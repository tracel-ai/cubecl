//! The order a plane level spanning the launch hands its tiles to the launch's planes
//! ([`PlaneOrder`]), and the cubes a unit level spanning the launch groups its units in
//! ([`UnitCube`]).

use cubecl::prelude::*;

use super::{CubeOrder, Level};
use crate::space::extent::Shape;
use crate::{Dimension, Space};

/// Fallback grid-dimension limits used only when a caller asks for a grid or overhang without
/// supplying a device's `HardwareProperties::max_cube_count` (the lowest common denominator across
/// GPU APIs such as WebGPU and Vulkan).
pub const FALLBACK_MAX_CUBE_COUNT: (u32, u32, u32) =
    (u16::MAX as u32, u16::MAX as u32, u16::MAX as u32);

/// Largest divisor-search bound before falling back to a rectangular spill, keeping `grid`
/// strictly bounded even on runtimes with `u32::MAX` grid dimensions.
const MAX_DIVISOR_SEARCH: usize = u16::MAX as usize;

/// The device's `max_cube_count` read from the expansion `Scope`, or [`FALLBACK_MAX_CUBE_COUNT`]
/// when the scope names no device.
#[cube]
pub fn device_max_cube_count() -> comptime_type!((u32, u32, u32)) {
    intrinsic!(|scope| {
        scope
            .state()
            .device_properties
            .as_ref()
            .map_or(FALLBACK_MAX_CUBE_COUNT, |device| {
                device.hardware.max_cube_count
            })
    })
}

/// The order the planes of a launch take a level's tiles in, where a plane level spans the launch
/// rather than one cube ([`Levels::launch_planes`](crate::Levels::launch_planes)): in blocks, each
/// a box of tiles held by consecutive planes, the blocks taken in a [`CubeOrder`] over their grid.
///
/// A plane of the launch is numbered by its cube and its place in it, `cube · planes_per_cube +
/// UNIT_POS_Y`, the cube read off the grid's `x` and `y`. Where a block holds a cube's planes,
/// as it does unless [`cubes_of`](PlaneOrder::cubes_of) says otherwise, each cube takes one block,
/// and the launch deals its tiles as a cube level with a plane level inside it would. Any order
/// is right: the planes share nothing, so the order only says which tiles the planes of one cube
/// take together.
///
/// # Guarantees
///
/// Every plane the launch spawns walks one tile, as every plane of a cube level's cube does: a
/// plane past the last tile, of a block the edge cuts short or of a cube past the last block,
/// walks one past the grid, which the binding masks (`PlaneOrder::overruns`). So the planes of a
/// cube all reach any barrier one of them meets.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct PlaneOrder {
    /// Tiles one block holds along each dimension it names, in the order named; along a dimension
    /// it does not name, one. A Keyed Usage by dimension, and an Arrival Usage in the order named.
    block: Shape,
    block_order: CubeOrder,
    /// The launch's `y`.
    planes_per_cube: usize,
    /// At most this many cubes, their planes walking the tiles past the launch's grid-stride
    /// ([`capped`](PlaneOrder::capped)); every block a cube of its own where `None`.
    cubes: Option<usize>,
}

impl PlaneOrder {
    /// Blocks of `block` tiles, one tile a plane, taken in `block_order`, one block a cube: what a
    /// cube level holding a plane level of `block` hands out.
    ///
    /// # Assumptions
    ///
    /// `block` names each dimension once, each at least one tile.
    ///
    /// # Panics
    ///
    /// Where `block` holds no tile along a dimension.
    pub fn new(block: &[(Dimension, usize)], block_order: CubeOrder) -> Self {
        for &(dimension, tiles) in block {
            assert!(
                tiles > 0,
                "PlaneOrder: a block holds no tile along {dimension:?}"
            );
        }
        let block = Space::new(block).shape().clone();
        let planes_per_cube = block.cells();
        Self {
            block,
            block_order: block_order.canonicalize(),
            planes_per_cube,
            cubes: None,
        }
    }

    /// This order launching at most `cubes` cubes: a plane then walks a tile, then the one a whole
    /// launch of planes further, until it runs past the last, as a persistent kernel's do. Fewer,
    /// longer-lived planes, where a launch of a plane a tile spends its time starting planes. The
    /// blocks are one cube's each and span one dimension.
    pub fn capped(self, cubes: usize) -> Self {
        assert!(
            cubes > 0,
            "PlaneOrder::capped: a launch holds at least one cube"
        );
        assert!(
            self.block.rank() == 1,
            "PlaneOrder::capped: the planes walk the tiles of one dimension grid-stride, not {}",
            self.block.rank()
        );
        Self {
            cubes: Some(cubes),
            ..self
        }
    }

    /// This order with the launch's cubes holding `planes` planes each, which need not be a
    /// block's: a block then spans several cubes, or a cube several blocks.
    pub fn cubes_of(self, planes: usize) -> Self {
        assert!(
            planes > 0,
            "PlaneOrder::cubes_of: a cube holds at least one plane"
        );
        Self {
            planes_per_cube: planes,
            ..self
        }
    }

    pub fn planes_per_cube(&self) -> usize {
        self.planes_per_cube
    }

    /// Tiles one block holds along `dimension`.
    pub fn block_along(&self, dimension: Dimension) -> usize {
        self.block.along(dimension)
    }

    pub fn block_order(&self) -> CubeOrder {
        self.block_order
    }
}

impl PlaneOrder {
    /// The most cubes the launch holds, where [`capped`](Self::capped).
    pub(crate) fn cap(&self) -> Option<usize> {
        self.cubes
    }

    pub(crate) fn block_dimensions(&self) -> impl Iterator<Item = Dimension> + '_ {
        self.block.dimensions()
    }

    /// Planes one block holds, a tile each.
    pub(crate) fn block_planes(&self) -> usize {
        self.block.cells()
    }

    /// Whether each cube takes one block.
    pub(crate) fn one_block_a_cube(&self) -> bool {
        self.block_planes() == self.planes_per_cube
    }

    /// The grid's `x` and `y` for `level`'s blocks over `space` within `max_cube_count`: every
    /// block's planes in cubes of [`planes_per_cube`](Self::planes_per_cube), laid along `x` and
    /// spilling into `y` past `max_cube_count.0`. At least one cube, so an empty problem divides
    /// by no empty dimension. Static extents only.
    ///
    /// A spill lays the cubes out exactly where it can: `x` is the widest count up to
    /// `max_cube_count.0` that divides the cubes with `y <= max_cube_count.1`, so no cube runs
    /// past the last block. Only a count with no such divisor rounds `y` up, and leaves the spare
    /// cubes [`overruns`](Self::overruns) masks.
    pub(crate) fn grid(
        &self,
        level: &Level,
        space: &Space,
        max_cube_count: (u32, u32, u32),
    ) -> (usize, usize) {
        let planes = self.blocks(level, space) * self.block_planes();
        let cubes = planes.div_ceil(self.planes_per_cube).max(1);
        let cubes = self.cubes.map_or(cubes, |cap| cubes.min(cap));
        let max_x = (max_cube_count.0 as usize).max(1);
        if cubes <= max_x {
            return (cubes, 1);
        }
        let max_y = (max_cube_count.1 as usize).max(1);
        let min_rows = cubes.div_ceil(max_x);
        if min_rows > max_y {
            return (max_x, min_rows);
        }
        let root = cubes.isqrt();
        if max_y.min(root) > MAX_DIVISOR_SEARCH {
            return (max_x, min_rows);
        }
        let x = (min_rows..=max_y.min(root))
            .find(|&rows| cubes.is_multiple_of(rows))
            .map(|rows| cubes / rows)
            .or_else(|| {
                let min_x = cubes.div_ceil(max_y).max(1);
                (min_x..=root.min(max_x))
                    .rev()
                    .find(|&x| cubes.is_multiple_of(x))
            })
            .unwrap_or(max_x);
        (x, cubes.div_ceil(x))
    }

    /// Whether some plane the launch spawns for `level` over `space` within `max_cube_count` walks
    /// a tile past the last along `dimension`, so the binding masks it there: where the edge cuts a
    /// block short along `dimension`, or where the grid holds more planes than the blocks do and
    /// the blocks past the last land past `dimension`
    /// ([`block_coords`](crate::space::walk::launch_span::block_coords)). `dimension` is static;
    /// where an extent the grid counts is only the launch's, the planes may run past it, and it is
    /// masked.
    pub(crate) fn overruns(
        &self,
        level: &Level,
        space: &Space,
        dimension: Dimension,
        max_cube_count: (u32, u32, u32),
    ) -> bool {
        self.overruns_with(level, space, dimension, || {
            self.grid(level, space, max_cube_count)
        })
    }

    /// [`overruns`](Self::overruns) for a launch running on an explicitly stated 2D cube `grid`.
    pub(crate) fn overruns_grid(
        &self,
        level: &Level,
        space: &Space,
        dimension: Dimension,
        grid: (usize, usize),
    ) -> bool {
        self.overruns_with(level, space, dimension, || grid)
    }

    fn overruns_with(
        &self,
        level: &Level,
        space: &Space,
        dimension: Dimension,
        grid: impl FnOnce() -> (usize, usize),
    ) -> bool {
        let ragged = !level
            .tiles(space, dimension)
            .is_multiple_of(self.block_along(dimension));
        if ragged {
            return true;
        }
        // A capped launch's planes stop at the last tile rather than run past it.
        if self.cubes.is_some() {
            return false;
        }
        if !self.spare_blocks_land_past(level, space, dimension) {
            return false;
        }
        if level
            .dimensions()
            .into_iter()
            .any(|dimension| space.is_dynamic(dimension))
        {
            return true;
        }
        let (x, y) = grid();
        x.saturating_mul(y).saturating_mul(self.planes_per_cube)
            > self.blocks(level, space) * self.block_planes()
    }

    /// Blocks `level` holds over `space`, the edge's counted.
    fn blocks(&self, level: &Level, space: &Space) -> usize {
        level
            .dimensions()
            .map(|dimension| {
                level
                    .tiles(space, dimension)
                    .div_ceil(self.block_along(dimension))
            })
            .product()
    }

    /// Whether a block index past the last can land past `dimension`
    /// ([`block_coords`](crate::space::walk::launch_span::block_coords)): the one dimension; of
    /// two, the one the order runs out along, and the other too where the order's strips leave a
    /// narrower last one, down which the index runs on; of more, the outermost, which is never
    /// wrapped.
    fn spare_blocks_land_past(&self, level: &Level, space: &Space, dimension: Dimension) -> bool {
        let dimensions: Vec<Dimension> = level.dimensions().collect();
        match dimensions.len() {
            1 => dimension == dimensions[0],
            2 => match self.block_order.canonicalize() {
                CubeOrder::RowMajor => dimension == dimensions[1],
                CubeOrder::SwizzleRow(width) => {
                    dimension == dimensions[0]
                        || self.strips_are_ragged(level, space, dimensions[0], width)
                }
                CubeOrder::SwizzleCol(width) => {
                    dimension == dimensions[1]
                        || self.strips_are_ragged(level, space, dimensions[1], width)
                }
            },
            _ => dimension == dimensions[dimensions.len() - 1],
        }
    }

    /// Whether strips of `width` blocks along `across` leave a narrower last one, or may: the
    /// launch alone knows a dynamic extent's blocks.
    fn strips_are_ragged(
        &self,
        level: &Level,
        space: &Space,
        across: Dimension,
        width: usize,
    ) -> bool {
        space.is_dynamic(across)
            || !level
                .tiles(space, across)
                .div_ceil(self.block_along(across))
                .is_multiple_of(width)
    }
}

/// The cubes a unit level spanning the launch groups its units in
/// ([`Levels::launch_units`](crate::Levels::launch_units)): `plane_count` planes of `plane_unit_count` units
/// each. The units share nothing, so the cube is only how the launch groups them.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct UnitCube {
    pub plane_unit_count: usize,
    pub plane_count: usize,
}

impl UnitCube {
    /// Units one cube holds.
    pub fn units(&self) -> usize {
        self.plane_unit_count * self.plane_count
    }
}

impl UnitCube {
    /// The order the launch's units take a level's tiles in: one tile a unit, the tiles in row
    /// order, [`units`](Self::units) a cube.
    pub(crate) fn order(&self) -> PlaneOrder {
        PlaneOrder::new(&[], CubeOrder::RowMajor).cubes_of(self.units())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::prelude::CubeCount;

    use crate::{Levels, Partitioning};

    const N: Dimension = Dimension(0);

    /// The grid's `x`, `y` and `z`.
    fn counts(partitioning: &Partitioning) -> (u32, u32, u32) {
        let CubeCount::Static(x, y, z) = partitioning.cube_count() else {
            unreachable!("a static space lays a static grid");
        };
        (x, y, z)
    }

    /// One plane a tile of two along `N`, one plane a cube, over `columns`.
    fn one_plane_a_cube_over_columns(columns: usize) -> Partitioning {
        Partitioning::new(
            Space::new(&[(N, columns)]),
            Levels::leaf(&[(N, 2)])
                .launch_planes(&[N], PlaneOrder::new(&[(N, 1)], CubeOrder::RowMajor))
                .build(),
        )
    }

    /// Over blocks whose last strip is narrower, spare planes run past the strips' far end too.
    #[test]
    fn spare_planes_overrun_the_far_end_of_a_ragged_strip() {
        const M: Dimension = Dimension(1);
        let partitioning = Partitioning::new(
            Space::new(&[(M, 1), (N, 3)]),
            Levels::leaf(&[(M, 1), (N, 1)])
                .launch_planes(
                    &[M, N],
                    PlaneOrder::new(&[], CubeOrder::SwizzleRow(2)).cubes_of(2),
                )
                .build(),
        );
        assert!(partitioning.overhangs(N));
    }

    /// A capped launch's planes walk one dimension: two are refused on the host.
    #[test]
    #[should_panic(expected = "a capped launch's cubes take a block each")]
    fn a_capped_launch_over_two_dimensions_is_refused() {
        const M: Dimension = Dimension(1);
        Levels::leaf(&[(M, 1), (N, 1)])
            .launch_planes(
                &[M, N],
                PlaneOrder::new(&[(M, 2)], CubeOrder::RowMajor).capped(4),
            )
            .build();
    }

    /// More cubes than one dimension takes are laid out exactly where a count one dimension takes
    /// divides them: a vocabulary of columns, two a plane, spills into a second row of the same
    /// width, and no plane runs past the last tile. A count with no such divisor, a prime past
    /// one dimension, still spills into a row it does not fill, and overruns it.
    #[test]
    fn a_spill_divides_the_cubes_where_it_can() {
        let vocabulary = one_plane_a_cube_over_columns(151_936);
        assert_eq!(counts(&vocabulary), (37_984, 2, 1));
        assert!(!vocabulary.overhangs(N));

        let prime = one_plane_a_cube_over_columns(2 * 65_537);
        assert_eq!(counts(&prime), (FALLBACK_MAX_CUBE_COUNT.0, 2, 1));
        assert!(prime.overhangs(N));
    }

    /// A device whose `x` grid dimension holds more cubes than the 16-bit fallback keeps the grid
    /// one-dimensional with no spill and no overrun.
    #[test]
    fn a_wider_device_grid_avoids_spilling_into_y() {
        let prime = one_plane_a_cube_over_columns(2 * 65_537);
        let wide = (u32::MAX, u32::from(u16::MAX), u32::from(u16::MAX));
        let CubeCount::Static(x, y, z) = prime.as_stated().cube_count_for(wide) else {
            unreachable!("a static space lays a static grid");
        };
        assert_eq!((x, y, z), (65_537, 1, 1));
        assert!(prime.as_stated().overhanging_for(wide).is_empty());
    }

    /// When the minimum row count already exceeds `max_y`, `grid` returns the unclipped spill so
    /// launch validation declines it as past the device grid limit.
    #[test]
    fn a_grid_exceeding_max_y_returns_the_spilled_row_count() {
        let launch = one_plane_a_cube_over_columns(2 * 250);
        let tiny = (10, 10, 1);
        let CubeCount::Static(x, y, z) = launch.as_stated().cube_count_for(tiny) else {
            unreachable!("a static space lays a static grid");
        };
        assert_eq!((x, y, z), (10, 25, 1));
    }

    /// When `min_rows > isqrt(cubes)`, the fallback divisor scan finds the largest exact `x <= max_x`
    /// with `y <= max_y`.
    #[test]
    fn a_spill_finds_exact_divisors_below_the_square_root() {
        let launch = one_plane_a_cube_over_columns(2 * 210);
        let narrow_x = (14, 20, 1);
        let CubeCount::Static(x, y, z) = launch.as_stated().cube_count_for(narrow_x) else {
            unreachable!("a static space lays a static grid");
        };
        assert_eq!((x, y, z), (14, 15, 1));
        assert!(launch.as_stated().overhanging_for(narrow_x).is_empty());
    }

    /// A grid one dimension holds stays one row.
    #[test]
    fn a_grid_one_dimension_holds_is_one_row() {
        assert_eq!(
            counts(&one_plane_a_cube_over_columns(2 * 1000)),
            (1000, 1, 1)
        );
    }

    /// A box projected off the cut space, lacking a dimension the level cuts, is asked about the
    /// dimensions it has: the planes are consulted over the cut space, where `N` is present, and
    /// the box alone is never asked for `N`.
    #[test]
    fn a_box_lacking_a_cut_dimension_is_asked_over_the_cut_space() {
        const M: Dimension = Dimension(1);
        let parent = Space::new(&[(N, 4), (M, 4)]);
        let levels = Levels::leaf(&[(N, 1), (M, 1)])
            .launch_planes(&[N, M], PlaneOrder::new(&[], CubeOrder::RowMajor))
            .build();
        let rows_only = Space::new(&[(M, 4)]);
        assert!(!levels[0].overhangs(&parent, &rows_only, M));
    }

    /// Spare planes the launch spawns past `M` are reported on a box that holds only `M`, even
    /// though that box alone counts no spare block: a block count with no exact grid divisor.
    #[test]
    fn a_launch_with_spare_planes_overhangs_a_box_lacking_the_other_dimension() {
        const M: Dimension = Dimension(1);
        let parent = Space::new(&[(N, 65_537), (M, 2)]);
        let levels = Levels::leaf(&[(N, 1), (M, 1)])
            .launch_planes(&[N, M], PlaneOrder::new(&[], CubeOrder::RowMajor))
            .build();
        let rows_only = Space::new(&[(M, 2)]);
        assert!(levels[0].overhangs(&parent, &rows_only, M));
    }
}
