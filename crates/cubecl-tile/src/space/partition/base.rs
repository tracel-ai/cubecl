//! A [`Space`] and the [`Level`]s that cut it, held as one value.

use cubecl::{prelude::*, unexpanded};

use crate::{
    ComputeScope, Decline, Dimension, Level, LevelTable, Region, RegionExpand, Space, Walk,
};

use super::StatedPartitioning;
use crate::launch::arg::last_arrival;
use crate::launch::arg::relay;

/// Why a partitioning does not fold by a factor of zero.
const FOLDED_BY_NOTHING: &str = "a partitioning folds by a positive factor";

/// Why a partitioning does not fold where the factor does not divide the extent.
const FOLD_CUTS_THE_EXTENT: &str =
    "the folding factor should divide the extent along the folded dimension";

/// Why a partitioning does not fold where the factor does not divide a level's tile.
const FOLD_CUTS_A_TILE: &str =
    "the folding factor should divide every level's tile along the folded dimension";

/// A space with the levels that partition it, outermost first: what a kernel's loops iterate.
///
/// # Assumptions
///
/// - Each level is finer than the one before it. Nothing checks this one: a coarser level below
///   a finer one cuts windows past its parent's box, which the overhang masks, so it costs work,
///   not results.
/// - At most one level distributes over a scope, but for cube levels riding different grid axes
///   ([`Levels::cubes`](crate::Levels::cubes)); a cube's planes are dealt singly or in groups of
///   one size.
/// - A level spanning the launch is the outermost, beside no cube level, no filling plane and,
///   for one dealing the launch's units, no plane level.
#[derive(CubeType, CubeLaunch, Debug, Clone, PartialEq, Eq, Hash)]
pub struct Partitioning {
    space: Space,
    #[cube(comptime)]
    levels: Vec<Level>,
}

/// The comptime partitioning of a runtime one.
impl PartitioningExpand {
    #[allow(clippy::should_implement_trait)]
    pub fn clone(&self) -> Partitioning {
        Partitioning::new(self.space.clone(), self.levels.clone())
    }

    pub fn space(&self) -> Space {
        self.space.clone()
    }
}

/// The comptime reads of a partitioning a kernel is handed.
impl PartitioningExpand {
    /// The levels, outermost first.
    pub fn levels(&self) -> &[Level] {
        &self.levels
    }
}

impl Partitioning {
    /// The levels, outermost first.
    pub fn levels(&self) -> &[Level] {
        &self.levels
    }

    /// Level `i`, outermost first.
    ///
    /// # Assumptions
    ///
    /// The partitioning has more than `i` levels.
    ///
    /// # Panics
    ///
    /// Where `i` breaks that Assumption.
    pub fn level(&self, i: usize) -> Level {
        self.levels[i].clone()
    }
}

#[cube]
impl Partitioning {
    /// The space these levels cut.
    pub fn space(&self) -> &Space {
        &self.space
    }

    /// The regions of the first level: what `for cube in space` iterates.
    pub fn walk(&self) -> Walk {
        Region::root(self).walk()
    }

    /// The regions of `level` over this space, a level of the kernel's own.
    pub fn over(&self, #[comptime] level: &Level) -> Walk {
        Walk::of(&self.space, level.clone(), Region::root(self))
    }
}

impl Partitioning {
    /// `space` cut by `levels`, outermost first: a scope's instances take one level's tiles, and a
    /// cube one tile of each cube level riding its own grid axes.
    ///
    /// # Panics
    ///
    /// Where `levels` break the type's second or third Assumption.
    pub fn new(space: Space, levels: Vec<Level>) -> Self {
        StatedPartitioning {
            space: &space,
            levels: &levels,
        }
        .assert_valid();
        Self { space, levels }
    }

    /// This partitioning folded by `factor` along `dimension`: `dimension`'s extent and every
    /// level's tile along it divided by `factor`, everything else as it is. What an operand
    /// `factor` times narrower along `dimension` than the space is cut by, each of its boxes the
    /// one a region of this partitioning covers, folded
    /// ([`Region::folded_along`](crate::Region::folded_along)).
    ///
    /// # Assumptions
    ///
    /// The space holds `dimension`.
    ///
    /// # Guarantees
    ///
    /// - The same levels, in the same cube order, so the same cube count and cube dim.
    /// - Every level's count of tiles along `dimension` is unchanged, so a region's step
    ///   coordinates name the same cube and the same instances in both.
    /// - A dynamic extent stays dynamic.
    ///
    /// # Errors
    ///
    /// [`Decline::Unserved`] where `factor` is zero, or does not divide a level's tile along
    /// `dimension` or a static extent along it.
    ///
    /// # Panics
    ///
    /// Where `dimension` breaks the Assumption.
    pub fn folded(&self, dimension: Dimension, factor: usize) -> Result<Partitioning, Decline> {
        if factor == 0 {
            return Err(Decline::Unserved {
                why: FOLDED_BY_NOTHING,
            });
        }
        let space = self
            .space
            .folded(dimension, factor)
            .ok_or(Decline::Unserved {
                why: FOLD_CUTS_THE_EXTENT,
            })?;
        let levels = self
            .levels
            .iter()
            .map(|level| level.folded(dimension, factor))
            .collect::<Option<Vec<_>>>()
            .ok_or(Decline::Unserved {
                why: FOLD_CUTS_A_TILE,
            })?;
        Ok(Partitioning::new(space, levels))
    }

    /// This partitioning with every extent `Dynamic`.
    pub fn all_dynamic(self) -> Self {
        Partitioning {
            space: self.space.all_dynamic(),
            levels: self.levels,
        }
    }

    /// This partitioning's table with a name for each dimension; unnamed dimensions print their
    /// index.
    pub fn table<'a>(&'a self, labels: &'a [(Dimension, &'a str)]) -> LevelTable<'a> {
        LevelTable::new(self, labels)
    }

    /// The leaf the levels reach.
    pub fn leaf(&self) -> Space {
        self.as_stated().leaf()
    }

    /// Whether some level's tile reaches past the extent of `dimension` handed to it
    /// ([`Level::overhangs`]).
    ///
    /// # Assumptions
    ///
    /// `dimension` is static in the space: only the concrete space knows a dynamic one's extent.
    ///
    /// # Panics
    ///
    /// Where `dimension` breaks that Assumption.
    pub fn overhangs(&self, dimension: Dimension) -> bool {
        self.as_stated().overhangs(dimension)
    }

    /// The one level distributed over `scope`'s workers, if any.
    pub fn level_distributed(&self, scope: ComputeScope) -> Option<&Level> {
        self.as_stated().level_distributed(scope)
    }

    /// The tiles along `dimension` that a level hands its units in turns, where one does.
    pub fn distributed(&self, dimension: Dimension) -> Option<usize> {
        self.as_stated().distributed(dimension)
    }

    /// The box one of `scope`'s instances covers: the space cut down through the innermost level
    /// distributed over it.
    ///
    /// # Assumptions
    ///
    /// Some level distributes over `scope`.
    ///
    /// # Panics
    ///
    /// Where `scope` breaks that Assumption.
    pub fn box_of(&self, scope: ComputeScope) -> Space {
        self.as_stated().box_of(scope)
    }

    /// The cube grid these levels distribute to.
    pub fn cube_count(&self) -> CubeCount {
        self.as_stated().cube_count()
    }

    /// Planes one cube holds: the levels' plane cuts, each plane group's planes, plus any that
    /// only fill; where the planes or units span the launch, the cubes their order groups them in.
    pub fn planes_per_cube(&self) -> u32 {
        self.as_stated().planes_per_cube()
    }

    /// Planes the cube holds that fill a walk's stages and take no tile
    /// ([`Levels::filled_by`](crate::Levels::filled_by)).
    pub fn fillers(&self) -> u32 {
        self.as_stated().fillers()
    }

    /// Units one instance holds; `1` where no level cuts to units or they take tiles in turns.
    pub fn units(&self) -> u32 {
        self.as_stated().units()
    }

    /// The cube this partitioning asks for at `plane_size`; where the units span the launch, the
    /// cube they are grouped in, whatever `plane_size`.
    pub fn cube_dim(&self, plane_size: u32) -> CubeDim {
        self.as_stated().cube_dim(plane_size)
    }
}

impl Partitioning {
    /// The arrival counters a [`LastArrival`](crate::launch::LastArrival) under this partitioning counts its runs in through:
    /// one `u32` a box of its shared cube level, holding zero.
    pub fn arrival_counters(&self) -> usize {
        last_arrival::arrival_counters(self)
    }

    /// The shape of a [`LastArrival`](crate::launch::LastArrival)'s slots for an output over `dimensions`, in that order: two
    /// cube boxes a run of the shared cube level, stacked along the first of `dimensions`.
    ///
    /// # Panics
    ///
    /// Where the outermost level shares no grid, or does not cut the first of `dimensions` by a
    /// stated tile.
    pub fn arrival_slots(&self, dimensions: &[Dimension]) -> cubecl::zspace::Shape {
        last_arrival::arrival_slots(self, dimensions)
    }

    /// The turn counters a [`Relay`](crate::launch::Relay) under this partitioning passes its boxes on through: one
    /// `u32` a cube, holding zero.
    pub fn relay_counters(&self) -> usize {
        relay::relay_counters(self)
    }
}

#[cube]
impl Partitioning {
    /// `space` cut by `levels`, as a kernel builds one it was not handed.
    pub(crate) fn from_parts(space: Space, #[comptime] levels: Vec<Level>) -> Partitioning {
        Partitioning { space, levels }
    }
}

/// Host-side stand-in for `for plane in space`; never runs.
impl IntoIterator for Partitioning {
    type Item = Region;
    type IntoIter = std::vec::IntoIter<Region>;

    fn into_iter(self) -> Self::IntoIter {
        unexpanded!()
    }
}

impl IntoIterator for &Partitioning {
    type Item = Region;
    type IntoIter = std::vec::IntoIter<Region>;

    fn into_iter(self) -> Self::IntoIter {
        unexpanded!()
    }
}

/// `for region in partitioning` iterates its first level.
impl Iterable for PartitioningExpand {
    type Item = RegionExpand;

    fn expand(self, scope: &Scope, body: &mut dyn FnMut(&Scope, RegionExpand)) {
        RegionExpand::__expand_root(scope, &self).expand(scope, body)
    }

    fn expand_unroll(self, scope: &Scope, body: &mut dyn FnMut(&Scope, RegionExpand)) {
        RegionExpand::__expand_root(scope, &self).expand_unroll(scope, body)
    }
}

/// `for cube in &space`: the same, leaving `space` to the body.
impl Iterable for &PartitioningExpand {
    type Item = RegionExpand;

    fn expand(self, scope: &Scope, body: &mut dyn FnMut(&Scope, RegionExpand)) {
        RegionExpand::__expand_root(scope, self).expand(scope, body)
    }

    fn expand_unroll(self, scope: &Scope, body: &mut dyn FnMut(&Scope, RegionExpand)) {
        RegionExpand::__expand_root(scope, self).expand_unroll(scope, body)
    }
}

impl Partitioning {
    /// This partitioning's space and levels, as the data its queries read.
    pub(crate) fn as_stated(&self) -> StatedPartitioning<'_> {
        StatedPartitioning {
            space: &self.space,
            levels: &self.levels,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Coverage, CubeAxis, Levels};

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);
    const K: Dimension = Dimension(2);

    /// A cube grid over `M`/`N`, a `K` walk, then one partition per plane.
    fn staged_with_fillers(fillers: usize) -> Partitioning {
        Partitioning::new(
            Space::new(&[(M, 256), (N, 256), (K, 512)]),
            Levels::leaf(&[(M, 64), (N, 64), (K, 64)])
                .planes(&[(M, 2), (N, 2)])
                .walk_every(&[K])
                .filled_by(fillers)
                .cubes(&[M, N])
                .build(),
        )
    }

    #[test]
    fn a_walk_with_no_fillers_is_the_partitioning_it_always_was() {
        let plain = staged_with_fillers(0);
        assert_eq!(plain.fillers(), 0);
        assert_eq!(plain.planes_per_cube(), 4);
        assert_eq!(plain.cube_dim(32), CubeDim::new_2d(32, 4));
    }

    /// Filling planes widen the cube and change nothing else.
    #[test]
    fn a_filling_plane_widens_the_cube_and_nothing_else() {
        let plain = staged_with_fillers(0);
        let filled = staged_with_fillers(1);

        assert_eq!(filled.planes_per_cube(), plain.planes_per_cube() + 1);
        assert_eq!(filled.cube_dim(32), CubeDim::new_2d(32, 5));

        assert_eq!(
            filled
                .as_stated()
                .instances(Coverage::Distribute(ComputeScope::Plane)),
            plain
                .as_stated()
                .instances(Coverage::Distribute(ComputeScope::Plane))
        );
        assert_eq!(filled.units(), plain.units());
        for cube_axis in [CubeAxis::X, CubeAxis::Y, CubeAxis::Z] {
            assert_eq!(
                filled.as_stated().cube_instances(cube_axis),
                plain.as_stated().cube_instances(cube_axis)
            );
        }
    }

    #[test]
    fn the_fillers_of_every_level_are_counted() {
        assert_eq!(staged_with_fillers(3).fillers(), 3);
    }

    /// Only a walk can be filled.
    #[test]
    #[should_panic(expected = "only a walk's regions are staged")]
    fn a_level_that_distributes_its_tiles_cannot_be_filled_by_anyone() {
        Levels::leaf(&[(M, 64)])
            .planes(&[(M, 2)])
            .filled_by(1)
            .build();
    }

    /// The overhanging dimensions are the ones some level's tile fails to divide, asked dimension
    /// by dimension, in the space's order: an edge at the cube level, one only a plane's box meets,
    /// and none.
    #[test]
    fn the_overhanging_dimensions_are_the_ones_some_level_overhangs() {
        let partitioning = Partitioning::new(
            Space::new(&[(M, 200), (N, 256), (K, 96)]),
            Levels::leaf(&[(M, 64), (N, 48), (K, 32)])
                .planes(&[(M, 2), (N, 2)])
                .walk_every(&[K])
                .cubes(&[M, N])
                .build(),
        );
        let asked: Vec<Dimension> = [M, N, K]
            .into_iter()
            .filter(|&dimension| partitioning.overhangs(dimension))
            .collect();
        assert_eq!(partitioning.as_stated().overhanging(), asked);
        assert_eq!(asked, vec![M, N]);
        assert!(staged_with_fillers(0).as_stated().overhanging().is_empty());
    }

    /// A scope's box is the space cut down through its level, whatever walks inside it.
    #[test]
    fn a_scope_covers_the_box_its_level_cuts() {
        let partitioning = staged_with_fillers(0);
        let cube = Space::new(&[(M, 128), (N, 128), (K, 512)]);
        assert_eq!(partitioning.box_of(ComputeScope::Cube), cube);
        let plane = Space::new(&[(M, 64), (N, 64), (K, 64)]);
        assert_eq!(partitioning.box_of(ComputeScope::Plane), plane);
    }

    /// A CPU-matmul-shaped scheme: cube tiles of `planes x leaf` leaves over `(m, n, k)`, `K`
    /// handed down whole to the cube and stepped by `leaf_k` under the plane grid.
    fn cpu_matmul_nest(m: usize, n: usize, k: usize) -> Partitioning {
        let (leaf_m, leaf_n, leaf_k) = (8, 8, 4);
        let (planes_m, planes_n) = (2, 4);
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, leaf_m), (N, leaf_n), (K, leaf_k)])
                .walk_every(&[K])
                .walk(&[(M, planes_m), (N, planes_n)])
                .walk_every(&[M, N])
                .build(),
        )
    }

    /// Every level divides: cube tiles 16×32, leaves 8×8×4.
    #[test]
    fn overhangs_nothing_where_every_level_divides() {
        let partitioning = cpu_matmul_nest(64, 64, 16);
        assert!(!partitioning.overhangs(M));
        assert!(!partitioning.overhangs(N));
        assert!(!partitioning.overhangs(K));
    }

    /// m = 40 is not a multiple of the cube tile (16): M overhangs (the CPU matmul's `check_m`).
    /// Within a cube the plane split is exact by construction, so the leaf level adds nothing.
    #[test]
    fn overhangs_where_the_cube_tile_misdivides() {
        assert!(cpu_matmul_nest(40, 64, 16).overhangs(M));
    }

    /// K is handed to the cube whole (nothing to overhang); k = 18 fails only at the leaf
    /// (`leaf_k` = 4): the deeper every-level alone drives the overhang (the CPU matmul's
    /// `check_k`).
    #[test]
    fn overhangs_where_only_the_leaf_misdivides() {
        let partitioning = cpu_matmul_nest(64, 64, 18);
        assert!(partitioning.overhangs(K));
        assert!(!partitioning.overhangs(M));
    }

    /// The cubes a static count launches along x, y and z.
    fn grid(count: CubeCount) -> Option<(u32, u32, u32)> {
        match count {
            CubeCount::Static(x, y, z) => Some((x, y, z)),
            CubeCount::Dynamic(_) => None,
        }
    }

    /// A cube grid over `M`/`N` in snaking strips, planes and a `K` walk below it, at an `N` the
    /// cube tile overhangs.
    fn swizzled_grid(n: usize, leaf_n: usize) -> Partitioning {
        Partitioning::new(
            Space::new(&[(M, 192), (N, n), (K, 64)]),
            Levels::leaf(&[(M, 16), (N, leaf_n), (K, 32)])
                .planes(&[(M, 2), (N, 2)])
                .walk_every(&[K])
                .cubes(&[M, N])
                .ordered(crate::CubeOrder::SwizzleRow(2))
                .build(),
        )
    }

    /// Folding by 2 along `N` halves its extent and every tile along it, and keeps the grid: the
    /// count of cubes along `N` is the same at the halved overhanging extent.
    #[test]
    fn a_folded_partitioning_keeps_the_grid_and_order() {
        let product = swizzled_grid(200, 32);
        let folded = product.folded(N, 2).unwrap();

        assert_eq!(folded, swizzled_grid(100, 16));
        assert_eq!(grid(folded.cube_count()), grid(product.cube_count()));
        assert_eq!(folded.cube_dim(32), product.cube_dim(32));
        assert_eq!(folded.levels()[0].order(), product.levels()[0].order());
    }

    #[test]
    fn folding_declines_a_tile_the_factor_does_not_divide() {
        assert_eq!(
            swizzled_grid(192, 24).folded(N, 16),
            Err(Decline::Unserved {
                why: FOLD_CUTS_A_TILE
            })
        );
    }

    #[test]
    fn folding_declines_an_extent_the_factor_does_not_divide() {
        assert_eq!(
            swizzled_grid(201, 32).folded(N, 2),
            Err(Decline::Unserved {
                why: FOLD_CUTS_THE_EXTENT
            })
        );
    }

    #[test]
    fn folding_by_nothing_declines() {
        assert_eq!(
            swizzled_grid(200, 32).folded(N, 0),
            Err(Decline::Unserved {
                why: FOLDED_BY_NOTHING
            })
        );
    }

    /// A dynamic extent has no size to divide on the host, and stays dynamic.
    #[test]
    fn a_dynamic_extent_folds_to_a_dynamic_one() {
        let dynamic = swizzled_grid(200, 32).all_dynamic();
        assert!(dynamic.folded(N, 2).unwrap().space().is_dynamic(N));
    }

    #[test]
    fn overhangs_with_no_level_never() {
        // No level: nothing to misdivide.
        assert!(!Partitioning::new(Space::new(&[(M, 7)]), vec![]).overhangs(M));
    }
}
