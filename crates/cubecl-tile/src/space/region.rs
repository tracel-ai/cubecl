//! Where a loop is: the box a kernel's loops reached ([`Region`]).

use super::{COPIED_LINE_DIMENSION, Level, Partitioning, Space};
use crate::tile::index;
use crate::{Coords, Dimension, Integer, IntegerExpand, MatrixDimensions, Path, Step, Walk};
use crate::{Leaves, Planes, Tile};
use cubecl::{prelude::*, unexpanded};

/// The path a kernel's loops took to a box, with the coordinates each loop handed out.
/// Iterating distributes the next level.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct Region {
    step_coords: Sequence<Coords<u32>>,
    /// The runtime sizes of the root's dynamic dimensions, positional.
    sizes: Sequence<usize>,
    #[cube(comptime)]
    path: Path,
}

#[cube]
impl Region {
    /// The regions of the level below this one.
    pub fn walk(&self) -> Walk {
        Walk::of(&self.child(), comptime!(self.path.next()), self.clone())
    }

    /// The regions at the partitioning's innermost level below this one, one loop per level
    /// between: a kernel reads the same however many levels its partitioning stacks there.
    pub fn leaves(&self) -> Leaves {
        Leaves::new(self)
    }

    /// The planes below this region, each once, at the first step of every walk between: what a
    /// plane holds across a walk, such as its rows, is the same at every step, while its
    /// coordinates along a walked dimension are the first step's.
    pub fn planes(&self) -> Planes {
        Planes::new(self)
    }

    /// The region one level below the root at coordinates `(c0, c1)` along the innermost two
    /// dimensions longer than one under `level`, `0` elsewhere, for a tile at `depth`. Comptime coordinates stay constant.
    pub fn trailing(
        #[comptime] depth: usize,
        #[comptime] space: Space,
        #[comptime] level: Level,
        c0: usize,
        c1: usize,
    ) -> Region {
        let edges = comptime!(MatrixDimensions::edges(&space));
        Region::cell(depth, &space, &level, edges, c0, c1)
    }

    /// The innermost level's coordinate along `dimension`; `0` when the dimension is absent.
    pub fn coord(&self, #[comptime] dimension: Dimension) -> usize {
        let last = comptime!(self.path.len() - 1);
        self.step_at(last).coord(dimension)
    }

    /// The first coordinate along `dimension` of the box this region covers, counted from its
    /// root's: every level's coordinate along `dimension` times the tile it cuts there. What a
    /// kernel bounds a walk of its own by, as an attention's causal queries bound the keys they
    /// read.
    pub fn origin(&self, #[comptime] dimension: Dimension) -> usize {
        let mut origin = 0usize;
        #[unroll]
        for i in 0..comptime!(self.path.len()) {
            if let Some(tile) = comptime!(self.path.level(i).tile(dimension)) {
                origin = origin_past(origin, self.step_at(i).coord(dimension), tile);
            }
        }
        origin
    }

    /// The regions of `level` over this region's own box.
    ///
    /// # Assumptions
    ///
    /// `level` is finer than this region's own level.
    pub fn over(&self, #[comptime] level: &Level) -> Walk {
        Walk::of(&self.child(), level.clone(), self.clone())
    }

    /// This region under its partitioning folded by `factor` along `dimension`
    /// ([`Partitioning::folded`]): the same step coordinates, so the box an operand bound under the
    /// folded partitioning holds for the same cube and instances. A product whose columns pair up
    /// reaches its half-width output at its own region folded by 2 along its columns.
    ///
    /// # Assumptions
    ///
    /// The region's partitioning, and every level its path took, fold by `factor` along
    /// `dimension` ([`Partitioning::folded`] returns `Ok`).
    ///
    /// # Guarantees
    ///
    /// [`origin`](Self::origin) along `dimension` is this region's divided by `factor`, and along
    /// every other dimension this region's.
    ///
    /// # Panics
    ///
    /// While the kernel expands, where the region breaks the Assumption.
    pub fn folded_along(
        &self,
        #[comptime] dimension: Dimension,
        #[comptime] factor: usize,
    ) -> Region {
        Region::new(
            self.step_coords.clone(),
            self.folded_sizes(dimension, factor),
            comptime!(self.path.folded(dimension, factor)),
        )
    }
}

#[cube]
impl Region {
    /// The regions of the level below this one, over what `tile` holds: along a dynamic dimension
    /// an index placed a run of `tile` along ([`Indexing::Run`](crate::Indexing::Run)), the run's tiles alone; along
    /// every other, this region's box. A tile whose entry names nothing, a coordinate past its
    /// dimension or an empty run, holds nothing, and the walk takes no step. What a cube walks its
    /// group's rows by, every operand it holds windowed by the same regions, and what a routine
    /// walks an indexed operand by, so a tile a padding row or a padding tile names does no work.
    pub fn walk_within(&self, tile: &Tile) -> Walk {
        index::walk_within(self, tile)
    }
}

#[cube]
impl Region {
    fn new(
        step_coords: Sequence<Coords<u32>>,
        sizes: Sequence<usize>,
        #[comptime] path: Path,
    ) -> Region {
        Region {
            step_coords,
            sizes,
            path,
        }
    }

    /// The empty path at the partitioning's space.
    pub(crate) fn root(partitioning: &Partitioning) -> Region {
        Region::rooted(
            partitioning.space(),
            comptime!(partitioning.levels().to_vec()),
            0usize,
        )
    }

    /// The empty path at `space`, which sits at `depth` in a partitioning of `levels`.
    pub(crate) fn rooted(
        space: &Space,
        #[comptime] levels: Vec<Level>,
        #[comptime] depth: usize,
    ) -> Region {
        Region::new(
            Sequence::new(),
            space.sizes().clone(),
            comptime!(Path::new(
                depth,
                Partitioning::new(space.clone(), levels),
                Vec::new()
            )),
        )
    }

    /// The region one level below the root at coordinates `(c0, c1)` along the first dimension of
    /// each of `edges`' two groups under `level`, `0` elsewhere, for a tile at `depth`.
    pub(crate) fn cell(
        #[comptime] depth: usize,
        #[comptime] space: &Space,
        #[comptime] level: &Level,
        #[comptime] edges: MatrixDimensions,
        c0: usize,
        c1: usize,
    ) -> Region {
        let rank = space.rank();
        let mut coords = Coords::<u32>::new();
        #[unroll]
        for p in 0..rank {
            // `cast`, not `as`, and `runtime` on the `0`: both keep a comptime coordinate constant.
            let c = if p == edges.row_split {
                c0.cast::<u32>()
            } else {
                col_coordinate(c1, p == edges.col_split)
            };
            coords.push(c);
        }
        let mut step_coords = Sequence::<Coords<u32>>::new();
        step_coords.push(coords);
        Region::new(
            step_coords,
            Sequence::new(),
            comptime!(Path::new(
                depth,
                Partitioning::new(space.clone(), Vec::new()),
                vec![level.clone()]
            )),
        )
    }

    /// The `i`-th step of the path.
    pub(crate) fn step_at(&self, #[comptime] i: usize) -> Step {
        Step::new(
            self.step_coords.index(i).clone(),
            comptime!(self.path.space_at(i)),
            comptime!(self.path.level(i).clone()),
            comptime!(self.path.depth() - self.path.len() + i),
        )
    }

    /// The box this region covers, as a runtime space.
    pub(crate) fn child(&self) -> Space {
        Space::with_sizes(&comptime!(self.path.child()), self.sizes.clone())
    }

    /// The line of a copy walk ([`Walk::copy`]) this region is: its coordinate along the walk's
    /// one dimension.
    pub(crate) fn copied_line(&self) -> usize {
        self.coord(COPIED_LINE_DIMENSION)
    }

    /// The root's runtime sizes with `dimension`'s divided by `factor`.
    fn folded_sizes(
        &self,
        #[comptime] dimension: Dimension,
        #[comptime] factor: usize,
    ) -> Sequence<usize> {
        let n = comptime!(self.sizes.len());
        let at = comptime!(self.path.root_position(dimension));
        let mut sizes = Sequence::<usize>::new();
        #[unroll]
        for i in 0..n {
            sizes.push(folded_size(
                *self.sizes.index(i),
                comptime!(i == at),
                factor,
            ));
        }
        sizes
    }

    /// This path with one more level's coordinates below it.
    pub(crate) fn below(&self, coords: Coords<u32>, #[comptime] level: &Level) -> Region {
        let n = comptime!(self.step_coords.len());
        let mut step_coords = Sequence::<Coords<u32>>::new();
        #[unroll]
        for i in 0..n {
            step_coords.push(self.step_coords.index(i).clone());
        }
        step_coords.push(coords);
        Region::new(
            step_coords,
            self.sizes.clone(),
            comptime!(self.path.below(level.clone())),
        )
    }
}

/// [`Region::cell`]'s coordinate at a position that does not lead the row group: `c1` where it
/// `leads` the column group, `0` elsewhere.
#[cube(harness)]
fn col_coordinate(c1: usize, #[comptime] leads: bool) -> u32 {
    // `cast`, not `as`, and `runtime` on the `0`: both keep a comptime coordinate constant.
    if leads {
        c1.cast::<u32>()
    } else {
        0u32.runtime()
    }
}

/// `origin` moved on past `coord` tiles of `tile` cells: one level's share of a region's origin.
#[cube(harness)]
fn origin_past(origin: usize, coord: usize, #[comptime] tile: usize) -> usize {
    origin.plus(coord.times(tile.runtime()))
}

/// A root dimension's runtime size under a fold: `size` divided by `factor` where it `folds`, as
/// it is elsewhere.
#[cube(harness)]
fn folded_size(size: usize, #[comptime] folds: bool, #[comptime] factor: usize) -> usize {
    if folds {
        size.divided_by(factor.runtime())
    } else {
        size
    }
}

/// Host-side stand-in for `for plane in cube`; never runs.
impl IntoIterator for Region {
    type Item = Region;
    type IntoIter = std::vec::IntoIter<Region>;

    fn into_iter(self) -> Self::IntoIter {
        unexpanded!()
    }
}

impl IntoIterator for &Region {
    type Item = Region;
    type IntoIter = std::vec::IntoIter<Region>;

    fn into_iter(self) -> Self::IntoIter {
        unexpanded!()
    }
}

/// `for plane in cube` iterates the level below `cube`.
impl Iterable for RegionExpand {
    type Item = RegionExpand;

    fn expand(self, scope: &Scope, body: &mut dyn FnMut(&Scope, RegionExpand)) {
        let walk = self.__expand_walk_method(scope);
        if walk.const_len() == Some(1) {
            walk.expand_unroll(scope, body)
        } else {
            walk.expand(scope, body)
        }
    }

    fn expand_unroll(self, scope: &Scope, body: &mut dyn FnMut(&Scope, RegionExpand)) {
        self.__expand_walk_method(scope).expand_unroll(scope, body)
    }
}

/// `for plane in &cube`: the same, leaving `cube` to the body.
impl Iterable for &RegionExpand {
    type Item = RegionExpand;

    fn expand(self, scope: &Scope, body: &mut dyn FnMut(&Scope, RegionExpand)) {
        self.clone().expand(scope, body)
    }

    fn expand_unroll(self, scope: &Scope, body: &mut dyn FnMut(&Scope, RegionExpand)) {
        self.clone().expand_unroll(scope, body)
    }
}

/// `body` over the regions of the level below `region`, unrolled where `unroll` says.
pub fn each_below(
    region: RegionExpand,
    scope: &Scope,
    body: &mut dyn FnMut(&Scope, RegionExpand),
    unroll: bool,
) {
    if unroll {
        region.expand_unroll(scope, body)
    } else {
        region.expand(scope, body)
    }
}

#[cube]
impl Region {
    pub(crate) fn path(&self) -> comptime_type!(Path) {
        comptime!(self.path.clone())
    }
}

impl RegionExpand {
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    /// An origin moves on by the tiles its level's coordinate counts.
    #[test]
    fn an_origin_moves_past_its_coordinate_in_tiles() {
        assert_eq!(origin_past::harness::<TestRuntime>(16, 3, 8), 40);
    }

    #[test]
    fn a_position_leading_the_column_group_takes_the_coordinate() {
        assert_eq!(col_coordinate::harness::<TestRuntime>(5, true), 5);
    }

    #[test]
    fn a_position_off_the_column_group_takes_zero() {
        assert_eq!(col_coordinate::harness::<TestRuntime>(5, false), 0);
    }

    #[test]
    fn a_folded_size_is_divided_by_the_factor() {
        assert_eq!(folded_size::harness::<TestRuntime>(300, true, 2), 150);
    }

    #[test]
    fn a_size_off_the_folded_dimension_is_kept() {
        assert_eq!(folded_size::harness::<TestRuntime>(300, false, 2), 300);
    }

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);

    /// The origins along `M` and `N` of the region at cube `(cube_m, cube_n)` and plane
    /// `(plane_m, plane_n)` of `partitioning`, a cube level then a plane level over `[M, N]`,
    /// folded by `factor` along `N`.
    #[cube(harness)]
    fn folded_origins(
        cube_m: u32,
        cube_n: u32,
        plane_m: u32,
        plane_n: u32,
        #[comptime] partitioning: Partitioning,
        #[comptime] factor: usize,
    ) -> (usize, usize) {
        let space = Space::with_sizes(&comptime!(partitioning.space().clone()), Sequence::new());
        let cubes = comptime!(partitioning.level(0));
        let planes = comptime!(partitioning.level(1));
        let mut cube = Coords::<u32>::new();
        cube.push(cube_m);
        cube.push(cube_n);
        let mut plane = Coords::<u32>::new();
        plane.push(plane_m);
        plane.push(plane_n);
        let region = Region::rooted(&space, comptime!(partitioning.levels().to_vec()), 0usize)
            .below(cube, &cubes)
            .below(plane, &planes)
            .folded_along(N, factor);
        (region.origin(M), region.origin(N))
    }

    /// Cubes of `32 × 64`, planes of `16 × 32`: plane `(1, 1)` of cube `(3, 2)` starts at
    /// `(112, 160)`, which folds by 2 along `N` to `(112, 80)`.
    #[test]
    fn a_folded_region_divides_its_origin_along_the_dimension() {
        let partitioning = Partitioning::new(
            Space::new(&[(M, 256), (N, 512)]),
            crate::Levels::leaf(&[(M, 16), (N, 32)])
                .planes(&[(M, 2), (N, 2)])
                .cubes(&[M, N])
                .build(),
        );
        assert_eq!(
            folded_origins::harness::<TestRuntime>(3, 2, 1, 1, partitioning, 2),
            (112, 80)
        );
    }
}
