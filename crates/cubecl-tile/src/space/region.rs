//! Where a loop is: the box a kernel's loops reached ([`Region`]).

use super::coords::Coords;
use super::dimension::Dimension;
use super::leaves::Leaves;
use super::matrix::MatrixDimensions;
use super::path::Path;
use super::planes::Planes;
use super::step::Step;
use super::walk::base::{Walk, WalkExpand};
use super::walk_bounds::{WalkBounded, WalkBoundedExpand, walk_within_bounds};
use super::{COPIED_LINE_DIMENSION, Level, Partitioning, Space};
use crate::algebra::{Integer, IntegerExpand};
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
}

impl Region {
    /// The regions of the level below this one, over what `tile` holds: along a dynamic dimension
    /// an index placed a run of `tile` along ([`Indexing::Run`](crate::Indexing::Run)), the run's tiles alone; along
    /// every other, this region's box. A tile whose entry names nothing, a coordinate past its
    /// dimension or an empty run, holds nothing, and the walk takes no step. What a cube walks its
    /// group's rows by, every operand it holds windowed by the same regions, and what a routine
    /// walks an indexed operand by, so a tile a padding row or a padding tile names does no work.
    pub fn walk_within<B: WalkBounded>(&self, tile: &B) -> Walk {
        let _ = tile;
        unexpanded!()
    }
}

impl RegionExpand {
    /// Expands [`Region::walk_within`] over any [`WalkBoundedExpand`] value.
    pub fn __expand_walk_within_method<B: WalkBoundedExpand>(
        &self,
        scope: &Scope,
        tile: &B,
    ) -> WalkExpand {
        walk_within_bounds(self, scope, tile)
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
        self.expand_with_likely_uniform(scope, false, body)
    }

    fn expand_with_likely_uniform(
        self,
        scope: &Scope,
        likely_uniform: bool,
        body: &mut dyn FnMut(&Scope, RegionExpand),
    ) {
        let walk = self.__expand_walk_method(scope);
        if walk.const_len() == Some(1) {
            walk.expand_unroll(scope, body)
        } else {
            walk.expand_with_likely_uniform(scope, likely_uniform, body)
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
        self.expand_with_likely_uniform(scope, false, body)
    }

    fn expand_with_likely_uniform(
        self,
        scope: &Scope,
        likely_uniform: bool,
        body: &mut dyn FnMut(&Scope, RegionExpand),
    ) {
        self.clone()
            .expand_with_likely_uniform(scope, likely_uniform, body)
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
    likely_uniform: bool,
) {
    if unroll {
        region.expand_unroll(scope, body)
    } else {
        region.expand_with_likely_uniform(scope, likely_uniform, body)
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
}
