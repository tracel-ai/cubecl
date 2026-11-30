//! [`Levels`]: stating a partitioning's levels from the leaf up, each as a count of the one below.
//!
//! ```ignore
//! Levels::leaf(&[(M, 16), (N, 8), (K, 16)])   // the instruction
//!     .walk(&[(M, 2), (N, 4)])                // fragments a plane holds
//!     .walk(&[(K, 2)])                        // instruction steps in one stage
//!     .planes(&[(M, 2), (N, 4)])              // planes a cube holds
//!     .walk_every(&[K])                       // every stage `k` holds
//!     .cubes(&[M, N]).batches(&[B])           // every box `m x n` holds
//!     .build()
//! ```
//!
//! An `every` level ([`Count::All`]) closes its dimension; only a level dealing it in runs may name
//! it again: a cube level [`across`](Levels::across) it, or
//! [`planes_across`](Levels::planes_across) it.

use super::{CubeOrder, LaunchSpan, PlaneOrder, UnitCube};
use crate::{ComputeScope, Count, Coverage, Dimension, Level, Spread};

/// One level as the builder holds it before it is a [`Level`].
#[derive(Clone, Debug)]
struct StatedLevel {
    coverage: Coverage,
    /// `(dimension, tile size, count)`; an every-level's count is unused.
    tiles: Vec<(Dimension, usize, usize)>,
    takes: Takes,
    /// A cube or plane level distributing one of its dimensions across several cubes or planes, in
    /// runs.
    across: Option<(Dimension, usize)>,
    shared_by: Option<usize>,
    fillers: usize,
    /// Batch dimensions this cube level hands out one tile of, each with the size the levels
    /// below give it.
    batches: Vec<(Dimension, usize)>,
    interleaved: Vec<Dimension>,
    reversed: Vec<Dimension>,
    /// Closed dimensions this cube or plane level names again, to distribute in runs.
    reopened: Vec<Dimension>,
    order: CubeOrder,
    /// Who across the whole launch takes this level's tiles, where it spans the launch.
    launch_span: Option<LaunchSpan>,
}

/// Which [`Count`] a stated level's entries carry.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Takes {
    Stated,
    Every,
    DistributedToUnits,
}

/// A partitioning stated from the leaf up.
///
/// # Assumptions
///
/// - Every count, and every number of cubes or planes a level is dealt to, is at least one.
/// - A level names a dimension a level below took whole again only to deal it in runs: a cube
///   level with [`across`](Self::across), or [`planes_across`](Self::planes_across). No walk names
///   it, and no level states a count of it.
/// - A modifier ([`across`](Self::across), [`ordered`](Self::ordered),
///   [`shared_by`](Self::shared_by), [`batches`](Self::batches), [`filled_by`](Self::filled_by),
///   [`interleaved`](Self::interleaved), [`reversed`](Self::reversed)) follows a stated level, and
///   `across` and `ordered` both follow a cube level, `across` one naming its dimension.
/// - A cube level names at most three dimensions; one stated above another sits over a cube level
///   of at most two dimensions and no batches.
/// - A level spanning the launch ([`launch_planes`](Self::launch_planes),
///   [`launch_units`](Self::launch_units)) is the outermost, reopens no dimension and is not
///   interleaved, shared, filled or batched.
/// - Plane groups are dealt by one level of more than one plane, beside no level of single planes.
/// - [`level`](Self::level) is called on exactly one stated level.
///
/// # Guarantees
///
/// [`build`](Self::build) returns the levels outermost first, each level's tile the product of
/// what was stated below it.
#[derive(Clone, Debug)]
pub struct Levels {
    /// What one tile of each dimension covers so far, leaf up: read and grown by dimension (Keyed
    /// Usage).
    sizes: Vec<(Dimension, usize)>,
    /// Dimensions an `every` level closed: asked whether it holds a dimension (Membership Usage).
    closed: Vec<Dimension>,
    /// The levels stated so far, innermost first: read in the order they were stated and from
    /// the last, which a modifier changes (Arrival Usage), and searched for the level of a
    /// coverage (Keyed Usage). [`build`](Self::build) reverses.
    stated: Vec<StatedLevel>,
}

impl Levels {
    /// The tile one worker holds at the bottom, e.g. an instruction's shape.
    pub fn leaf(tile: &[(Dimension, usize)]) -> Self {
        Levels {
            sizes: tile.to_vec(),
            closed: Vec::new(),
            stated: Vec::new(),
        }
    }

    /// Every worker steps through this many of the level below.
    ///
    /// # Panics
    ///
    /// Where a count is zero, or names a dimension a level below took whole.
    pub fn walk(self, counts: &[(Dimension, usize)]) -> Self {
        self.state(Coverage::Walk, counts)
    }

    /// Every worker steps through every tile of the level below along `dimensions`.
    ///
    /// # Panics
    ///
    /// Where a level below took one of `dimensions` whole.
    pub fn walk_every(self, dimensions: &[Dimension]) -> Self {
        self.every(Coverage::Walk, dimensions)
    }

    /// This many of the thing below, one per unit of the plane.
    ///
    /// # Panics
    ///
    /// Where a count is zero, or names a dimension a level below took whole.
    pub fn units(self, counts: &[(Dimension, usize)]) -> Self {
        self.state(Coverage::Distribute(ComputeScope::Unit), counts)
    }

    /// This many of the level below, taken in turns by however many units the launch runs.
    ///
    /// # Panics
    ///
    /// Where a count is zero, or names a dimension a level below took whole.
    pub fn units_distributed(mut self, dimension: Dimension, count: usize) -> Self {
        let tiles = vec![(dimension, self.size(dimension), count)];
        let mut stated = StatedLevel::new(
            Coverage::Distribute(ComputeScope::Unit),
            tiles,
            Takes::DistributedToUnits,
        );
        stated.interleaved.push(dimension);
        self.stated.push(stated);
        self.grow(dimension, count);
        self
    }

    /// This many of the level below, one per plane of the cube.
    ///
    /// # Panics
    ///
    /// Where a count is zero, or names a dimension a level below took whole.
    pub fn planes(self, counts: &[(Dimension, usize)]) -> Self {
        self.state(Coverage::Distribute(ComputeScope::Plane), counts)
    }

    /// This many of the level below, one per group of `planes` consecutive planes of the cube: an
    /// instruction the group's planes issue together, a plane group MMA's four, takes each tile.
    ///
    /// # Panics
    ///
    /// Where `planes` is one or fewer, or a count is zero or names a dimension a level
    /// below took whole.
    pub fn plane_groups(self, planes: usize, counts: &[(Dimension, usize)]) -> Self {
        assert!(
            planes > 1,
            "Levels::plane_groups: a group of {planes} plane is a plane; state `planes`"
        );
        self.state(
            Coverage::Distribute(ComputeScope::PlaneGroup { planes }),
            counts,
        )
    }

    /// Every tile of the level below along `dimension`, dealt to `planes` planes of the cube in
    /// runs: the planes need not divide the tiles, and a plane past the last whole run takes the
    /// rest. What splits a walk between the planes where its steps have no factor the planes fit.
    ///
    /// # Panics
    ///
    /// Where `planes` is zero.
    pub fn planes_across(self, dimension: Dimension, planes: usize) -> Self {
        assert!(
            planes > 0,
            "Levels::planes_across: the tiles should go to at least one plane"
        );
        let mut levels = self.every(Coverage::Distribute(ComputeScope::Plane), &[dimension]);
        levels.last("planes_across").across = Some((dimension, planes));
        levels
    }

    /// One cube for every box these dimensions hold; the entries ride the grid's `X`, `Y`, `Z` in
    /// order.
    ///
    /// Stated above another cube level, it is a level of its own whose entries ride the grid's `Z`,
    /// as batches do, the cube level below holding `X` and `Y`: each cube takes one tile of these
    /// dimensions, then its box of the level below inside it. A table keyed by these dimensions is
    /// read there, so a run it places along a dimension the level below cuts is placed before that
    /// cut.
    ///
    /// # Panics
    ///
    /// Where `dimensions` names more than three, or, stated above another cube level, that
    /// level names more than two or batches.
    pub fn cubes(mut self, dimensions: &[Dimension]) -> Self {
        assert!(
            dimensions.len() <= 3,
            "Levels::cubes: {} dimensions, but a launch grid has three dimensions",
            dimensions.len()
        );
        let below = Coverage::Distribute(ComputeScope::Cube);
        let Some(inner) = self.stated.iter().find(|stated| stated.coverage == below) else {
            return self.every(below, dimensions);
        };
        assert!(
            inner.tiles.len() <= 2 && inner.batches.is_empty(),
            "Levels::cubes: a cube level above another rides the grid's Z, which the one below \
             holds"
        );
        let mut stated = StatedLevel::new(below, Vec::new(), Takes::Every);
        stated.batches = self.sized(dimensions);
        self.stated.push(stated);
        self.closed.extend_from_slice(dimensions);
        self
    }

    /// One plane of the launch for every tile these dimensions hold, the planes taking them in
    /// `order`: the outermost level of a partitioning with no cube level. A plane routine's planes
    /// share nothing, so which cube a plane sits in is the launch's grouping, not a level of the
    /// partitioning; the order sets the cubes' size ([`PlaneOrder::planes_per_cube`]).
    ///
    /// # Panics
    ///
    /// Where a level below took one of `dimensions` whole.
    pub fn launch_planes(mut self, dimensions: &[Dimension], order: PlaneOrder) -> Self {
        self = self.every(Coverage::Distribute(ComputeScope::Plane), dimensions);
        let stated = self.last("launch_planes");
        assert!(
            stated.reopened.is_empty(),
            "Levels::launch_planes: {:?} was taken whole by a level below",
            stated.reopened
        );
        stated.launch_span = Some(LaunchSpan::Planes(order));
        self
    }

    /// One unit of the launch for every tile these dimensions hold, in row order, the units grouped
    /// in cubes of `cube`: the outermost level of a partitioning with no cube or plane level. A
    /// unit routine's units share nothing, so which cube or plane a unit sits in is the launch's
    /// grouping, not a level of the partitioning, and `for unit in &partitioning` walks them.
    ///
    /// # Panics
    ///
    /// Where a level below took one of `dimensions` whole.
    pub fn launch_units(mut self, dimensions: &[Dimension], cube: UnitCube) -> Self {
        self = self.every(Coverage::Distribute(ComputeScope::Unit), dimensions);
        let stated = self.last("launch_units");
        assert!(
            stated.reopened.is_empty(),
            "Levels::launch_units: {:?} was taken whole by a level below",
            stated.reopened
        );
        stated.launch_span = Some(LaunchSpan::Units(cube));
        self
    }

    /// Distribute `dimension` of the cube level just stated across `cubes` cubes, each a run
    /// (split-K).
    ///
    /// # Panics
    ///
    /// Where `cubes` is zero, no level is stated yet, or the level just stated is no cube level
    /// naming `dimension`.
    pub fn across(mut self, dimension: Dimension, cubes: usize) -> Self {
        assert!(
            cubes > 0,
            "Levels::across: the runs should go to at least one cube"
        );
        let stated = self.last("across");
        assert!(
            stated.coverage == Coverage::Distribute(ComputeScope::Cube),
            "Levels::across: only cubes take a dimension in runs here; the level just stated is {:?}",
            stated.coverage
        );
        assert!(
            stated.tiles.iter().any(|&(a, _, _)| a == dimension),
            "Levels::across: {dimension:?} is not a dimension of the cube level just stated; name it there"
        );
        stated.across = Some((dimension, cubes));
        self
    }

    /// Distribute this level's tiles to `cubes` cubes as one flat index (stream-K).
    ///
    /// # Panics
    ///
    /// Where `cubes` is zero, or no level is stated yet.
    pub fn shared_by(mut self, cubes: usize) -> Self {
        assert!(
            cubes > 0,
            "Levels::shared_by: the tiles should go to at least one cube"
        );
        self.last("shared_by").shared_by = Some(cubes);
        self
    }

    /// The order the cube level just stated distributes its boxes to the grid.
    ///
    /// # Panics
    ///
    /// Where the level just stated is no cube level, or none is stated.
    pub fn ordered(mut self, order: CubeOrder) -> Self {
        let stated = self.last("ordered");
        assert!(
            stated.coverage == Coverage::Distribute(ComputeScope::Cube),
            "Levels::ordered: only cubes are distributed to a grid; the level just stated is {:?}",
            stated.coverage
        );
        stated.order = order.canonicalize();
        self
    }

    /// This walk's stages are filled by `n` extra planes that take no tile.
    ///
    /// # Panics
    ///
    /// Where no level is stated yet.
    pub fn filled_by(mut self, n: usize) -> Self {
        self.last("filled_by").fillers = n;
        self
    }

    /// Batch dimensions this cube level hands out one of.
    ///
    /// # Panics
    ///
    /// Where no level is stated yet.
    pub fn batches(mut self, dimensions: &[Dimension]) -> Self {
        let sized = self.sized(dimensions);
        self.last("batches").batches.extend(sized);
        self
    }

    /// The workers of the level just stated take `dimension`'s tiles in turns rather than in runs.
    ///
    /// # Panics
    ///
    /// Where no level is stated yet.
    pub fn interleaved(mut self, dimension: Dimension) -> Self {
        self.last("interleaved").interleaved.push(dimension);
        self
    }

    /// The level just stated, a cube level or one spanning the launch, hands out
    /// `dimension`'s tiles from the last to the first: the first workers launched take the last
    /// tiles. Where the later tiles hold more work, the heaviest start first and the light ones
    /// fill in behind them.
    ///
    /// # Panics
    ///
    /// Where no level is stated yet.
    pub fn reversed(mut self, dimension: Dimension) -> Self {
        self.last("reversed").reversed.push(dimension);
        self
    }

    /// The levels, outermost first.
    ///
    /// # Panics
    ///
    /// Where a level names a dimension a level below took whole without dealing it in runs, a
    /// level spanning the launch is interleaved, shared, filled or batched, or plane groups are
    /// dealt by more than one level or beside a level of single planes.
    pub fn build(self) -> Vec<Level> {
        for stated in &self.stated {
            for &dimension in &stated.reopened {
                assert!(
                    matches!(stated.across, Some((a, _)) if a == dimension),
                    "Levels::cubes: {dimension:?} was taken whole by a level below; a cube level names \
                     it again only to distribute it across cubes (`.across({dimension:?}, n)`)"
                );
            }
        }
        let groups = self
            .stated
            .iter()
            .filter(|stated| {
                matches!(
                    stated.coverage,
                    Coverage::Distribute(ComputeScope::PlaneGroup { .. })
                )
            })
            .count();
        let planes = self
            .stated
            .iter()
            .any(|stated| stated.coverage == Coverage::Distribute(ComputeScope::Plane));
        assert!(
            groups == 0 || (groups == 1 && !planes),
            "Levels: a cube's planes are dealt to plane groups by one level, beside no level of \
             single planes; these levels state {groups} plane group level(s){}",
            if planes { " and a plane level" } else { "" }
        );
        self.stated.iter().rev().map(StatedLevel::level).collect()
    }

    /// The single level this tiling states.
    ///
    /// # Panics
    ///
    /// Where other than exactly one level is stated.
    pub fn level(self) -> Level {
        assert!(
            self.stated.len() == 1,
            "Levels::level: {} levels are stated; a walk over a region takes exactly one",
            self.stated.len()
        );
        self.build().remove(0)
    }
}

impl Levels {
    /// State a level of `counts` of the level below, then grow each dimension by its count.
    fn state(mut self, coverage: Coverage, counts: &[(Dimension, usize)]) -> Self {
        let tiles = counts
            .iter()
            .map(|&(dimension, count)| (dimension, self.size(dimension), count));
        self.stated
            .push(StatedLevel::new(coverage, tiles.collect(), Takes::Stated));
        for &(dimension, count) in counts {
            self.grow(dimension, count);
        }
        self
    }

    /// State a level covering every tile these dimensions hold, and close them.
    fn every(mut self, coverage: Coverage, dimensions: &[Dimension]) -> Self {
        let reopened: Vec<Dimension> = dimensions
            .iter()
            .copied()
            .filter(|dimension| self.closed.contains(dimension))
            .collect();
        if let (Coverage::Walk, Some(dimension)) = (coverage, reopened.first()) {
            panic!(
                "Levels::walk_every: {dimension:?} was taken whole by a level below, so a walk above \
                 it has nothing to step through"
            );
        }
        let tiles = dimensions
            .iter()
            .map(|&dimension| (dimension, self.size(dimension), 1));
        let mut stated = StatedLevel::new(coverage, tiles.collect(), Takes::Every);
        stated.reopened = reopened;
        self.stated.push(stated);
        self.closed.extend_from_slice(dimensions);
        self
    }

    /// Each of `dimensions` with what one tile of it covers so far.
    fn sized(&self, dimensions: &[Dimension]) -> Vec<(Dimension, usize)> {
        dimensions
            .iter()
            .map(|&dimension| (dimension, self.size(dimension)))
            .collect()
    }

    /// What one tile of `dimension` covers so far; `1` if unbuilt.
    fn size(&self, dimension: Dimension) -> usize {
        self.sizes
            .iter()
            .find(|&&(a, _)| a == dimension)
            .map_or(1, |&(_, size)| size)
    }

    fn grow(&mut self, dimension: Dimension, count: usize) {
        assert!(
            count > 0,
            "Levels: {dimension:?} should be stated a count of at least one tile"
        );
        assert!(
            !self.closed.contains(&dimension),
            "Levels: {dimension:?} was taken whole by a level below, so nothing above it may state a \
             count of its tiles"
        );
        match self.sizes.iter_mut().find(|(a, _)| *a == dimension) {
            Some((_, size)) => *size *= count,
            None => self.sizes.push((dimension, count)),
        }
    }

    fn last(&mut self, verb: &str) -> &mut StatedLevel {
        self.stated
            .last_mut()
            .unwrap_or_else(|| panic!("Levels::{verb}: no level has been stated for it to modify"))
    }
}

impl StatedLevel {
    fn new(coverage: Coverage, tiles: Vec<(Dimension, usize, usize)>, takes: Takes) -> Self {
        StatedLevel {
            coverage,
            tiles,
            takes,
            across: None,
            shared_by: None,
            fillers: 0,
            batches: Vec::new(),
            interleaved: Vec::new(),
            reversed: Vec::new(),
            reopened: Vec::new(),
            order: CubeOrder::RowMajor,
            launch_span: None,
        }
    }

    /// How the level's workers take `dimension`'s tiles.
    fn spread(&self, dimension: Dimension) -> Spread {
        if self.interleaved.contains(&dimension) {
            Spread::Interleaved
        } else {
            Spread::Contiguous
        }
    }

    /// The [`Level`] this states.
    fn level(&self) -> Level {
        match &self.launch_span {
            Some(span) => self.spanning_launch(span),
            None => self.dealt(),
        }
    }

    /// The [`Level`] this states, spanning the launch as `span` says.
    fn spanning_launch(&self, span: &LaunchSpan) -> Level {
        assert!(
            self.interleaved.is_empty()
                && self.shared_by.is_none()
                && self.fillers == 0
                && self.batches.is_empty(),
            "Levels: a level spanning the launch deals its tiles in its own order, so it is not \
             interleaved, shared, filled or batched"
        );
        let tile = self.tile();
        let level = match span {
            LaunchSpan::Planes(order) => Level::spanning_launch(&tile, order.clone()),
            LaunchSpan::Units(cube) => Level::units_spanning_launch(&tile, *cube),
        };
        level.reversed(&self.reversed)
    }

    /// The [`Level`] this states, dealt to its workers or walked.
    fn dealt(&self) -> Level {
        let cuts: Vec<(Dimension, usize, Count, Spread)> = self
            .tiles
            .iter()
            .map(|&(dimension, tile, count)| {
                (
                    dimension,
                    tile,
                    self.count(dimension, count),
                    self.spread(dimension),
                )
            })
            .collect();
        let level = Level::new(self.coverage, &cuts);
        let level = self.batching(level);
        let level = match self.fillers {
            0 => level,
            n => level.filling(n),
        };
        let level = self.ordering(level);
        let level = match self.shared_by {
            None => level,
            Some(cubes) => level.sharing(cubes),
        };
        self.reversing(level)
    }

    /// The tile of the level: each dimension with what one tile of it covers.
    fn tile(&self) -> Vec<(Dimension, usize)> {
        self.tiles
            .iter()
            .map(|&(dimension, tile, _)| (dimension, tile))
            .collect()
    }

    /// How the level takes `dimension`'s tiles, `stated` of them where it states its counts.
    fn count(&self, dimension: Dimension, stated: usize) -> Count {
        match (self.takes, self.across) {
            (Takes::Every, Some((across, cubes))) if across == dimension => Count::AllAcross(cubes),
            (Takes::Every, _) => Count::All,
            (Takes::Stated, _) => Count::Stated(stated),
            (Takes::DistributedToUnits, _) => Count::InTurns {
                tiles: Some(stated),
                within: ComputeScope::Plane,
                units: None,
            },
        }
    }

    /// `level` batching this level's batched dimensions, where it has any.
    fn batching(&self, level: Level) -> Level {
        if self.batches.is_empty() {
            level
        } else {
            level.batching(&self.batches)
        }
    }

    /// `level` distributed in this level's cube order, where that order swizzles.
    fn ordering(&self, level: Level) -> Level {
        if self.order.swizzles() {
            level.distributed_in(self.order)
        } else {
            level
        }
    }

    /// `level` reversing this level's reversed dimensions, where it has any.
    fn reversing(&self, level: Level) -> Level {
        if self.reversed.is_empty() {
            level
        } else {
            level.reversed(&self.reversed)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Partitioning, Space};

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);
    const K: Dimension = Dimension(2);
    const B: Dimension = Dimension(3);
    const B1: Dimension = Dimension(4);

    /// A level spanning the launch takes no filling plane.
    #[test]
    #[should_panic(expected = "a level spanning the launch deals its tiles in its own order")]
    fn a_level_spanning_the_launch_is_not_filled() {
        Levels::leaf(&[(M, 64)])
            .launch_planes(&[M], PlaneOrder::new(&[(M, 1)], CubeOrder::RowMajor))
            .filled_by(1)
            .build();
    }

    /// A level's tiles stay inside the box it is handed exactly where its tile divides that box,
    /// which is what lets a window cut by it keep the page of the window it was cut from: pages of
    /// 16 keys over 20 overhang, and steps of 4 inside a page's box of 16 do not.
    #[test]
    fn a_level_overhangs_only_a_box_its_tile_does_not_divide() {
        let levels = Levels::leaf(&[(K, 4)])
            .walk(&[(K, 4)])
            .walk_every(&[K])
            .build();
        let keys = Space::new(&[(K, 20)]);
        assert!(levels[0].overhangs(&keys, K));
        let page = levels[0].child(&keys);
        assert_eq!(page.extent(K), 16);
        assert!(!levels[1].overhangs(&page, K));
    }

    /// Every level's tile is the product of what was stated below it.
    #[test]
    fn every_level_is_a_count_of_the_level_before() {
        let levels = Levels::leaf(&[(M, 16), (N, 8), (K, 16)])
            .walk(&[(M, 2), (N, 4)])
            .walk(&[(K, 2)])
            .planes(&[(M, 2), (N, 4)])
            .walk_every(&[K])
            .cubes(&[M, N])
            .batches(&[B])
            .build();
        assert_eq!(levels.len(), 5);
        let tiles = |i: usize, dimension| levels[i].tile(dimension);
        let counts = |i: usize, dimension| levels[i].count(dimension);

        assert_eq!((tiles(0, M), tiles(0, N)), (Some(64), Some(128)));
        assert_eq!(
            (counts(0, M), counts(0, N)),
            (Some(Count::All), Some(Count::All))
        );
        assert_eq!((tiles(0, B), counts(0, B)), (Some(1), Some(Count::All)));
        assert_eq!(tiles(0, K), None);

        assert_eq!((tiles(1, K), counts(1, K)), (Some(32), Some(Count::All)));
        assert_eq!(
            (tiles(2, M), counts(2, M)),
            (Some(32), Some(Count::Stated(2)))
        );
        assert_eq!(
            (tiles(2, N), counts(2, N)),
            (Some(32), Some(Count::Stated(4)))
        );
        assert_eq!(
            (tiles(3, K), counts(3, K)),
            (Some(16), Some(Count::Stated(2)))
        );
        assert_eq!(
            (tiles(4, M), counts(4, M)),
            (Some(16), Some(Count::Stated(2)))
        );
        assert_eq!(
            (tiles(4, N), counts(4, N)),
            (Some(8), Some(Count::Stated(4)))
        );
    }

    /// The planes take a walk's steps in runs at a count that need not divide them: the plane
    /// level states the count of planes, not a tile of planes times a step.
    #[test]
    fn the_planes_take_every_step_across_in_runs() {
        let levels = Levels::leaf(&[(N, 8), (K, 16)])
            .planes_across(K, 4)
            .cubes(&[N])
            .build();
        assert_eq!(
            levels[1].coverage(),
            Coverage::Distribute(ComputeScope::Plane)
        );
        assert_eq!(levels[1].count(K), Some(Count::AllAcross(4)));
        assert_eq!(levels[1].tile(K), Some(16));
    }

    /// Plane groups are dealt by one level, beside no level of single planes, which the cube's
    /// count of planes would otherwise take twice.
    #[test]
    #[should_panic(expected = "a cube's planes are dealt to plane groups by one level")]
    fn plane_groups_take_no_plane_level_beside_them() {
        Levels::leaf(&[(M, 64), (N, 128), (K, 64)])
            .planes(&[(N, 2)])
            .plane_groups(4, &[(M, 2)])
            .walk_every(&[K])
            .build();
    }

    /// A cube level stated above another is a level of its own, its dimension on the grid's `Z` and
    /// the boxes below on `X` and `Y`, and a cube's box is the one the innermost cube level cuts.
    /// A run keyed by the outer level's dimension is read there, before the inner level cuts it.
    #[test]
    fn a_cube_level_above_another_rides_z() {
        let levels = Levels::leaf(&[(M, 16), (N, 16)])
            .walk_every(&[K])
            .cubes(&[M, N])
            .cubes(&[B])
            .build();
        assert_eq!(levels.len(), 3);
        assert_eq!(levels[0].cube_axis(B), Some(crate::CubeAxis::Z));
        assert_eq!(levels[1].cube_axis(M), Some(crate::CubeAxis::X));
        assert_eq!(levels[1].cube_axis(N), Some(crate::CubeAxis::Y));
        assert_eq!(crate::Indexing::Run(M).read_at(&[B], &levels), Ok(Some(0)));
        let space = Space::new(&[(B, 3), (M, 64), (N, 32), (K, 8)]);
        let partitioning = Partitioning::new(space, levels);
        let cubecl::prelude::CubeCount::Static(x, y, z) = partitioning.cube_count() else {
            panic!("a partitioning's grid is static")
        };
        assert_eq!((x, y, z), (4, 2, 3));
        assert_eq!(
            partitioning.box_of(ComputeScope::Cube).extents(),
            vec![(B, 1), (M, 16), (N, 16), (K, 8)]
        );
    }

    /// A cube level stated above another cuts its dimensions at the size the levels below give
    /// them, as one cube level naming both would.
    #[test]
    fn a_cube_level_above_another_cuts_at_the_size_below() {
        const E: Dimension = Dimension(4);
        let space = Space::new(&[(M, 32), (E, 8)]);
        let stacked = Partitioning::new(
            space.clone(),
            Levels::leaf(&[(M, 16), (E, 4)])
                .cubes(&[M])
                .cubes(&[E])
                .build(),
        );
        let cubecl::prelude::CubeCount::Static(x, y, z) = stacked.cube_count() else {
            panic!("a partitioning's grid is static")
        };
        assert_eq!((x, y, z), (2, 1, 2));
        assert_eq!(
            stacked.box_of(ComputeScope::Cube).extents(),
            vec![(M, 16), (E, 4)]
        );
    }

    /// A batch dimension a level below already cut is handed out a tile at a time.
    #[test]
    fn a_batch_is_cut_at_the_size_below() {
        let levels = Levels::leaf(&[(M, 16), (B, 2)])
            .cubes(&[M])
            .batches(&[B])
            .build();
        assert_eq!(levels[0].tile(B), Some(2));
    }

    /// A plane group's level counts its groups, and the cube holds each group's planes.
    #[test]
    fn a_plane_group_holds_its_planes() {
        let levels = Levels::leaf(&[(M, 64), (N, 128), (K, 64)])
            .plane_groups(4, &[(M, 2)])
            .walk_every(&[K])
            .filled_by(1)
            .cubes(&[M, N])
            .build();
        let groups = Coverage::Distribute(ComputeScope::PlaneGroup { planes: 4 });
        assert!(levels.iter().any(|level| level.coverage() == groups));
        let partitioning = Partitioning::new(Space::new(&[(M, 1024), (N, 1024), (K, 512)]), levels);
        assert_eq!(partitioning.instances(groups), 2);
        assert_eq!(partitioning.planes_per_cube(), 9);
    }

    /// A closed dimension returns to the cube level to be split across cubes.
    #[test]
    fn a_closed_dimension_returns_to_the_cube_level_to_be_distributed_across() {
        let levels = Levels::leaf(&[(M, 16), (N, 8), (K, 16)])
            .walk_every(&[K])
            .cubes(&[M, N, K])
            .across(K, 4)
            .build();
        assert_eq!(levels[0].count(K), Some(Count::AllAcross(4)));
        assert_eq!(levels[0].tile(K), Some(16));
        assert_eq!(levels[0].cube_axis(K), Some(crate::CubeAxis::Z));
        assert_eq!(levels[1].count(K), Some(Count::All));
    }

    /// A count builds its tile, so nothing can fail to divide.
    #[test]
    fn a_count_builds_its_tile_and_nothing_refuses() {
        let levels = Levels::leaf(&[(M, 5)])
            .planes(&[(M, 3)])
            .walk(&[(M, 7)])
            .cubes(&[M])
            .build();
        assert_eq!(levels[0].tile(M), Some(105));
        assert_eq!(levels[1].tile(M), Some(15));
        assert_eq!(levels[1].count(M), Some(Count::Stated(7)));
        assert_eq!(levels[2].count(M), Some(Count::Stated(3)));
        // Only the top every-level can overhang.
        let space = Space::new(&[(M, 100)]);
        assert!(levels[0].overhangs(&space, M));
        let cube = levels[0].child(&space);
        assert!(!levels[1].overhangs(&cube, M));
        assert!(!levels[2].overhangs(&levels[1].child(&cube), M));
    }

    /// Walking every tile is not walking one.
    #[test]
    fn every_is_not_one() {
        let every = Levels::leaf(&[(K, 16)]).walk_every(&[K]).level();
        let one = Levels::leaf(&[(K, 16)]).walk(&[(K, 1)]).level();
        assert_ne!(every, one);
        assert_eq!(every.count(K), Some(Count::All));
        assert_eq!(one.count(K), Some(Count::Stated(1)));
    }

    /// A count distributed to the units builds its tile like any other.
    #[test]
    fn a_count_distributed_to_the_units_builds_its_tile() {
        let levels = Levels::leaf(&[(M, 4), (N, 4)])
            .units_distributed(N, 64)
            .planes(&[(M, 2)])
            .cubes(&[M, N])
            .build();
        assert_eq!(levels[0].tile(N), Some(256));
        assert_eq!(
            levels[2].count(N),
            Some(Count::InTurns {
                tiles: Some(64),
                within: ComputeScope::Plane,
                units: None
            })
        );
        assert_eq!(
            levels[2].coverage(),
            Coverage::Distribute(ComputeScope::Unit)
        );
        assert_eq!(levels[2].spread(N), Some(Spread::Interleaved));
        let partitioning = Partitioning::new(Space::new(&[(M, 100), (N, 1000)]), levels);
        assert_eq!(partitioning.units(), 1);
        assert_eq!(partitioning.planes_per_cube(), 2);
    }

    #[test]
    #[should_panic(expected = "distributes no other dimension to the units")]
    fn a_count_distributed_to_the_units_is_their_only_dimension() {
        let _ = Level::new(
            Coverage::Distribute(ComputeScope::Unit),
            &[
                (
                    M,
                    4,
                    Count::InTurns {
                        tiles: Some(8),
                        within: ComputeScope::Plane,
                        units: None,
                    },
                    Spread::Interleaved,
                ),
                (N, 4, Count::Stated(4), Spread::Contiguous),
            ],
        );
    }

    /// A region walk is the chain it stands for.
    #[test]
    fn a_region_walk_is_stated_once() {
        assert_eq!(
            Level::every(&[(M, 8), (K, 16)]),
            Levels::leaf(&[(M, 8), (K, 16)]).walk_every(&[M, K]).level()
        );
    }

    #[test]
    #[should_panic(
        expected = "taken whole by a level below, so nothing above it may state a count"
    )]
    fn nothing_above_all_of_it_may_count_it() {
        let _ = Levels::leaf(&[(K, 16)]).walk_every(&[K]).walk(&[(K, 2)]);
    }

    #[test]
    #[should_panic(expected = "a walk above it has nothing to step through")]
    fn all_of_it_is_walked_once() {
        let _ = Levels::leaf(&[(K, 16)]).walk_every(&[K]).walk_every(&[K]);
    }

    #[test]
    #[should_panic(expected = "names it again only to distribute it across cubes")]
    fn a_closed_dimension_on_the_cube_level_must_be_distributed_across() {
        let _ = Levels::leaf(&[(M, 16), (K, 16)])
            .walk_every(&[K])
            .cubes(&[M, K])
            .build();
    }

    #[test]
    #[should_panic(expected = "only cubes take a dimension in runs")]
    fn only_cubes_take_a_dimension_in_runs() {
        let _ = Levels::leaf(&[(K, 16)]).planes(&[(K, 4)]).across(K, 2);
    }

    /// A reversed dimension reaches the cube level that states it, and no level below.
    #[test]
    fn a_reversed_dimension_reaches_the_cube_level() {
        let levels = Levels::leaf(&[(M, 16), (N, 8), (K, 16)])
            .walk_every(&[K])
            .planes(&[(M, 2)])
            .cubes(&[M, N])
            .reversed(M)
            .build();
        assert!(levels[0].is_reversed(M));
        assert!(!levels[0].is_reversed(N));
        assert!(levels[1..].iter().all(|level| !level.is_reversed(M)));
    }

    /// The planes of one cube are not dealt in launch order, so there is nothing to reverse.
    #[test]
    #[should_panic(expected = "only a cube level or a level spanning the launch")]
    fn only_a_launch_order_is_reversed() {
        let _ = Levels::leaf(&[(M, 16)])
            .planes(&[(M, 2)])
            .reversed(M)
            .build();
    }

    #[test]
    #[should_panic(expected = "a walk over a region takes exactly one")]
    fn a_walk_over_a_region_takes_one_level() {
        let _ = Levels::leaf(&[(K, 16)])
            .walk(&[(K, 2)])
            .walk_every(&[K])
            .level();
    }

    #[test]
    fn levels_chain_into_a_multi_level_scheme() {
        let space = Space::new(&[(M, 64), (N, 64)]);
        let levels = Levels::leaf(&[(M, 4), (N, 4)])
            .walk(&[(M, 4), (N, 4)])
            .walk_every(&[M, N])
            .build();
        let level1 = levels[0].child(&space);
        let level2 = levels[1].child(&level1);

        assert_eq!(level1.extent(M), 16);
        assert_eq!(level2.extent(M), 4);
        assert_eq!(level2.extent(N), 4);
        assert_eq!(Partitioning::new(space.clone(), levels).leaf(), level2);
    }

    /// The tiles of several dimensions distributed as one index: the shares ride the cubes even
    /// though no dimension does, so the launch grid is their count.
    #[test]
    fn shared_tiles_launch_their_instances() {
        let levels = Levels::leaf(&[(M, 16), (N, 32), (K, 4)])
            .walk(&[(K, 4)])
            .cubes(&[M, N, K])
            .shared_by(5)
            .build();
        assert!(levels[0].shared_by().is_some());
        assert_eq!(levels.len(), 2);
    }

    /// Batch dimensions ride `Z` one tile each, however many there are and however they are
    /// listed: a box of the grid, not a share.
    #[test]
    fn batches_are_a_dial_each() {
        let one_line = Levels::leaf(&[(M, 16), (N, 32)])
            .cubes(&[M, N])
            .batches(&[B, B1])
            .build();
        let a_dial_each = Levels::leaf(&[(M, 16), (N, 32)])
            .cubes(&[M, N])
            .batches(&[B])
            .batches(&[B1])
            .build();

        assert_eq!(one_line, a_dial_each);
        // No work: the lowering that reads this is the one that picks the per-region accumulator
        // nest.
        assert!(one_line[0].shared_by().is_none());
    }

    /// One dimension is a box whatever the count, so `across` on it distributes the dimension's
    /// own tiles over the scope, which is what a cut has always meant: no work is stated.
    #[test]
    fn one_dimension_across_a_count_is_a_dial() {
        let levels = Levels::leaf(&[(M, 16), (N, 32)])
            .walk_every(&[N])
            .cubes(&[M])
            .across(M, 4)
            .build();
        assert!(levels[0].shared_by().is_none());
    }

    /// Nothing named is nothing said: a level that names no dimension cuts every cube the whole
    /// space.
    #[test]
    fn a_level_naming_no_dimension_distributes_everything_to_one_cube() {
        let space = Space::new(&[(M, 64), (N, 64), (K, 16)]);
        let levels = Levels::leaf(&[(M, 16), (N, 32), (K, 16)])
            .walk_every(&[M, N, K])
            .cubes(&[])
            .build();
        assert!(levels[0].shared_by().is_none());
        assert_eq!(levels[0].child(&space), space);
    }

    /// A level that takes one of the thing below has one region on every dimension, so it
    /// partitions nothing. It stays all the same: the kernel walks the levels it stated, one loop
    /// per level, so the list must hold every one. A one-region walk evaluates away in the kernel,
    /// so it costs nothing.
    #[test]
    fn a_level_that_cuts_nothing_is_kept() {
        let space = Space::new(&[(M, 64), (N, 64)]);
        let plain = Levels::leaf(&[(M, 16), (N, 32)])
            .walk_every(&[M, N])
            .build();
        let levels = Levels::leaf(&[(M, 16), (N, 32)])
            // One of the tile below: nothing left to cut, still a level.
            .walk(&[(M, 1), (N, 1)])
            .walk_every(&[M, N])
            .build();

        assert_ne!(levels, plain);
        assert_eq!(levels.len(), 2);
        assert_eq!(levels[0].child(&space).extent(M), 16);
        assert_eq!(Partitioning::new(space, levels).leaf().extent(M), 16);
    }

    /// A plane level beneath the launch's units would take a tile the units already split.
    #[test]
    #[should_panic(expected = "no plane level holds them")]
    fn no_plane_level_sits_beneath_the_launch_units() {
        Partitioning::new(
            Space::new(&[(M, 8), (N, 8)]),
            Levels::leaf(&[(M, 2), (N, 2)])
                .planes(&[(M, 2)])
                .launch_units(
                    &[M, N],
                    UnitCube {
                        plane_width: 2,
                        planes: 1,
                    },
                )
                .build(),
        );
    }
}
