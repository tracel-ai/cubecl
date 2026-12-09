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
//! An `every` level ([`Count::All`](crate::Count::All)) closes its dimension; only a level dealing it in runs may name
//! it again: a cube level [`across`](Levels::across) it, or
//! [`planes_across`](Levels::planes_across) it.

use super::{CubeOrder, LaunchSpan, PlaneOrder, StatedLevel, StatedLevels, UnitCube};
use crate::space::partition::compute_scope::ComputeScope;
use crate::space::partition::coverage::Coverage;
use crate::{Dimension, Level};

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
    stated: StatedLevels,
}

impl Levels {
    /// The tile one worker holds at the bottom, e.g. an instruction's shape.
    pub fn leaf(tile: &[(Dimension, usize)]) -> Self {
        Levels {
            stated: StatedLevels {
                leaf: tile.to_vec(),
                levels: Vec::new(),
            },
        }
    }

    /// Every worker steps through this many of the level below.
    ///
    /// # Panics
    ///
    /// Where a count is zero, or names a dimension a level below took whole.
    pub fn walk(self, counts: &[(Dimension, usize)]) -> Self {
        self.stating(|stated| stated.counting(Coverage::Walk, counts))
    }

    /// Every worker steps through every tile of the level below along `dimensions`.
    ///
    /// # Panics
    ///
    /// Where a level below took one of `dimensions` whole.
    pub fn walk_every(self, dimensions: &[Dimension]) -> Self {
        self.stating(|stated| stated.every(Coverage::Walk, dimensions))
    }

    /// This many of the thing below, one per unit of the plane.
    ///
    /// # Panics
    ///
    /// Where a count is zero, or names a dimension a level below took whole.
    pub fn units(self, counts: &[(Dimension, usize)]) -> Self {
        let units = Coverage::Distribute(ComputeScope::Unit);
        self.stating(|stated| stated.counting(units, counts))
    }

    /// This many of the level below, taken in turns by however many units the launch runs.
    ///
    /// # Panics
    ///
    /// Where a count is zero, or names a dimension a level below took whole.
    pub fn units_distributed(self, dimension: Dimension, count: usize) -> Self {
        self.stating(|stated| stated.distributed_to_units(dimension, count))
    }

    /// This many of the level below, one per plane of the cube.
    ///
    /// # Panics
    ///
    /// Where a count is zero, or names a dimension a level below took whole.
    pub fn planes(self, counts: &[(Dimension, usize)]) -> Self {
        let planes = Coverage::Distribute(ComputeScope::Plane);
        self.stating(|stated| stated.counting(planes, counts))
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
        let groups = Coverage::Distribute(ComputeScope::PlaneGroup { planes });
        self.stating(|stated| stated.counting(groups, counts))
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
        self.stating(|stated| stated.planes_across(dimension, planes))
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
    /// level names more than two or batches, or two cube levels are stated already: the grid's
    /// `Z` holds one level above the first.
    pub fn cubes(self, dimensions: &[Dimension]) -> Self {
        assert!(
            dimensions.len() <= 3,
            "Levels::cubes: {} dimensions, but a launch grid has three dimensions",
            dimensions.len()
        );
        self.stating(|stated| stated.cubes(dimensions))
    }

    /// One plane of the launch for every tile these dimensions hold, the planes taking them in
    /// `order`: the outermost level of a partitioning with no cube level. A plane routine's planes
    /// share nothing, so which cube a plane sits in is the launch's grouping, not a level of the
    /// partitioning; the order sets the cubes' size ([`PlaneOrder::planes_per_cube`]).
    ///
    /// # Panics
    ///
    /// Where a level below took one of `dimensions` whole.
    pub fn launch_planes(self, dimensions: &[Dimension], order: PlaneOrder) -> Self {
        self.stating(|stated| stated.spanning_launch(dimensions, LaunchSpan::Planes(order)))
    }

    /// One unit of the launch for every tile these dimensions hold, in row order, the units grouped
    /// in cubes of `cube`: the outermost level of a partitioning with no cube or plane level. A
    /// unit routine's units share nothing, so which cube or plane a unit sits in is the launch's
    /// grouping, not a level of the partitioning, and `for unit in &partitioning` walks them.
    ///
    /// # Panics
    ///
    /// Where a level below took one of `dimensions` whole.
    pub fn launch_units(self, dimensions: &[Dimension], cube: UnitCube) -> Self {
        self.stating(|stated| stated.spanning_launch(dimensions, LaunchSpan::Units(cube)))
    }

    /// Distribute `dimension` of the cube level just stated across `cubes` cubes, each a run
    /// (split-K).
    ///
    /// # Panics
    ///
    /// Where `cubes` is zero, no level is stated yet, or the level just stated is no cube level
    /// naming `dimension`.
    pub fn across(self, dimension: Dimension, cubes: usize) -> Self {
        assert!(
            cubes > 0,
            "Levels::across: the runs should go to at least one cube"
        );
        self.modifying("across", |stated| {
            assert!(
                stated.coverage == Coverage::Distribute(ComputeScope::Cube),
                "Levels::across: only cubes take a dimension in runs here; the level just stated is {:?}",
                stated.coverage
            );
            assert!(
                stated.names(dimension),
                "Levels::across: {dimension:?} is not a dimension of the cube level just stated; name it there"
            );
            stated.across = Some((dimension, cubes));
        })
    }

    /// Distribute this level's tiles to `cubes` cubes as one flat index (stream-K).
    ///
    /// # Panics
    ///
    /// Where `cubes` is zero, or no level is stated yet.
    pub fn shared_by(self, cubes: usize) -> Self {
        assert!(
            cubes > 0,
            "Levels::shared_by: the tiles should go to at least one cube"
        );
        self.modifying("shared_by", |stated| stated.shared_by = Some(cubes))
    }

    /// The order the cube level just stated distributes its boxes to the grid.
    ///
    /// # Panics
    ///
    /// Where the level just stated is no cube level, or none is stated.
    pub fn ordered(self, order: CubeOrder) -> Self {
        self.modifying("ordered", |stated| {
            assert!(
                stated.coverage == Coverage::Distribute(ComputeScope::Cube),
                "Levels::ordered: only cubes are distributed to a grid; the level just stated is {:?}",
                stated.coverage
            );
            stated.order = order.canonicalize();
        })
    }

    /// This walk's stages are filled by `n` extra planes that take no tile.
    ///
    /// # Panics
    ///
    /// Where no level is stated yet.
    pub fn filled_by(self, n: usize) -> Self {
        self.modifying("filled_by", |stated| stated.fillers = n)
    }

    /// Batch dimensions this cube level hands out one of. Like a cube level's own dimensions,
    /// they are named again here, so [`build`](Self::build) refuses one that a level below took
    /// whole.
    ///
    /// # Panics
    ///
    /// Where no level is stated yet.
    pub fn batches(self, dimensions: &[Dimension]) -> Self {
        let sized = self.stated.sized(dimensions);
        let reopened: Vec<Dimension> = dimensions
            .iter()
            .copied()
            .filter(|&dimension| self.stated.is_closed(dimension))
            .collect();
        self.modifying("batches", |stated| {
            stated.batches.extend(sized);
            stated.closes.extend_from_slice(dimensions);
            stated.reopened.extend(reopened);
        })
    }

    /// The workers of the level just stated take `dimension`'s tiles in turns rather than in runs.
    ///
    /// # Panics
    ///
    /// Where no level is stated yet.
    pub fn interleaved(self, dimension: Dimension) -> Self {
        self.modifying("interleaved", |stated| stated.interleaved.push(dimension))
    }

    /// The level just stated, a cube level or one spanning the launch, hands out
    /// `dimension`'s tiles from the last to the first: the first workers launched take the last
    /// tiles. Where the later tiles hold more work, the heaviest start first and the light ones
    /// fill in behind them.
    ///
    /// # Panics
    ///
    /// Where no level is stated yet.
    pub fn reversed(self, dimension: Dimension) -> Self {
        self.modifying("reversed", |stated| stated.reversed.push(dimension))
    }

    /// The levels, outermost first.
    ///
    /// # Panics
    ///
    /// Where a level names a dimension a level below took whole without dealing it in runs, a
    /// level spanning the launch is interleaved, shared, filled or batched, or plane groups are
    /// dealt by more than one level or beside a level of single planes.
    pub fn build(self) -> Vec<Level> {
        self.stated.built()
    }

    /// The single level this tiling states.
    ///
    /// # Panics
    ///
    /// Where other than exactly one level is stated.
    pub fn level(self) -> Level {
        assert!(
            self.stated.levels.len() == 1,
            "Levels::level: {} levels are stated; a walk over a region takes exactly one",
            self.stated.levels.len()
        );
        self.build().remove(0)
    }
}

impl Levels {
    /// These levels with the one `level` states over them on top.
    fn stating(mut self, level: impl FnOnce(&StatedLevels) -> StatedLevel) -> Self {
        let level = level(&self.stated);
        self.stated.levels.push(level);
        self
    }

    /// These levels with the last one stated changed by `modify`, for the modifier `verb`.
    fn modifying(mut self, verb: &str, modify: impl FnOnce(&mut StatedLevel)) -> Self {
        let Some(last) = self.stated.levels.last_mut() else {
            panic!("Levels::{verb}: no level has been stated for it to modify");
        };
        modify(last);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::space::partition::count::Count;
    use crate::space::partition::spread::Spread;
    use crate::{Partitioning, Space};

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);
    const K: Dimension = Dimension(2);
    const B: Dimension = Dimension(3);
    const B1: Dimension = Dimension(4);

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
        assert!(levels[0].overhangs(&keys, &keys, K));
        let page = levels[0].child(&keys);
        assert_eq!(page.extent(K), 16);
        assert!(!levels[1].overhangs(&page, &page, K));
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
        assert_eq!(
            levels[0].cube_axis(B),
            Some(crate::space::partition::cube_axis::CubeAxis::Z)
        );
        assert_eq!(
            levels[1].cube_axis(M),
            Some(crate::space::partition::cube_axis::CubeAxis::X)
        );
        assert_eq!(
            levels[1].cube_axis(N),
            Some(crate::space::partition::cube_axis::CubeAxis::Y)
        );
        assert_eq!(crate::Indexing::Run(M).read_at(&[B], &levels), Ok(Some(0)));
        let space = Space::new(&[(B, 3), (M, 64), (N, 32), (K, 8)]);
        let partitioning = Partitioning::new(space, levels);
        let cubecl::prelude::CubeCount::Static(x, y, z) = partitioning.cube_count() else {
            panic!("a partitioning's grid is static")
        };
        assert_eq!((x, y, z), (4, 2, 3));
        assert_eq!(
            partitioning
                .box_of(ComputeScope::Cube)
                .extents()
                .collect::<Vec<_>>(),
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
            stacked
                .box_of(ComputeScope::Cube)
                .extents()
                .collect::<Vec<_>>(),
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
        assert_eq!(partitioning.as_stated().instances(groups), 2);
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
        assert_eq!(
            levels[0].cube_axis(K),
            Some(crate::space::partition::cube_axis::CubeAxis::Z)
        );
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
        assert!(levels[0].overhangs(&space, &space, M));
        let cube = levels[0].child(&space);
        assert!(!levels[1].overhangs(&cube, &cube, M));
        let unit = levels[1].child(&cube);
        assert!(!levels[2].overhangs(&unit, &unit, M));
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

    /// `shared_by` marks the cube level as dealing its tiles of several dimensions as one index,
    /// adding no level of its own.
    #[test]
    fn shared_by_shares_the_cube_level() {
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
                        plane_unit_count: 2,
                        plane_count: 1,
                    },
                )
                .build(),
        );
    }
}
