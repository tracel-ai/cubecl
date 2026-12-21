//! [`StatedLevels`]: the levels a [`Levels`](crate::Levels) chain has stated, from which every
//! size and every closed dimension is read.

use super::{CubeOrder, LaunchSpan};
use crate::space::partition::compute_scope::ComputeScope;
use crate::space::partition::count::Count;
use crate::space::partition::coverage::Coverage;
use crate::space::partition::spread::Spread;
use crate::{Dimension, Level};

/// The levels stated so far over the leaf they count up from.
#[derive(Clone, Debug)]
pub struct StatedLevels {
    /// The tile one worker holds at the bottom: looked up by dimension.
    pub leaf: Vec<(Dimension, usize)>,
    /// The levels, innermost first: read in the order they were stated, changed from the last, and
    /// searched for the first cube level.
    pub levels: Vec<StatedLevel>,
}

/// One level as the chain states it before it is a [`Level`].
#[derive(Clone, Debug)]
pub struct StatedLevel {
    pub coverage: Coverage,
    /// `(dimension, tile size, count)`; an every-level counts one of each, growing nothing.
    pub tiles: Vec<(Dimension, usize, usize)>,
    pub takes: Takes,
    /// A cube or plane level distributing one of its dimensions across several cubes or planes, in
    /// runs.
    pub across: Option<(Dimension, usize)>,
    pub shared_by: Option<usize>,
    pub fillers: usize,
    /// Batch dimensions this cube level hands out one tile of, each with the size the levels
    /// below give it.
    pub batches: Vec<(Dimension, usize)>,
    pub interleaved: Vec<Dimension>,
    pub reversed: Vec<Dimension>,
    /// Dimensions this level takes whole, which no level above may state a count of: asked whether
    /// it holds a dimension.
    pub closes: Vec<Dimension>,
    /// Closed dimensions this cube or plane level names again, to distribute in runs.
    pub reopened: Vec<Dimension>,
    pub order: CubeOrder,
    /// Who across the whole launch takes this level's tiles, where it spans the launch.
    pub launch_span: Option<LaunchSpan>,
}

/// Which [`Count`] a stated level's entries carry.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Takes {
    Stated,
    Every,
    DistributedToUnits,
}

impl StatedLevels {
    /// What one tile of `dimension` covers above every level stated: the leaf's, `1` if it has
    /// none, times every count stated of it.
    pub fn size(&self, dimension: Dimension) -> usize {
        let leaf = self
            .leaf
            .iter()
            .find(|&&(a, _)| a == dimension)
            .map_or(1, |&(_, size)| size);
        let counts = self.levels.iter().flat_map(|level| &level.tiles);
        leaf * counts
            .filter(|&&(a, _, _)| a == dimension)
            .map(|&(_, _, count)| count)
            .product::<usize>()
    }

    /// Each of `dimensions` with what one tile of it covers so far.
    pub fn sized(&self, dimensions: &[Dimension]) -> Vec<(Dimension, usize)> {
        dimensions
            .iter()
            .map(|&dimension| (dimension, self.size(dimension)))
            .collect()
    }

    /// Whether a level stated took `dimension` whole.
    pub fn is_closed(&self, dimension: Dimension) -> bool {
        self.levels
            .iter()
            .any(|level| level.closes.contains(&dimension))
    }

    /// A level of `counts` of the levels stated.
    pub fn counting(&self, coverage: Coverage, counts: &[(Dimension, usize)]) -> StatedLevel {
        for &(dimension, count) in counts {
            assert!(
                count > 0,
                "Levels: {dimension:?} should be stated a count of at least one tile"
            );
            assert!(
                !self.is_closed(dimension),
                "Levels: {dimension:?} was taken whole by a level below, so nothing above it may \
                 state a count of its tiles"
            );
        }
        let tiles = counts
            .iter()
            .map(|&(dimension, count)| (dimension, self.size(dimension), count));
        StatedLevel::new(coverage, tiles.collect(), Takes::Stated)
    }

    /// A level of `count` tiles of `dimension`, taken in turns by the launch's units.
    pub fn distributed_to_units(&self, dimension: Dimension, count: usize) -> StatedLevel {
        StatedLevel {
            takes: Takes::DistributedToUnits,
            interleaved: vec![dimension],
            ..self.counting(
                Coverage::Distribute(ComputeScope::Unit),
                &[(dimension, count)],
            )
        }
    }

    /// A level covering every tile these dimensions hold, closing them.
    pub fn every(&self, coverage: Coverage, dimensions: &[Dimension]) -> StatedLevel {
        let reopened: Vec<Dimension> = dimensions
            .iter()
            .copied()
            .filter(|&dimension| self.is_closed(dimension))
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
        StatedLevel {
            closes: dimensions.to_vec(),
            reopened,
            ..StatedLevel::new(coverage, tiles.collect(), Takes::Every)
        }
    }

    /// Every tile of `dimension`, dealt to `planes` planes in runs.
    pub fn planes_across(&self, dimension: Dimension, planes: usize) -> StatedLevel {
        StatedLevel {
            across: Some((dimension, planes)),
            ..self.every(Coverage::Distribute(ComputeScope::Plane), &[dimension])
        }
    }

    /// The cube level of `dimensions`: the first, or one riding the grid's `Z` above it.
    pub fn cubes(&self, dimensions: &[Dimension]) -> StatedLevel {
        let cube = Coverage::Distribute(ComputeScope::Cube);
        let cube_levels: Vec<&StatedLevel> = self
            .levels
            .iter()
            .filter(|level| level.coverage == cube)
            .collect();
        let Some(&inner) = cube_levels.first() else {
            return self.every(cube, dimensions);
        };
        assert!(
            cube_levels.len() == 1 && inner.tiles.len() <= 2 && inner.batches.is_empty(),
            "Levels::cubes: a cube level above another rides the grid's Z, which the one below \
             holds"
        );
        let reopened: Vec<Dimension> = dimensions
            .iter()
            .copied()
            .filter(|&dimension| self.is_closed(dimension))
            .collect();
        StatedLevel {
            batches: self.sized(dimensions),
            closes: dimensions.to_vec(),
            reopened,
            ..StatedLevel::new(cube, Vec::new(), Takes::Every)
        }
    }

    /// The outermost level, one worker of the launch for every tile these dimensions hold.
    pub fn spanning_launch(&self, dimensions: &[Dimension], span: LaunchSpan) -> StatedLevel {
        let (scope, verb) = match span {
            LaunchSpan::Planes(_) => (ComputeScope::Plane, "launch_planes"),
            LaunchSpan::Units(_) => (ComputeScope::Unit, "launch_units"),
        };
        let level = self.every(Coverage::Distribute(scope), dimensions);
        assert!(
            level.reopened.is_empty(),
            "Levels::{verb}: {:?} was taken whole by a level below",
            level.reopened
        );
        StatedLevel {
            launch_span: Some(span),
            ..level
        }
    }

    /// The levels, outermost first.
    pub fn built(&self) -> Vec<Level> {
        for level in &self.levels {
            for &dimension in &level.reopened {
                assert!(
                    matches!(level.across, Some((a, _)) if a == dimension),
                    "Levels::cubes: {dimension:?} was taken whole by a level below; a cube level names \
                     it again only to distribute it across cubes (`.across({dimension:?}, n)`)"
                );
            }
        }
        let groups = self
            .levels
            .iter()
            .filter(|level| {
                matches!(
                    level.coverage,
                    Coverage::Distribute(ComputeScope::PlaneGroup { .. })
                )
            })
            .count();
        let planes = self
            .levels
            .iter()
            .any(|level| level.coverage == Coverage::Distribute(ComputeScope::Plane));
        assert!(
            groups == 0 || (groups == 1 && !planes),
            "Levels: a cube's planes are dealt to plane groups by one level, beside no level of \
             single planes; these levels state {groups} plane group level(s){}",
            if planes { " and a plane level" } else { "" }
        );
        self.levels.iter().rev().map(StatedLevel::level).collect()
    }
}

impl StatedLevel {
    pub fn new(coverage: Coverage, tiles: Vec<(Dimension, usize, usize)>, takes: Takes) -> Self {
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
            closes: Vec::new(),
            reopened: Vec::new(),
            order: CubeOrder::RowMajor,
            launch_span: None,
        }
    }

    /// Whether the level names `dimension` among its tiles.
    pub fn names(&self, dimension: Dimension) -> bool {
        self.tiles.iter().any(|&(a, _, _)| a == dimension)
    }

    /// The [`Level`] this states.
    pub fn level(&self) -> Level {
        match &self.launch_span {
            Some(span) => self.spanning_launch(span),
            None => self.dealt(),
        }
    }
}

impl StatedLevel {
    /// How the level's workers take `dimension`'s tiles.
    fn spread(&self, dimension: Dimension) -> Spread {
        if self.interleaved.contains(&dimension) {
            Spread::Interleaved
        } else {
            Spread::Contiguous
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
    use crate::space::partition::plane_order::{PlaneOrder, UnitCube};

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);
    const K: Dimension = Dimension(2);
    const B: Dimension = Dimension(3);

    const PLANES: Coverage = Coverage::Distribute(ComputeScope::Plane);

    /// `leaf` with a level stated over it by each of `states` in turn.
    fn stated(
        leaf: &[(Dimension, usize)],
        states: &[&dyn Fn(&StatedLevels) -> StatedLevel],
    ) -> StatedLevels {
        let mut stated = StatedLevels {
            leaf: leaf.to_vec(),
            levels: Vec::new(),
        };
        for state in states {
            let level = state(&stated);
            stated.levels.push(level);
        }
        stated
    }

    /// A tile covers the leaf's times every count stated of it, and an every-level grows nothing.
    #[test]
    fn a_size_is_the_leaf_times_every_count() {
        let stated = stated(
            &[(M, 5)],
            &[
                &|s| s.counting(PLANES, &[(M, 3)]),
                &|s| s.every(Coverage::Walk, &[K]),
                &|s| s.counting(Coverage::Walk, &[(M, 7), (N, 2)]),
            ],
        );
        assert_eq!(stated.size(M), 105);
        assert_eq!(stated.size(N), 2);
        assert_eq!(stated.size(K), 1);
    }

    #[test]
    #[should_panic(
        expected = "taken whole by a level below, so nothing above it may state a count"
    )]
    fn nothing_above_all_of_it_may_count_it() {
        let stated = stated(&[(K, 16)], &[&|s| s.every(Coverage::Walk, &[K])]);
        stated.counting(Coverage::Walk, &[(K, 2)]);
    }

    #[test]
    #[should_panic(expected = "should be stated a count of at least one tile")]
    fn a_count_is_at_least_one() {
        stated(&[(K, 16)], &[]).counting(Coverage::Walk, &[(K, 0)]);
    }

    #[test]
    #[should_panic(expected = "a walk above it has nothing to step through")]
    fn all_of_it_is_walked_once() {
        let stated = stated(&[(K, 16)], &[&|s| s.every(Coverage::Walk, &[K])]);
        stated.every(Coverage::Walk, &[K]);
    }

    /// A cube level above another takes one tile of its dimensions, at the size below, and closes
    /// them.
    #[test]
    fn a_cube_level_above_another_closes_its_dimensions() {
        let stated = stated(
            &[(M, 16), (B, 2)],
            &[&|s| s.cubes(&[M]), &|s| s.cubes(&[B])],
        );
        assert!(stated.is_closed(B));
        assert_eq!(stated.levels[1].batches, vec![(B, 2)]);
    }

    #[test]
    #[should_panic(expected = "a cube level above another rides the grid's Z")]
    fn a_cube_level_above_another_sits_over_two_dimensions() {
        stated(&[(M, 16)], &[&|s| s.cubes(&[M, N, K])]).cubes(&[B]);
    }

    #[test]
    #[should_panic(expected = "a cube level above another rides the grid's Z")]
    fn a_third_cube_level_is_refused() {
        stated(&[(M, 16)], &[&|s| s.cubes(&[M]), &|s| s.cubes(&[B])]).cubes(&[N]);
    }

    #[test]
    #[should_panic(expected = "names it again only to distribute it across cubes")]
    fn a_second_cube_level_checks_closed_dimensions() {
        stated(
            &[(M, 16), (B, 2)],
            &[
                &|s| s.every(Coverage::Walk, &[B]),
                &|s| s.cubes(&[M]),
                &|s| s.cubes(&[B]),
            ],
        )
        .built();
    }

    #[test]
    #[should_panic(expected = "Levels::launch_units: [Dimension(2)] was taken whole")]
    fn a_level_spanning_the_launch_reopens_nothing() {
        let cube = UnitCube {
            plane_unit_count: 2,
            plane_count: 1,
        };
        stated(&[(K, 16)], &[&|s| s.every(PLANES, &[K])])
            .spanning_launch(&[K], LaunchSpan::Units(cube));
    }

    #[test]
    #[should_panic(expected = "names it again only to distribute it across cubes")]
    fn a_closed_dimension_on_the_cube_level_must_be_distributed_across() {
        stated(
            &[(M, 16), (K, 16)],
            &[&|s| s.every(Coverage::Walk, &[K]), &|s| s.cubes(&[M, K])],
        )
        .built();
    }

    /// Plane groups are dealt by one level, beside no level of single planes, which the cube's
    /// count of planes would otherwise take twice.
    #[test]
    #[should_panic(expected = "a cube's planes are dealt to plane groups by one level")]
    fn plane_groups_take_no_plane_level_beside_them() {
        let groups = Coverage::Distribute(ComputeScope::PlaneGroup { planes: 4 });
        stated(
            &[(M, 64), (N, 128)],
            &[&|s| s.counting(PLANES, &[(N, 2)]), &|s| {
                s.counting(groups, &[(M, 2)])
            }],
        )
        .built();
    }

    /// A level spanning the launch takes no filling plane.
    #[test]
    #[should_panic(expected = "a level spanning the launch deals its tiles in its own order")]
    fn a_level_spanning_the_launch_is_not_filled() {
        let order = PlaneOrder::new(&[(M, 1)], CubeOrder::RowMajor);
        let level = stated(&[(M, 64)], &[]).spanning_launch(&[M], LaunchSpan::Planes(order));
        StatedLevel {
            fillers: 1,
            ..level
        }
        .level();
    }
}
