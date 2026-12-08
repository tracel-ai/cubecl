//! A partitioning's space and levels as data, and the queries on them ([`StatedPartitioning`]).

use cubecl::prelude::*;
use cubecl::zspace::Shape;

use super::{LevelCutter, PlaneOrder, UnitCube};
use crate::space::base::Space;
use crate::space::dimension::Dimension;
use crate::space::extent::Extent;
use crate::space::partition::base::Partitioning;
use crate::space::partition::compute_scope::ComputeScope;
use crate::space::partition::count::Count;
use crate::space::partition::coverage::Coverage;
use crate::space::partition::cube_axis::CubeAxis;
use crate::space::partition::level::Level;

/// A [`Partitioning`](crate::Partitioning)'s space and levels, outermost first, as data: what its
/// queries read, as [`StatedLevels`](super::StatedLevels) is to [`Levels`](crate::Levels).
#[derive(Clone, Copy, Debug)]
pub struct StatedPartitioning<'a> {
    pub space: &'a Space,
    /// The levels, outermost first: an Arrival Usage, read in that order, and a Position Usage.
    pub levels: &'a [Level],
}

impl<'a> StatedPartitioning<'a> {
    /// Panics where the levels break the second or third Assumption of
    /// [`Partitioning`](crate::Partitioning).
    pub fn assert_valid(&self) {
        let plane_levels: Vec<Coverage> = self
            .levels
            .iter()
            .map(Level::coverage)
            .filter(|coverage| {
                matches!(
                    coverage,
                    Coverage::Distribute(ComputeScope::Plane | ComputeScope::PlaneGroup { .. })
                )
            })
            .collect();
        assert!(
            plane_levels.windows(2).all(|pair| pair[0] == pair[1]),
            "Partitioning::new: a cube's planes are dealt singly or in groups of one size, by one \
             level"
        );
        for i in 0..self.levels.len() {
            self.assert_scope_dealt_once_at_level(i);
            self.assert_launch_span_outermost_at_level(i);
            self.assert_unit_cube_holds_no_plane_at_level(i);
        }
    }

    /// As [`Partitioning::leaf`](crate::Partitioning::leaf).
    pub fn leaf(&self) -> Space {
        LevelCutter::new(self.space, self.levels).cut_to_leaf()
    }

    /// As [`Partitioning::overhangs`](crate::Partitioning::overhangs).
    pub fn overhangs(&self, dimension: Dimension) -> bool {
        assert!(
            !self.space.is_dynamic(dimension),
            "Partitioning::overhangs: dimension {dimension:?} should be static; ask the concrete space"
        );
        self.cuts()
            .any(|(level, space)| level.overhangs(&space, &space, dimension))
    }

    /// As [`Partitioning::level_distributed`](crate::Partitioning::level_distributed).
    pub fn level_distributed(&self, scope: ComputeScope) -> Option<&'a Level> {
        let coverage = Coverage::Distribute(scope);
        self.levels
            .iter()
            .find(|level| level.coverage() == coverage)
    }

    /// As [`Partitioning::distributed`](crate::Partitioning::distributed).
    pub fn distributed(&self, dimension: Dimension) -> Option<usize> {
        self.levels
            .iter()
            .find_map(|level| match level.count(dimension) {
                Some(Count::InTurns { tiles, .. }) => tiles,
                _ => None,
            })
    }

    /// As [`Partitioning::box_of`](crate::Partitioning::box_of).
    pub fn box_of(&self, scope: ComputeScope) -> Space {
        let coverage = Coverage::Distribute(scope);
        let (level, space) = self
            .cuts()
            .filter(|(level, _)| level.coverage() == coverage)
            .last()
            .unwrap_or_else(|| {
                panic!("Partitioning::box_of: some level should distribute over {scope:?}")
            });
        level.child(&space)
    }

    /// As [`Partitioning::cube_count`](crate::Partitioning::cube_count).
    pub fn cube_count(&self) -> CubeCount {
        self.cube_count_for(crate::space::partition::plane_order::FALLBACK_MAX_CUBE_COUNT)
    }

    /// As [`Partitioning::cube_count_for`](crate::Partitioning::cube_count_for) within
    /// `max_cube_count`.
    pub fn cube_count_for(&self, max_cube_count: (u32, u32, u32)) -> CubeCount {
        match self.levels.first().and_then(Level::launch_order) {
            Some(order) => self.launch_cube_count(&order, max_cube_count),
            None => CubeCount::Static(
                self.cube_instances(CubeAxis::X),
                self.cube_instances(CubeAxis::Y),
                self.cube_instances(CubeAxis::Z),
            ),
        }
    }

    /// As [`Partitioning::planes_per_cube`](crate::Partitioning::planes_per_cube).
    pub fn planes_per_cube(&self) -> u32 {
        match (
            self.levels.first().and_then(Level::plane_order),
            self.unit_cube(),
        ) {
            (Some(order), _) => order.planes_per_cube() as u32,
            (None, Some(cube)) => cube.plane_count as u32,
            (None, None) => self.dealt_planes_per_cube(),
        }
    }

    /// As [`Partitioning::fillers`](crate::Partitioning::fillers).
    pub fn fillers(&self) -> u32 {
        self.levels.iter().map(|level| level.fillers() as u32).sum()
    }

    /// As [`Partitioning::units`](crate::Partitioning::units).
    pub fn units(&self) -> u32 {
        self.instances(Coverage::Distribute(ComputeScope::Unit))
    }

    /// As [`Partitioning::cube_dim`](crate::Partitioning::cube_dim).
    pub fn cube_dim(&self, plane_size: u32) -> CubeDim {
        match self.unit_cube() {
            Some(cube) => CubeDim::new_2d(cube.plane_unit_count as u32, cube.plane_count as u32),
            None => CubeDim::new_2d(plane_size, self.planes_per_cube()),
        }
    }

    /// Every dimension some tile reaches past the end of, whose accesses are masked, in the space's
    /// order, using [`FALLBACK_MAX_CUBE_COUNT`](crate::space::partition::plane_order::FALLBACK_MAX_CUBE_COUNT).
    #[cfg(test)]
    pub fn overhanging(&self) -> Vec<Dimension> {
        self.overhanging_for(crate::space::partition::plane_order::FALLBACK_MAX_CUBE_COUNT)
    }

    /// Every dimension some tile reaches past the end of, whose accesses are masked, in the space's
    /// order, on a device whose grid axes cap at `max_cube_count`.
    #[cfg(test)]
    pub fn overhanging_for(&self, max_cube_count: (u32, u32, u32)) -> Vec<Dimension> {
        self.overhanging_for_grid(max_cube_count, None)
    }

    /// [`overhanging_for`](Self::overhanging_for), using an explicitly stated 2D launch `grid`
    /// for any launch-ordered level when `stated_grid` is `Some((x, y))`.
    pub fn overhanging_for_grid(
        &self,
        max_cube_count: (u32, u32, u32),
        stated_grid: Option<(usize, usize)>,
    ) -> Vec<Dimension> {
        let dimensions: Vec<Dimension> = self.space.dimensions().collect();
        for &dimension in &dimensions {
            assert!(
                !self.space.is_dynamic(dimension),
                "Partitioning::overhanging: dimension {dimension:?} should be static; ask the concrete space"
            );
        }
        let mut overhanging = vec![false; dimensions.len()];
        for (level, space) in self.cuts() {
            for (hangs, &dimension) in overhanging.iter_mut().zip(&dimensions) {
                *hangs |= match stated_grid {
                    Some(grid) => level.overhangs_grid(&space, &space, dimension, grid),
                    None => level.overhangs_within(&space, &space, dimension, max_cube_count),
                };
            }
        }
        dimensions
            .into_iter()
            .zip(overhanging)
            .filter(|&(_, hangs)| hangs)
            .map(|(dimension, _)| dimension)
            .collect()
    }

    /// The cube grid of a launch whose planes or units, outermost, `order` groups in cubes within
    /// `max_cube_count`.
    pub fn launch_cube_count(
        &self,
        order: &PlaneOrder,
        max_cube_count: (u32, u32, u32),
    ) -> CubeCount {
        let (x, y) = order.grid(&self.levels[0], self.space, max_cube_count);
        CubeCount::Static(
            u32::try_from(x).unwrap_or(u32::MAX),
            u32::try_from(y).unwrap_or(u32::MAX),
            1,
        )
    }

    /// Planes one cube holds where no plane or unit level spans the launch: the levels' plane
    /// cuts, each plane group's planes, plus any that only fill.
    pub fn dealt_planes_per_cube(&self) -> u32 {
        // `Levels` deals plane groups by one level, beside no plane level.
        let grouped = self.levels.iter().find_map(|level| {
            let scope = level.coverage().scope()?;
            let planes = scope.planes().filter(|_| scope != ComputeScope::Plane)?;
            Some(self.instances(level.coverage()) * planes as u32)
        });
        grouped.unwrap_or_else(|| self.instances(Coverage::Distribute(ComputeScope::Plane)))
            + self.fillers()
    }

    /// Instances `coverage` distributes the space to.
    pub fn instances(&self, coverage: Coverage) -> u32 {
        match coverage {
            Coverage::Distribute(ComputeScope::Cube) => [CubeAxis::X, CubeAxis::Y, CubeAxis::Z]
                .into_iter()
                .map(|cube_axis| self.cube_instances(cube_axis))
                .product(),
            Coverage::Distribute(ComputeScope::Plane)
            | Coverage::Distribute(ComputeScope::PlaneGroup { .. })
            | Coverage::Distribute(ComputeScope::Unit) => {
                self.count_instances(|level| level.coverage() == coverage, |_, _| true)
            }
            Coverage::Walk => 1,
        }
    }

    /// Cubes on grid axis `cube_axis`.
    pub fn cube_instances(&self, cube_axis: CubeAxis) -> u32 {
        self.count_instances(
            |level| {
                level.coverage() == Coverage::Distribute(ComputeScope::Cube)
                    && (level.shared_by().is_none() || cube_axis == CubeAxis::X)
            },
            |level, dimension| level.cube_axis(dimension) == Some(cube_axis),
        )
    }

    /// The product over the selected levels of their instance counts; partial tiles count.
    pub fn count_instances(
        &self,
        levels: impl Fn(&Level) -> bool,
        dimensions: impl Fn(&Level, Dimension) -> bool,
    ) -> u32 {
        // A unit of a level spanning the launch takes one tile, and asks for no units of its own.
        self.cuts()
            .filter(|(level, _)| levels(level) && level.unit_cube().is_none())
            .map(|(level, space)| StatedPartitioning::level_instances(level, &space, &dimensions))
            .product()
    }

    /// Each level, outermost first, with the space it cuts.
    pub fn cuts(&self) -> impl Iterator<Item = (&'a Level, Space)> + 'a {
        LevelCutter::new(self.space, self.levels)
    }

    /// The dimensions some tile reaches past the end of at some extent: `overhanging`, those it
    /// reaches past at the launch's extents, then every dimension the space leaves dynamic that a
    /// level cuts in tiles wider than one or launches in an order that can overrun it. A tile of
    /// one divides every extent.
    pub fn may_overhang<'b>(
        &self,
        overhanging: &'b [Dimension],
    ) -> impl Iterator<Item = Dimension> + use<'a, 'b> {
        let levels = self.levels;
        let space = self.space;
        let cut_short = move |dimension: Dimension| {
            levels.iter().any(|level| {
                level
                    .tile(dimension)
                    .is_some_and(|tile| tile > 1 || level.launch_order().is_some())
            })
        };
        let dynamic = space
            .dimensions()
            .filter(move |&dimension| space.is_dynamic(dimension))
            .filter(move |&dimension| cut_short(dimension) && !overhanging.contains(&dimension));
        overhanging.iter().copied().chain(dynamic)
    }

    /// The cubes the launch's units are grouped in, where a unit level spans the launch.
    pub fn unit_cube(&self) -> Option<UnitCube> {
        self.levels.first().and_then(Level::unit_cube)
    }

    /// The instances `level` deals over `space`: its workers where it shares its tiles, else the
    /// product over the dimensions it distributes that `dimensions` selects.
    pub fn level_instances(
        level: &Level,
        space: &Space,
        dimensions: &impl Fn(&Level, Dimension) -> bool,
    ) -> u32 {
        match level.shared_by() {
            Some(workers) => workers as u32,
            None => space
                .dimensions()
                .filter(|&dimension| level.distributes(dimension) && dimensions(level, dimension))
                .map(|dimension| StatedPartitioning::dimension_instances(level, space, dimension))
                .product(),
        }
    }

    /// The instances `level` deals `dimension` of `space` to; partial tiles count.
    pub fn dimension_instances(level: &Level, space: &Space, dimension: Dimension) -> u32 {
        match level.count(dimension) {
            Some(Count::AllAcross(workers)) => workers as u32,
            // Launch-sized units ask for none of their own.
            Some(Count::InTurns { .. }) => 1,
            _ => level.tiles(space, dimension) as u32,
        }
    }

    /// Panics where a level below `levels[i]` distributes over its scope, unless both are cube
    /// levels riding different grid axes.
    pub fn assert_scope_dealt_once_at_level(&self, i: usize) {
        let levels = self.levels;
        let level = &levels[i];
        let Some(scope) = level.coverage().scope() else {
            return;
        };
        let cubes = Coverage::Distribute(ComputeScope::Cube);
        assert!(
            levels[i + 1..].iter().all(|other| {
                other.coverage() != level.coverage()
                    || (level.coverage() == cubes
                        && other
                            .cube_axes()
                            .all(|cube_axis| level.cube_axes().all(|axis| axis != cube_axis)))
            }),
            "Partitioning::new: two levels distribute over {scope:?}"
        );
    }

    /// Panics where `levels[i]` spans the launch yet is not the outermost level, or beside a cube
    /// level or a filling plane.
    pub fn assert_launch_span_outermost_at_level(&self, i: usize) {
        let levels = self.levels;
        let spans = levels[i].spans_launch();
        assert!(
            !spans || i == 0,
            "Partitioning::new: a level spanning the launch is the outermost level, and \
             this one sits {i} levels down"
        );
        assert!(
            !spans
                || levels.iter().all(|other| other.coverage()
                    != Coverage::Distribute(ComputeScope::Cube)
                    && other.fillers() == 0),
            "Partitioning::new: the launch's planes or units take the outermost level, so \
             no cube level groups them and no plane only fills a cube's stages"
        );
    }

    /// Panics where `levels[i]` deals the launch's units beside a plane level.
    pub fn assert_unit_cube_holds_no_plane_at_level(&self, i: usize) {
        let levels = self.levels;
        assert!(
            levels[i].unit_cube().is_none()
                || levels.iter().all(|other| !matches!(
                    other.coverage(),
                    Coverage::Distribute(ComputeScope::Plane | ComputeScope::PlaneGroup { .. })
                )),
            "Partitioning::new: the launch's units take the outermost level, so no plane \
             level holds them"
        );
    }

    /// The arrival counters a `LastArrival` under this partitioning counts its runs in through:
    /// one `u32` a box of its shared cube level, holding zero.
    pub fn arrival_counters(&self) -> usize {
        let level = &self.levels[0];
        self.space
            .dimensions()
            .map(|dimension| level.tiles(self.space, dimension))
            .product()
    }

    /// The shape of a `LastArrival`'s slots for an output over `dimensions`, in that order: two
    /// cube boxes a run of the shared cube level, stacked along the first of `dimensions`.
    pub fn arrival_slots(&self, dimensions: &[Dimension]) -> Shape {
        let boxes = self.arrival_slots_space(dimensions);
        Shape::from(
            dimensions
                .iter()
                .map(|&dimension| boxes.space().extent(dimension)),
        )
    }

    /// The space the slots of a `LastArrival` for an output over `dimensions` are boxes of, cut
    /// by these levels: one cube box, with the first of `dimensions` two boxes a run long. Every
    /// dimension the cube level cuts, a batch one included, is one box long, so the slot boxes are
    /// counted along that first dimension alone.
    pub fn arrival_slots_space(&self, dimensions: &[Dimension]) -> Partitioning {
        let level = &self.levels[0];
        let runs = level.shared_by().expect(
            "LastArrival: the cube level should distribute a grid as one index; say `shared_by`",
        );
        let stacked = dimensions[0];
        assert!(
            level.tile(stacked).is_some(),
            "LastArrival: the cube level does not cut {stacked:?}, the output's first dimension, \
             which the slots are counted along; put a dimension it cuts first"
        );
        let cube_box = level.child(self.space);
        let Extent::Static(edge) = cube_box.shape().extent_raw(stacked) else {
            panic!(
                "LastArrival: the cube box's {stacked:?} extent is known only at launch; the slots \
                 stack cube boxes along it, so the cube level cuts it by a stated tile"
            )
        };
        let extents: Vec<(Dimension, Extent)> = cube_box
            .dimensions()
            .map(|dimension| {
                if dimension == stacked {
                    (dimension, Extent::Static(2 * runs * edge))
                } else {
                    (dimension, cube_box.shape().extent_raw(dimension))
                }
            })
            .collect();
        Partitioning::new(Space::from_extents(&extents), self.levels.to_vec())
    }

    /// The turn counters a `Relay` under this partitioning passes its boxes on through: one `u32`
    /// a cube, holding zero.
    pub fn relay_counters(&self) -> usize {
        self.instances(Coverage::Distribute(ComputeScope::Cube)) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Levels;
    use crate::space::partition::cube_order::CubeOrder;
    use crate::space::partition::spread::Spread;

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);

    fn plane_launch() -> Level {
        Level::spanning_launch(&[(M, 2)], PlaneOrder::new(&[], CubeOrder::RowMajor))
    }

    fn assert_valid(levels: &[Level]) {
        let space = Space::new(&[(M, 64), (N, 64)]);
        StatedPartitioning {
            space: &space,
            levels,
        }
        .assert_valid();
    }

    /// A cube's planes are dealt singly or in groups, not both.
    #[test]
    #[should_panic(expected = "dealt singly or in groups of one size")]
    fn planes_beside_plane_groups_panic() {
        assert_valid(&[
            Levels::leaf(&[(N, 8)]).plane_groups(4, &[(N, 2)]).level(),
            Levels::leaf(&[(M, 8)]).planes(&[(M, 2)]).level(),
        ]);
    }

    /// A scope's instances take one level's tiles, so a second level over the same scope panics.
    #[test]
    #[should_panic(expected = "two levels distribute over Plane")]
    fn two_levels_over_one_scope_panic() {
        assert_valid(
            &Levels::leaf(&[(M, 8), (N, 8)])
                .planes(&[(M, 2)])
                .planes(&[(N, 2)])
                .build(),
        );
    }

    /// A dynamic extent's overhang is the concrete space's to answer.
    #[test]
    #[should_panic(expected = "concrete space")]
    fn overhangs_of_a_dynamic_dimension_panics() {
        let space = Space::new(&[(M, 64)]).all_dynamic();
        let levels = Levels::leaf(&[(M, 16)]).walk_every(&[M]).build();
        let stated = StatedPartitioning {
            space: &space,
            levels: &levels,
        };
        let _ = stated.overhangs(M);
    }

    /// A scope no level distributes over has no box.
    #[test]
    #[should_panic(expected = "some level should distribute over Plane")]
    fn the_box_of_an_undistributed_scope_panics() {
        let space = Space::new(&[(M, 64)]);
        let levels = Levels::leaf(&[(M, 16)]).walk_every(&[M]).build();
        let stated = StatedPartitioning {
            space: &space,
            levels: &levels,
        };
        let _ = stated.box_of(ComputeScope::Plane);
    }

    /// The launch's planes take the outermost level, never one below another.
    #[test]
    #[should_panic(expected = "a level spanning the launch is the outermost level")]
    fn a_launch_span_below_another_level_panics() {
        assert_valid(&[Level::every(&[(M, 8)]), plane_launch()]);
    }

    /// The launch's planes are grouped by their order, so no cube level groups them too.
    #[test]
    #[should_panic(expected = "no cube level groups them")]
    fn a_launch_span_beside_a_cube_level_panics() {
        let cubes = Level::new(
            Coverage::Distribute(ComputeScope::Cube),
            &[(M, 4, Count::All, Spread::Contiguous)],
        );
        assert_valid(&[plane_launch(), cubes]);
    }

    #[test]
    fn stated_partitioning_arrival_and_relay_counts() {
        let k = Dimension(2);
        let shared = Space::new(&[(M, 32), (N, 32), (k, 64)]);
        let shared_levels = Levels::leaf(&[(M, 16), (N, 16), (k, 32)])
            .cubes(&[M, N, k])
            .shared_by(3)
            .build();
        let stated_shared = StatedPartitioning {
            space: &shared,
            levels: &shared_levels,
        };
        assert_eq!(stated_shared.arrival_counters(), 8);
        assert_eq!(stated_shared.arrival_slots(&[M, N]), Shape::from([96, 16]));

        let relay_levels = Levels::leaf(&[(M, 16), (N, 16), (k, 16)])
            .walk_every(&[k])
            .cubes(&[M, N, k])
            .across(k, 2)
            .build();
        let stated_relay = StatedPartitioning {
            space: &shared,
            levels: &relay_levels,
        };
        assert_eq!(stated_relay.relay_counters(), 8);
    }
}
