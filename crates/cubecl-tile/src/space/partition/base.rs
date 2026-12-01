//! A [`Space`] and the [`Level`]s that cut it, held as one value.

use cubecl::{prelude::*, unexpanded};

use crate::{
    ComputeScope, Count, Coverage, CubeAxis, Dimension, Level, LevelTable, Region, RegionExpand,
    Space, Walk,
};

use super::{LevelCutter, PlaneOrder, UnitCube};
use crate::launch::arg::last_arrival;
use crate::launch::arg::relay;

/// A space with the levels that partition it, outermost first: what a kernel's loops iterate.
///
/// # Assumptions
///
/// - Each level is finer than the one before it.
/// - At most one level distributes over a scope, but for cube levels riding different grid axes
///   ([`Levels::cubes`](crate::Levels::cubes)); a cube's planes are dealt singly or in groups of
///   one size.
/// - A level spanning the launch is the outermost, beside no cube level, no filling plane and,
///   for one dealing the launch's units, no plane level.
///
/// # Panics
///
/// [`new`](Self::new) panics where its levels break an Assumption.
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
    pub fn new(space: Space, levels: Vec<Level>) -> Self {
        let plane_levels: Vec<Coverage> = levels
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
        for i in 0..levels.len() {
            Partitioning::assert_scope_dealt_once(&levels, i);
            Partitioning::assert_launch_span_outermost(&levels, i);
            Partitioning::assert_unit_cube_holds_no_plane(&levels, i);
        }
        Self { space, levels }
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
        self.cuts().cut_to_leaf()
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
        assert!(
            !self.space.is_dynamic(dimension),
            "Partitioning::overhangs: dimension {dimension:?} should be static; ask the concrete space"
        );
        self.cuts()
            .any(|(level, space)| level.overhangs(&space, &space, dimension))
    }

    /// The one level distributed over `scope`'s workers, if any.
    pub fn level_distributed(&self, scope: ComputeScope) -> Option<&Level> {
        let coverage = Coverage::Distribute(scope);
        self.levels
            .iter()
            .find(|level| level.coverage() == coverage)
    }

    /// The tiles along `dimension` that a level hands its units in turns, where one does.
    pub fn distributed(&self, dimension: Dimension) -> Option<usize> {
        self.levels
            .iter()
            .find_map(|level| match level.count(dimension) {
                Some(Count::InTurns { tiles, .. }) => tiles,
                _ => None,
            })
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

    /// The cube grid these levels distribute to.
    pub fn cube_count(&self) -> CubeCount {
        match self.levels.first().and_then(Level::launch_order) {
            Some(order) => self.launch_cube_count(&order),
            None => CubeCount::Static(
                self.cube_instances(CubeAxis::X),
                self.cube_instances(CubeAxis::Y),
                self.cube_instances(CubeAxis::Z),
            ),
        }
    }

    /// Planes one cube holds: the levels' plane cuts, each plane group's planes, plus any that
    /// only fill; where the planes or units span the launch, the cubes their order groups them in.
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

    /// Planes the cube holds that fill a walk's stages and take no tile
    /// ([`Levels::filled_by`](crate::Levels::filled_by)).
    pub fn fillers(&self) -> u32 {
        self.levels.iter().map(|level| level.fillers() as u32).sum()
    }

    /// Units one instance holds; `1` where no level cuts to units or they take tiles in turns.
    pub fn units(&self) -> u32 {
        self.instances(Coverage::Distribute(ComputeScope::Unit))
    }

    /// The cube this partitioning asks for at `plane_size`; where the units span the launch, the
    /// cube they are grouped in, whatever `plane_size`.
    pub fn cube_dim(&self, plane_size: u32) -> CubeDim {
        match self.unit_cube() {
            Some(cube) => CubeDim::new_2d(cube.plane_unit_count as u32, cube.plane_count as u32),
            None => CubeDim::new_2d(plane_size, self.planes_per_cube()),
        }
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
    /// Every dimension some tile reaches past the end of, whose accesses are masked, in the space's
    /// order.
    ///
    /// One walk down the levels, every dimension asked at each: [`overhangs`](Self::overhangs)
    /// asked dimension by dimension would cut the space down through every level once per
    /// dimension, and a launch asks this of every operand it binds, on every call.
    pub(crate) fn overhanging(&self) -> Vec<Dimension> {
        let dimensions: Vec<Dimension> = self.space.dimensions().collect();
        for &dimension in &dimensions {
            assert!(
                !self.space.is_dynamic(dimension),
                "Partitioning::overhanging: dimension {dimension:?} is Dynamic; ask the concrete space"
            );
        }
        let mut overhanging = vec![false; dimensions.len()];
        for (level, space) in self.cuts() {
            for (hangs, &dimension) in overhanging.iter_mut().zip(&dimensions) {
                *hangs |= level.overhangs(&space, &space, dimension);
            }
        }
        dimensions
            .into_iter()
            .zip(overhanging)
            .filter(|&(_, hangs)| hangs)
            .map(|(dimension, _)| dimension)
            .collect()
    }

    /// The cube grid of a launch whose planes or units, outermost, `order` groups in cubes.
    fn launch_cube_count(&self, order: &PlaneOrder) -> CubeCount {
        let (x, y) = order.grid(&self.levels[0], &self.space);
        CubeCount::Static(x as u32, y as u32, 1)
    }

    /// Planes one cube holds where no plane or unit level spans the launch: the levels' plane
    /// cuts, each plane group's planes, plus any that only fill.
    fn dealt_planes_per_cube(&self) -> u32 {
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
    pub(crate) fn instances(&self, coverage: Coverage) -> u32 {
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
    fn cube_instances(&self, cube_axis: CubeAxis) -> u32 {
        self.count_instances(
            |level| {
                level.coverage() == Coverage::Distribute(ComputeScope::Cube)
                    && (level.shared_by().is_none() || cube_axis == CubeAxis::X)
            },
            |level, dimension| level.cube_axis(dimension) == Some(cube_axis),
        )
    }

    /// The product over the selected levels of their instance counts; partial tiles count.
    fn count_instances(
        &self,
        levels: impl Fn(&Level) -> bool,
        dimensions: impl Fn(&Level, Dimension) -> bool,
    ) -> u32 {
        // A unit of a level spanning the launch takes one tile, and asks for no units of its own.
        self.cuts()
            .filter(|(level, _)| levels(level) && level.unit_cube().is_none())
            .map(|(level, space)| Partitioning::level_instances(level, &space, &dimensions))
            .product()
    }

    /// Each level, outermost first, with the space it cuts.
    pub(crate) fn cuts(&self) -> LevelCutter<'_> {
        LevelCutter::new(&self.space, &self.levels)
    }

    /// The dimensions some tile reaches past the end of at some extent: `overhanging`, those it
    /// reaches past at the launch's extents, then every dimension the space leaves dynamic that a
    /// level cuts in tiles wider than one or launches in an order that can overrun it. A tile of
    /// one divides every extent.
    pub(crate) fn may_overhang(&self, overhanging: &[Dimension]) -> Vec<Dimension> {
        let cut_short = |dimension: Dimension| {
            self.levels.iter().any(|level| {
                level
                    .tile(dimension)
                    .is_some_and(|tile| tile > 1 || level.launch_order().is_some())
            })
        };
        let dynamic = self
            .space
            .dimensions()
            .filter(|&dimension| self.space.is_dynamic(dimension))
            .filter(|&dimension| cut_short(dimension) && !overhanging.contains(&dimension));
        overhanging.iter().copied().chain(dynamic).collect()
    }

    /// The cubes the launch's units are grouped in, where a unit level spans the launch.
    pub(crate) fn unit_cube(&self) -> Option<UnitCube> {
        self.levels.first().and_then(Level::unit_cube)
    }

    /// The instances `level` deals over `space`: its workers where it shares its tiles, else the
    /// product over the dimensions it distributes that `dimensions` selects.
    fn level_instances(
        level: &Level,
        space: &Space,
        dimensions: &impl Fn(&Level, Dimension) -> bool,
    ) -> u32 {
        match level.shared_by() {
            Some(workers) => workers as u32,
            None => space
                .dimensions()
                .filter(|&dimension| level.distributes(dimension) && dimensions(level, dimension))
                .map(|dimension| Partitioning::dimension_instances(level, space, dimension))
                .product(),
        }
    }

    /// The instances `level` deals `dimension` of `space` to; partial tiles count.
    fn dimension_instances(level: &Level, space: &Space, dimension: Dimension) -> u32 {
        match level.count(dimension) {
            Some(Count::AllAcross(workers)) => workers as u32,
            // Launch-sized units ask for none of their own.
            Some(Count::InTurns { .. }) => 1,
            _ => level.tiles(space, dimension) as u32,
        }
    }

    /// The grid axes `level`'s dimensions ride.
    fn cube_axes(level: &Level) -> Vec<CubeAxis> {
        level
            .dimensions()
            .into_iter()
            .filter_map(|dimension| level.cube_axis(dimension))
            .collect()
    }

    /// Panics where a level below `levels[i]` distributes over its scope, unless both are cube
    /// levels riding different grid axes.
    fn assert_scope_dealt_once(levels: &[Level], i: usize) {
        let level = &levels[i];
        let Some(scope) = level.coverage().scope() else {
            return;
        };
        let cubes = Coverage::Distribute(ComputeScope::Cube);
        assert!(
            levels[i + 1..].iter().all(|other| {
                other.coverage() != level.coverage()
                    || (level.coverage() == cubes
                        && Partitioning::cube_axes(other)
                            .iter()
                            .all(|cube_axis| !Partitioning::cube_axes(level).contains(cube_axis)))
            }),
            "Partitioning::new: two levels distribute over {scope:?}"
        );
    }

    /// Panics where `levels[i]` spans the launch yet is not the outermost level, or beside a cube
    /// level or a filling plane.
    fn assert_launch_span_outermost(levels: &[Level], i: usize) {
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
    fn assert_unit_cube_holds_no_plane(levels: &[Level], i: usize) {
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Levels;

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

    /// A cube's planes are dealt singly or in groups, not both.
    #[test]
    #[should_panic(expected = "dealt singly or in groups of one size")]
    fn planes_beside_plane_groups_are_refused() {
        Partitioning::new(
            Space::new(&[(M, 16), (N, 16)]),
            vec![
                Levels::leaf(&[(N, 8)]).plane_groups(4, &[(N, 2)]).level(),
                Levels::leaf(&[(M, 8)]).planes(&[(M, 2)]).level(),
            ],
        );
    }

    /// Filling planes widen the cube and change nothing else.
    #[test]
    fn a_filling_plane_widens_the_cube_and_nothing_else() {
        let plain = staged_with_fillers(0);
        let filled = staged_with_fillers(1);

        assert_eq!(filled.planes_per_cube(), plain.planes_per_cube() + 1);
        assert_eq!(filled.cube_dim(32), CubeDim::new_2d(32, 5));

        assert_eq!(
            filled.instances(Coverage::Distribute(ComputeScope::Plane)),
            plain.instances(Coverage::Distribute(ComputeScope::Plane))
        );
        assert_eq!(filled.units(), plain.units());
        for cube_axis in [CubeAxis::X, CubeAxis::Y, CubeAxis::Z] {
            assert_eq!(
                filled.cube_instances(cube_axis),
                plain.cube_instances(cube_axis)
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

    /// A scope's instances take one level's tiles, so a second level over the same scope is
    /// refused.
    #[test]
    #[should_panic(expected = "two levels distribute over Plane")]
    fn two_levels_over_one_scope_are_refused() {
        Partitioning::new(
            Space::new(&[(M, 64), (N, 64)]),
            Levels::leaf(&[(M, 8), (N, 8)])
                .planes(&[(M, 2)])
                .planes(&[(N, 2)])
                .build(),
        );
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
        assert_eq!(partitioning.overhanging(), asked);
        assert_eq!(asked, vec![M, N]);
        assert!(staged_with_fillers(0).overhanging().is_empty());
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

    #[test]
    fn overhangs_with_no_level_never() {
        // No level: nothing to misdivide.
        assert!(!Partitioning::new(Space::new(&[(M, 7)]), vec![]).overhangs(M));
    }

    #[test]
    #[should_panic(expected = "concrete space")]
    fn overhangs_dynamic_dimension_panics() {
        let partitioning = Partitioning::new(
            Space::new(&[(M, 64)]).all_dynamic(),
            Levels::leaf(&[(M, 16)]).walk_every(&[M]).build(),
        );
        let _ = partitioning.overhangs(M);
    }
}
