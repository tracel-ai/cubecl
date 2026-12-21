//! One [`Level`]: which dimensions a loop steps, in tiles of what size, how many, and who takes
//! them.

use super::{
    ComputeScope, Count, Coverage, CubeAxis, CubeOrder, GridCount, PlaneOrder, Spread, UnitCube,
};
use crate::space::dimension::DimensionMap;
use crate::space::extent::Extent;
use crate::{Dimension, Space};

/// The one dimension of a copy's lines, which its level deals
/// ([`copied_by`](Level::copied_by)).
pub const COPIED_LINE_DIMENSION: Dimension = Dimension(0);

/// One decomposition level of a space: who takes its tiles and how it cuts each dimension it names.
/// Unnamed dimensions are handed down whole.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Level {
    coverage: Coverage,
    /// How the level cuts each dimension it names: a Keyed Usage by dimension, and an Arrival
    /// Usage for the order it named them in.
    cuts: DimensionMap<Cut>,
    /// Dimensions a cube level hands one tile of, riding the grid's `Z`
    /// ([`batching`](Level::batching)): asked whether it holds a dimension, and
    /// read in the order the dimensions were added.
    batches: Vec<Dimension>,
    shared_by: Option<usize>,
    fillers: usize,
    order: CubeOrder,
    /// Who across the whole launch takes this level's tiles, where it spans the launch rather than
    /// one cube.
    launch_span: Option<LaunchSpan>,
    /// Dimensions whose tiles go out last first ([`Levels::reversed`](crate::Levels::reversed)):
    /// asked whether it holds a dimension.
    reversed: Vec<Dimension>,
}

/// Who takes the tiles of a level spanning the launch.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum LaunchSpan {
    /// The launch's planes, in this order ([`spanning_launch`](Level::spanning_launch)).
    Planes(PlaneOrder),
    /// The launch's units, grouped in these cubes
    /// ([`units_spanning_launch`](Level::units_spanning_launch)).
    Units(UnitCube),
}

/// One dimension of a level: the tile it steps in, how many, and how its instances spread them.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Cut {
    pub tile: usize,
    pub count: Count,
    pub spread: Spread,
}

impl Level {
    /// The walk level over a region in tiles of `tile`, taking every one of them.
    pub fn every(tile: &[(Dimension, usize)]) -> Level {
        let cuts: Vec<_> = tile
            .iter()
            .map(|&(dimension, tile)| (dimension, tile, Count::All, Spread::Contiguous))
            .collect();
        Level::new(Coverage::Walk, &cuts)
    }

    /// The order the launch's planes take this level's tiles in, where it is a plane level
    /// spanning the launch.
    pub fn plane_order(&self) -> Option<&PlaneOrder> {
        match &self.launch_span {
            Some(LaunchSpan::Planes(order)) => Some(order),
            _ => None,
        }
    }

    /// Whether this level hands its tiles to the planes or units of the whole launch.
    pub fn spans_launch(&self) -> bool {
        self.launch_span.is_some()
    }

    /// Who takes this level's tiles.
    pub fn coverage(&self) -> Coverage {
        self.coverage
    }

    /// The dimensions this level names, in the order it named them.
    pub fn dimensions(
        &self,
    ) -> impl DoubleEndedIterator<Item = Dimension> + ExactSizeIterator + '_ {
        self.cuts.dimensions()
    }

    /// The tile this level steps `dimension` in, where it names it.
    pub fn tile(&self, dimension: Dimension) -> Option<usize> {
        self.named_cut(dimension).map(|cut| cut.tile)
    }

    /// The workers taking this level's grid as one flat index.
    pub fn shared_by(&self) -> Option<usize> {
        self.shared_by
    }

    /// Planes that fill this level's stages.
    pub fn fillers(&self) -> usize {
        self.fillers
    }

    /// The order this level distributes its boxes to the grid.
    pub fn order(&self) -> CubeOrder {
        self.order
    }

    /// Whether this level hands out `dimension`'s tiles from the last to the first.
    pub fn is_reversed(&self, dimension: Dimension) -> bool {
        self.reversed.contains(&dimension)
    }

    /// The space one region of this level covers.
    ///
    /// # Assumptions
    ///
    /// `space` holds every dimension this level names.
    pub fn child(&self, space: &Space) -> Space {
        Space::from_extents(
            &space
                .dimensions()
                .map(|dimension| (dimension, self.extent_in(space, dimension)))
                .collect::<Vec<_>>(),
        )
    }
}

impl Level {
    /// A level covered as `coverage` says over `cuts`, each `(dimension, tile, count, spread)`.
    pub(crate) fn new(coverage: Coverage, cuts: &[(Dimension, usize, Count, Spread)]) -> Level {
        for (i, &(dimension, ..)) in cuts.iter().enumerate() {
            assert!(
                !cuts[..i].iter().any(|&(a, ..)| a == dimension),
                "Level: {dimension:?} is named twice; a level states each of its dimensions once"
            );
        }
        for &(dimension, tile, count, _) in cuts {
            assert!(tile > 0, "Level: {dimension:?} has a tile of nothing");
            match (coverage, count) {
                (
                    Coverage::Distribute(ComputeScope::Cube)
                    | Coverage::Distribute(ComputeScope::Plane),
                    Count::AllAcross(_),
                ) => {}
                (_, Count::AllAcross(_)) => {
                    panic!(
                        "Level: {dimension:?} is distributed across workers in runs, which only cubes \
                         and planes take"
                    )
                }
                (
                    Coverage::Distribute(ComputeScope::Unit)
                    | Coverage::Distribute(ComputeScope::Plane)
                    | Coverage::Distribute(ComputeScope::PlaneGroup { .. }),
                    Count::All,
                ) => panic!(
                    "Level: {dimension:?} takes every tile on a plane's workers, whose count is the \
                     device's; state how many"
                ),
                (Coverage::Distribute(ComputeScope::Unit), Count::InTurns { .. }) => assert!(
                    matches!(
                        cuts.iter()
                            .find(|&&(a, ..)| a == dimension)
                            .map(|&(.., s)| s),
                        Some(Spread::Interleaved)
                    ),
                    "Level: {dimension:?} is taken in turns by units, so they take it interleaved"
                ),
                (_, Count::InTurns { .. }) => panic!(
                    "Level: {dimension:?} is taken in turns by units, which only a units level hands \
                     them"
                ),
                _ => {}
            }
        }
        let distributed = cuts
            .iter()
            .any(|&(_, _, count, _)| matches!(count, Count::InTurns { .. }));
        assert!(
            !distributed
                || (coverage == Coverage::Distribute(ComputeScope::Unit) && cuts.len() == 1),
            "Level: a dimension taken in turns by units takes all of them, so the level distributes no \
             other dimension to the units; it distributes {}",
            cuts.len()
        );
        let cuts: Vec<_> = cuts
            .iter()
            .map(|&(dimension, tile, count, spread)| {
                (
                    dimension,
                    Cut {
                        tile,
                        count,
                        spread,
                    },
                )
            })
            .collect();
        Level {
            coverage,
            cuts: DimensionMap::new(&cuts),
            batches: Vec::new(),
            shared_by: None,
            fillers: 0,
            order: CubeOrder::RowMajor,
            launch_span: None,
            reversed: Vec::new(),
        }
    }

    /// The level a copy into or out of a window held by `holder` deals its lines by: line
    /// `w + t·n` to unit `w` of the `n` units of one instance of `holder`, `units` of them where
    /// the launch states it, so neighbouring units take neighbouring lines at once; every line to
    /// the one unit of a window a unit holds.
    pub(crate) fn copied_by(holder: ComputeScope, units: Option<usize>) -> Level {
        match holder {
            ComputeScope::Unit => Level::every(&[(COPIED_LINE_DIMENSION, 1)]),
            within => Level::new(
                Coverage::Distribute(ComputeScope::Unit),
                &[(
                    COPIED_LINE_DIMENSION,
                    1,
                    Count::InTurns {
                        tiles: None,
                        within,
                        units,
                    },
                    Spread::Interleaved,
                )],
            ),
        }
    }

    /// The level a copy into or out of a window the cube holds deals its lines by
    /// ([`copied_by`](Level::copied_by)), `units` of them where a binding states its launch's count
    /// ([`TileSpec::units`](crate::TileSpec), `0` where it states none).
    pub(crate) fn copied_by_cube(units: usize) -> Level {
        Level::copied_by(ComputeScope::Cube, Some(units).filter(|&units| units > 0))
    }

    /// The level a copy into a cube's stage deals its lines by where the cube sets `planes` planes
    /// aside to fill its stages: to their units alone, the cube's last.
    pub(crate) fn copied_by_fillers(planes: usize) -> Level {
        let mut level = Level::copied_by(ComputeScope::Cube, None);
        level.fillers = planes;
        level
    }

    /// This copy's level narrowed to `holder`'s units where they are fewer: a plane's window of a
    /// buffer the cube copies is the plane's to copy.
    pub(crate) fn held_by(self, holder: ComputeScope) -> Level {
        if holder < self.copied_within() {
            Level::copied_by(holder, None)
        } else {
            self
        }
    }

    /// The scope whose units a copy's level deals its lines to: a unit where it walks them all.
    pub(crate) fn copied_within(&self) -> ComputeScope {
        match self.count(COPIED_LINE_DIMENSION) {
            Some(Count::InTurns { within, .. }) => within,
            _ => ComputeScope::Unit,
        }
    }

    /// The units a copy's level deals its lines to: the scope they are the units of, how many where
    /// the launch states it, and the filling planes at the end of the cube they are confined to.
    pub(crate) fn copied_units(&self) -> (ComputeScope, Option<usize>, usize) {
        match self.count(COPIED_LINE_DIMENSION) {
            Some(Count::InTurns { within, units, .. }) => (within, units, self.fillers),
            _ => (ComputeScope::Unit, Some(1), 0),
        }
    }

    /// The turns each unit takes over `lines` of a copy dealt by this level, the last of them
    /// ragged, where the count of its units is known.
    pub(crate) fn copy_turns(&self, lines: usize) -> Option<usize> {
        match self.count(COPIED_LINE_DIMENSION) {
            Some(Count::InTurns { units, .. }) => units.map(|units| lines.div_ceil(units)),
            _ => Some(lines),
        }
    }

    /// The plane level over every tile of `tile`'s dimensions, each `(dimension, tile)`, dealt to
    /// the planes of the whole launch in `order` rather than to the planes of one cube: the
    /// outermost level of a partitioning with no cube level, whose cubes are only how the launch
    /// groups its planes.
    pub(crate) fn spanning_launch(tile: &[(Dimension, usize)], order: PlaneOrder) -> Level {
        assert!(
            !tile.is_empty(),
            "Level::spanning_launch: the launch's planes take the tiles of at least one dimension"
        );
        for dimension in order.block_dimensions() {
            assert!(
                tile.iter().any(|&(a, _)| a == dimension),
                "Level::spanning_launch: the order's block names {dimension:?}, which the level does not"
            );
        }
        assert!(
            tile.len() > 1 || !order.block_order().swizzles(),
            "Level::spanning_launch: the blocks of one dimension have one order; a swizzle takes two"
        );
        assert!(
            order.cap().is_none() || (order.one_block_a_cube() && tile.len() == 1),
            "Level::spanning_launch: a capped launch's cubes take a block each, along the level's \
             one dimension"
        );
        // A capped launch's planes take the tiles in turns: a whole launch of planes apart.
        let spread = match order.cap() {
            Some(_) => Spread::Interleaved,
            None => Spread::Contiguous,
        };
        let cuts: Vec<_> = tile
            .iter()
            .map(|&(dimension, tile)| {
                assert!(tile > 0, "Level: {dimension:?} has a tile of nothing");
                (
                    dimension,
                    Cut {
                        tile,
                        count: Count::All,
                        spread,
                    },
                )
            })
            .collect();
        Level {
            coverage: Coverage::Distribute(ComputeScope::Plane),
            cuts: DimensionMap::new(&cuts),
            batches: Vec::new(),
            shared_by: None,
            fillers: 0,
            order: CubeOrder::RowMajor,
            launch_span: Some(LaunchSpan::Planes(order)),
            reversed: Vec::new(),
        }
    }

    /// The unit level over every tile of `tile`'s dimensions, each `(dimension, tile)`, one tile to
    /// each unit of the whole launch, the units grouped in cubes of `cube`: the outermost level of
    /// a partitioning with no cube or plane level.
    pub(crate) fn units_spanning_launch(tile: &[(Dimension, usize)], cube: UnitCube) -> Level {
        assert!(
            cube.units() > 0,
            "Level::units_spanning_launch: a cube holds at least one unit"
        );
        let order = cube.order();
        Level {
            coverage: Coverage::Distribute(ComputeScope::Unit),
            launch_span: Some(LaunchSpan::Units(cube)),
            ..Level::spanning_launch(tile, order)
        }
    }

    /// The cubes the launch's units are grouped in, where it is a unit level spanning the launch.
    pub(crate) fn unit_cube(&self) -> Option<UnitCube> {
        match self.launch_span {
            Some(LaunchSpan::Units(cube)) => Some(cube),
            _ => None,
        }
    }

    /// The order the launch's planes or units take this level's tiles in, where it spans the
    /// launch: one tile a unit, in row order, for units.
    pub(crate) fn launch_order(&self) -> Option<PlaneOrder> {
        match &self.launch_span {
            Some(LaunchSpan::Planes(order)) => Some(order.clone()),
            Some(LaunchSpan::Units(cube)) => Some(cube.order()),
            None => None,
        }
    }

    /// One tile of each of `dimensions`, at its size, per cube, on the grid's `Z` dimension.
    pub(crate) fn batching(mut self, dimensions: &[(Dimension, usize)]) -> Level {
        assert!(
            self.coverage == Coverage::Distribute(ComputeScope::Cube),
            "Level::batching: batches ride cubes; this level's tiles are taken by {:?}",
            self.coverage
        );
        for &(dimension, tile) in dimensions {
            self.push(
                dimension,
                Cut {
                    tile,
                    count: Count::All,
                    spread: Spread::Contiguous,
                },
            );
            self.batches.push(dimension);
        }
        self
    }

    /// Every cut's tiles read as one index, of which each of `n` workers takes a run.
    pub(crate) fn sharing(mut self, n: usize) -> Level {
        match self.coverage {
            Coverage::Distribute(ComputeScope::Cube)
            | Coverage::Distribute(ComputeScope::Plane) => {}
            Coverage::Distribute(ComputeScope::PlaneGroup { .. }) => panic!(
                "Level::sharing: a plane group's partials of one box are not merged yet; deal \
                 each group a box of its own"
            ),
            Coverage::Distribute(ComputeScope::Unit) => panic!(
                "Level::sharing: the plane's units combine in registers, which needs them in \
                 lockstep, and units holding different shares never are"
            ),
            Coverage::Walk => panic!("Level::sharing: a walk has no workers to share its tiles"),
        }
        assert!(
            self.shared_by.is_none(),
            "Level::sharing: this level already cuts its tiles as one"
        );
        for dimension in self.dimensions() {
            let cut = self.cuts.get(dimension);
            assert!(
                cut.count == Count::All && cut.spread == Spread::Contiguous,
                "Level::sharing: {dimension:?} states a count or a spread of its own, which a share \
                 of the whole has no use for"
            );
        }
        self.shared_by = Some(n);
        self
    }

    /// The stages of this walk are filled by `n` extra planes at the end of the cube.
    pub(crate) fn filling(mut self, n: usize) -> Level {
        assert!(
            self.coverage == Coverage::Walk,
            "Level::filling: only a walk's regions are staged, and this level's tiles are taken \
             by {:?}",
            self.coverage
        );
        self.fillers = n;
        self
    }

    /// The order this cube level distributes its boxes to the grid.
    pub(crate) fn distributed_in(mut self, order: CubeOrder) -> Level {
        assert!(
            self.coverage == Coverage::Distribute(ComputeScope::Cube),
            "Level::distributed_in: only a cube level is distributed to a grid, and this level's tiles are \
             taken by {:?}",
            self.coverage
        );
        self.order = order.canonicalize();
        self
    }

    /// This level handing out the tiles of each of `dimensions` from the last to the first, on top
    /// of whatever order it deals them in: the first workers launched take the last tiles.
    pub(crate) fn reversed(mut self, dimensions: &[Dimension]) -> Level {
        assert!(
            self.coverage == Coverage::Distribute(ComputeScope::Cube) || self.spans_launch(),
            "Level::reversed: only a cube level or a level spanning the launch hands its tiles out \
             in a launch order, and this level's tiles are taken by {:?}",
            self.coverage
        );
        assert!(
            self.shared_by.is_none(),
            "Level::reversed: this level cuts its tiles as one index, which has no dimension to reverse"
        );
        for &dimension in dimensions {
            assert!(
                self.cuts.contains(dimension),
                "Level::reversed: {dimension:?} is not a dimension of this level"
            );
            assert!(
                !self.reversed.contains(&dimension),
                "Level::reversed: {dimension:?} is reversed twice"
            );
            self.reversed.push(dimension);
        }
        self
    }

    fn push(&mut self, dimension: Dimension, cut: Cut) {
        assert!(
            !self.cuts.contains(dimension),
            "Level: {dimension:?} is named twice; a level states each of its dimensions once"
        );
        let mut cuts: Vec<_> = self.dimensions().map(|a| (a, self.cuts.get(a))).collect();
        cuts.push((dimension, cut));
        self.cuts = DimensionMap::new(&cuts);
    }

    /// How many tiles this level takes along `dimension`, where it names it.
    pub(crate) fn count(&self, dimension: Dimension) -> Option<Count> {
        self.named_cut(dimension).map(|cut| cut.count)
    }

    /// How the instances spread `dimension`'s tiles, where the level names it.
    pub(crate) fn spread(&self, dimension: Dimension) -> Option<Spread> {
        self.named_cut(dimension).map(|cut| cut.spread)
    }

    /// The cut of `dimension`, where the level names it.
    fn named_cut(&self, dimension: Dimension) -> Option<Cut> {
        if self.cuts.contains(dimension) {
            Some(self.cuts.get(dimension))
        } else {
            None
        }
    }

    pub(crate) fn cut(&self, dimension: Dimension) -> Cut {
        self.cuts.get(dimension)
    }

    /// Whether this level distributes `dimension`'s tiles over its scope one by one.
    pub(crate) fn distributes(&self, dimension: Dimension) -> bool {
        self.coverage != Coverage::Walk && self.shared_by.is_none() && self.cuts.contains(dimension)
    }

    /// Whether each instance at this level may take multiple tiles along `dimension`, stepping
    /// through them rather than holding one fixed tile on the grid.
    pub(crate) fn steps(&self, dimension: Dimension) -> bool {
        let Some(count) = self.count(dimension) else {
            return false;
        };
        if self.coverage == Coverage::Walk || self.shared_by.is_some() {
            return true;
        }
        match self.launch_order() {
            Some(order) => order.cap().is_some(),
            None => matches!(count, Count::AllAcross(_) | Count::InTurns { .. }),
        }
    }

    /// Whether this level steps `dimension` in ascending order and steps no other dimension;
    /// other dimensions may still be distributed one tile per worker on the grid.
    pub(crate) fn steps_alone_in_order(&self, dimension: Dimension) -> bool {
        self.steps(dimension)
            && !self.is_reversed(dimension)
            && self
                .dimensions()
                .all(|other| other == dimension || !self.steps(other))
    }

    /// The grid axis `dimension` rides on a cube level: batches on `Z`, the others `X`, `Y`, `Z`
    /// in the order named.
    pub(crate) fn cube_axis(&self, dimension: Dimension) -> Option<CubeAxis> {
        if self.coverage != Coverage::Distribute(ComputeScope::Cube)
            || !self.cuts.contains(dimension)
        {
            return None;
        }
        if self.batches.contains(&dimension) {
            return Some(CubeAxis::Z);
        }
        let cube_axes = [CubeAxis::X, CubeAxis::Y, CubeAxis::Z];
        let position = self
            .dimensions()
            .filter(|a| !self.batches.contains(a))
            .position(|a| a == dimension)
            .expect("the dimension should be named and not a batch");
        Some(cube_axes[position])
    }

    /// The grid axes this level's dimensions ride, none off a cube level.
    pub(crate) fn cube_axes(&self) -> impl Iterator<Item = CubeAxis> + '_ {
        self.dimensions()
            .filter_map(|dimension| self.cube_axis(dimension))
    }

    /// The extent one region of this level covers along `dimension` of `space`.
    pub(crate) fn extent_in(&self, space: &Space, dimension: Dimension) -> Extent {
        match self.tile(dimension) {
            Some(tile) => Extent::Static(tile),
            None => space.shape().extent_raw(dimension),
        }
    }

    /// Whether some tile of this level reaches past the extent of `operand` along `dimension`:
    /// one the tile does not divide, or one the planes or units run past ([`PlaneOrder::overruns`]).
    /// `parent` is the space the level cuts and `operand` is `parent` or a box projected from it,
    /// which may lack dimensions the level cuts. Static extents only.
    pub(crate) fn overhangs(&self, parent: &Space, operand: &Space, dimension: Dimension) -> bool {
        self.overhangs_within(
            parent,
            operand,
            dimension,
            crate::space::partition::plane_order::FALLBACK_MAX_CUBE_COUNT,
        )
    }

    /// [`overhangs`](Self::overhangs) for a device whose grid axes cap at `max_cube_count`.
    pub(crate) fn overhangs_within(
        &self,
        parent: &Space,
        operand: &Space,
        dimension: Dimension,
        max_cube_count: (u32, u32, u32),
    ) -> bool {
        let Some(tile) = self.tile(dimension) else {
            return false;
        };
        let misaligned = !operand.extent(dimension).is_multiple_of(tile);
        match self.launch_order() {
            None => misaligned,
            Some(order) => misaligned || order.overruns(self, parent, dimension, max_cube_count),
        }
    }

    /// [`overhangs`](Self::overhangs) for a launch running on an explicitly stated 2D cube `grid`.
    pub(crate) fn overhangs_grid(
        &self,
        parent: &Space,
        operand: &Space,
        dimension: Dimension,
        grid: (usize, usize),
    ) -> bool {
        let Some(tile) = self.tile(dimension) else {
            return false;
        };
        let misaligned = !operand.extent(dimension).is_multiple_of(tile);
        match self.launch_order() {
            None => misaligned,
            Some(order) => misaligned || order.overruns_grid(self, parent, dimension, grid),
        }
    }

    /// Tiles along `dimension` of `space` at this level, a partial tile counted; static extents
    /// only.
    pub(crate) fn tiles(&self, space: &Space, dimension: Dimension) -> usize {
        match self.count(dimension) {
            None => 1,
            Some(count) => count.tiles(space.extent(dimension), self.cut(dimension).tile),
        }
    }

    /// Tiles along `dimension` where the count is comptime.
    pub(crate) fn tiles_const(&self, space: &Space, dimension: Dimension) -> Option<usize> {
        match self.count(dimension) {
            None => Some(1),
            Some(count) => count.tiles_const(
                space.shape().extent_raw(dimension),
                self.cut(dimension).tile,
            ),
        }
    }

    /// What a walk counts along `dimension`.
    pub(crate) fn grid(&self, dimension: Dimension) -> GridCount {
        match self.count(dimension) {
            None => GridCount::Const(1),
            Some(count) => count.grid(self.cut(dimension).tile),
        }
    }

    /// How many workers `dimension` is distributed out to at this level, where comptime.
    pub(crate) fn instances_along(&self, space: &Space, dimension: Dimension) -> Option<usize> {
        match self.count(dimension) {
            None => Some(1),
            Some(Count::InTurns { units, .. }) => units,
            Some(count) => match count.stated() {
                Some(n) => Some(n),
                None if !space.contains(dimension) => None,
                None => self.tiles_const(space, dimension),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Levels;

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);
    const K: Dimension = Dimension(2);

    #[test]
    fn a_level_cuts_each_dimension_to_its_tile() {
        let level = Level::every(&[(M, 4), (N, 3), (K, 2)]);
        let tile = level.child(&Space::new(&[(M, 16), (N, 12), (K, 8)]));
        assert_eq!(tile.extent(M), 4);
        assert_eq!(tile.extent(N), 3);
        assert_eq!(tile.extent(K), 2);
        assert_eq!(tile.rank(), 3);
    }

    /// The plane's units combine in registers, which needs them in lockstep. Units holding
    /// different shares are on different regions, so they never reach a reduction together.
    #[test]
    #[should_panic = "combine in registers"]
    fn sharing_tiles_across_units_is_refused() {
        let _ = Levels::leaf(&[(M, 16), (N, 32), (K, 16)])
            .units(&[(M, 4), (N, 4), (K, 4)])
            .shared_by(4)
            .build();
    }

    /// A share is a run of one index, so its entries say nothing of their own: a count or a spread
    /// on one of them would size a box a share has no use for.
    #[test]
    #[should_panic = "states a count or a spread of its own"]
    fn sharing_tiles_with_a_knob_on_an_entry_is_refused() {
        let _ = Levels::leaf(&[(M, 16), (N, 32), (K, 16)])
            .cubes(&[M, N, K])
            .interleaved(M)
            .shared_by(5)
            .build();
    }

    /// A level states each of its dimensions once, whichever way it states them.
    #[test]
    #[should_panic = "a level states each of its dimensions once"]
    fn a_dimension_named_twice_is_refused() {
        let _ = Levels::leaf(&[(M, 16)]).cubes(&[M, M]).build();
    }

    #[test]
    fn steps_alone_in_order_admits_single_walk_and_distributed_across_levels() {
        let batch = Dimension(3);
        let walk_one = Levels::leaf(&[(M, 16), (K, 16)]).walk_every(&[K]).build();
        assert!(walk_one[0].steps_alone_in_order(K));
        assert!(!walk_one[0].steps_alone_in_order(M));

        let interleaved_cubes = Levels::leaf(&[(M, 16), (N, 8), (K, 32), (batch, 1)])
            .cubes(&[M, N, K])
            .across(K, 4)
            .interleaved(K)
            .batches(&[batch])
            .build();
        assert!(interleaved_cubes[0].steps_alone_in_order(K));
        assert!(!interleaved_cubes[0].steps_alone_in_order(M));
        assert!(!interleaved_cubes[0].steps_alone_in_order(batch));

        let contiguous_cubes = Levels::leaf(&[(M, 16), (K, 32)])
            .cubes(&[M, K])
            .across(K, 4)
            .reversed(M)
            .build();
        assert!(contiguous_cubes[0].steps_alone_in_order(K));

        let shared_one = Levels::leaf(&[(K, 32)]).cubes(&[K]).shared_by(4).build();
        assert!(shared_one[0].steps_alone_in_order(K));

        let unit_turns = Level::copied_by(ComputeScope::Cube, Some(64));
        assert!(unit_turns.steps_alone_in_order(COPIED_LINE_DIMENSION));
    }

    #[test]
    fn steps_alone_in_order_refuses_reversed_multi_stepped_and_grid_levels() {
        let walk_two = Levels::leaf(&[(M, 16), (K, 16)])
            .walk_every(&[M, K])
            .build();
        assert!(!walk_two[0].steps_alone_in_order(K));

        let grid_cubes = Levels::leaf(&[(M, 16), (K, 32)]).cubes(&[M, K]).build();
        assert!(!grid_cubes[0].steps_alone_in_order(K));

        let reversed_k = Levels::leaf(&[(M, 16), (K, 32)])
            .cubes(&[M, K])
            .across(K, 4)
            .interleaved(K)
            .reversed(K)
            .build();
        assert!(!reversed_k[0].steps_alone_in_order(K));

        let two_across = Level::new(
            Coverage::Distribute(ComputeScope::Cube),
            &[
                (M, 16, Count::AllAcross(2), Spread::Contiguous),
                (K, 32, Count::AllAcross(4), Spread::Contiguous),
            ],
        );
        assert!(!two_across.steps_alone_in_order(K));

        let shared_two = Levels::leaf(&[(M, 16), (K, 32)])
            .cubes(&[M, K])
            .shared_by(4)
            .build();
        assert!(!shared_two[0].steps_alone_in_order(K));
    }
}
