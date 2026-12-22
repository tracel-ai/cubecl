//! The [`Walk`]: the regions one [`Level`] of a [`Space`] hands the instance running the code.

use cubecl::ir::ExpandValue;
use cubecl::prelude::*;

use crate::algebra::{Integer, IntegerExpand};
use crate::dialect::LevelOp;
use crate::space::base::Space;
use crate::space::coords::Coords;
use crate::space::dimension::Dimension;
use crate::space::extent::Extent;
use crate::space::partition::GridCount;
use crate::space::partition::compute_scope::ComputeScope;
use crate::space::partition::count::Count;
use crate::space::partition::level::{COPIED_LINE_DIMENSION, Level};
use crate::space::partition::spread::Spread;
use crate::space::planes::Planes;
use crate::space::region::{Region, RegionExpand};
use crate::space::walk::level_tiles::{LevelTiles, LevelTilesExpand};
use crate::space::walk::portion::{self, Portion};

use super::distribution::{DimensionDistribution, Distribution, Workers, quotient_rounded_up};
use super::launch_span::launch_tiles;
use super::swizzled::{in_plane_dimensions, swizzled_positions};

/// The scope, cube plane count and filling plane count of a [`Walk`]: the facts a stage reads off
/// the walk to decide who owns its allocation.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct WalkScope {
    pub scope: ComputeScope,
    pub plane_count: usize,
    pub filler_count: usize,
}

/// The runtime odometer over a [`Space`]'s tiles under one [`Level`].
#[derive(CubeType)]
pub struct Walk {
    /// The level's tiles along each dimension, which a reversed dimension counts back from.
    tiles: Coords<usize>,
    /// The steps the walk takes along each dimension: a Position Usage by dimension.
    counts: Coords<usize>,
    /// This instance's position along each dimension: a Position Usage by dimension.
    positions: Coords<usize>,
    /// The steps between this instance's tiles along each dimension: a Position Usage by
    /// dimension.
    scales: Coords<usize>,
    /// Per-dimension routed coordinate ([`routed`](Walk::routed)), `0` elsewhere.
    route: Coords<u32>,
    /// Which dimensions [`route`](Self::route) speaks for: a Membership Usage, asked whether it
    /// holds a dimension's position.
    #[cube(comptime)]
    routed_at: Vec<usize>,
    base: usize,
    steps: usize,
    /// Whether the walk takes some of its steps alone ([`range`](Walk::range)).
    #[cube(comptime)]
    ranged: bool,
    parent: Region,
    #[cube(comptime)]
    space: Space,
    #[cube(comptime)]
    level: Level,
    /// How the level distributes each dimension of the space: a Position Usage by dimension.
    #[cube(comptime)]
    distributes: Vec<DimensionDistribution>,
    /// Whether iterating this walk unrolls.
    #[cube(comptime)]
    unroll: bool,
    /// The steps every instance takes and the most any takes, where the host knows both though
    /// not this instance's own: an unrolled walk writes the most out and guards the rest.
    #[cube(comptime)]
    bounds: Option<(usize, usize)>,
    /// The dimension this walk steps a run along ([`Region::walk_within`]), where it steps nothing
    /// else and in order: every region but the last then lies inside the run.
    #[cube(comptime)]
    run: Option<Dimension>,
}

#[cube]
impl Walk {
    /// This walk taking one step along `dimension`, at the coordinate `coord`, counted in the
    /// level's tiles; a coordinate past the last takes the last.
    ///
    /// # Assumptions
    ///
    /// - `dimension` is a dimension of this walk's space.
    ///
    /// # Panics
    ///
    /// - Where `dimension` is not one of this walk's space, as the kernel expands.
    pub fn routed(self, #[comptime] dimension: Dimension, coord: usize) -> Walk {
        let rank = comptime!(self.space.rank());
        comptime!(assert!(
            self.space.contains(dimension),
            "Walk::routed: {dimension:?} is not a dimension of this walk's space, so it has no \
             coordinate to state"
        ));
        let at = comptime!(self.space.position(dimension));

        let mut counts = Coords::<usize>::new();
        let mut route = Coords::<u32>::new();
        #[unroll]
        for p in 0..rank {
            // Clamped: a data-derived coordinate may be out of range, and a panic here goes unseen.
            if p == at {
                self.push_routed(at, coord, &mut counts, &mut route);
            } else {
                self.push_kept(p, &mut counts, &mut route);
            }
        }
        let steps = counts.product(comptime!((0..rank).collect::<Vec<_>>()));

        Walk {
            tiles: self.tiles,
            counts,
            positions: self.positions,
            scales: self.scales,
            route,
            routed_at: comptime!({
                let mut routed_at = self.routed_at.clone();
                routed_at.push(at);
                routed_at
            }),
            base: self.base,
            steps,
            ranged: comptime!(self.ranged),
            parent: self.parent,
            distributes: comptime!(self.distributes.clone()),
            space: comptime!(self.space.clone()),
            level: comptime!(self.level.clone()),
            unroll: comptime!(self.unroll),
            bounds: comptime!(None),
            run: comptime!(self.run),
        }
    }

    /// The region count.
    pub fn total(&self) -> usize {
        self.steps
    }

    /// This instance's place among the workers the level deals `dimension` to, `0` for a walked
    /// dimension: which plane of those taking `dimension` in runs, where the tiles a worker walks
    /// no longer name it.
    pub fn position(&self, #[comptime] dimension: Dimension) -> usize {
        self.positions.at(comptime!(self.space.position(dimension)))
    }

    /// The `i`-th region of the walk.
    pub fn region(&self, i: usize) -> Region {
        let idx = self.base.plus(i);
        self.parent.below(self.resolve_step(idx), &self.level)
    }

    /// The planes below this walk's regions, each once, at its first step ([`Region::planes`]):
    /// for a walk with no single region above it, such as a run of interleaved steps.
    pub fn planes(&self) -> Planes {
        self.region(0).planes()
    }
}

/// The settings a walk is told after it is built.
#[cube]
impl Walk {
    /// This walk, unrolled when iterated (static spaces only).
    pub fn unrolled(self) -> Walk {
        intrinsic!(|_| self.with_unroll())
    }

    /// This walk, which steps `dimension` alone and in order (other dimensions may be distributed
    /// one tile per worker on the grid), over the run its operands are cut to along it
    /// ([`Tile::within`](crate::Tile::within) from the walk's first region): every region but the
    /// last lies inside the run, so a ring over it ([`Stages::walk`](crate::Stages::walk)) fills
    /// those unchecked and bounds only the last, as over a run an index places
    /// ([`Region::walk_within`](crate::Region::walk_within)). A [`range`](Self::range) of it keeps
    /// the run.
    ///
    /// # Panics
    ///
    /// At expansion, where the walk's level does not step `dimension`, steps another dimension as
    /// well, or steps `dimension` back.
    pub fn over_run(self, #[comptime] dimension: Dimension) -> Walk {
        intrinsic!(|_| self.with_run(dimension))
    }

    /// This walk over the `steps` regions starting at flat step `base`.
    ///
    /// # Assumptions
    ///
    /// `base + steps` is within [`total`](Walk::total); nothing checks it.
    pub fn range(self, base: usize, steps: usize) -> Walk {
        intrinsic!(|_| self.with_range(base, steps))
    }
}

#[cube]
impl Walk {
    /// This instance's portion of the level's flat index, counted in steps of `below`.
    pub fn portion(self, #[comptime] below: Level) -> Portion {
        portion::portion(self, below)
    }

    /// [`portion`](Self::portion) of the first `steps` steps of every region, counted in the
    /// level below's, the rest left out of every run: where a region's steps are a prefix only the
    /// launch reads, as the attended keys of a longer cache are, the runs share that prefix evenly
    /// rather than every step the space states.
    pub fn portion_of(self, steps: usize) -> Portion {
        portion::portion_of(self, steps)
    }
}

#[cube]
impl Walk {
    /// Pushes the one step a [`routed`](Walk::routed) walk takes along dimension `at`, at `coord`
    /// clamped to the dimension's last tile (or zero steps where the dimension has no tiles).
    fn push_routed(
        &self,
        #[comptime] at: usize,
        coord: usize,
        counts: &mut Coords<usize>,
        route: &mut Coords<u32>,
    ) {
        // The dimension's own tiles (static or dynamic), not `counts`, which is this instance's
        // share.
        let total = self.tiles.at(at);
        let last = total.max_with(1usize).minus(1usize);
        counts.push(total.min_with(1usize));
        route.push(coord.min_with(last).cast::<u32>());
    }

    /// Pushes this walk's own count and route along dimension `p`.
    fn push_kept(&self, #[comptime] p: usize, counts: &mut Coords<usize>, route: &mut Coords<u32>) {
        counts.push(self.counts.at(p));
        route.push(self.route.at(p));
    }
}

#[cube]
impl Walk {
    // The loops are `#[unroll]`ed cube loops over a comptime `Vec`, not host iteration.
    #[allow(clippy::needless_range_loop)]
    pub(crate) fn of(space: &Space, #[comptime] level: Level, parent: Region) -> Walk {
        let host = comptime!(space.clone());
        let rank = host.rank();
        // A swizzled cube level decodes its two in-plane dimensions jointly from the flat dispatch
        // index.
        let in_plane = comptime!(Walk::in_plane(&host, &level));
        let distributes = comptime!(
            (0..rank)
                .map(|p| DimensionDistribution::new(&level, &host, p, in_plane))
                .collect::<Vec<_>>()
        );

        let mut grid = Coords::<usize>::new();
        #[unroll]
        for p in 0..rank {
            match comptime!(level.grid(space.dimension_at(p))) {
                GridCount::Const(n) => grid.push(n.runtime()),
                GridCount::Extent(tile) => grid.push(space.count(p, tile)),
            }
        }

        // A level distributed over a scope reaches the IR as one `tile.level` op.
        let tiles = match level.coverage().scope() {
            Some(_) => intrinsic!(|scope| trace_level_tiles(scope, |child| {
                Walk::__expand_tiles_of(child, &host, &level, distributes.clone(), &grid)
            })),
            None => Walk::tiles_of(&host, &level, distributes.clone(), &grid),
        };

        // Computed whole, not accumulated, so a static walk can unroll.
        let steps = tiles
            .counts
            .product(comptime!((0..rank).collect::<Vec<_>>()));

        let bounds = comptime!(Walk::bounds(&host, &level));
        Walk {
            tiles: grid,
            counts: tiles.counts,
            positions: tiles.positions,
            scales: tiles.scales,
            route: Coords::constant(comptime!(vec![0; rank])),
            routed_at: comptime!(Vec::new()),
            base: 0usize,
            steps,
            ranged: comptime!(false),
            parent,
            distributes,
            space: host,
            level,
            unroll: comptime!(false),
            bounds,
            run: comptime!(None),
        }
    }

    /// The walk over a copy's `lines` lines that `level` deals ([`Level::copied_by`]): each region
    /// holds one line, at its coordinate along [`COPIED_LINE_DIMENSION`]. The turns are written out where
    /// each unit takes a known few of them, the last guarded where it can run past the lines; a
    /// stride from the unit's place otherwise.
    pub(crate) fn copy(#[comptime] level: &Level, lines: usize) -> Walk {
        let known = lines.constant();
        let extent = comptime!(match known {
            Some(lines) => Extent::Static(lines as usize),
            None => Extent::Dynamic,
        });
        let sizes = Walk::runtime_lines(lines, comptime!(known.is_none()));
        let space = Space::with_sizes(
            &comptime!(Space::from_extents(&[(COPIED_LINE_DIMENSION, extent)])),
            sizes,
        );
        let walk = Region::rooted(&space, comptime!(vec![level.clone()]), 0usize).walk();
        let written = comptime!(Walk::copy_turns_written(
            level,
            known.map(|lines| lines as usize)
        ));
        if written { walk.unrolled() } else { walk }
    }

    /// The sizes a copy's space takes at runtime: its `lines` where they are `dynamic`, none
    /// otherwise.
    fn runtime_lines(lines: usize, #[comptime] dynamic: bool) -> Sequence<usize> {
        let mut sizes = Sequence::<usize>::new();
        if dynamic {
            sizes.push(lines);
        }
        sizes
    }

    /// `(counts, positions, scales)` of this instance at `level`.
    fn tiles_of(
        #[comptime] host: &Space,
        #[comptime] level: &Level,
        #[comptime] distributes: Vec<DimensionDistribution>,
        grid: &Coords<usize>,
    ) -> LevelTiles {
        if level.spans_launch() {
            launch_tiles(host, level, grid)
        } else {
            Walk::dealt(host, level, distributes, grid)
        }
    }

    /// The tiles of a level dealt to the instances of one cube, or of the
    /// grid's cubes, each dimension as `distributes` says.
    #[allow(clippy::needless_range_loop)]
    fn dealt(
        #[comptime] host: &Space,
        #[comptime] level: &Level,
        #[comptime] distributes: Vec<DimensionDistribution>,
        grid: &Coords<usize>,
    ) -> LevelTiles {
        let rank = host.rank();
        // Computed whole, so a constant grid's decode stays constant too.
        let mut instances = Coords::<usize>::new();
        #[unroll]
        for p in 0..rank {
            match comptime!(distributes[p].clone()) {
                DimensionDistribution::Distributed(Distribution { workers, .. }) => {
                    match comptime!(workers) {
                        Workers::Across(workers) => instances.push(workers.runtime()),
                        // A count the launch states is compiled in, any other read off it.
                        Workers::Units {
                            within,
                            units,
                            fillers,
                        } => instances
                            .push(DimensionDistribution::units_within(within, units, fillers)),
                        Workers::Grid => instances.push(grid.at(p)),
                    }
                }
                DimensionDistribution::Walked => instances.push(1usize),
            }
        }
        let swizzled = swizzled_positions(host, level, &instances);

        let mut counts = Coords::<usize>::new();
        let mut positions = Coords::<usize>::new();
        let mut scales = Coords::<usize>::new();
        #[unroll]
        for p in 0..rank {
            match comptime!(distributes[p].clone()) {
                DimensionDistribution::Walked => DimensionDistribution::push_walked(
                    grid.at(p),
                    &mut positions,
                    &mut counts,
                    &mut scales,
                ),
                DimensionDistribution::Distributed(distribution) => Walk::push_dealt(
                    grid.at(p),
                    instances.at(p),
                    Walk::dealt_position(p, comptime!(distribution.clone()), &instances, &swizzled),
                    distribution,
                    &mut counts,
                    &mut positions,
                    &mut scales,
                ),
            }
        }

        LevelTiles {
            counts,
            positions,
            scales,
        }
    }

    /// This instance's position along dimension `p`, which `distribution` deals: its place in
    /// the jointly decoded `swizzled` pair, among the units taking turns, or in the hardware
    /// index past the later same-dimension dimensions of `instances`.
    fn dealt_position(
        #[comptime] p: usize,
        #[comptime] distribution: Distribution,
        instances: &Coords<usize>,
        swizzled: &Coords<usize>,
    ) -> usize {
        // Mixed-radix stride over the later same-dimension dimensions, spanned or not.
        let inner_weight =
            instances.product(distribution.inner.clone()) * distribution.unspanned.runtime();
        match comptime!((distribution.swizzled, distribution.workers)) {
            (Some(i), _) => swizzled.at(i),
            (
                None,
                Workers::Units {
                    within, fillers, ..
                },
            ) => DimensionDistribution::unit_within(within, fillers),
            (None, _) => mixed_radix_digit_of(
                DimensionDistribution::hardware(distribution.scope, distribution.cube_axis),
                inner_weight,
                instances.at(p),
            ),
        }
    }

    /// Pushes the tiles of a dimension of `extent` tiles that `distribution` deals to `instances`
    /// workers, this one at `position`.
    fn push_dealt(
        extent: usize,
        instances: usize,
        position: usize,
        #[comptime] distribution: Distribution,
        counts: &mut Coords<usize>,
        positions: &mut Coords<usize>,
        scales: &mut Coords<usize>,
    ) {
        let divides = distribution.divides;
        let run = match distribution.workers {
            Workers::Across(workers) => quotient_rounded_up(extent, workers),
            // Units taking turns, where the host proved the deal even, each take every
            // `instances`-th tile; elsewhere their count is reckoned per unit.
            Workers::Units { .. } if divides => extent.divided_by(instances),
            Workers::Grid | Workers::Units { .. } => 1usize.runtime(),
        };
        counts.push(DimensionDistribution::tiles(
            extent,
            position,
            instances,
            run,
            distribution.spread,
            divides,
        ));
        positions.push(position);
        match distribution.spread {
            Spread::Contiguous => scales.push(run),
            Spread::Interleaved => scales.push(instances),
        }
    }

    /// The scope, cube plane count and filling plane count of this walk: what a stage filled
    /// along it reads to decide its owner.
    pub(crate) fn walk_scope(&self) -> comptime_type!(WalkScope) {
        comptime!(WalkScope {
            scope: self
                .parent
                .path()
                .scope()
                .min(self.level.coverage().scope().unwrap_or(ComputeScope::Cube)),
            plane_count: self.parent.path().planes_per_cube(),
            filler_count: self.level.fillers(),
        })
    }

    /// Whether this instance takes turn `t` of a bounded walk: a constant for a turn every
    /// instance takes ([`takes_step`](Walk::takes_step) otherwise).
    pub(crate) fn takes_turn(&self, #[comptime] t: usize) -> bool {
        match comptime!(self.bounds) {
            Some((sure, _)) if t >= sure => self.takes_step(t),
            _ => true.runtime(),
        }
    }

    /// The line a copy walk ([`Walk::copy`]) hands this instance at turn `t`.
    pub(crate) fn copied_line(&self, t: usize) -> usize {
        self.region(t).copied_line()
    }

    /// Whether this instance takes step `i` of a bounded walk ([`bounds`](Walk::bounds)): whether
    /// the tile it reaches along the dimension its units take in turns lies inside the dimension's
    /// tiles.
    fn takes_step(&self, i: usize) -> bool {
        let p = comptime!(Walk::turns_at(&self.space, &self.level));
        self.tile_coord(self.step_coord(i, p), p) < self.tiles.at(p)
    }

    /// A walk whose units take its one dimension in turns, as a stride: this unit's first tile, the
    /// dimension's tiles, and how many units take them.
    #[allow(dead_code)] // Reached through its expand, from iterating a striding walk.
    fn stride(&self) -> (usize, usize, usize) {
        (self.positions.at(0), self.tiles.at(0), self.scales.at(0))
    }

    /// The region of a striding walk at its dimension's tile `tile`.
    #[allow(dead_code)] // Reached through its expand, from iterating a striding walk.
    pub(crate) fn region_at_tile(&self, tile: usize) -> Region {
        let mut coords = Coords::<u32>::new();
        coords.push(tile.cast::<u32>());
        self.parent.below(coords, &self.level)
    }

    /// This instance's position among those the level distributes dimension `p` to, `0` for a
    /// walked dimension.
    pub(crate) fn position_at(&self, #[comptime] p: usize) -> usize {
        self.positions.at(p)
    }

    /// Unravel a runtime step `idx` to its per-dimension coordinates.
    fn resolve_step(&self, idx: usize) -> Coords<u32> {
        let mut coords = Coords::<u32>::new();

        #[unroll]
        for p in 0..comptime!(self.space.rank()) {
            if comptime!(self.routed_at.contains(&p)) {
                coords.push(self.route.at(p));
            } else {
                coords.push(self.tile_coord(self.step_coord(idx, p), p).cast::<u32>());
            }
        }
        coords
    }

    /// The coordinate of step `idx` along dimension `p` (last dimension fastest).
    fn step_coord(&self, idx: usize, #[comptime] p: usize) -> usize {
        let rank = comptime!(self.space.rank());
        let inner = self
            .counts
            .product(comptime!(((p + 1)..rank).collect::<Vec<_>>()));
        // `% count` is skipped when `idx` has no more significant coordinate, which constant
        // evaluation cannot know; except for a count of one, where `% 1` is `0`.
        let count = self.counts.at(p);
        let one = count.constant();
        let earlier = self
            .counts
            .product(comptime!((0..p).collect::<Vec<_>>()))
            .constant();
        let outermost = comptime!(one != Some(1) && earlier == Some(1));
        step_coordinate(idx, inner, count, outermost)
    }

    /// The tile dimension `p`'s step coordinate `coord` reaches, with the instance's position added
    /// per the [`Spread`], counted from the last tile where the level hands the dimension out
    /// [`reversed`](crate::Levels::reversed).
    fn tile_coord(&self, coord: usize, #[comptime] p: usize) -> usize {
        let spread = comptime!(match &self.distributes[p] {
            DimensionDistribution::Walked => None,
            DimensionDistribution::Distributed(distribution) => Some(distribution.spread),
        });
        reached_tile(
            coord,
            self.positions.at(p),
            self.scales.at(p),
            self.tiles.at(p),
            spread,
            comptime!(self.level.is_reversed(self.space.dimension_at(p))),
        )
    }
}

/// The tile a step coordinate `coord` reaches along a dimension of `tiles` tiles: `coord` itself
/// along a walked dimension (`spread` none), else with the instance's `position` among the
/// workers added per the [`Spread`], their runs `scale` tiles long or their turns `scale` tiles
/// apart; counted from the last tile where the dimension is handed out `reversed`.
#[cube(harness)]
fn reached_tile(
    coord: usize,
    position: usize,
    scale: usize,
    tiles: usize,
    #[comptime] spread: Option<Spread>,
    #[comptime] reversed: bool,
) -> usize {
    let tile = match spread {
        None => coord,
        Some(Spread::Contiguous) => coord.plus(position.times(scale)),
        Some(Spread::Interleaved) => coord.times(scale).plus(position),
    };
    // A plane past the last tile stays past it, where the binding masks it.
    if reversed && tile < tiles {
        tiles.minus(1usize).minus(tile)
    } else {
        tile
    }
}

/// How iterating a [`Walk`] writes its steps out.
enum WalkExpansion {
    /// Its `most` steps written out, every step past the first `sure` guarded.
    Bounded { sure: usize, most: usize },
    /// A stride from the unit's place, over the one dimension its units take in turns.
    Strided,
    /// Every step, written out where the walk unrolls.
    Steps,
}

/// `for region in walk` visits the regions in order.
impl IntoIterator for Walk {
    type Item = Region;
    type IntoIter = std::vec::IntoIter<Region>;

    fn into_iter(self) -> Self::IntoIter {
        let mut regions = Vec::new();
        for i in 0..self.total() {
            regions.push(self.region(i));
        }
        regions.into_iter()
    }
}

impl Iterable for WalkExpand {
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
        match self.expansion() {
            WalkExpansion::Bounded { sure, most } => self.expand_bounded(scope, body, sure, most),
            WalkExpansion::Strided => self.expand_strided(scope, body, likely_uniform),
            WalkExpansion::Steps => self.expand_steps(scope, body, self.unroll, likely_uniform),
        }
    }

    fn expand_unroll(self, scope: &Scope, body: &mut dyn FnMut(&Scope, RegionExpand)) {
        self.expand_steps(scope, body, true, false)
    }

    /// The region count when it is a constant, so a single region needs no loop.
    fn const_len(&self) -> Option<usize> {
        crate::algebra::constant(&self.steps).map(|n| n as usize)
    }
}

impl Walk {
    /// The most turns a copy's walk writes out one after another ([`copy`](Walk::copy)): past
    /// it, a loop strides by the units. A runtime stride stalls each store on Metal's in-order
    /// pipe; a long run written out bloats the kernel.
    const MOST_WRITTEN_TURN_COUNT: usize = 8;

    /// Whether a copy of `lines` lines that `level` deals writes its turns out: where each unit
    /// takes a known few of them, a known count of lines dealt to a known count of units.
    pub(crate) fn copy_turns_written(level: &Level, lines: Option<usize>) -> bool {
        lines
            .and_then(|lines| level.copy_turns(lines))
            .is_some_and(|turns| turns <= Walk::MOST_WRITTEN_TURN_COUNT)
    }

    /// The position of the one dimension `level`'s units take in turns ([`Count::InTurns`]): such a
    /// level cuts that dimension alone.
    fn turns_at(space: &Space, level: &Level) -> usize {
        (0..space.rank())
            .find(|&p| {
                matches!(
                    level.count(space.dimension_at(p)),
                    Some(Count::InTurns { .. })
                )
            })
            .expect("Walk: a walk that guards its turns should be one whose units take a dimension in turns")
    }

    /// Whether this walk's units take the one dimension of its space in turns
    /// ([`Count::InTurns`]): walked as a stride from the unit's place, not counted through its
    /// steps.
    fn strides(space: &Space, level: &Level) -> bool {
        space.rank() == 1
            && matches!(
                level.count(space.dimension_at(0)),
                Some(Count::InTurns { .. })
            )
    }

    /// The steps every instance of `level` over `space` takes and the most any takes, where they
    /// differ only by how a dimension taken in turns splits among its units and the host knows
    /// both: the one walk whose instance's step count is not a constant but is bounded by one.
    fn bounds(space: &Space, level: &Level) -> Option<(usize, usize)> {
        Walk::step_bounds(space, level).filter(|(sure, most)| sure != most)
    }

    /// The steps every instance of `level` over `space` takes and the most any takes, where the
    /// host knows both, equal or not.
    fn step_bounds(space: &Space, level: &Level) -> Option<(usize, usize)> {
        let mut bounds = (1usize, 1usize);
        for dimension in space.dimensions() {
            let tiles = level.tiles_const(space, dimension)?;
            let (sure, most) = match level.count(dimension) {
                Some(Count::InTurns {
                    units: Some(units), ..
                }) => (tiles / units, tiles.div_ceil(units)),
                Some(Count::InTurns { units: None, .. }) => return None,
                _ if level.distributes(dimension) => return None,
                _ => (tiles, tiles),
            };
            bounds = (bounds.0 * sure, bounds.1 * most);
        }
        Some(bounds)
    }

    /// The two in-plane dimensions a swizzled cube level decodes jointly from the flat dispatch
    /// index, none for a level that does not swizzle.
    fn in_plane(space: &Space, level: &Level) -> Option<(usize, usize)> {
        if level.order().swizzles() {
            Some(in_plane_dimensions(space, level))
        } else {
            None
        }
    }
}

impl Walk {
    /// The depth of the regions this walk hands out.
    pub(crate) fn depth(&self) -> usize {
        self.parent.path().depth() + 1
    }
}

impl WalkExpand {
    /// This walk, unrolled when iterated.
    fn with_unroll(mut self) -> Self {
        self.unroll = true;
        self
    }

    /// This walk, stepping the run along `dimension`.
    fn with_run(mut self, dimension: Dimension) -> Self {
        assert!(
            self.level.steps_alone_in_order(dimension),
            "Walk::over_run: a walk over a run along {dimension:?} steps that dimension alone, in order"
        );
        self.run = Some(dimension);
        self
    }

    /// This walk over the `steps` regions starting at flat step `base`.
    fn with_range(mut self, base: NativeExpand<usize>, steps: NativeExpand<usize>) -> Self {
        self.base = base;
        self.steps = steps;
        self.ranged = true;
        self
    }

    /// How iterating this walk writes its steps out.
    fn expansion(&self) -> WalkExpansion {
        // A bounded walk writes out its most steps, and guards those not every instance takes.
        match self.written_bounds() {
            Some((sure, most)) => WalkExpansion::Bounded { sure, most },
            None => self.unbounded_expansion(),
        }
    }

    /// The [`bounds`](Walk::bounds) of this walk where it is unrolled and its step count is not a
    /// constant.
    fn written_bounds(&self) -> Option<(usize, usize)> {
        self.bounds
            .filter(|_| self.unroll && self.const_len().is_none())
    }

    /// How iterating this walk writes its steps out where it writes out no bounds.
    fn unbounded_expansion(&self) -> WalkExpansion {
        // Units taking the one dimension in turns, not written out: stride from the unit's place,
        // which is what taking every `n`-th tile is, with no count of its own to reckon.
        if !self.unroll && self.whole() && Walk::strides(&self.space, &self.level) {
            WalkExpansion::Strided
        } else {
            WalkExpansion::Steps
        }
    }

    /// Whether this walk takes all its steps, neither [`ranged`](Walk::range) nor
    /// [`routed`](Walk::routed) along any dimension.
    fn whole(&self) -> bool {
        !self.ranged && self.routed_at.is_empty()
    }

    /// `body` over the regions of a bounded walk: its `most` steps written out, every step past
    /// the first `sure` guarded by whether this instance takes it.
    fn expand_bounded(
        &self,
        scope: &Scope,
        body: &mut dyn FnMut(&Scope, RegionExpand),
        sure: usize,
        most: usize,
    ) {
        for i in 0..most {
            let step = i.into_expand(scope);
            if i < sure {
                body(scope, self.__expand_region_method(scope, step))
            } else {
                self.expand_guarded(scope, body, step)
            }
        }
    }

    /// `body` over the region at `step`, where this instance takes it.
    fn expand_guarded(
        &self,
        scope: &Scope,
        body: &mut dyn FnMut(&Scope, RegionExpand),
        step: NativeExpand<usize>,
    ) {
        let taken = self.__expand_takes_step_method(scope, step);
        if_expand(scope, taken, false, |scope| {
            body(scope, self.__expand_region_method(scope, step))
        });
    }

    /// `body` over the regions of a walk whose units take its one dimension in turns, as a
    /// stride from the unit's place.
    fn expand_strided(
        &self,
        scope: &Scope,
        body: &mut dyn FnMut(&Scope, RegionExpand),
        likely_uniform: bool,
    ) {
        let (first, lines, units) = self.__expand_stride_method(scope);
        let tiles = range_stepped::expand(scope, first, lines, units);
        tiles.expand_with_likely_uniform(scope, likely_uniform, &mut |scope, tile| {
            body(scope, self.__expand_region_at_tile_method(scope, tile))
        });
    }

    /// `body` over every step of the walk, written out where `unroll` says.
    fn expand_steps(
        &self,
        scope: &Scope,
        body: &mut dyn FnMut(&Scope, RegionExpand),
        unroll: bool,
        likely_uniform: bool,
    ) {
        let start = 0usize.into_expand(scope);
        let total = self.__expand_total_method(scope);
        let range = RangeExpand::new(start, total);
        let mut each = |scope: &Scope, i| body(scope, self.__expand_region_method(scope, i));
        if unroll {
            range.expand_unroll(scope, &mut each)
        } else {
            range.expand_with_likely_uniform(scope, likely_uniform, &mut each)
        }
    }
}

impl WalkExpand {
    pub(crate) fn depth(&self) -> usize {
        self.parent.path().depth() + 1
    }
}

#[cube]
impl Walk {
    pub(crate) fn level(&self) -> comptime_type!(Level) {
        comptime!(self.level.clone())
    }

    pub(crate) fn parent(&self) -> &Region {
        &self.parent
    }

    pub(crate) fn run(&self) -> comptime_type!(Option<Dimension>) {
        comptime!(self.run)
    }

    pub(crate) fn unroll(&self) -> comptime_type!(bool) {
        comptime!(self.unroll)
    }
}

impl WalkExpand {
    pub(crate) fn level(&self) -> &Level {
        &self.level
    }

    pub(crate) fn parent(&self) -> &<Region as CubeType>::ExpandType {
        &self.parent
    }

    pub(crate) fn run(&self) -> Option<Dimension> {
        self.run
    }

    pub(crate) fn run_mut(&mut self) -> &mut Option<Dimension> {
        &mut self.run
    }
}

#[cube]
impl Walk {
    pub(crate) fn space(&self) -> comptime_type!(Space) {
        comptime!(self.space.clone())
    }
}

impl WalkExpand {
    pub(crate) fn space(&self) -> &Space {
        &self.space
    }
}

/// The coordinate of step `idx` along a dimension `count` steps long, below which `inner` steps
/// of the finer dimensions pass for each of its own: no remainder taken where it is the
/// `outermost` one, whose quotient no coarser dimension wraps.
#[cube(harness)]
fn step_coordinate(idx: usize, inner: usize, count: usize, #[comptime] outermost: bool) -> usize {
    let quotient = idx.divided_by(inner);
    if outermost {
        quotient
    } else {
        quotient.remainder(count)
    }
}

/// The digit of `index` of radix `count` whose finer digits weigh `weight` together.
#[cube(harness)]
fn mixed_radix_digit_of(index: usize, weight: usize, count: usize) -> usize {
    index.divided_by(weight).remainder(count)
}

/// Traces a distributed level's tiles inside a `tile.level` op, yielding its runtime coordinates
/// and rebinding them to the op's results.
fn trace_level_tiles(
    scope: &Scope,
    body: impl FnOnce(&Scope) -> LevelTilesExpand,
) -> LevelTilesExpand {
    let (mut tiles, results) = LevelOp::trace(scope, |child| {
        let mut tiles = body(child);
        let yielded = tiles
            .counts
            .runtime_mut()
            .chain(tiles.positions.runtime_mut())
            .chain(tiles.scales.runtime_mut())
            .map(|v| v.expand.value(child))
            .collect();
        (tiles, yielded)
    });
    for (v, result) in tiles
        .counts
        .runtime_mut()
        .chain(tiles.positions.runtime_mut())
        .chain(tiles.scales.runtime_mut())
        .zip(results)
    {
        *v = ExpandValue::Value(result).into();
    }
    tiles
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    #[test]
    fn a_walked_dimension_reaches_its_coordinate() {
        assert_eq!(
            reached_tile::harness::<TestRuntime>(3, 9, 9, 10, None, false),
            3
        );
    }

    #[test]
    fn a_contiguous_spread_adds_the_runs_before_the_instance() {
        let spread = Some(Spread::Contiguous);
        assert_eq!(
            reached_tile::harness::<TestRuntime>(1, 2, 4, 16, spread, false),
            9
        );
    }

    #[test]
    fn an_interleaved_spread_adds_the_instance_to_its_turn() {
        let spread = Some(Spread::Interleaved);
        assert_eq!(
            reached_tile::harness::<TestRuntime>(1, 2, 4, 16, spread, false),
            6
        );
    }

    #[test]
    fn a_reversed_dimension_counts_from_the_last_tile() {
        assert_eq!(
            reached_tile::harness::<TestRuntime>(3, 0, 1, 10, None, true),
            6
        );
    }

    #[test]
    fn a_reversed_tile_past_the_last_stays_past_it() {
        assert_eq!(
            reached_tile::harness::<TestRuntime>(12, 0, 1, 10, None, true),
            12
        );
    }

    fn bounds(lines: usize, units: Option<usize>) -> Option<(usize, usize)> {
        Walk::bounds(
            &Space::new(&[(COPIED_LINE_DIMENSION, lines)]),
            &Level::copied_by(ComputeScope::Cube, units),
        )
    }

    /// Lines dealt to a known count of units that does not divide them: every unit takes the
    /// whole turns, some one more.
    #[test]
    fn a_ragged_deal_is_bounded_by_its_whole_and_its_last_turn() {
        assert_eq!(bounds(200, Some(64)), Some((3, 4)));
        assert_eq!(bounds(1, Some(64)), Some((0, 1)));
    }

    /// A copy whose every unit takes a known few turns writes them out.
    #[test]
    fn a_copy_of_a_few_known_turns_writes_them_out() {
        let level = Level::copied_by(ComputeScope::Cube, Some(64));
        assert!(Walk::copy_turns_written(&level, Some(256)));
        assert!(Walk::copy_turns_written(
            &level,
            Some(64 * Walk::MOST_WRITTEN_TURN_COUNT)
        ));
    }

    /// A copy of many turns, of an unknown count of lines, or dealt to an unknown count of units
    /// strides from the unit's place instead.
    #[test]
    fn a_copy_of_many_or_unknown_turns_strides() {
        let known = Level::copied_by(ComputeScope::Cube, Some(64));
        let unknown = Level::copied_by(ComputeScope::Cube, None);
        let many = 64 * (Walk::MOST_WRITTEN_TURN_COUNT + 1);
        assert!(!Walk::copy_turns_written(&known, Some(many)));
        assert!(!Walk::copy_turns_written(&known, None));
        assert!(!Walk::copy_turns_written(&unknown, Some(256)));
    }

    /// A step's coordinate is its quotient by the finer steps, wrapped by its own count.
    #[test]
    fn a_step_coordinate_wraps_within_its_count() {
        assert_eq!(step_coordinate::harness::<TestRuntime>(23, 4, 3, false), 2);
    }

    /// The outermost dimension's coordinate is its quotient whole.
    #[test]
    fn an_outermost_step_coordinate_is_not_wrapped() {
        assert_eq!(step_coordinate::harness::<TestRuntime>(23, 4, 3, true), 5);
    }

    /// A digit is the index past its finer digits, within its radix.
    #[test]
    fn a_digit_is_read_past_its_finer_digits() {
        assert_eq!(mixed_radix_digit_of::harness::<TestRuntime>(23, 4, 3), 2);
    }

    /// An even deal takes a constant count, and an unknown count of units bounds nothing.
    #[test]
    fn an_even_or_unknown_deal_has_no_bounds() {
        assert_eq!(bounds(256, Some(64)), None);
        assert_eq!(bounds(256, None), None);
    }

    #[test]
    fn walk_scope_reports_scope_planes_and_fillers() {
        use crate::space::partition::base::Partitioning;
        use crate::space::partition::levels::Levels;
        use crate::test_scope::test_scope;

        const M: Dimension = Dimension(0);
        const N: Dimension = Dimension(1);
        const K: Dimension = Dimension(2);

        let scope = test_scope();
        let space = Space::new(&[(M, 64), (N, 64), (K, 128)]);
        let levels = Levels::leaf(&[(M, 16), (N, 16), (K, 16)])
            .planes(&[(M, 2), (N, 2)])
            .walk_every(&[K])
            .filled_by(1)
            .cubes(&[M, N])
            .build();
        let partitioning = Partitioning::new(space, levels);
        let space_expand = Space::__expand_with_sizes(
            &scope,
            &partitioning.space().clone(),
            Sequence::<usize>::__expand_new(&scope),
        );
        let root =
            Region::__expand_rooted(&scope, &space_expand, partitioning.levels().to_vec(), 0);
        let cube_walk = root.__expand_walk_method(&scope);
        let cube = cube_walk.__expand_region_method(&scope, 0usize.into());
        let k_walk = cube.__expand_walk_method(&scope);
        assert_eq!(
            k_walk.__expand_walk_scope_method(&scope),
            WalkScope {
                scope: ComputeScope::Cube,
                plane_count: 5,
                filler_count: 1,
            }
        );
    }

    fn root_for(space: Space, levels: Vec<Level>, scope: &Scope) -> RegionExpand {
        use crate::space::partition::base::Partitioning;

        let partitioning = Partitioning::new(space, levels);
        let space_expand = Space::__expand_with_sizes(
            scope,
            &partitioning.space().clone(),
            Sequence::<usize>::__expand_new(scope),
        );
        Region::__expand_rooted(scope, &space_expand, partitioning.levels().to_vec(), 0)
    }

    #[test]
    fn over_run_accepts_interleaved_cube_walk_with_fixed_grid_and_batch_dims() {
        use crate::space::partition::levels::Levels;
        use crate::test_scope::test_scope;

        const Q: Dimension = Dimension(0);
        const G: Dimension = Dimension(1);
        const S: Dimension = Dimension(2);
        const B: Dimension = Dimension(3);

        let scope = test_scope();
        let space = Space::new(&[(B, 2), (Q, 16), (G, 4), (S, 128)]);
        let levels = Levels::leaf(&[(Q, 16), (G, 4), (S, 32), (B, 1)])
            .cubes(&[Q, G, S])
            .across(S, 4)
            .interleaved(S)
            .batches(&[B])
            .reversed(Q)
            .build();
        let root = root_for(space, levels, &scope);
        let walk = root.__expand_walk_method(&scope).with_run(S);
        assert_eq!(walk.run(), Some(S));
    }

    #[test]
    #[should_panic = "Walk::over_run"]
    fn over_run_rejects_reversed_interleaved_dimension() {
        use crate::space::partition::levels::Levels;
        use crate::test_scope::test_scope;

        const Q: Dimension = Dimension(0);
        const S: Dimension = Dimension(1);

        let scope = test_scope();
        let space = Space::new(&[(Q, 16), (S, 128)]);
        let levels = Levels::leaf(&[(Q, 16), (S, 32)])
            .cubes(&[Q, S])
            .across(S, 4)
            .interleaved(S)
            .reversed(S)
            .build();
        let root = root_for(space, levels, &scope);
        let _ = root.__expand_walk_method(&scope).with_run(S);
    }

    #[test]
    #[should_panic = "Walk::over_run"]
    fn over_run_rejects_grid_dimension_not_stepped() {
        use crate::space::partition::levels::Levels;
        use crate::test_scope::test_scope;

        const Q: Dimension = Dimension(0);
        const S: Dimension = Dimension(1);

        let scope = test_scope();
        let space = Space::new(&[(Q, 16), (S, 128)]);
        let levels = Levels::leaf(&[(Q, 16), (S, 32)])
            .cubes(&[Q, S])
            .across(S, 4)
            .interleaved(S)
            .build();
        let root = root_for(space, levels, &scope);
        let _ = root.__expand_walk_method(&scope).with_run(Q);
    }

    #[test]
    #[should_panic = "Walk::over_run"]
    fn over_run_rejects_level_stepping_two_dimensions() {
        use crate::space::Coverage;
        use crate::test_scope::test_scope;

        const Q: Dimension = Dimension(0);
        const S: Dimension = Dimension(1);

        let scope = test_scope();
        let space = Space::new(&[(Q, 64), (S, 128)]);
        let level = Level::new(
            Coverage::Distribute(ComputeScope::Cube),
            &[
                (Q, 16, Count::AllAcross(2), Spread::Contiguous),
                (S, 32, Count::AllAcross(4), Spread::Contiguous),
            ],
        );
        let root = root_for(space, vec![level], &scope);
        let _ = root.__expand_walk_method(&scope).with_run(S);
    }
}
