//! A destination the cubes of a split contraction write in turns: the [`Relay`].

use crate::algebra::constant::{Integer, IntegerExpand};
use cubecl::prelude::*;

use crate::launch::arg::adding::adding_tile;
use crate::launch::arg::tensor::TileTensor;
use crate::space::partition::GridCount;
use crate::space::partition::base::Partitioning;
use crate::space::partition::compute_scope::ComputeScope;
use crate::space::partition::count::Count;
use crate::space::partition::coverage::Coverage;
use crate::space::partition::level::Level;
use crate::space::partition::spread::Spread;
use crate::space::walk::base::Walk;
use crate::space::walk::distribution::quotient_rounded_up;
use crate::spec::base::TileSpec;
use crate::tile::base::Tile;

/// One output box, relayed by the cubes a [`Levels::across`](crate::Levels::across) split hands it: each contracts its
/// own run, then takes its turn at the box's carry in the order of the runs. The first turn writes
/// its partial, each after adds its own into what is there a line at a time, and the last hands the
/// sum on to the output. The carry is the [`TileTensor`] the relay was opened on; the turns are
/// passed on through `turns`, one counter a cube ([`Partitioning::relay_counters`]).
///
/// A cube opens its accumulator on the relayed [`tile`](Relay::tile), takes its turn with
/// [`take`](Relay::take), drains into the tile, and passes it on with [`pass`](Relay::pass). It
/// reads its turn with a `u32` atomic add, which every GPU runtime offers.
///
/// # Assumptions
///
/// - Every unit of the cube reaches both [`take`](Relay::take) and [`pass`](Relay::pass).
/// - The runtime hands one cube's writes to another within a dispatch (`device_memory_scope`).
/// - A box's earlier runs have started by the time a later one waits, as a grid whose runs are
///   neighbours gives: a waiting cube holds its place on the device, and would wait forever on a
///   run that cannot start.
/// - The turn counters arrive holding zero ([`Partitioning::relay_counters`]).
///
/// # Guarantees
///
/// A turn's lines are published at device scope before the box is passed on, and acquired after
/// it is taken; the last turn leaves its counter at zero, ready for the next launch.
#[derive(CubeType)]
pub struct Relay<'a> {
    /// The carry, read by the last turn.
    carry: Tile,
    /// The carry written in turns: replaced by the first, added into by the rest.
    sink: Tile,
    turns: &'a [Atomic<u32>],
    /// The cube level's walk, whose first region is this cube's box.
    walk: Walk,
    /// This box's counter.
    counter: usize,
    /// This cube's turn: its run's position along the split dimension.
    turn: usize,
    /// The turns whose run holds a tile: the leading ones.
    holders: usize,
}

#[cube]
pub fn relay<'a, 't, V: Size>(
    this: &mut TileTensor<'a>,
    partitioning: &Partitioning,
    turns: &'t [Atomic<u32>],
) -> Relay<'t> {
    let space = comptime!(partitioning.clone());
    let split = comptime!(Relay::split(&space, &this.spec()));
    let walk = partitioning.walk();
    let counter = Relay::counter(partitioning, &walk, split);
    let turn = walk.position_at(split);
    let holders = Relay::holders(partitioning, split);

    let carry = this.tile(partitioning);
    let define!(Served) = this.element();
    let sink = adding_tile::<Served, V>(this, partitioning, turn == 0usize);

    Relay::<'t> {
        carry,
        sink,
        turns,
        walk,
        counter,
        turn,
        holders,
    }
}

#[cube]
impl<'a> Relay<'a> {
    /// Whether this cube's run holds a tile, and so takes a turn: a cube past the last such run
    /// holds nothing and never meets the box. Uniform across the cube.
    pub fn has_turn(&self) -> bool {
        self.turn < self.holders
    }

    /// This cube's box of the carry, relayed: what its accumulator opens on, starting from the
    /// monoid's identity, and what it drains into once it has [`take`](Relay::take)n its turn. The
    /// first turn replaces what the box held; every later one adds into it.
    pub fn tile(&self) -> Tile {
        self.sink.at(&self.walk.region(0usize))
    }

    /// Wait for this cube's turn at its box, and acquire what the turns before it wrote. Every
    /// unit of the cube reaches it.
    ///
    /// The counter is read with `fetch_add(0)`. On Metal, an atomic load spinning on the counter
    /// can keep returning the value it first read long after the previous turn's store has
    /// landed, and the cube then never leaves the loop. A plain `load` serves once the Metal
    /// backend's atomic load reads the counter coherently on every spin.
    pub fn take(&self) {
        if UNIT_POS == 0 {
            self.wait_for_turn();
        }
        sync_storage();
    }

    /// Hand the box on: to the next turn, or, on the last, into `out` with a cast, once every
    /// plane's lines of the carry are in. Every unit of the cube reaches it.
    pub fn pass(&self, out: &mut Tile) {
        let last = self.is_last();
        // Publishes this turn's lines before the next turn, or the last's copy, reads them.
        sync_storage();
        if last {
            self.copy_out(out);
        }
        self.pass_turn_or_reset_on_last(last);
    }
}

#[cube]
impl<'a> Relay<'a> {
    /// Whether this cube takes its box's last turn, whose carry [`pass`](Relay::pass) hands on to
    /// the output. Uniform across the cube.
    fn is_last(&self) -> bool {
        self.turn + 1 == self.holders
    }

    /// Spin on the box's counter until it reaches this cube's turn.
    fn wait_for_turn(&self) {
        loop {
            if self.turns[self.counter].fetch_add(0u32) == self.turn as u32 {
                break;
            }
        }
    }

    /// Copy this cube's box of the carry into `out`, with a cast.
    fn copy_out(&self, out: &mut Tile) {
        let region = self.walk.region(0usize);
        let mut out_box = out.at(&region);
        out_box.copy_cast_from(&self.carry.at(&region));
    }

    /// Hand the box's counter on to the next turn, from one unit; the `last` turn leaves it at
    /// zero, ready for the next launch.
    fn pass_turn_or_reset_on_last(&self, last: bool) {
        if UNIT_POS == 0 {
            self.store_next_turn_or_reset_on_last(last);
        }
    }

    /// Store the turn after this cube's in the box's counter, zero after the `last`.
    fn store_next_turn_or_reset_on_last(&self, last: bool) {
        if last {
            self.turns[self.counter].store(0u32);
        } else {
            self.turns[self.counter].store(self.turn as u32 + 1);
        }
    }

    /// The counter of this cube's box: the cube's position over every dimension the cube level
    /// distributes but the `split` one, as one mixed-radix index, the split's coordinate left at
    /// zero.
    fn counter(partitioning: &Partitioning, walk: &Walk, #[comptime] split: usize) -> usize {
        let space = comptime!(partitioning.clone());
        let level = comptime!(space.levels()[0].clone());
        let mut counter = 0usize;
        #[unroll]
        for p in 0..space.space().rank() {
            let dimension = space.space().dimension_at(p);
            if level.distributes(dimension) {
                counter = Self::counted(partitioning, walk, counter, &level, p, split);
            }
        }
        counter
    }

    /// `counter` with dimension `p` counted in, as its next mixed-radix digit: the cube's position
    /// along it, or zero along the `split` one.
    fn counted(
        partitioning: &Partitioning,
        walk: &Walk,
        counter: usize,
        #[comptime] level: &Level,
        #[comptime] p: usize,
        #[comptime] split: usize,
    ) -> usize {
        let radix = Self::radix(partitioning, level, p);
        let position = if p == split {
            0usize.runtime()
        } else {
            walk.position_at(p)
        };
        counted_in(counter, radix, position)
    }

    /// The turns along `split` whose run holds a tile: the leading ones, a run being
    /// `ceil(grid / workers)` tiles.
    fn holders(partitioning: &Partitioning, #[comptime] split: usize) -> usize {
        let space = comptime!(partitioning.clone());
        let level = comptime!(space.levels()[0].clone());
        let dimension = space.space().dimension_at(split);
        let workers = comptime!(match level.count(dimension) {
            Some(Count::AllAcross(workers)) => workers,
            _ => unreachable!("Relay::split names a dimension spread across cubes"),
        });
        let grid = Self::grid(partitioning, &level, split);
        match level.cut(dimension).spread {
            Spread::Contiguous => contiguous_holders(grid, workers),
            Spread::Interleaved => grid.min_with(workers.runtime()),
        }
    }

    /// The instances the cube level distributes dimension `p` to: its workers where spread across
    /// them, its tile count otherwise.
    fn radix(
        partitioning: &Partitioning,
        #[comptime] level: &Level,
        #[comptime] p: usize,
    ) -> usize {
        let dimension = comptime!(partitioning.space().dimension_at(p));
        match level.count(dimension) {
            Some(Count::AllAcross(workers)) => workers.runtime(),
            _ => Self::grid(partitioning, level, p),
        }
    }

    /// The tiles the cube level cuts dimension `p` into.
    fn grid(partitioning: &Partitioning, #[comptime] level: &Level, #[comptime] p: usize) -> usize {
        let dimension = comptime!(partitioning.space().dimension_at(p));
        match level.grid(dimension) {
            GridCount::Const(n) => n.runtime(),
            GridCount::Extent(tile) => partitioning.space().count(p, tile),
        }
    }
}

impl Relay<'_> {
    /// The position in `space` of the one dimension a relay splits: spread across cubes by the
    /// first level, the cube level, and not spanned by the carry. Refuses any other partitioning.
    fn split(space: &Partitioning, spec: &TileSpec) -> usize {
        let level = &space.levels()[0];
        assert!(
            level.coverage() == Coverage::Distribute(ComputeScope::Cube)
                && level.shared_by().is_none(),
            "TileTensor::relay: the first level must hand each cube its own boxes; a relay's turns \
             are taken by the cubes of one box"
        );
        let split: Vec<usize> = (0..space.space().rank())
            .filter(|&p| {
                let dimension = space.space().dimension_at(p);
                matches!(level.count(dimension), Some(Count::AllAcross(_)))
                    && !spec.dimensions().contains(&dimension)
            })
            .collect();
        assert!(
            split.len() == 1,
            "TileTensor::relay: the carry must leave out exactly one dimension the cube level spreads \
             across cubes (`Levels::across`), the one whose runs take the turns; it leaves out {}",
            split.len()
        );
        split[0]
    }
}

/// The runs of `grid` tiles cut contiguously among `workers` that hold a tile, a run being
/// `ceil(grid / workers)` tiles.
///
/// # Assumptions
///
/// `workers` is at least one.
#[cube(harness)]
fn contiguous_holders(grid: usize, #[comptime] workers: usize) -> usize {
    let run = quotient_rounded_up(grid, workers).max_with(1usize.runtime());
    grid.plus(run.minus(1usize.runtime())).divided_by(run)
}

/// `counter` with one more mixed-radix digit, `position` of `radix`, counted in below it.
#[cube(harness)]
fn counted_in(counter: usize, radix: usize, position: usize) -> usize {
    counter.times(radix).plus(position)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::space::base::Space;
    use crate::space::dimension::Dimension;
    use crate::space::partition::levels::Levels;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);
    const K: Dimension = Dimension(2);

    fn split_across_cubes(levels: Levels) -> Partitioning {
        Partitioning::new(Space::new(&[(M, 16), (N, 16), (K, 64)]), levels.build())
    }

    /// The carry leaves out the one dimension spread across the cubes of a box.
    #[test]
    fn a_relay_splits_the_dimension_the_carry_leaves_out() {
        let partitioning = split_across_cubes(
            Levels::leaf(&[(M, 8), (N, 8), (K, 8)])
                .walk_every(&[K])
                .cubes(&[M, N, K])
                .across(K, 4),
        );
        assert_eq!(Relay::split(&partitioning, &TileSpec::direct(&[M, N])), 2);
    }

    /// A first level that is no cube level hands no cube boxes of its own to relay.
    #[test]
    #[should_panic(expected = "the first level must hand each cube its own boxes")]
    fn a_relay_under_no_cube_level_panics() {
        let partitioning =
            split_across_cubes(Levels::leaf(&[(M, 8), (N, 8), (K, 8)]).walk_every(&[M, N, K]));
        let _ = Relay::split(&partitioning, &TileSpec::direct(&[M, N]));
    }

    /// A carry that spans every dimension spread across cubes leaves no turns to take.
    #[test]
    #[should_panic(expected = "the carry must leave out exactly one dimension")]
    fn a_carry_spanning_the_split_panics() {
        let partitioning = split_across_cubes(
            Levels::leaf(&[(M, 8), (N, 8), (K, 8)])
                .walk_every(&[K])
                .cubes(&[M, N, K])
                .across(K, 4),
        );
        let _ = Relay::split(&partitioning, &TileSpec::direct(&[M, K]));
    }

    /// Ten tiles over four workers run three a worker, so four runs hold a tile.
    #[test]
    fn every_run_holds_a_tile_where_the_grid_fills_them() {
        assert_eq!(contiguous_holders::harness::<TestRuntime>(10, 4), 4);
    }

    /// Five tiles over four workers run two a worker, so only three runs hold a tile.
    #[test]
    fn the_runs_past_the_grid_hold_no_tile() {
        assert_eq!(contiguous_holders::harness::<TestRuntime>(5, 4), 3);
    }

    /// No tile is held by no run.
    #[test]
    fn an_empty_grid_has_no_holder() {
        assert_eq!(contiguous_holders::harness::<TestRuntime>(0, 4), 0);
    }

    /// A digit is counted in below the ones before it.
    #[test]
    fn a_digit_counts_in_below_the_counter() {
        assert_eq!(counted_in::harness::<TestRuntime>(2, 3, 1), 7);
    }
}
