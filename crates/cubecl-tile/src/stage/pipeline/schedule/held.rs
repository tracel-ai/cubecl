//! [`HeldWalker`]: the waiting stages held in the units' registers.

use crate::algebra::constant::{Integer, IntegerExpand};
use cubecl::prelude::*;

use super::laps::{lap_count, run_laps, steady_laps};
use crate::space::region::Region;
use crate::space::walk::base::Walk;
use crate::stage::pipeline::base::Stages;
use crate::stage::pipeline::base::{FetchBuffers, RingShape};
use crate::stage::pipeline::payload::base::{Payload, PayloadExpand};
use crate::stage::pipeline::payload::pair::OperandPair;
use crate::stage::pipeline::pipelining::PipelineBoundary;
use crate::stage::pipeline::slot::{FIRST_SLOT, Slot};

/// Walks stages whose waiting stages are held in registers: region `i`'s contraction issued once
/// region `i + in_flight - 1`'s loads are, into register buffer `(i + in_flight - 1) mod B` of `B`
/// buffers, then region `i + 1` stored out of buffer `(i + 1) mod B` into its slot,
/// `(i + 1) mod S` of the `S` slots, once the contraction is done. A lap runs `lcm(S, B)`
/// regions, so every buffer and slot is known as it expands.
pub struct HeldWalker;

#[cube]
impl HeldWalker {
    /// Walk `walk`'s regions over `stages`, `compute` consuming each region from its slot.
    pub fn walk(
        stages: &mut Stages<OperandPair>,
        walk: Walk,
        mut compute: impl FnMut(&mut Slot<OperandPair>, &Region),
    ) {
        let total = walk.total();
        HeldWalker::prime(stages, &walk, total);

        let ring = stages.ring();
        let pipelining = stages.pipelining();
        let boundary = comptime!(pipelining.boundary());
        let lap = comptime!(HeldStep::lap(ring));
        // The registers a fetch holds a region in are at the elements the sources hold, or the
        // words a decoded source is stored in.
        let (lhs_element, rhs_element) = stages.fetched_elements();
        let define!(Lhs) = lhs_element;
        let define!(Rhs) = rhs_element;
        // One unit's register buffers, one set per waiting stage, by buffer.
        let mut buffers = Sequence::<FetchBuffers<Lhs, Rhs>>::new();
        #[unroll]
        for _ in 0..comptime!(ring.register_buffer_count()) {
            buffers.push(stages.fetch_buffers::<Lhs, Rhs>());
        }
        HeldWalker::fetch_ahead::<Lhs, Rhs>(stages, &walk, total, &mut buffers);
        let steady = HeldWalker::steady_laps::<Lhs, Rhs>(
            stages,
            &walk,
            total,
            &mut buffers,
            &mut compute,
            boundary,
        );
        // With two in flight and no run, one lap is left whenever the walk holds a region
        // (`ceil(t / l) - floor((t - 1) / l)`), none when it holds nothing, and the lap guards
        // every region it names: it runs once, straight, rather than as a loop around a copy of
        // the contraction. The region a run's steady laps leave, or more regions in flight, may
        // make it more.
        let run = walk.run();
        if comptime!(run.is_none() && ring.in_flight == 2) {
            HeldWalker::last_lap::<Lhs, Rhs>(
                stages,
                &walk,
                total,
                &mut buffers,
                steady,
                &mut compute,
                boundary,
            );
        } else {
            run_laps(steady, lap_count(total, lap), walk.unroll(), |lap_index| {
                HeldWalker::last_lap::<Lhs, Rhs>(
                    stages,
                    &walk,
                    total,
                    &mut buffers,
                    lap_index,
                    &mut compute,
                    boundary,
                )
            });
        }
    }

    /// Fill and publish the first region before any contraction, where the walk holds one.
    fn prime(stages: &mut Stages<OperandPair>, walk: &Walk, total: usize) {
        if 0 < total {
            HeldWalker::fill_first(stages, walk);
        }
    }

    /// Fill and publish the walk's first region.
    fn fill_first(stages: &mut Stages<OperandPair>, walk: &Walk) {
        let first = walk.region(FIRST_SLOT);
        stages.fill_streamed(FIRST_SLOT, &first);
        stages.publish_slot(FIRST_SLOT);
    }

    /// Fetch the regions past the first that wait in registers before the first contraction:
    /// each region `r` of `1..in_flight - 1` into buffer `r`, where the walk holds it.
    fn fetch_ahead<Lhs: Numeric, Rhs: Numeric>(
        stages: &mut Stages<OperandPair>,
        walk: &Walk,
        total: usize,
        buffers: &mut Sequence<FetchBuffers<Lhs, Rhs>>,
    ) {
        let ring = stages.ring();
        // Buffer `r` waits for region `r`: the walk's first fetch, of region `in_flight - 1`,
        // takes buffer 0.
        #[unroll]
        for region in 1..comptime!(ring.register_buffer_count()) {
            if region < total {
                HeldWalker::fetch_region::<Lhs, Rhs>(stages, walk, buffers, region);
            }
        }
    }

    /// Fetch region `region` into buffer `region`, for its slot.
    fn fetch_region<Lhs: Numeric, Rhs: Numeric>(
        stages: &mut Stages<OperandPair>,
        walk: &Walk,
        buffers: &mut Sequence<FetchBuffers<Lhs, Rhs>>,
        #[comptime] region: usize,
    ) {
        let ring = stages.ring();
        let upcoming = walk.region(region);
        let sources = stages.sources().clone();
        HeldWalker::fetch_into::<Lhs, Rhs>(
            stages,
            buffers,
            comptime!(region % ring.slot_count),
            region,
            &sources,
            &upcoming,
        );
    }

    /// Fetch `sources` at `region` for slot `slot` into buffer `buffer`.
    fn fetch_into<Lhs: Numeric, Rhs: Numeric>(
        stages: &mut Stages<OperandPair>,
        buffers: &mut Sequence<FetchBuffers<Lhs, Rhs>>,
        #[comptime] slot: usize,
        #[comptime] buffer: usize,
        sources: &OperandPair,
        region: &Region,
    ) {
        let fetched = buffers.index_mut(buffer);
        stages.fetch::<Lhs, Rhs>(
            slot,
            sources,
            region,
            &mut fetched.0,
            &mut fetched.1,
            &mut fetched.2,
            &mut fetched.3,
        );
    }

    /// Store what buffer `buffer` holds of `sources` at `region` into slot `slot`.
    fn store_from<Lhs: Numeric, Rhs: Numeric>(
        stages: &mut Stages<OperandPair>,
        buffers: &mut Sequence<FetchBuffers<Lhs, Rhs>>,
        #[comptime] slot: usize,
        #[comptime] buffer: usize,
        sources: &OperandPair,
        region: &Region,
    ) {
        let held = buffers.index(buffer);
        stages.store::<Lhs, Rhs>(slot, sources, region, &held.0, &held.1, &held.2, &held.3);
    }

    /// The laps whose every region has the one `in_flight - 1` ahead to fetch, run with no
    /// branch around the fetch, so what it computes that no lap changes (each unit's place in the
    /// stage) leaves the loop. How many ran.
    fn steady_laps<Lhs: Numeric, Rhs: Numeric>(
        stages: &mut Stages<OperandPair>,
        walk: &Walk,
        total: usize,
        buffers: &mut Sequence<FetchBuffers<Lhs, Rhs>>,
        mut compute: impl FnMut(&mut Slot<OperandPair>, &Region),
        boundary: PipelineBoundary,
    ) -> usize {
        let ring = stages.ring();
        let lap = comptime!(HeldStep::lap(ring));
        // Over a run ([`Walk::run`]) the steady laps leave its last region to the last laps and
        // fetch unchecked.
        let run = walk.run();
        let held_back = comptime!(run.map_or(0usize, |_| 1usize));
        let sources = if comptime!(run.is_none()) {
            stages.sources().clone()
        } else {
            stages.sources().inside_runs()
        };
        let steady = steady_laps(total, comptime!(ring.in_flight - 1 + held_back), lap);
        run_laps(0usize, steady, walk.unroll(), |lap_index| {
            HeldWalker::steady_lap::<Lhs, Rhs>(
                stages,
                walk,
                &sources,
                buffers,
                lap_index,
                &mut compute,
                boundary,
            )
        });
        steady
    }

    /// Steady lap `lap_index`: each region fetches the one `in_flight - 1` ahead, contracts,
    /// then stores the next one into its slot, all unchecked.
    fn steady_lap<Lhs: Numeric, Rhs: Numeric>(
        stages: &mut Stages<OperandPair>,
        walk: &Walk,
        sources: &OperandPair,
        buffers: &mut Sequence<FetchBuffers<Lhs, Rhs>>,
        lap_index: usize,
        mut compute: impl FnMut(&mut Slot<OperandPair>, &Region),
        boundary: PipelineBoundary,
    ) {
        let ring = stages.ring();
        let lap = comptime!(HeldStep::lap(ring));
        #[unroll]
        for j in 0..lap {
            let step = comptime!(HeldStep::of(j, ring));
            let region_idx = lap_index.times(lap).plus(j);
            let upcoming = walk.region(region_idx.plus(step.ahead));
            HeldWalker::fetch_into::<Lhs, Rhs>(
                stages,
                buffers,
                step.fetched_slot,
                step.fetched,
                sources,
                &upcoming,
            );
            // The fetch, the boundary, the contraction it hides behind, the boundary, then the
            // store that decodes what the fetch read.
            boundary.mark();
            let region = walk.region(region_idx);
            compute(stages.placed_slot(step.read_slot, &region), &region);
            boundary.mark();
            // One slot: every unit has read it before any overwrites it.
            HeldWalker::publish_lone_slot(stages);
            let stored = HeldWalker::region_stored(walk, region_idx, upcoming, step.ahead);
            HeldWalker::store_from::<Lhs, Rhs>(
                stages,
                buffers,
                step.stored_slot,
                step.stored,
                sources,
                &stored,
            );
            stages.publish_slot(step.stored_slot);
        }
    }

    /// Publish the ring's slot where it has one alone: every unit has read it before any
    /// overwrites it.
    fn publish_lone_slot(stages: &mut Stages<OperandPair>) {
        let ring = stages.ring();
        if comptime!(ring.slot_count == 1) {
            stages.publish_slot(FIRST_SLOT);
        }
    }

    /// The region a steady region `region_idx` stores: two in flight (`ahead` one) store the
    /// region they fetched, `upcoming`; more store the next one, fetched earlier.
    fn region_stored(
        walk: &Walk,
        region_idx: usize,
        upcoming: Region,
        #[comptime] ahead: usize,
    ) -> Region {
        if ahead == 1 {
            upcoming
        } else {
            walk.region(region_idx.plus(1usize))
        }
    }

    /// Last lap `lap_index`, where the walk runs out under it: each region the walk holds
    /// fetches, contracts and stores where the walk holds what it names.
    #[allow(clippy::too_many_arguments)]
    fn last_lap<Lhs: Numeric, Rhs: Numeric>(
        stages: &mut Stages<OperandPair>,
        walk: &Walk,
        total: usize,
        buffers: &mut Sequence<FetchBuffers<Lhs, Rhs>>,
        lap_index: usize,
        mut compute: impl FnMut(&mut Slot<OperandPair>, &Region),
        boundary: PipelineBoundary,
    ) {
        let ring = stages.ring();
        let lap = comptime!(HeldStep::lap(ring));
        #[unroll]
        for j in 0..lap {
            let step = comptime!(HeldStep::of(j, ring));
            let region_idx = lap_index.times(lap).plus(j);
            let next = region_idx.plus(step.ahead);
            if region_idx < total {
                HeldWalker::last_region::<Lhs, Rhs>(
                    stages,
                    walk,
                    total,
                    buffers,
                    region_idx,
                    next,
                    step,
                    &mut compute,
                    boundary,
                );
            }
        }
    }

    /// Region `region_idx` of a last lap, the walk holding it: fetch the one `in_flight - 1`
    /// ahead, `next`, into registers where the walk holds it, contract, then store the next one
    /// into its slot where the walk holds it.
    #[allow(clippy::too_many_arguments)]
    fn last_region<Lhs: Numeric, Rhs: Numeric>(
        stages: &mut Stages<OperandPair>,
        walk: &Walk,
        total: usize,
        buffers: &mut Sequence<FetchBuffers<Lhs, Rhs>>,
        region_idx: usize,
        next: usize,
        #[comptime] step: HeldStep,
        mut compute: impl FnMut(&mut Slot<OperandPair>, &Region),
        boundary: PipelineBoundary,
    ) {
        let fetching = next < total;
        let storing = HeldWalker::stores(region_idx, total, fetching, step.ahead);
        HeldWalker::fetch_where::<Lhs, Rhs>(fetching, stages, walk, buffers, next, step);
        boundary.mark();
        let region = walk.region(region_idx);
        compute(stages.placed_slot(step.read_slot, &region), &region);
        boundary.mark();
        HeldWalker::store_where::<Lhs, Rhs>(storing, stages, walk, buffers, region_idx, next, step);
    }

    /// Whether a last region `region_idx` stores: two in flight (`ahead` one) store the region
    /// they fetched, under the same guard, `fetching`; more store the next one where the walk of
    /// `total` holds it.
    fn stores(region_idx: usize, total: usize, fetching: bool, #[comptime] ahead: usize) -> bool {
        if ahead == 1 {
            fetching
        } else {
            region_idx.plus(1usize) < total
        }
    }

    /// Fetch region `next` into its buffer where `fetching`.
    fn fetch_where<Lhs: Numeric, Rhs: Numeric>(
        fetching: bool,
        stages: &mut Stages<OperandPair>,
        walk: &Walk,
        buffers: &mut Sequence<FetchBuffers<Lhs, Rhs>>,
        next: usize,
        #[comptime] step: HeldStep,
    ) {
        if fetching {
            HeldWalker::fetch_next::<Lhs, Rhs>(stages, walk, buffers, next, step);
        }
    }

    /// Fetch region `next` into buffer `step.fetched`, for slot `step.fetched_slot`.
    fn fetch_next<Lhs: Numeric, Rhs: Numeric>(
        stages: &mut Stages<OperandPair>,
        walk: &Walk,
        buffers: &mut Sequence<FetchBuffers<Lhs, Rhs>>,
        next: usize,
        #[comptime] step: HeldStep,
    ) {
        let upcoming = walk.region(next);
        let sources = stages.sources().clone();
        HeldWalker::fetch_into::<Lhs, Rhs>(
            stages,
            buffers,
            step.fetched_slot,
            step.fetched,
            &sources,
            &upcoming,
        );
    }

    /// Store the region a last region stores where `storing`.
    #[allow(clippy::too_many_arguments)]
    fn store_where<Lhs: Numeric, Rhs: Numeric>(
        storing: bool,
        stages: &mut Stages<OperandPair>,
        walk: &Walk,
        buffers: &mut Sequence<FetchBuffers<Lhs, Rhs>>,
        region_idx: usize,
        next: usize,
        #[comptime] step: HeldStep,
    ) {
        if storing {
            HeldWalker::store_next::<Lhs, Rhs>(stages, walk, buffers, region_idx, next, step);
        }
    }

    /// Store the region a last region stores out of buffer `step.stored` into slot
    /// `step.stored_slot`, then publish it.
    fn store_next<Lhs: Numeric, Rhs: Numeric>(
        stages: &mut Stages<OperandPair>,
        walk: &Walk,
        buffers: &mut Sequence<FetchBuffers<Lhs, Rhs>>,
        region_idx: usize,
        next: usize,
        #[comptime] step: HeldStep,
    ) {
        // One slot: every unit must finish reading before any overwrites it.
        HeldWalker::publish_lone_slot(stages);
        // The region stored, named again: the decode of a decoded source reads its table and
        // places its lines off it.
        let stored = HeldWalker::index_stored(region_idx, next, step.ahead);
        let upcoming = walk.region(stored);
        let sources = stages.sources().clone();
        HeldWalker::store_from::<Lhs, Rhs>(
            stages,
            buffers,
            step.stored_slot,
            step.stored,
            &sources,
            &upcoming,
        );
        stages.publish_slot(step.stored_slot);
    }

    /// The index of the region a last region `region_idx` stores: two in flight (`ahead` one)
    /// store the one they fetched, `next`; more the next one.
    fn index_stored(region_idx: usize, next: usize, #[comptime] ahead: usize) -> usize {
        if ahead == 1 {
            next
        } else {
            region_idx.plus(1usize)
        }
    }
}

/// Where a held ring's region `i`, the `j`th of its lap, takes its loads from and stores into:
/// the region `ahead` past `i` fetched into buffer `fetched` for slot `fetched_slot`, region
/// `i + 1` stored out of buffer `stored` into slot `stored_slot`, region `i` read from slot
/// `read_slot`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct HeldStep {
    pub ahead: usize,
    pub fetched: usize,
    pub fetched_slot: usize,
    pub stored: usize,
    pub stored_slot: usize,
    pub read_slot: usize,
}

impl HeldStep {
    /// The `j`th region of a lap over `ring`.
    fn of(j: usize, ring: RingShape) -> Self {
        let (buffers, slots) = (ring.register_buffer_count(), ring.slot_count);
        let ahead = ring.in_flight - 1;
        HeldStep {
            ahead,
            fetched: (j + ahead) % buffers,
            fetched_slot: (j + ahead) % slots,
            stored: (j + 1) % buffers,
            stored_slot: (j + 1) % slots,
            read_slot: j % slots,
        }
    }

    /// Regions a lap over `ring` runs: every buffer and slot comes round whole in it.
    fn lap(ring: RingShape) -> usize {
        let (buffers, slots) = (ring.register_buffer_count(), ring.slot_count);
        buffers * slots / gcd(buffers, slots)
    }
}

/// The greatest common divisor of `a` and `b`.
fn gcd(a: usize, b: usize) -> usize {
    match b {
        0 => a,
        _ => gcd(b, a % b),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ring(in_flight: usize, slot_count: usize) -> RingShape {
        RingShape {
            in_flight,
            slot_count,
            held: true,
        }
    }

    /// Two in flight over two slots: the region fetched is the one stored, into the slot the
    /// lap does not read.
    #[test]
    fn two_in_flight_store_what_they_fetch_into_the_other_slot() {
        let ring = ring(2, 2);
        assert_eq!(HeldStep::lap(ring), 2);
        for j in 0..2 {
            let step = HeldStep::of(j, ring);
            assert_eq!((step.fetched, step.stored), (0, 0));
            assert_eq!(step.fetched_slot, step.stored_slot);
            assert_ne!(step.stored_slot, step.read_slot);
        }
    }

    /// Three in flight over two slots hold two buffers: each region stores the buffer the region
    /// before it fetched into, never the one it fetches into.
    #[test]
    fn three_in_flight_store_the_buffer_fetched_a_region_earlier() {
        let ring = ring(3, 2);
        let lap = HeldStep::lap(ring);
        assert_eq!(lap, 2);
        for j in 0..lap {
            let step = HeldStep::of(j, ring);
            assert_ne!(step.fetched, step.stored);
            let before = HeldStep::of((j + lap - 1) % lap, ring);
            assert_eq!(before.fetched, step.stored);
        }
    }

    /// A lap brings every buffer and slot round whole: four in flight over two slots run six
    /// regions a lap.
    #[test]
    fn a_lap_brings_every_buffer_and_slot_round() {
        assert_eq!(HeldStep::lap(ring(4, 2)), 6);
        assert_eq!(HeldStep::lap(ring(4, 1)), 3);
        assert_eq!(HeldStep::lap(ring(2, 1)), 1);
    }

    /// A stage is stored into the slot it was fetched for, `in_flight - 2` regions later.
    #[test]
    fn a_stage_lands_in_the_slot_it_was_fetched_for() {
        for (in_flight, slots) in [(2, 1), (2, 2), (3, 1), (3, 2), (4, 2)] {
            let ring = ring(in_flight, slots);
            let lap = HeldStep::lap(ring);
            for j in 0..lap {
                let fetch = HeldStep::of(j, ring);
                let store = HeldStep::of((j + in_flight - 2) % lap, ring);
                assert_eq!(fetch.fetched_slot, store.stored_slot, "{ring:?} {j}");
                assert_eq!(fetch.fetched, store.stored, "{ring:?} {j}");
            }
        }
    }
}
