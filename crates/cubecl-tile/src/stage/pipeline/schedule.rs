//! The schedules that drive a walk over [`Stages`]: fill each slot ahead of the region that
//! reads it.

use cubecl::prelude::*;

use super::base::{FetchBuffers, RingShape};
use super::payload::base::{Payload, PayloadExpand};
use crate::*;

/// Which sources a schedule's fill reads: the stages' own, or the ones a walk proves its region
/// inside the runs of ([`Stages::fill_inside_run`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Reach {
    Walked,
    InsideRuns,
}

/// How a schedule fills one slot of a ring for a region.
#[cube]
pub(crate) trait SlotFiller<P: Payload<P> + Clone + CubeType<ExpandType: Clone>> {
    /// Fill slot `slot` for `region` from the sources `reach` names.
    fn fill(
        stages: &mut Stages<P>,
        #[comptime] slot: usize,
        region: &Region,
        #[comptime] reach: Reach,
    );
}

/// Fills a slot through its own refill, each unit's loads and stores interleaved.
pub(crate) struct StreamedSlotFiller;

#[cube]
impl<P: Payload<P> + Clone + CubeType<ExpandType: Clone>> SlotFiller<P> for StreamedSlotFiller {
    fn fill(
        stages: &mut Stages<P>,
        #[comptime] slot: usize,
        region: &Region,
        #[comptime] reach: Reach,
    ) {
        match reach {
            Reach::Walked => stages.fill_streamed(slot, region),
            Reach::InsideRuns => stages.fill_inside_run(slot, region),
        }
    }
}

/// Fills a slot through registers: all of a unit's loads of the slot issue before its first
/// store ([`Stages::fill_through_registers`]).
pub(crate) struct RegisterSlotFiller;

#[cube]
impl SlotFiller<OperandPair> for RegisterSlotFiller {
    fn fill(
        stages: &mut Stages<OperandPair>,
        #[comptime] slot: usize,
        region: &Region,
        #[comptime] reach: Reach,
    ) {
        let (lhs_element, rhs_element) = stages.fetched_elements();
        let define!(Lhs) = lhs_element;
        let define!(Rhs) = rhs_element;
        let sources = match reach {
            Reach::Walked => stages.sources().clone(),
            Reach::InsideRuns => stages.sources().inside_runs(),
        };
        stages.fill_through_registers::<Lhs, Rhs>(slot, &sources, region);
    }
}

/// The walk of stages of one operand: every waiting stage in a slot of its own.
#[cube]
pub(crate) fn walk_one(
    stages: &mut Stages<Tile>,
    walk: Walk,
    compute: impl FnMut(&mut Slot<Tile>, &Region),
) {
    in_slots::<Tile, StreamedSlotFiller>(stages, walk, compute);
}

/// The walk of stages of two operands, in the schedule their ring takes: the waiting stages held
/// in registers; one slot whose every fill passes through registers, where every unit can hold
/// its share of both operands' fill ([`Stages::fills_through_registers`]); else every waiting
/// stage in a slot of its own.
#[cube]
pub(crate) fn walk_pair(
    stages: &mut Stages<OperandPair>,
    walk: Walk,
    compute: impl FnMut(&mut Slot<OperandPair>, &Region),
) {
    let ring = stages.ring();
    if comptime!(ring.held) {
        held_in_registers(stages, walk, compute);
    } else {
        in_ring_slots(stages, walk, compute);
    }
}

/// [`walk_pair`] where every waiting stage waits in a slot: one slot filled through registers
/// where its fill fits them, else each stage in a slot of its own. Asks whether a fill fits the
/// registers only of one slot, the asking emitting the fill's shape.
#[cube]
fn in_ring_slots(
    stages: &mut Stages<OperandPair>,
    walk: Walk,
    compute: impl FnMut(&mut Slot<OperandPair>, &Region),
) {
    let ring = stages.ring();
    let through_registers = if comptime!(ring.in_flight == 1) {
        stages.fills_through_registers()
    } else {
        comptime!(false)
    };
    if comptime!(through_registers) {
        in_slots::<OperandPair, RegisterSlotFiller>(stages, walk, compute);
    } else {
        in_slots::<OperandPair, StreamedSlotFiller>(stages, walk, compute);
    }
}

/// [`walk_pair`], `contractor` contracting each stage: step by step, the operand read where it
/// lies loaded a step ahead, where more than one stage is in flight and the stages hold one
/// operand alone; whole otherwise.
#[cube]
pub(crate) fn walk_pair_steps<C: StepContractor>(
    stages: &mut Stages<OperandPair>,
    walk: Walk,
    contractor: &C,
) {
    let ring = stages.ring();
    let loads_ahead = stages.reads_one_where_it_lies();
    let boundary = comptime!(ring.boundary());
    if comptime!(ring.in_flight > 1 && loads_ahead) {
        walk_pair(stages, walk, |slot, region| {
            contract_steps_ahead::<C>(contractor, slot, region, boundary)
        });
    } else {
        walk_pair(stages, walk, |slot, region| {
            slot.consume(|lhs, rhs| contractor.contract_stage(region, lhs, rhs))
        });
    }
}

/// Contract the stage `slot` holds for `region` step by step, pipelined through registers: each
/// step's operand read where it lies is loaded while the step before it is contracted, the next
/// step's loads, the ring's [`boundary`](RingShape::boundary), the current step's contraction, the
/// boundary.
#[cube]
fn contract_steps_ahead<C: StepContractor>(
    contractor: &C,
    slot: &mut Slot<OperandPair>,
    region: &Region,
    boundary: PipelineBoundary,
) {
    let steps = contractor.steps(region);
    let placed = slot.data().clone();
    // What each step's load read, by step.
    let mut loaded = Sequence::<Tile>::new();
    loaded.push(contractor.load(region, &placed.lhs, &placed.rhs, 0usize));
    slot.consume(|lhs, rhs| {
        #[unroll]
        for step in 0..steps {
            if comptime!(step + 1 < steps) {
                loaded.push(contractor.load(region, lhs, rhs, step + 1));
            }
            boundary.mark();
            contractor.contract(region, lhs, rhs, step, loaded.index(step));
            boundary.mark();
        }
    });
}

/// Every waiting stage in a slot of its own, each filled by `F` `in_flight - 1` regions ahead of
/// the region that reads it: a prologue, laps prefetching one region ahead, and the last laps
/// draining, publishing.
#[cube]
fn in_slots<P: Payload<P> + Clone + CubeType<ExpandType: Clone>, F: SlotFiller<P>>(
    stages: &mut Stages<P>,
    walk: Walk,
    mut compute: impl FnMut(&mut Slot<P>, &Region),
) {
    let depth = stages.depth();
    let total = walk.total();

    fill_fixed_operands(&walk, stages);

    #[unroll]
    for slot in 0..comptime!(depth - 1) {
        if slot < total {
            let region = walk.region(slot);
            F::fill(stages, slot, &region, Reach::Walked);
        }
    }

    let laps = lap_count(total, depth);
    // Over a run ([`Walk::run`]) the steady laps leave its last region to the last laps and fill
    // unchecked.
    let run = walk.run();
    let held_back = comptime!(run.map_or(0usize, |_| 1usize));
    let reach = comptime!(run.map_or(Reach::Walked, |_| Reach::InsideRuns));
    let steady = steady_ahead_laps::<P, F>(&walk, stages, total, held_back, reach, &mut compute);
    run_laps(steady, laps, walk.unroll(), |lap| {
        #[unroll]
        for j in 0..depth {
            let region_idx = lap.times(depth).plus(j);
            if comptime!(depth == 1) {
                one_slot_step::<P, F>(&walk, stages, region_idx, &mut compute);
            } else {
                ring_step::<P, F>(&walk, stages, j, region_idx, total, &mut compute);
            }
        }
    });
}

/// Fill every slot's fixed operands from the walk's first region, where any has one.
#[cube]
fn fill_fixed_operands<P: Payload<P> + Clone + CubeType<ExpandType: Clone>>(
    walk: &Walk,
    stages: &mut Stages<P>,
) {
    let fixed = stages.has_fixed();
    if comptime!(fixed) {
        let first = walk.region(FIRST_SLOT);
        #[unroll]
        for slot in 0..stages.depth() {
            stages.fill_fixed(slot, &first);
        }
    }
}

/// One region of a last lap over one slot: fill it, publish it, then contract it.
#[cube]
fn one_slot_step<P: Payload<P> + Clone + CubeType<ExpandType: Clone>, F: SlotFiller<P>>(
    walk: &Walk,
    stages: &mut Stages<P>,
    region_idx: usize,
    mut compute: impl FnMut(&mut Slot<P>, &Region),
) {
    let region = walk.region(region_idx);
    F::fill(stages, FIRST_SLOT, &region, Reach::Walked);
    stages.publish(FIRST_SLOT);
    compute(stages.placed_slot(FIRST_SLOT, &region), &region);
}

/// Region `region_idx`, read from slot `j`, of a last lap over a ring of slots: fill the region
/// `depth - 1` ahead where the walk holds it, else publish slot `j`, then contract the region
/// where the walk of `total` holds it.
#[cube]
fn ring_step<P: Payload<P> + Clone + CubeType<ExpandType: Clone>, F: SlotFiller<P>>(
    walk: &Walk,
    stages: &mut Stages<P>,
    #[comptime] j: usize,
    region_idx: usize,
    total: usize,
    mut compute: impl FnMut(&mut Slot<P>, &Region),
) {
    let depth = stages.depth();
    let ahead = region_idx.plus(comptime!(depth - 1));
    let prefetching = ahead < total;
    let in_walk = region_idx < total;
    // Compute is emitted once, after the fill branch, keeping its accumulator live.
    if prefetching {
        let prefetch = walk.region(ahead);
        F::fill(
            stages,
            comptime!(slot_before(j, depth)),
            &prefetch,
            Reach::Walked,
        );
    } else {
        // Draining: no fill follows, so this consume publishes.
        if in_walk {
            stages.publish(j);
        }
    }
    if in_walk {
        let region = walk.region(region_idx);
        compute(stages.placed_slot(j, &region), &region);
    }
}

/// The laps whose every region has the one `depth - 1` ahead to fill, `held_back` regions short
/// of the walk's end, run with no branch around the fill, so what it computes that no lap changes
/// (each unit's place in the stage) leaves the loop; the last laps keep the branches and the
/// regions held back. One slot fills the region it contracts, so it has steady laps only where a
/// region is held back. How many ran.
#[cube]
fn steady_ahead_laps<P: Payload<P> + Clone + CubeType<ExpandType: Clone>, F: SlotFiller<P>>(
    walk: &Walk,
    stages: &mut Stages<P>,
    total: usize,
    #[comptime] held_back: usize,
    #[comptime] reach: Reach,
    mut compute: impl FnMut(&mut Slot<P>, &Region),
) -> usize {
    let depth = stages.depth();
    let ahead = comptime!(depth - 1 + held_back);
    if ahead == 0 {
        0usize.runtime()
    } else {
        let steady = steady_laps(total, ahead, depth);
        run_laps(0, steady, walk.unroll(), |lap| {
            #[unroll]
            for j in 0..depth {
                let region_idx = lap.times(depth).plus(j);
                let prefetch = walk.region(region_idx.plus(comptime!(depth - 1)));
                F::fill(stages, comptime!(slot_before(j, depth)), &prefetch, reach);
                // One slot: the fill is the region contracted next, published before it is read.
                if comptime!(depth == 1) {
                    stages.publish(FIRST_SLOT);
                }
                let region = walk.region(region_idx);
                compute(stages.placed_slot(j, &region), &region);
            }
        });
        steady
    }
}

/// The waiting stages held in registers: region `i`'s contraction issued once region
/// `i + in_flight - 1`'s loads are, into register buffer `(i + in_flight - 1) mod B` of `B`
/// buffers, then region `i + 1` stored out of buffer `(i + 1) mod B` into its slot,
/// `(i + 1) mod S` of the `S` slots, once the contraction is done. A lap runs `lcm(S, B)` regions,
/// so every buffer and slot is known as it expands.
#[cube]
fn held_in_registers(
    stages: &mut Stages<OperandPair>,
    walk: Walk,
    mut compute: impl FnMut(&mut Slot<OperandPair>, &Region),
) {
    let total = walk.total();
    prime(stages, &walk, total);

    let ring = stages.ring();
    let boundary = comptime!(ring.boundary());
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
    fetch_ahead::<Lhs, Rhs>(stages, &walk, total, &mut buffers);
    let steady =
        steady_held_laps::<Lhs, Rhs>(stages, &walk, total, &mut buffers, &mut compute, boundary);
    // With two in flight and no run, one lap is left whenever the walk holds a region
    // (`ceil(t / l) - floor((t - 1) / l)`), none when it holds nothing, and the lap guards every
    // region it names: it runs once, straight, rather than as a loop around a copy of the
    // contraction. The region a run's steady laps leave, or more regions in flight, may make it
    // more.
    if comptime!(walk.run().is_none() && ring.in_flight == 2) {
        last_held_lap::<Lhs, Rhs>(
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
            last_held_lap::<Lhs, Rhs>(
                stages,
                &walk,
                total,
                &mut buffers,
                lap_index,
                &mut compute,
                boundary,
            );
        });
    }
}

/// Fill and publish the first region before any contraction.
#[cube]
fn prime(stages: &mut Stages<OperandPair>, walk: &Walk, total: usize) {
    if 0 < total {
        let first = walk.region(FIRST_SLOT);
        stages.fill_streamed(FIRST_SLOT, &first);
        stages.publish(FIRST_SLOT);
    }
}

/// Fetch the regions past the first that wait in registers before the first contraction: each
/// region `r` of `1..in_flight - 1` into buffer `r`, where the walk holds it.
#[cube]
fn fetch_ahead<Lhs: Numeric, Rhs: Numeric>(
    stages: &mut Stages<OperandPair>,
    walk: &Walk,
    total: usize,
    buffers: &mut Sequence<FetchBuffers<Lhs, Rhs>>,
) {
    let ring = stages.ring();
    // Buffer `r` waits for region `r`: the walk's first fetch, of region `in_flight - 1`, takes
    // buffer 0.
    #[unroll]
    for region in 1..comptime!(ring.register_buffer_count()) {
        if region < total {
            let upcoming = walk.region(region);
            let sources = stages.sources().clone();
            let buffer = buffers.index_mut(region);
            stages.fetch::<Lhs, Rhs>(
                comptime!(region % ring.slot_count),
                &sources,
                &upcoming,
                &mut buffer.0,
                &mut buffer.1,
                &mut buffer.2,
                &mut buffer.3,
            );
        }
    }
}

/// The laps whose every region has the one `in_flight - 1` ahead to fetch, run with no branch
/// around the fetch, so what it computes that no lap changes (each unit's place in the stage)
/// leaves the loop. How many ran.
#[cube]
fn steady_held_laps<Lhs: Numeric, Rhs: Numeric>(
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
    run_laps(0, steady, walk.unroll(), |lap_index| {
        #[unroll]
        for j in 0..lap {
            let step = comptime!(HeldStep::of(j, ring));
            let region_idx = lap_index.times(lap).plus(j);
            let upcoming = walk.region(region_idx.plus(step.ahead));
            let fetched = buffers.index_mut(step.fetched);
            stages.fetch::<Lhs, Rhs>(
                step.fetched_slot,
                &sources,
                &upcoming,
                &mut fetched.0,
                &mut fetched.1,
                &mut fetched.2,
                &mut fetched.3,
            );
            // The fetch, the boundary, the contraction it hides behind, the boundary, then the
            // store that decodes what the fetch read.
            boundary.mark();
            let region = walk.region(region_idx);
            compute(stages.placed_slot(step.read_slot, &region), &region);
            boundary.mark();
            // One slot: every unit has read it before any overwrites it.
            if comptime!(ring.slot_count == 1) {
                stages.publish(FIRST_SLOT);
            }
            // Two in flight store the region they fetched; more store one fetched earlier.
            let stored = if step.ahead == 1 {
                upcoming
            } else {
                walk.region(region_idx.plus(1))
            };
            let held = buffers.index(step.stored);
            stages.store::<Lhs, Rhs>(
                step.stored_slot,
                &sources,
                &stored,
                &held.0,
                &held.1,
                &held.2,
                &held.3,
            );
            stages.publish(step.stored_slot);
        }
    });
    steady
}

/// Lap `lap_index` of a register-held ring where the walk runs out under it: each region the walk
/// holds fetches the one `in_flight - 1` ahead into registers where the walk holds that one,
/// contracts, then stores the next one into its slot where the walk holds it.
#[cube]
fn last_held_lap<Lhs: Numeric, Rhs: Numeric>(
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
            let fetching = next < total;
            // Two in flight store the region they fetched, under the same guard.
            let storing = if step.ahead == 1 {
                fetching
            } else {
                region_idx.plus(1) < total
            };
            if fetching {
                let upcoming = walk.region(next);
                let sources = stages.sources().clone();
                let fetched = buffers.index_mut(step.fetched);
                stages.fetch::<Lhs, Rhs>(
                    step.fetched_slot,
                    &sources,
                    &upcoming,
                    &mut fetched.0,
                    &mut fetched.1,
                    &mut fetched.2,
                    &mut fetched.3,
                );
            }
            boundary.mark();
            let region = walk.region(region_idx);
            compute(stages.placed_slot(step.read_slot, &region), &region);
            boundary.mark();
            if storing {
                // One slot: every unit must finish reading before any overwrites it.
                if comptime!(ring.slot_count == 1) {
                    stages.publish(FIRST_SLOT);
                }
                // The region stored, named again: the decode of a decoded source reads its
                // table and places its lines off it. Two in flight store the one fetched.
                let stored = if step.ahead == 1 {
                    next
                } else {
                    region_idx.plus(1)
                };
                let upcoming = walk.region(stored);
                let sources = stages.sources().clone();
                let held = buffers.index(step.stored);
                stages.store::<Lhs, Rhs>(
                    step.stored_slot,
                    &sources,
                    &upcoming,
                    &held.0,
                    &held.1,
                    &held.2,
                    &held.3,
                );
                stages.publish(step.stored_slot);
            }
        }
    }
}

/// Laps of `depth` regions each that cover a walk of `total`: `ceil(total / depth)`.
#[cube]
fn lap_count(total: usize, #[comptime] depth: usize) -> usize {
    total.plus(depth - 1).divided_by(depth)
}

/// Laps of `depth` regions each, out of a walk of `total`, in which every region has the one
/// `ahead` of it to fill: `(total - ahead) / depth`, none where the walk is shorter than `ahead`.
/// What a schedule runs with no branch around its fills before the laps where the walk runs out.
#[cube]
fn steady_laps(total: usize, #[comptime] ahead: usize, #[comptime] depth: usize) -> usize {
    total.max_with(ahead).minus(ahead).divided_by(depth)
}

/// `body` on every lap in `from..to`, unrolled where `unroll` says: a loop even where the range
/// is known to hold one lap, which a `for` would expand straight.
#[cube]
#[allow(unused_mut)] // `body` is borrowed mutably inside the intrinsic.
fn run_laps(from: usize, to: usize, #[comptime] unroll: bool, mut body: impl FnMut(usize)) {
    intrinsic!(|scope| {
        let range = RangeExpand::new(from, to);
        if unroll {
            range.expand_unroll(scope, &mut body);
        } else {
            range.expand(scope, &mut body);
        }
    })
}

/// Where a held ring's region `i`, the `j`th of its lap, takes its loads from and stores into:
/// the region `ahead` past `i` fetched into buffer `fetched` for slot `fetched_slot`, region
/// `i + 1` stored out of buffer `stored` into slot `stored_slot`, region `i` read from slot
/// `read_slot`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct HeldStep {
    ahead: usize,
    fetched: usize,
    fetched_slot: usize,
    stored: usize,
    stored_slot: usize,
    read_slot: usize,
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
