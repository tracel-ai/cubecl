//! The schedules that drive a walk over [`Stages`]: fill each slot ahead of the region that
//! reads it.

use cubecl::frontend::branch::{if_else_expand, if_expand};
use cubecl::ir::Scope;
use cubecl::prelude::*;

use super::base::{FetchBuffers, RingShape};
use super::payload::base::{Payload, PayloadExpand};
use crate::*;

/// How stages fill their slots from their own sources, at expand level.
pub trait StagesFill {
    /// Whether any operand's window is fixed across the walk.
    fn has_fixed(&self, scope: &Scope) -> bool;
    /// Fill slot `slot`'s fixed operands from `region`'s window.
    fn fill_fixed(&mut self, scope: &Scope, slot: usize, region: &RegionExpand);
    /// Fill slot `slot`'s streamed operands from `region`'s window.
    fn fill_streamed(&mut self, scope: &Scope, slot: usize, region: &RegionExpand);
    /// [`fill_streamed`](StagesFill::fill_streamed) for a region the walk proves inside the runs
    /// its operands hold ([`Payload::inside_runs`]).
    fn fill_inside_run(&mut self, scope: &Scope, slot: usize, region: &RegionExpand);
    /// Publish slot `slot`'s last fill where no later fill will (see [`Slot::publish`]).
    fn publish(&mut self, scope: &Scope, slot: usize);
    /// Place what slot `slot` reads where it lies at `region`, which it is about to be read for.
    fn place(&mut self, scope: &Scope, slot: usize, region: &RegionExpand);
}

/// How stages walk their regions, at expand level: the schedule their ring takes
/// ([`Stages::walk`]).
pub trait StagesWalk<T: CubeType> {
    /// Walk `walk`'s regions, `compute` consuming each from its slot.
    fn walk<F>(&mut self, scope: &Scope, walk: WalkExpand, compute: F)
    where
        F: FnMut(&Scope, &mut SlotExpand<T>, &RegionExpand);
}

impl StagesWalk<Tile> for StagesExpand<Tile> {
    fn walk<F>(&mut self, scope: &Scope, walk: WalkExpand, compute: F)
    where
        F: FnMut(&Scope, &mut SlotExpand<Tile>, &RegionExpand),
    {
        in_slots(self, scope, walk, compute)
    }
}

impl StagesWalk<OperandPair> for StagesExpand<OperandPair> {
    fn walk<F>(&mut self, scope: &Scope, walk: WalkExpand, compute: F)
    where
        F: FnMut(&Scope, &mut SlotExpand<OperandPair>, &RegionExpand),
    {
        let ring = self.__expand_ring_method(scope);
        match (ring.held, ring.in_flight) {
            (true, _) => held_in_registers(self, scope, walk, compute),
            (false, 1) if self.__expand_fills_through_registers_method(scope) => {
                filled_through_registers(self, scope, walk, compute)
            }
            (false, _) => in_slots(self, scope, walk, compute),
        }
    }
}

/// Every waiting stage in a slot of its own: each filled `in_flight - 1` regions ahead of the
/// region that reads it.
fn in_slots<T: CubeType, F>(this: &mut StagesExpand<T>, scope: &Scope, walk: WalkExpand, compute: F)
where
    StagesExpand<T>: StagesFill,
    F: FnMut(&Scope, &mut SlotExpand<T>, &RegionExpand),
{
    shared::run(
        scope,
        walk,
        this,
        |scope, stages, slot, region, reach| match reach {
            Reach::Walked => stages.fill_streamed(scope, slot, region),
            Reach::InsideRuns => stages.fill_inside_run(scope, slot, region),
        },
        compute,
    )
}

/// Which sources a schedule's fill reads: the stages' own, or the ones a walk proves its region
/// inside the runs of ([`StagesFill::fill_inside_run`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reach {
    Walked,
    InsideRuns,
}

pub fn expand_walk_steps(
    this: &mut StagesExpand<OperandPair>,
    scope: &Scope,
    walk: WalkExpand,
    mut contractor: BoxedStepContractor<'_>,
) {
    let in_flight = this.__expand_ring_method(scope).in_flight;
    let loads_ahead = this.__expand_reads_one_where_it_lies_method(scope);
    let boundary = this.__expand_ring_method(scope).boundary();
    match in_flight > 1 && loads_ahead {
        true => StagesWalk::walk(this, scope, walk, move |scope, slot, region| {
            contract_steps_ahead(scope, &mut contractor, slot, region, boundary)
        }),
        false => StagesWalk::walk(this, scope, walk, move |scope, slot, region| {
            contractor.contract_stage(scope, slot, region)
        }),
    }
}

/// Contract the stage `slot` holds for `region` step by step, pipelined through registers: each
/// step's operand read where it lies is loaded while the step before it is contracted, the next
/// step's loads, the ring's [`boundary`](RingShape::boundary), the current step's contraction, the
/// boundary.
fn contract_steps_ahead(
    scope: &Scope,
    contractor: &mut BoxedStepContractor<'_>,
    slot: &mut SlotExpand<OperandPair>,
    region: &RegionExpand,
    boundary: PipelineBoundary,
) {
    let steps = contractor.steps(scope, region);
    let placed = slot.data().clone();
    let mut held = Some(contractor.load(scope, &placed.lhs, &placed.rhs, region, 0));
    slot.__expand_consume_method(scope, |scope, lhs, rhs| {
        for step in 0..steps {
            let current = held
                .take()
                .expect("contract_steps_ahead: each step should hold what its load read");
            held = (step + 1 < steps).then(|| contractor.load(scope, lhs, rhs, region, step + 1));
            boundary.__expand_mark_method(scope);
            contractor.contract(scope, lhs, rhs, region, step, current);
            boundary.__expand_mark_method(scope);
        }
    });
}

/// [`in_slots`] of one slot whose every fill passes through registers, where every unit can
/// hold its share of both operands' fill ([`Stages::fills_through_registers`]): all of a unit's
/// loads of a slot issue before its first store.
fn filled_through_registers<F>(
    this: &mut StagesExpand<OperandPair>,
    scope: &Scope,
    walk: WalkExpand,
    compute: F,
) where
    F: FnMut(&Scope, &mut SlotExpand<OperandPair>, &RegionExpand),
{
    define_scalar!(Lhs);
    define_scalar!(Rhs);
    let (lhs_element, rhs_element) = this.__expand_fetched_elements_method(scope);
    let _lhs = scope.define_type::<Lhs>(lhs_element);
    let _rhs = scope.define_type::<Rhs>(rhs_element);
    shared::run(
        scope,
        walk,
        this,
        |scope, stages, slot, region, reach| {
            let sources = match reach {
                Reach::Walked => stages.sources().clone(),
                Reach::InsideRuns => stages.sources().__expand_inside_runs_method(scope),
            };
            stages
                .__expand_fill_through_registers_method::<Lhs, Rhs>(scope, slot, &sources, region);
        },
        compute,
    )
}

/// One unit's register buffers of a register-held ring, one set per waiting stage.
type HeldBuffers<Lhs, Rhs> = Vec<<FetchBuffers<Lhs, Rhs> as CubeType>::ExpandType>;

/// The waiting stages held in registers: region `i`'s contraction issued once region
/// `i + in_flight - 1`'s loads are, into register buffer `(i + in_flight - 1) mod B` of `B`
/// buffers, then region `i + 1` stored out of buffer `(i + 1) mod B` into its slot,
/// `(i + 1) mod S` of the `S` slots, once the contraction is done. A lap runs `lcm(S, B)` regions,
/// so every buffer and slot is known as it expands.
fn held_in_registers<F>(
    this: &mut StagesExpand<OperandPair>,
    scope: &Scope,
    walk: WalkExpand,
    compute: F,
) where
    F: FnMut(&Scope, &mut SlotExpand<OperandPair>, &RegionExpand),
{
    let total = walk.__expand_total_method(scope);
    prime(this, scope, &walk, &total);
    held_laps(this, scope, walk, total, compute);
}

/// Fill and publish the first region before any contraction.
fn prime(
    this: &mut StagesExpand<OperandPair>,
    scope: &Scope,
    walk: &WalkExpand,
    total: &NativeExpand<usize>,
) {
    let any = 0usize.into_expand(scope).__expand_lt_method(scope, total);
    if_expand(scope, any, |scope| {
        let first = walk.__expand_region_method(scope, FIRST_SLOT.into_expand(scope));
        this.fill_streamed(scope, FIRST_SLOT, &first);
        this.publish(scope, FIRST_SLOT);
    });
}

/// Where a held ring's region `i`, the `j`th of its lap, takes its loads from and stores into:
/// the region `ahead` past `i` fetched into buffer `fetched` for slot `fetched_slot`, region
/// `i + 1` stored out of buffer `stored` into slot `stored_slot`, region `i` read from slot
/// `read_slot`.
#[derive(Clone, Copy, Debug)]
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

/// The region `ahead` past `index`.
fn region_ahead(scope: &Scope, index: &NativeExpand<usize>, ahead: usize) -> NativeExpand<usize> {
    index.__expand_plus_method(scope, ahead.into_expand(scope))
}

/// The laps whose every region has the one `in_flight - 1` ahead to fetch, run with no branch
/// around the fetch, so what it computes that no lap changes (each unit's place in the stage)
/// leaves the loop. How many ran.
#[allow(clippy::too_many_arguments)]
fn steady_held_laps<Lhs: Numeric, Rhs: Numeric, F>(
    this: &mut StagesExpand<OperandPair>,
    scope: &Scope,
    walk: &WalkExpand,
    total: NativeExpand<usize>,
    buffers: &mut HeldBuffers<Lhs, Rhs>,
    compute: &mut F,
) -> NativeExpand<usize>
where
    F: FnMut(&Scope, &mut SlotExpand<OperandPair>, &RegionExpand),
{
    // Over a run ([`Walk::run`]) the steady laps leave its last region to the last laps and
    // fetch unchecked.
    let ring = this.__expand_ring_method(scope);
    let boundary = ring.boundary();
    let lap = HeldStep::lap(ring);
    let (held_back, sources) = match walk.run() {
        None => (0, this.sources().clone()),
        Some(_) => (1, this.sources().__expand_inside_runs_method(scope)),
    };
    let steady = steady_laps(scope, total, ring.in_flight - 1 + held_back, lap);
    let mut steady_body = |scope: &Scope, lap_index: NativeExpand<usize>| {
        for j in 0..lap {
            let step = HeldStep::of(j, ring);
            let region_idx = lap_index
                .__expand_times_method(scope, lap.into_expand(scope))
                .__expand_plus_method(scope, j.into_expand(scope));
            let next = region_ahead(scope, &region_idx, step.ahead);
            let upcoming = walk.__expand_region_method(scope, next);
            let (lhs, rhs, lhs_scales, rhs_scales) = &mut buffers[step.fetched];
            this.__expand_fetch_method(
                scope,
                step.fetched_slot,
                &sources,
                &upcoming,
                lhs,
                rhs,
                lhs_scales,
                rhs_scales,
            );
            // The fetch, the boundary, the contraction it hides behind, the boundary, then the
            // store that decodes what the fetch read.
            boundary.__expand_mark_method(scope);
            let region = walk.__expand_region_method(scope, region_idx);
            let slot = this.placed_slot(scope, step.read_slot, &region);
            compute(scope, slot, &region);
            boundary.__expand_mark_method(scope);
            // One slot: every unit has read it before any overwrites it.
            if ring.slot_count == 1 {
                this.publish(scope, FIRST_SLOT);
            }
            // Two in flight store the region they fetched; more store one fetched earlier.
            let stored = match step.ahead {
                1 => upcoming,
                _ => walk.__expand_region_method(scope, region_ahead(scope, &region_idx, 1)),
            };
            let (lhs, rhs, lhs_scales, rhs_scales) = &buffers[step.stored];
            this.__expand_store_method(
                scope,
                step.stored_slot,
                &sources,
                &stored,
                lhs,
                rhs,
                lhs_scales,
                rhs_scales,
            );
            this.publish(scope, step.stored_slot);
        }
    };
    run_laps(
        scope,
        0usize.into_expand(scope),
        steady,
        walk.unroll(),
        &mut steady_body,
    );
    steady
}

/// Fetch the regions past the first that wait in registers before the first contraction: each
/// region `r` of `1..in_flight - 1` into buffer `r`, where the walk holds it.
fn fetch_ahead<Lhs: Numeric, Rhs: Numeric>(
    this: &mut StagesExpand<OperandPair>,
    scope: &Scope,
    walk: &WalkExpand,
    total: &NativeExpand<usize>,
    buffers: &mut HeldBuffers<Lhs, Rhs>,
) {
    let ring = this.__expand_ring_method(scope);
    // Buffer `r` waits for region `r`: the walk's first fetch, of region `in_flight - 1`, takes
    // buffer 0.
    for (region, (lhs, rhs, lhs_scales, rhs_scales)) in buffers.iter_mut().enumerate().skip(1) {
        let in_walk = region.into_expand(scope).__expand_lt_method(scope, total);
        if_expand(scope, in_walk, |scope| {
            let upcoming = walk.__expand_region_method(scope, region.into_expand(scope));
            let sources = this.sources().clone();
            this.__expand_fetch_method(
                scope,
                region % ring.slot_count,
                &sources,
                &upcoming,
                lhs,
                rhs,
                lhs_scales,
                rhs_scales,
            );
        });
    }
}

/// Each region fetches the one `in_flight - 1` ahead into registers, contracts, then stores the
/// next one into its slot.
fn held_laps<F>(
    this: &mut StagesExpand<OperandPair>,
    scope: &Scope,
    walk: WalkExpand,
    total: NativeExpand<usize>,
    mut compute: F,
) where
    F: FnMut(&Scope, &mut SlotExpand<OperandPair>, &RegionExpand),
{
    let ring = this.__expand_ring_method(scope);
    assert!(
        ring.held,
        "Stages: a register-held walk on stages that wait in their slots"
    );
    let boundary = ring.boundary();
    let lap = HeldStep::lap(ring);
    // The registers a fetch holds a region in are at the elements the sources hold, or the
    // words a decoded source is stored in.
    define_scalar!(Lhs);
    define_scalar!(Rhs);
    let (lhs_element, rhs_element) = this.__expand_fetched_elements_method(scope);
    let _lhs = scope.define_type::<Lhs>(lhs_element);
    let _rhs = scope.define_type::<Rhs>(rhs_element);
    let mut buffers: HeldBuffers<Lhs, Rhs> = (0..ring.register_buffer_count())
        .map(|_| this.__expand_fetch_buffers_method::<Lhs, Rhs>(scope))
        .collect();
    fetch_ahead(this, scope, &walk, &total, &mut buffers);
    let steady = steady_held_laps(this, scope, &walk, total, &mut buffers, &mut compute);
    // The last laps, where the walk runs out under them.
    let mut body = |scope: &Scope, lap_index: NativeExpand<usize>| {
        for j in 0..lap {
            let step = HeldStep::of(j, ring);
            let region_idx = lap_index
                .__expand_times_method(scope, lap.into_expand(scope))
                .__expand_plus_method(scope, j.into_expand(scope));
            let next = region_ahead(scope, &region_idx, step.ahead);
            let in_walk = region_idx.__expand_lt_method(scope, &total);
            if_expand(scope, in_walk, |scope| {
                let fetching = next.__expand_lt_method(scope, &total);
                // Two in flight store the region they fetched, under the same guard.
                let storing = match step.ahead {
                    1 => fetching,
                    _ => region_ahead(scope, &region_idx, 1).__expand_lt_method(scope, &total),
                };
                let (lhs, rhs, lhs_scales, rhs_scales) = &mut buffers[step.fetched];
                if_expand(scope, fetching, |scope| {
                    let upcoming = walk.__expand_region_method(scope, next);
                    let sources = this.sources().clone();
                    this.__expand_fetch_method(
                        scope,
                        step.fetched_slot,
                        &sources,
                        &upcoming,
                        lhs,
                        rhs,
                        lhs_scales,
                        rhs_scales,
                    );
                });
                boundary.__expand_mark_method(scope);
                let region = walk.__expand_region_method(scope, region_idx);
                let slot = this.placed_slot(scope, step.read_slot, &region);
                compute(scope, slot, &region);
                boundary.__expand_mark_method(scope);
                let (lhs, rhs, lhs_scales, rhs_scales) = &buffers[step.stored];
                if_expand(scope, storing, |scope| {
                    // One slot: every unit must finish reading before any overwrites it.
                    if ring.slot_count == 1 {
                        this.publish(scope, FIRST_SLOT);
                    }
                    // The region stored, named again: the decode of a decoded source reads its
                    // table and places its lines off it. Two in flight store the one fetched.
                    let stored = match step.ahead {
                        1 => next,
                        _ => region_ahead(scope, &region_idx, 1),
                    };
                    let upcoming = walk.__expand_region_method(scope, stored);
                    let sources = this.sources().clone();
                    this.__expand_store_method(
                        scope,
                        step.stored_slot,
                        &sources,
                        &upcoming,
                        lhs,
                        rhs,
                        lhs_scales,
                        rhs_scales,
                    );
                    this.publish(scope, step.stored_slot);
                });
            });
        }
    };
    // With two in flight and no run, one lap is left whenever the walk holds a region
    // (`ceil(t / l) - floor((t - 1) / l)`), none when it holds nothing, and the body guards every
    // region it names: it runs once, straight, rather than as a loop around a copy of the
    // contraction. The region a run's steady laps leave, or more regions in flight, may make it
    // more.
    match (walk.run(), ring.in_flight) {
        (None, 2) => body(scope, steady),
        _ => run_laps(
            scope,
            steady,
            lap_count(scope, &total, lap),
            walk.unroll(),
            &mut body,
        ),
    }
}

/// Laps of `depth` regions each that cover a walk of `total`: `ceil(total / depth)`.
fn lap_count(scope: &Scope, total: &NativeExpand<usize>, depth: usize) -> NativeExpand<usize> {
    total
        .__expand_plus_method(scope, (depth - 1).into_expand(scope))
        .__expand_divided_by_method(scope, depth.into_expand(scope))
}

/// Laps of `depth` regions each, out of a walk of `total`, in which every region has the one
/// `ahead` of it to fill: `(total - ahead) / depth`, none where the walk is shorter than `ahead`.
/// What a schedule runs with no branch around its fills before the laps where the walk runs out.
fn steady_laps(
    scope: &Scope,
    total: NativeExpand<usize>,
    ahead: usize,
    depth: usize,
) -> NativeExpand<usize> {
    total
        .__expand_max_with_method(scope, ahead.into_expand(scope))
        .__expand_minus_method(scope, ahead.into_expand(scope))
        .__expand_divided_by_method(scope, depth.into_expand(scope))
}

/// `body` on every lap in `from..to`, unrolled where the walk says.
fn run_laps(
    scope: &Scope,
    from: NativeExpand<usize>,
    to: NativeExpand<usize>,
    unroll: bool,
    body: &mut dyn FnMut(&Scope, NativeExpand<usize>),
) {
    let range = RangeExpand::new(from, to);
    if unroll {
        range.expand_unroll(scope, body);
    } else {
        range.expand(scope, body);
    }
}

impl<P: Payload<P> + CubeType<ExpandType: Clone>> StagesFill for StagesExpand<P> {
    fn has_fixed(&self, scope: &Scope) -> bool {
        self.slots()
            .__expand_index_method(scope, FIRST_SLOT.into_expand(scope))
            .__expand_has_fixed_method(scope)
    }

    fn fill_fixed(&mut self, scope: &Scope, slot: usize, region: &RegionExpand) {
        let sources = self.sources().clone();
        self.__expand_slot_mut_method(scope, slot)
            .__expand_refill_method(scope, &sources, region, Refill::Once);
    }

    fn fill_streamed(&mut self, scope: &Scope, slot: usize, region: &RegionExpand) {
        let sources = self.sources().clone();
        self.__expand_slot_mut_method(scope, slot)
            .__expand_refill_method(scope, &sources, region, Refill::EveryRegion);
    }

    fn fill_inside_run(&mut self, scope: &Scope, slot: usize, region: &RegionExpand) {
        let sources = self.sources().__expand_inside_runs_method(scope);
        self.__expand_slot_mut_method(scope, slot)
            .__expand_refill_method(scope, &sources, region, Refill::EveryRegion);
    }

    fn publish(&mut self, scope: &Scope, slot: usize) {
        self.__expand_slot_mut_method(scope, slot)
            .__expand_publish_method(scope);
    }

    fn place(&mut self, scope: &Scope, slot: usize, region: &RegionExpand) {
        let sources = self.sources().clone();
        let slot = self.__expand_slot_mut_method(scope, slot);
        let refills = slot.refills().clone();
        *slot.data_mut() = slot
            .data()
            .__expand_placed_at_method(scope, &sources, region, refills);
    }
}

pub fn placed_slot<'a, T: CubeType>(
    this: &'a mut StagesExpand<T>,
    scope: &Scope,
    slot: usize,
    region: &RegionExpand,
) -> &'a mut SlotExpand<T>
where
    StagesExpand<T>: StagesFill,
{
    this.place(scope, slot, region);
    this.__expand_slot_mut_method(scope, slot)
}

/// The shared schedule: prologue, laps prefetching one region ahead, drain publishing.
mod shared {
    use super::*;

    pub fn run<T: CubeType, Fill, F>(
        scope: &Scope,
        walk: WalkExpand,
        stages: &mut StagesExpand<T>,
        mut fill: Fill,
        mut compute: F,
    ) where
        StagesExpand<T>: StagesFill,
        Fill: FnMut(&Scope, &mut StagesExpand<T>, usize, &RegionExpand, Reach),
        F: FnMut(&Scope, &mut SlotExpand<T>, &RegionExpand),
    {
        let depth = stages.depth();
        let unroll = walk.unroll();
        let total = walk.__expand_total_method(scope);

        fill_fixed_operands(scope, &walk, stages);

        for slot in 0..depth - 1 {
            let index = slot.into_expand(scope);
            let cond = index.__expand_lt_method(scope, &total);
            if_expand(scope, cond, |scope| {
                let region = walk.__expand_region_method(scope, slot.into_expand(scope));
                fill(scope, stages, slot, &region, Reach::Walked);
            });
        }

        let laps = lap_count(scope, &total, depth);
        // Over a run ([`Walk::run`]) the steady laps leave its last region to the last laps and fill
        // unchecked.
        let (held_back, reach) = match walk.run() {
            None => (0, Reach::Walked),
            Some(_) => (1, Reach::InsideRuns),
        };
        let steady = steady_ahead_laps(
            scope,
            &walk,
            stages,
            total,
            held_back,
            &mut |scope, stages: &mut StagesExpand<T>, slot, region: &RegionExpand| {
                fill(scope, stages, slot, region, reach)
            },
            &mut compute,
        );
        let mut body = |scope: &Scope, lap: NativeExpand<usize>| {
            for j in 0..depth {
                let region_idx = lap
                    .__expand_times_method(scope, depth.into_expand(scope))
                    .__expand_plus_method(scope, j.into_expand(scope));
                if depth == 1 {
                    one_slot_step(scope, &walk, stages, region_idx, &mut fill, &mut compute);
                } else {
                    ring_step(
                        scope,
                        &walk,
                        stages,
                        j,
                        region_idx,
                        &total,
                        &mut fill,
                        &mut compute,
                    );
                }
            }
        };
        run_laps(scope, steady, laps, unroll, &mut body);
    }

    /// Fill every slot's fixed operands from the walk's first region, where any has one.
    fn fill_fixed_operands<T: CubeType>(
        scope: &Scope,
        walk: &WalkExpand,
        stages: &mut StagesExpand<T>,
    ) where
        StagesExpand<T>: StagesFill,
    {
        if stages.has_fixed(scope) {
            fill_fixed_from_first_region(scope, walk, stages);
        }
    }

    /// [`fill_fixed_operands`] once a slot has fixed operands.
    fn fill_fixed_from_first_region<T: CubeType>(
        scope: &Scope,
        walk: &WalkExpand,
        stages: &mut StagesExpand<T>,
    ) where
        StagesExpand<T>: StagesFill,
    {
        let first = walk.__expand_region_method(scope, FIRST_SLOT.into_expand(scope));
        for slot in 0..stages.depth() {
            stages.fill_fixed(scope, slot, &first);
        }
    }

    /// One region of a last lap over one slot: fill it, publish it, then contract it.
    fn one_slot_step<T: CubeType, Fill, F>(
        scope: &Scope,
        walk: &WalkExpand,
        stages: &mut StagesExpand<T>,
        region_idx: NativeExpand<usize>,
        fill: &mut Fill,
        compute: &mut F,
    ) where
        StagesExpand<T>: StagesFill,
        Fill: FnMut(&Scope, &mut StagesExpand<T>, usize, &RegionExpand, Reach),
        F: FnMut(&Scope, &mut SlotExpand<T>, &RegionExpand),
    {
        let region = walk.__expand_region_method(scope, region_idx);
        fill(scope, stages, FIRST_SLOT, &region, Reach::Walked);
        stages.publish(scope, FIRST_SLOT);
        let slot = stages.placed_slot(scope, FIRST_SLOT, &region);
        compute(scope, slot, &region);
    }

    /// Region `region_idx`, read from slot `j`, of a last lap over a ring of slots: fill the
    /// region `depth - 1` ahead where the walk holds it, else publish slot `j`, then contract the
    /// region where the walk of `total` holds it.
    #[allow(clippy::too_many_arguments)]
    fn ring_step<T: CubeType, Fill, F>(
        scope: &Scope,
        walk: &WalkExpand,
        stages: &mut StagesExpand<T>,
        j: usize,
        region_idx: NativeExpand<usize>,
        total: &NativeExpand<usize>,
        fill: &mut Fill,
        compute: &mut F,
    ) where
        StagesExpand<T>: StagesFill,
        Fill: FnMut(&Scope, &mut StagesExpand<T>, usize, &RegionExpand, Reach),
        F: FnMut(&Scope, &mut SlotExpand<T>, &RegionExpand),
    {
        let depth = stages.depth();
        let ahead = region_idx.__expand_plus_method(scope, (depth - 1).into_expand(scope));
        let prefetching = ahead.__expand_lt_method(scope, total);
        let in_walk = region_idx.__expand_lt_method(scope, total);
        // Compute is emitted once, after the fill branch, keeping its accumulator live.
        if_else_expand(scope, prefetching, |scope| {
            let prefetch = walk.__expand_region_method(scope, ahead);
            fill(
                scope,
                stages,
                slot_before(j, depth),
                &prefetch,
                Reach::Walked,
            );
        })
        .or_else(scope, |scope| {
            // Draining: no fill follows, so this consume publishes.
            if_expand(scope, in_walk, |scope| {
                stages.publish(scope, j);
            });
        });
        if_expand(scope, in_walk, |scope| {
            let region = walk.__expand_region_method(scope, region_idx);
            let slot = stages.placed_slot(scope, j, &region);
            compute(scope, slot, &region);
        });
    }

    /// The laps whose every region has the one `depth - 1` ahead to fill, `held_back` regions
    /// short of the walk's end, run with no branch around the fill, so what it computes that no
    /// lap changes (each unit's place in the stage) leaves the loop; the last laps keep the
    /// branches and the regions held back. One slot fills the region it contracts, so it has
    /// steady laps only where a region is held back. How many ran.
    fn steady_ahead_laps<T: CubeType, Fill, F>(
        scope: &Scope,
        walk: &WalkExpand,
        stages: &mut StagesExpand<T>,
        total: NativeExpand<usize>,
        held_back: usize,
        fill: &mut Fill,
        compute: &mut F,
    ) -> NativeExpand<usize>
    where
        StagesExpand<T>: StagesFill,
        Fill: FnMut(&Scope, &mut StagesExpand<T>, usize, &RegionExpand),
        F: FnMut(&Scope, &mut SlotExpand<T>, &RegionExpand),
    {
        let depth = stages.depth();
        let ahead = depth - 1 + held_back;
        if ahead == 0 {
            return 0usize.into_expand(scope);
        }
        let steady = steady_laps(scope, total, ahead, depth);
        let mut steady_body = |scope: &Scope, lap: NativeExpand<usize>| {
            for j in 0..depth {
                let region_idx = lap
                    .__expand_times_method(scope, depth.into_expand(scope))
                    .__expand_plus_method(scope, j.into_expand(scope));
                let ahead = region_idx.__expand_plus_method(scope, (depth - 1).into_expand(scope));
                let prefetch = walk.__expand_region_method(scope, ahead);
                fill(scope, stages, slot_before(j, depth), &prefetch);
                publish_lone_slot(scope, stages, depth);
                let region = walk.__expand_region_method(scope, region_idx);
                let slot = stages.placed_slot(scope, j, &region);
                compute(scope, slot, &region);
            }
        };
        run_laps(
            scope,
            0usize.into_expand(scope),
            steady,
            walk.unroll(),
            &mut steady_body,
        );
        steady
    }

    /// Publish the fill of a ring of `depth` slots where it is one slot: the fill is then the
    /// region contracted next, published before it is read.
    fn publish_lone_slot<T: CubeType>(scope: &Scope, stages: &mut StagesExpand<T>, depth: usize)
    where
        StagesExpand<T>: StagesFill,
    {
        if depth == 1 {
            stages.publish(scope, FIRST_SLOT);
        }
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
