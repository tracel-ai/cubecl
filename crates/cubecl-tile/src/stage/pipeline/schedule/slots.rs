//! [`SlotWalker`]: every waiting stage in a slot of its own.

use crate::algebra::constant::{Integer, IntegerExpand};
use crate::stage::pipeline::slot::slot_before;
use cubecl::prelude::*;

use super::laps::{lap_count, run_laps, steady_laps};
use super::slot_filler::{Reach, SlotFiller, SlotFillerExpand};
use crate::space::region::Region;
use crate::space::walk::base::Walk;
use crate::stage::pipeline::base::Stages;
use crate::stage::pipeline::payload::base::Payload;
use crate::stage::pipeline::slot::{FIRST_SLOT, Slot};

/// Walks stages whose every waiting stage sits in a slot of its own, each filled `in_flight - 1`
/// regions ahead of the region that reads it: a prologue, laps prefetching one region ahead, and
/// the last laps draining, publishing.
pub struct SlotWalker;

#[cube]
impl SlotWalker {
    /// Walk `walk`'s regions over `stages`, each slot filled by `filler`, `compute` consuming
    /// each region from its slot.
    pub fn walk<P: Payload<P> + Clone + CubeType<ExpandType: Clone>, F: SlotFiller<P>>(
        stages: &mut Stages<P>,
        filler: F,
        walk: Walk,
        mut compute: impl FnMut(&mut Slot<P>, &Region),
    ) {
        let depth = stages.depth();
        let total = walk.total();

        SlotWalker::fill_fixed_operands::<P>(&walk, stages);

        #[unroll]
        for slot in 0..comptime!(depth - 1) {
            if slot < total {
                SlotWalker::fill_ahead::<P, F>(stages, filler, &walk, slot);
            }
        }

        let laps = lap_count(total, depth);
        // Over a run ([`Walk::run`]) the steady laps leave its last region to the last laps and
        // fill unchecked.
        let run = walk.run();
        let held_back = comptime!(run.map_or(0usize, |_| 1usize));
        let reach = comptime!(run.map_or(Reach::Walked, |_| Reach::InsideRuns));
        let steady = SlotWalker::steady_ahead_laps::<P, F>(
            stages,
            filler,
            &walk,
            total,
            held_back,
            reach,
            &mut compute,
        );
        run_laps(steady, laps, walk.unroll(), |lap| {
            SlotWalker::last_lap::<P, F>(stages, filler, &walk, total, lap, &mut compute)
        });
    }

    /// Fill every slot's fixed operands from the walk's first region, where any has one.
    fn fill_fixed_operands<P: Payload<P> + Clone + CubeType<ExpandType: Clone>>(
        walk: &Walk,
        stages: &mut Stages<P>,
    ) {
        let fixed = stages.has_fixed();
        if comptime!(fixed) {
            SlotWalker::fill_fixed_from_first::<P>(walk, stages);
        }
    }

    /// Fill every slot's fixed operands from the walk's first region.
    fn fill_fixed_from_first<P: Payload<P> + Clone + CubeType<ExpandType: Clone>>(
        walk: &Walk,
        stages: &mut Stages<P>,
    ) {
        let first = walk.region(FIRST_SLOT);
        #[unroll]
        for slot in 0..stages.depth() {
            stages.fill_fixed(slot, &first);
        }
    }

    /// Fill slot `slot` with the walk's region `slot`, before the first lap.
    fn fill_ahead<P: Payload<P> + Clone + CubeType<ExpandType: Clone>, F: SlotFiller<P>>(
        stages: &mut Stages<P>,
        filler: F,
        walk: &Walk,
        #[comptime] slot: usize,
    ) {
        let region = walk.region(slot);
        filler.fill(stages, slot, &region, Reach::Walked);
    }

    /// The laps whose every region has the one `depth - 1` ahead to fill, `held_back` regions
    /// short of the walk's end, run with no branch around the fill, so what it computes that no
    /// lap changes (each unit's place in the stage) leaves the loop; the last laps keep the
    /// branches and the regions held back. One slot fills the region it contracts, so it has
    /// steady laps only where a region is held back. How many ran.
    fn steady_ahead_laps<P: Payload<P> + Clone + CubeType<ExpandType: Clone>, F: SlotFiller<P>>(
        stages: &mut Stages<P>,
        filler: F,
        walk: &Walk,
        total: usize,
        #[comptime] held_back: usize,
        #[comptime] reach: Reach,
        compute: impl FnMut(&mut Slot<P>, &Region),
    ) -> usize {
        let depth = stages.depth();
        let ahead = comptime!(depth - 1 + held_back);
        if ahead == 0 {
            0usize.runtime()
        } else {
            SlotWalker::steady_ahead::<P, F>(stages, filler, walk, total, ahead, reach, compute)
        }
    }

    /// [`steady_ahead_laps`](SlotWalker::steady_ahead_laps) where a region is `ahead` of the one
    /// contracted.
    fn steady_ahead<P: Payload<P> + Clone + CubeType<ExpandType: Clone>, F: SlotFiller<P>>(
        stages: &mut Stages<P>,
        filler: F,
        walk: &Walk,
        total: usize,
        #[comptime] ahead: usize,
        #[comptime] reach: Reach,
        mut compute: impl FnMut(&mut Slot<P>, &Region),
    ) -> usize {
        let depth = stages.depth();
        let steady = steady_laps(total, ahead, depth);
        run_laps(0usize, steady, walk.unroll(), |lap| {
            SlotWalker::steady_lap::<P, F>(stages, filler, walk, lap, reach, &mut compute)
        });
        steady
    }

    /// Steady lap `lap`: each region fills the one `depth - 1` ahead, unchecked, then contracts.
    fn steady_lap<P: Payload<P> + Clone + CubeType<ExpandType: Clone>, F: SlotFiller<P>>(
        stages: &mut Stages<P>,
        filler: F,
        walk: &Walk,
        lap: usize,
        #[comptime] reach: Reach,
        mut compute: impl FnMut(&mut Slot<P>, &Region),
    ) {
        let depth = stages.depth();
        #[unroll]
        for j in 0..depth {
            let region_idx = lap.times(depth).plus(j);
            let prefetch = walk.region(region_idx.plus(comptime!(depth - 1)));
            filler.fill(stages, comptime!(slot_before(j, depth)), &prefetch, reach);
            // One slot: the fill is the region contracted next, published before it is read.
            if comptime!(depth == 1) {
                stages.publish_slot(FIRST_SLOT);
            }
            let region = walk.region(region_idx);
            compute(stages.placed_slot(j, &region), &region);
        }
    }

    /// Last lap `lap`, where the walk runs out under it: each region of one slot filled where it
    /// is contracted, of a ring filled `depth - 1` ahead where the walk holds that one.
    fn last_lap<P: Payload<P> + Clone + CubeType<ExpandType: Clone>, F: SlotFiller<P>>(
        stages: &mut Stages<P>,
        filler: F,
        walk: &Walk,
        total: usize,
        lap: usize,
        mut compute: impl FnMut(&mut Slot<P>, &Region),
    ) {
        let depth = stages.depth();
        #[unroll]
        for j in 0..depth {
            let region_idx = lap.times(depth).plus(j);
            if comptime!(depth == 1) {
                SlotWalker::one_slot_step::<P, F>(stages, filler, walk, region_idx, &mut compute);
            } else {
                SlotWalker::ring_step::<P, F>(
                    stages,
                    filler,
                    walk,
                    j,
                    region_idx,
                    total,
                    &mut compute,
                );
            }
        }
    }

    /// One region of a last lap over one slot: fill it, publish it, then contract it.
    fn one_slot_step<P: Payload<P> + Clone + CubeType<ExpandType: Clone>, F: SlotFiller<P>>(
        stages: &mut Stages<P>,
        filler: F,
        walk: &Walk,
        region_idx: usize,
        mut compute: impl FnMut(&mut Slot<P>, &Region),
    ) {
        let region = walk.region(region_idx);
        filler.fill(stages, FIRST_SLOT, &region, Reach::Walked);
        stages.publish_slot(FIRST_SLOT);
        compute(stages.placed_slot(FIRST_SLOT, &region), &region);
    }

    /// Region `region_idx`, read from slot `j`, of a last lap over a ring of slots: fill the
    /// region `depth - 1` ahead where the walk holds it, else publish slot `j`, then contract the
    /// region where the walk of `total` holds it.
    fn ring_step<P: Payload<P> + Clone + CubeType<ExpandType: Clone>, F: SlotFiller<P>>(
        stages: &mut Stages<P>,
        filler: F,
        walk: &Walk,
        #[comptime] j: usize,
        region_idx: usize,
        total: usize,
        mut compute: impl FnMut(&mut Slot<P>, &Region),
    ) {
        let depth = stages.depth();
        let ahead = region_idx.plus(comptime!(depth - 1));
        let prefetching = ahead < total;
        let in_walk = region_idx < total;
        SlotWalker::prefetch_or_publish::<P, F>(
            stages,
            filler,
            walk,
            j,
            ahead,
            prefetching,
            in_walk,
        );
        // Compute is emitted once, after the fill branch, keeping its accumulator live.
        if in_walk {
            SlotWalker::contract_region::<P>(stages, walk, j, region_idx, &mut compute);
        }
    }

    /// Fill region `ahead` into the slot before `j` where `prefetching`; else, draining, no fill
    /// follows, so publish slot `j` where the walk holds its region.
    #[allow(clippy::too_many_arguments)]
    fn prefetch_or_publish<
        P: Payload<P> + Clone + CubeType<ExpandType: Clone>,
        F: SlotFiller<P>,
    >(
        stages: &mut Stages<P>,
        filler: F,
        walk: &Walk,
        #[comptime] j: usize,
        ahead: usize,
        prefetching: bool,
        in_walk: bool,
    ) {
        if prefetching {
            SlotWalker::prefetch::<P, F>(stages, filler, walk, j, ahead);
        } else {
            SlotWalker::publish_in_walk::<P>(stages, j, in_walk);
        }
    }

    /// Fill region `ahead` into the slot before `j`.
    fn prefetch<P: Payload<P> + Clone + CubeType<ExpandType: Clone>, F: SlotFiller<P>>(
        stages: &mut Stages<P>,
        filler: F,
        walk: &Walk,
        #[comptime] j: usize,
        ahead: usize,
    ) {
        let depth = stages.depth();
        let prefetch = walk.region(ahead);
        filler.fill(
            stages,
            comptime!(slot_before(j, depth)),
            &prefetch,
            Reach::Walked,
        );
    }

    /// Publish slot `j` where `in_walk`.
    fn publish_in_walk<P: Payload<P> + Clone + CubeType<ExpandType: Clone>>(
        stages: &mut Stages<P>,
        #[comptime] j: usize,
        in_walk: bool,
    ) {
        if in_walk {
            stages.publish_slot(j);
        }
    }

    /// Contract region `region_idx` out of slot `j`.
    fn contract_region<P: Payload<P> + Clone + CubeType<ExpandType: Clone>>(
        stages: &mut Stages<P>,
        walk: &Walk,
        #[comptime] j: usize,
        region_idx: usize,
        mut compute: impl FnMut(&mut Slot<P>, &Region),
    ) {
        let region = walk.region(region_idx);
        compute(stages.placed_slot(j, &region), &region);
    }
}
