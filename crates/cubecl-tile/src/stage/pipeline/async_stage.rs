//! A compute plane's walk over stages whose reads outlast the consume that issues them
//! ([`Stages::consume_async`]), a plane group MMA's.

use crate::stage::pipeline::slot::slot_before;
use cubecl::prelude::*;

use super::payload::pair::OperandPair;
use crate::operand::copy_engine::CopyEngine;
use crate::space::region::Region;
use crate::space::walk::base::Walk;
use crate::stage::pipeline::base::Stages;
use crate::stage::pipeline::payload::pair::StagedOperands;
use crate::stage::pipeline::slot::Slot;
use crate::tile::base::Tile;

/// What a compute plane does with each stage of a walk whose reads run on after it returns: it
/// issues them, and hands back their completion, which frees the stage once it resolves.
#[cube]
pub trait AsyncStage: CubeType {
    /// Issue the reads of the stage `lhs` and `rhs` hold for `region`, and return their
    /// completion.
    fn issue(&self, region: &Region, lhs: &Tile, rhs: &Tile) -> Pending<()>;

    /// A completion of the same work with nothing in flight, which is done at once: what a slot
    /// holds before the walk first reads it.
    fn done(&self) -> Pending<()>;
}

#[cube]
pub fn consume_async<S: AsyncStage>(this: &mut Stages<OperandPair>, walk: &Walk, stage: &S) {
    let lhs = this.sources().lhs.delivery();
    let rhs = this.sources().rhs.delivery();
    let staged = comptime!(this.sources().staged);
    comptime!(assert!(
        staged == StagedOperands::Both,
        "Stages::consume_async: a plane group MMA reads both operands out of their stages, and \
         these stage {staged:?}"
    ));
    comptime!(assert!(
        this.fillers() > 0 && lhs == CopyEngine::Tma && rhs == CopyEngine::Tma,
        "Stages::consume_async: reads that outlast their consume see a stage only the TMA \
         engine filled, beside planes of their own that wait for its release; these stages \
         are filled by {} plane(s) of their own, their sources delivered {lhs:?} and {rhs:?}",
        this.fillers()
    ));
    let depth = comptime!(this.depth());
    let total = walk.total();
    let laps = (total + (depth - 1)) / comptime!(depth);
    // Each slot's last issued reads. A ring of one holds none: it waits for them at once.
    let mut issued = done_per_slot::<S>(stage, depth);
    for lap in 0..laps {
        #[unroll]
        for slot in 0..depth {
            let index = lap * comptime!(depth) + slot;
            if index < total {
                consume_slot::<S>(this, walk, stage, &mut issued, index, slot);
            }
        }
    }
    release_last_if_ring(this, &mut issued, total);
}

/// A completion with nothing in flight for each slot of a ring of `depth`, none for a ring of
/// one.
#[cube]
fn done_per_slot<S: AsyncStage>(stage: &S, #[comptime] depth: usize) -> Sequence<Pending<()>> {
    let mut issued = Sequence::<Pending<()>>::new();
    if depth > 1 {
        push_done::<S>(&mut issued, stage, depth);
    }
    issued
}

/// Push a completion with nothing in flight for each of `depth` slots.
#[cube]
fn push_done<S: AsyncStage>(
    issued: &mut Sequence<Pending<()>>,
    stage: &S,
    #[comptime] depth: usize,
) {
    #[unroll]
    for _ in 0..depth {
        // A slot assigned again holds a variable, not the value itself.
        #[allow(unused_mut)]
        let mut done = stage.done();
        issued.push(done);
    }
}

/// Issue the reads of region `index` out of slot `slot`, and free a slot whose reads completed.
#[cube]
fn consume_slot<S: AsyncStage>(
    this: &mut Stages<OperandPair>,
    walk: &Walk,
    stage: &S,
    issued: &mut Sequence<Pending<()>>,
    index: usize,
    #[comptime] slot: usize,
) {
    let depth = comptime!(this.depth());
    let region = walk.region(index);
    let held = this.slots_mut().index_mut(slot);
    held.meeting().acquire_read();
    let reads = stage.issue(&region, &held.data().lhs, &held.data().rhs);
    if depth == 1 {
        release_at_once(held, reads);
    } else {
        release_previous(this, issued, reads, index, slot);
    }
}

/// [`consume_slot`] over a ring of one: wait for `reads`, then free the slot `held`.
#[cube]
fn release_at_once(held: &mut Slot<OperandPair>, reads: Pending<()>) {
    reads.wait();
    held.meeting_mut().release_read();
}

/// [`consume_slot`] over a ring of several: wait for the slot before `slot`'s reads and free it,
/// then hold `reads` in its place.
#[cube]
fn release_previous(
    this: &mut Stages<OperandPair>,
    issued: &mut Sequence<Pending<()>>,
    reads: Pending<()>,
    index: usize,
    #[comptime] slot: usize,
) {
    let depth = comptime!(this.depth());
    let previous = comptime!(slot_before(slot, depth));
    issued.index(previous).wait();
    // The first stage has no slot before it to free.
    if index > 0 {
        this.slots_mut()
            .index_mut(previous)
            .meeting_mut()
            .release_read();
    }
    *issued.index_mut(slot) = reads;
}

/// The last stage has no stage after it to free it: free it once its reads complete, as
/// `consume` frees every stage, so the ring is whole again for another walk. A ring of one has
/// freed it already.
#[cube]
fn release_last_if_ring(
    this: &mut Stages<OperandPair>,
    issued: &mut Sequence<Pending<()>>,
    total: usize,
) {
    let depth = comptime!(this.depth());
    if depth > 1 {
        release_last(this, issued, total);
    }
}

/// [`release_last_if_ring`] over a ring of several, its walk `total` regions long.
#[cube]
fn release_last(this: &mut Stages<OperandPair>, issued: &mut Sequence<Pending<()>>, total: usize) {
    let depth = comptime!(this.depth());
    let last = (total + (depth - 1)) % comptime!(depth);
    #[unroll]
    for slot in 0..depth {
        if total > 0 && slot == last {
            release_slot(this, issued, slot);
        }
    }
}

/// Wait for slot `slot`'s last issued reads, then free it.
#[cube]
fn release_slot(
    this: &mut Stages<OperandPair>,
    issued: &mut Sequence<Pending<()>>,
    #[comptime] slot: usize,
) {
    issued.index(slot).wait();
    this.slots_mut()
        .index_mut(slot)
        .meeting_mut()
        .release_read();
}
