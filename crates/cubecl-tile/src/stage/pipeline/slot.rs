//! [`Slot`]: a payload plus the [`Meeting`] sequencing its fill against its read.

use cubecl::prelude::*;

use super::payload::base::{Payload, PayloadExpand};
use super::payload::pair::OperandPair;
use crate::space::region::Region;
use crate::stage::pipeline::plan::Refill;
use crate::stage::rendezvous::base::Meeting;
use crate::tile::base::Tile;

pub const FIRST_SLOT: usize = 0;

/// The slot before `slot` in a ring of `depth` slots: the last before the first.
///
/// # Assumptions
///
/// `depth` is at least one.
pub fn slot_before(slot: usize, depth: usize) -> usize {
    (slot + depth - 1) % depth
}

/// One slot of a buffered walk: payload `T` and the rendezvous sequencing fill against read.
#[derive(CubeType)]
pub struct Slot<T: CubeType> {
    data: T,
    meeting: Meeting,
    /// When each operand of `T` is filled, in the order `T` holds them.
    #[cube(comptime)]
    refills: Vec<Refill>,
}

#[cube]
impl<T: CubeType> Slot<T> {
    /// Publish this slot's last fill where no later fill will; call right before
    /// [`consume`](Slot::consume).
    pub fn publish(&self) {
        self.meeting.publish();
    }
}

// `consume` is spelled per payload shape: a generic payload's tiles are not named.
#[cube]
impl Slot<OperandPair> {
    /// Wait for the slot's fill, pass its two tiles to `compute`, then free the slot.
    pub fn consume(&mut self, compute: impl FnOnce(&Tile, &Tile)) {
        self.meeting
            .read_with(|| compute(&self.data.lhs, &self.data.rhs));
    }
}

#[cube]
impl Slot<Tile> {
    /// [`consume`](Slot::consume) for the sole operand.
    pub fn consume(&mut self, compute: impl FnOnce(&Tile)) {
        self.meeting.read_with(|| compute(&self.data));
    }
}

#[cube]
impl<T: CubeType> Slot<T> {
    /// Wrap an already-built payload and meeting.
    pub(crate) fn wrap(data: T, meeting: Meeting, #[comptime] refills: Vec<Refill>) -> Slot<T> {
        Slot::<T> {
            data,
            meeting,
            refills,
        }
    }

    /// Whether this slot has any fixed operand.
    pub(crate) fn has_fixed(&self) -> comptime_type!(bool) {
        comptime!(self.refills.contains(&Refill::Once))
    }
}

#[cube]
impl<P: Payload<P> + CubeType<ExpandType: Clone>> Slot<P> {
    /// Bring `src`'s window at `region` into this slot, for every operand whose refill is `only`.
    pub(crate) fn refill(&mut self, src: &P, region: &Region, #[comptime] only: Refill) {
        let refills = comptime!(self.refills.clone());
        let writes = refills.contains(&only);
        if comptime!(writes || only == Refill::EveryRegion) {
            self.bring_behind_meeting(src, region, comptime!(refills), only);
        }
    }

    /// Place what this slot reads where it lies at `region` of `src`, which it is about to be
    /// read for.
    pub(crate) fn place(&mut self, src: &P, region: &Region) {
        let placed = self
            .data
            .placed_at(src, region, comptime!(self.refills.clone()));
        intrinsic!(|_| self.data = placed)
    }
}

#[cube]
impl<P: Payload<P> + CubeType<ExpandType: Clone>> Slot<P> {
    /// [`refill`](Slot::refill) once it writes: bring `src`'s window at `region` into this slot
    /// between taking and handing back its write side.
    fn bring_behind_meeting(
        &mut self,
        src: &P,
        region: &Region,
        #[comptime] refills: Vec<Refill>,
        #[comptime] only: Refill,
    ) {
        self.meeting.acquire_write();
        self.data.bring(src, &self.meeting, region, refills, only);
        self.meeting.release_write();
    }
}

#[cube]
impl<T: CubeType> Slot<T> {
    pub(crate) fn data(&self) -> &T {
        &self.data
    }

    pub(crate) fn data_mut(&mut self) -> &mut T {
        &mut self.data
    }

    pub(crate) fn meeting(&self) -> &Meeting {
        &self.meeting
    }

    pub(crate) fn meeting_mut(&mut self) -> &mut Meeting {
        &mut self.meeting
    }
}

impl<T: CubeType> SlotExpand<T> {
    pub(crate) fn data(&self) -> &<T as CubeType>::ExpandType {
        &self.data
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_slot_before_the_first_is_the_last() {
        assert_eq!(slot_before(1, 3), 0);
        assert_eq!(slot_before(0, 3), 2);
    }

    #[test]
    fn a_ring_of_one_slot_is_its_own_neighbour() {
        assert_eq!(slot_before(0, 1), 0);
    }
}
