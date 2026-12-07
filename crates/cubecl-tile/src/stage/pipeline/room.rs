//! The room a walk's ring of stages is laid out in ([`RingRoom`]), and what the units hold of a
//! stage's fill on its way in ([`RingFill`]): the one rule by which the Lowering lays a ring out,
//! and by which a host that sizes a launch's shared memory before the kernel expands counts it.

use super::base::RingShape;
use super::pipelining::Pipelining;

/// The shared memory a walk's ring of stages is laid out in: the bytes one slot is counted at, and
/// the bytes its slots may take together.
///
/// A Kernel Selection that counts a launch's shared memory before the kernel expands states the
/// room it counted the ring in, and the Lowering lays the ring out in that same room
/// ([`Stages::smem_factors`](crate::Stages::smem_factors)), so the slots the kernel declares are
/// the ones counted. Where none is stated, the Lowering lays the ring out in the room of the
/// stage it built and the cube's whole shared memory.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct RingRoom {
    /// Bytes one slot is counted at: at least what each slot's stages declare.
    pub stage_bytes: usize,
    /// Bytes the ring's slots may take together: the cube's shared memory less what its kernel
    /// holds beside the stages while they are live.
    pub budget_bytes: usize,
}

/// What the units hold of a stage's fill between its loads and its stores, which decides where
/// the stages waiting behind the contracted one can wait.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum RingFill {
    /// A fill the units cannot hold in registers: one an engine or planes set aside land, or one
    /// the register fetch does not hold. Every waiting stage takes a slot of its own.
    Unheld,
    /// A fill the units hold as the lines they loaded, stored as they are or transposed.
    Copied,
    /// A fill the units hold as packed words and their scales, decoded as they are stored, which
    /// holds the values they decode into beside them: its waiting stages are held in registers
    /// only where the ring's slots do not fit.
    Decoded,
}

impl RingRoom {
    /// The ring of `pipelining`'s stages in flight laid out in this room, its stages filled as
    /// `fill` says.
    ///
    /// # Guarantees
    ///
    /// - One stage in flight takes one slot and holds nothing in registers.
    /// - An [`Unheld`](RingFill::Unheld) fill takes a slot for every stage in flight, whatever the
    ///   budget.
    /// - A [`Copied`](RingFill::Copied) fill holds its waiting stages in registers, behind two
    ///   slots where two fit the budget, else one.
    /// - A [`Decoded`](RingFill::Decoded) fill takes a slot for every stage in flight where they
    ///   all fit the budget, and is laid out as a copied one where they do not.
    pub fn layout(&self, pipelining: Pipelining, fill: RingFill) -> RingShape {
        let in_flight = pipelining.stage_count();
        let held = match fill {
            RingFill::Unheld => false,
            RingFill::Copied => true,
            RingFill::Decoded => !self.fits_slot_count(in_flight),
        };
        match (in_flight > 1 && held, self.fits_slot_count(2)) {
            (true, true) => RingShape {
                in_flight,
                slot_count: 2,
                held: true,
            },
            (true, false) => RingShape {
                in_flight,
                slot_count: 1,
                held: true,
            },
            (false, _) => RingShape::in_slots(in_flight),
        }
    }
}

impl RingRoom {
    /// Whether `slot_count` slots fit the budget.
    fn fits_slot_count(&self, slot_count: usize) -> bool {
        slot_count.saturating_mul(self.stage_bytes) <= self.budget_bytes
    }
}

impl RingFill {
    /// The fill of a stage holding this operand's fill and `other`'s: the units hold neither where
    /// they cannot hold one, and a stage decoding either is a decoding one.
    pub fn beside(self, other: RingFill) -> RingFill {
        match (self, other) {
            (RingFill::Unheld, _) | (_, RingFill::Unheld) => RingFill::Unheld,
            (RingFill::Decoded, _) | (_, RingFill::Decoded) => RingFill::Decoded,
            (RingFill::Copied, RingFill::Copied) => RingFill::Copied,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const STAGE_BYTES: usize = 16 * 1024;

    const PIPELININGS: [Pipelining; 4] = [
        Pipelining::SINGLE,
        Pipelining::DOUBLE,
        Pipelining::TRIPLE,
        Pipelining::QUAD,
    ];

    /// A room of `budget_bytes` whose slots are counted at [`STAGE_BYTES`].
    fn room(budget_bytes: usize) -> RingRoom {
        RingRoom {
            stage_bytes: STAGE_BYTES,
            budget_bytes,
        }
    }

    /// An unheld fill takes a slot for every stage in flight, even past a budget that holds none.
    #[test]
    fn an_unheld_fill_takes_a_slot_for_every_stage_in_flight() {
        for budget_bytes in [64 * 1024, STAGE_BYTES - 1] {
            for pipelining in PIPELININGS {
                let ring = room(budget_bytes).layout(pipelining, RingFill::Unheld);
                assert!(!ring.held);
                assert_eq!(ring.slot_count, pipelining.stage_count());
            }
        }
    }

    /// A copied fill holds its waiting stages in registers past one stage in flight, behind two
    /// slots where two fit and one where they do not.
    #[test]
    fn a_copied_fill_is_held_behind_two_slots_where_two_fit_else_one() {
        let roomy =
            PIPELININGS.map(|pipelining| room(64 * 1024).layout(pipelining, RingFill::Copied));
        assert_eq!(roomy.map(|ring| ring.slot_count), [1, 2, 2, 2]);
        assert_eq!(roomy.map(|ring| ring.held), [false, true, true, true]);
        let cramped = room(2 * STAGE_BYTES - 1).layout(Pipelining::TRIPLE, RingFill::Copied);
        assert_eq!((cramped.slot_count, cramped.held), (1, true));
    }

    /// A decoded fill takes a slot for every stage in flight where they all fit: two at two in
    /// flight, three at three.
    #[test]
    fn a_decoded_fill_takes_slots_where_every_stage_in_flight_fits() {
        for pipelining in [Pipelining::DOUBLE, Pipelining::TRIPLE] {
            let slots = pipelining.stage_count();
            let ring = room(slots * STAGE_BYTES).layout(pipelining, RingFill::Decoded);
            assert!(!ring.held);
            assert_eq!(ring.slot_count, slots);
        }
    }

    /// A decoded fill whose stages in flight do not all fit holds its waiting stages in
    /// registers: behind one slot at two in flight, behind two at three in flight where two fit.
    #[test]
    fn a_decoded_fill_is_held_where_its_slots_do_not_fit() {
        let double = room(2 * STAGE_BYTES - 1).layout(Pipelining::DOUBLE, RingFill::Decoded);
        assert_eq!((double.slot_count, double.held), (1, true));
        let triple = room(2 * STAGE_BYTES).layout(Pipelining::TRIPLE, RingFill::Decoded);
        assert_eq!((triple.slot_count, triple.held), (2, true));
    }

    /// Two stages counted at 36864 bytes beside a 4-byte word on a device of 64 KiB do not fit,
    /// so a decoded fill is held behind one slot; a stage of 32768 bytes laid out in the device's
    /// whole shared memory would have taken two. The room a Kernel Selection states is the one
    /// laid out in, so its count, 36868 bytes, is what the kernel declares at most.
    #[test]
    fn a_ring_counted_beside_a_word_takes_the_slots_its_room_holds() {
        let device_bytes = 64 * 1024;
        let counted = RingRoom {
            stage_bytes: 36864,
            budget_bytes: device_bytes - 4,
        };
        let ring = counted.layout(Pipelining::DOUBLE, RingFill::Decoded);
        assert_eq!((ring.slot_count, ring.held), (1, true));
        assert_eq!(ring.slot_count * counted.stage_bytes + 4, 36868);
        let built = RingRoom {
            stage_bytes: 32768,
            budget_bytes: device_bytes,
        };
        let unstated = built.layout(Pipelining::DOUBLE, RingFill::Decoded);
        assert_eq!((unstated.slot_count, unstated.held), (2, false));
    }

    /// A stage's fill is the costliest of its operands': unheld over decoded over copied, in
    /// either order.
    #[test]
    fn a_stage_takes_the_costlier_fill_of_its_operands() {
        let fills = [RingFill::Unheld, RingFill::Copied, RingFill::Decoded];
        for fill in fills {
            assert_eq!(RingFill::Unheld.beside(fill), RingFill::Unheld);
            assert_eq!(fill.beside(RingFill::Unheld), RingFill::Unheld);
        }
        assert_eq!(
            RingFill::Decoded.beside(RingFill::Copied),
            RingFill::Decoded
        );
        assert_eq!(
            RingFill::Copied.beside(RingFill::Decoded),
            RingFill::Decoded
        );
        assert_eq!(RingFill::Copied.beside(RingFill::Copied), RingFill::Copied);
    }
}
