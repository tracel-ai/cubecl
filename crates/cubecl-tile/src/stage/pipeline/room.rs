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
/// ([`Stages::smem_in`](crate::Stages::smem_in),
/// [`Stages::smem_factors`](crate::Stages::smem_factors)), so the slots the kernel declares are
/// the ones counted.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct RingRoom {
    /// Bytes one slot is counted at: at least what each slot's stages declare.
    pub stage_bytes: usize,
    /// Bytes the ring's slots may take together: at most the cube's shared memory, less what its
    /// kernel counted beside the stages while they are live where it counted any.
    pub budget_bytes: usize,
}

/// What the units hold of a stage's fill between its loads and its stores, which decides where
/// the stages waiting behind the contracted one can wait.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum RingFill {
    /// A fill the units cannot hold in registers: one an engine or planes set aside land, a walk
    /// with a fixed operand, or one the register fetch does not hold. Every waiting stage takes a
    /// slot of its own.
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
    /// Whether `slot_count` slots fit the budget without overflowing `usize`.
    fn fits_slot_count(&self, slot_count: usize) -> bool {
        self.stage_bytes
            .checked_mul(slot_count)
            .is_some_and(|total| total <= self.budget_bytes)
    }
}

impl RingFill {
    /// The fill of a stage holding this operand's fill and `other`'s.
    ///
    /// # Guarantees
    ///
    /// - [`Unheld`](RingFill::Unheld) where either is: the units hold neither where they cannot
    ///   hold one.
    /// - Otherwise [`Decoded`](RingFill::Decoded) where either is, and
    ///   [`Copied`](RingFill::Copied) where both are.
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

    const FILLS: [RingFill; 3] = [RingFill::Unheld, RingFill::Copied, RingFill::Decoded];

    /// A room of `budget_bytes` whose slots are counted at [`STAGE_BYTES`].
    fn room_with_budget_bytes(budget_bytes: usize) -> RingRoom {
        RingRoom {
            stage_bytes: STAGE_BYTES,
            budget_bytes,
        }
    }

    /// One stage in flight always takes one unheld slot, whatever its fill or budget.
    #[test]
    fn one_stage_in_flight_takes_one_unheld_slot() {
        for budget_bytes in [64 * 1024, STAGE_BYTES - 1] {
            for fill in FILLS {
                let ring = room_with_budget_bytes(budget_bytes).layout(Pipelining::SINGLE, fill);
                assert_eq!(ring, RingShape::in_slots(1));
            }
        }
    }

    /// An unheld fill takes a slot for every stage in flight, even past a budget that holds none.
    #[test]
    fn an_unheld_fill_takes_a_slot_for_every_stage_in_flight() {
        for budget_bytes in [64 * 1024, STAGE_BYTES - 1] {
            for pipelining in PIPELININGS {
                let ring =
                    room_with_budget_bytes(budget_bytes).layout(pipelining, RingFill::Unheld);
                assert_eq!(ring, RingShape::in_slots(pipelining.stage_count()));
            }
        }
    }

    /// A copied fill past one stage in flight holds its waiting stages in registers behind two
    /// slots where two fit.
    #[test]
    fn a_copied_fill_takes_two_slots_when_two_fit() {
        for pipelining in [Pipelining::DOUBLE, Pipelining::TRIPLE, Pipelining::QUAD] {
            let ring = room_with_budget_bytes(2 * STAGE_BYTES).layout(pipelining, RingFill::Copied);
            assert_eq!(
                ring,
                RingShape {
                    in_flight: pipelining.stage_count(),
                    slot_count: 2,
                    held: true,
                }
            );
        }
    }

    /// A copied fill past one stage in flight holds its waiting stages in registers behind one
    /// slot where two do not fit.
    #[test]
    fn a_copied_fill_takes_one_slot_when_two_do_not_fit() {
        for pipelining in [Pipelining::DOUBLE, Pipelining::TRIPLE, Pipelining::QUAD] {
            let ring =
                room_with_budget_bytes(2 * STAGE_BYTES - 1).layout(pipelining, RingFill::Copied);
            assert_eq!(
                ring,
                RingShape {
                    in_flight: pipelining.stage_count(),
                    slot_count: 1,
                    held: true,
                }
            );
        }
    }

    /// A decoded fill takes a slot for every stage in flight where they all fit: two at two in
    /// flight, three at three.
    #[test]
    fn a_decoded_fill_takes_slots_where_every_stage_in_flight_fits() {
        for pipelining in [Pipelining::DOUBLE, Pipelining::TRIPLE] {
            let slots = pipelining.stage_count();
            let ring =
                room_with_budget_bytes(slots * STAGE_BYTES).layout(pipelining, RingFill::Decoded);
            assert_eq!(ring, RingShape::in_slots(slots));
        }
    }

    /// A decoded fill whose stages in flight do not all fit holds its waiting stages in
    /// registers: behind one slot at two in flight, behind two at three in flight where two fit.
    #[test]
    fn a_decoded_fill_is_held_where_its_slots_do_not_fit() {
        let double = room_with_budget_bytes(2 * STAGE_BYTES - 1)
            .layout(Pipelining::DOUBLE, RingFill::Decoded);
        assert_eq!((double.slot_count, double.held), (1, true));
        let triple =
            room_with_budget_bytes(2 * STAGE_BYTES).layout(Pipelining::TRIPLE, RingFill::Decoded);
        assert_eq!((triple.slot_count, triple.held), (2, true));
    }

    /// A slot total that overflows `usize` does not fit even an unbounded budget.
    #[test]
    fn overflowing_slot_bytes_does_not_fit_even_an_unbounded_budget() {
        let overflowing = RingRoom {
            stage_bytes: usize::MAX / 2 + 1,
            budget_bytes: usize::MAX,
        };
        let ring = overflowing.layout(Pipelining::DOUBLE, RingFill::Decoded);
        assert_eq!((ring.slot_count, ring.held), (1, true));
    }

    /// A stage's fill is the costliest of its operands': unheld over decoded over copied, in
    /// either order.
    #[test]
    fn a_stage_takes_the_costlier_fill_of_its_operands() {
        for fill in FILLS {
            assert_eq!(RingFill::Unheld.beside(fill), RingFill::Unheld);
            assert_eq!(fill.beside(RingFill::Unheld), RingFill::Unheld);
        }
        assert_eq!(
            RingFill::Decoded.beside(RingFill::Decoded),
            RingFill::Decoded
        );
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
