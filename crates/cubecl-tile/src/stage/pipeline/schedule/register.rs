//! [`RegisterSlotFiller`]: a slot filled through registers.

use crate::comptime_only;
use cubecl::prelude::*;

use super::slot_filler::{Reach, SlotFiller, SlotFillerExpand};
use crate::space::region::Region;
use crate::stage::pipeline::base::Stages;
use crate::stage::pipeline::payload::base::{Payload, PayloadExpand};
use crate::stage::pipeline::payload::pair::OperandPair;

/// Fills a slot through registers: all of a unit's loads of the slot issue before its first
/// store ([`Stages::fill_through_registers`]).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct RegisterSlotFiller;

comptime_only!(RegisterSlotFiller);

/// What `#[cube]` names the expand form of [`RegisterSlotFiller`], which is itself.
pub type RegisterSlotFillerExpand = RegisterSlotFiller;

#[cube]
impl SlotFiller<OperandPair> for RegisterSlotFiller {
    fn fill(
        &self,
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
