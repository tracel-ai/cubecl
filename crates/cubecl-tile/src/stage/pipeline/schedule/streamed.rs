//! [`StreamedSlotFiller`]: a slot filled through its own refill.

use crate::comptime_only;
use cubecl::prelude::*;

use super::slot_filler::{Reach, SlotFiller, SlotFillerExpand};
use crate::space::region::Region;
use crate::stage::pipeline::base::Stages;
use crate::stage::pipeline::payload::base::Payload;

/// Fills a slot through its own refill, each unit's loads and stores interleaved.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct StreamedSlotFiller;

comptime_only!(StreamedSlotFiller);

/// What `#[cube]` names the expand form of [`StreamedSlotFiller`], which is itself.
pub type StreamedSlotFillerExpand = StreamedSlotFiller;

#[cube]
impl<P: Payload<P> + Clone + CubeType<ExpandType: Clone>> SlotFiller<P> for StreamedSlotFiller {
    fn fill(
        &self,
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
