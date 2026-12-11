//! How a schedule fills one slot of a ring ([`SlotFiller`]).

use cubecl::prelude::*;

use crate::space::region::Region;
use crate::stage::pipeline::base::Stages;
use crate::stage::pipeline::payload::base::Payload;

/// Which sources a fill reads: the stages' own, or the ones a walk proves its region inside the
/// runs of ([`Stages::fill_inside_run`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reach {
    Walked,
    InsideRuns,
}

/// Fills one slot of a ring for a region, as a schedule asks.
#[cube]
pub trait SlotFiller<P: Payload<P> + Clone + CubeType<ExpandType: Clone>>:
    CubeType<ExpandType: Copy> + Copy
{
    /// Fill slot `slot` of `stages` for `region`, from the sources `reach` names.
    fn fill(
        &self,
        stages: &mut Stages<P>,
        #[comptime] slot: usize,
        region: &Region,
        #[comptime] reach: Reach,
    );
}
