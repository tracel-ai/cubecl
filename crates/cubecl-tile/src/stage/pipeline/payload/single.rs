//! The one-operand payload.

use crate::tile::base::TileExpand;
use cubecl::prelude::*;

use crate::space::partition::level::Level;
use crate::space::region::Region;
use crate::stage::pipeline::plan::Refill;
use crate::stage::pipeline::room::RingFill;
use crate::stage::rendezvous::base::Meeting;
use crate::tile::base::Tile;
use crate::tile::kind::memory::stage::StageOwner;

use super::base::{
    Payload, PayloadExpand, StageOperand, StageRequest, StageSpec, bring_if_refilled,
    moved_by_lowering, stage_bytes_of, stage_one,
};

#[cube]
impl Payload<Tile> for Tile {
    fn operands(&self) -> comptime_type!(Vec<Option<StageOperand>>) {
        let operand = self.stage_operand();
        let scales = self.scale_operands();
        comptime!([operand].into_iter().chain(scales).map(Some).collect())
    }

    fn staged(
        &self,
        first: &Tile,
        #[comptime] spec: StageSpec,
        #[comptime] refills: Vec<Refill>,
    ) -> Tile {
        if comptime!(refills[0] == Refill::Shared) {
            first.clone()
        } else {
            stage_one(self, comptime!(spec))
        }
    }

    fn free(&self) {
        self.free_stage();
    }

    fn moved_by_lowering(
        &self,
        #[comptime] level: Level,
        #[comptime] request: StageRequest,
        #[comptime] owner: StageOwner,
    ) -> Tile {
        moved_by_lowering(self, &level, &request, owner)
    }

    /// A sole operand's waiting stages take slots of their own: its register-held schedule is a
    /// pair's.
    fn ring_fill(&self, _src: &Tile) -> comptime_type!(RingFill) {
        comptime!(RingFill::Unheld)
    }

    fn stage_bytes(&self) -> comptime_type!(usize) {
        stage_bytes_of(self)
    }

    fn placed_at(&self, _src: &Tile, _region: &Region, #[comptime] _refills: Vec<Refill>) -> Tile {
        self.clone()
    }

    fn inside_runs(&self) -> Tile {
        self.inside_run()
    }

    fn bring(
        &mut self,
        src: &Tile,
        meeting: &Meeting,
        region: &Region,
        #[comptime] refills: Vec<Refill>,
        #[comptime] only: Refill,
    ) {
        bring_if_refilled(self, src, meeting, region, comptime!(refills[0] == only));
    }
}
