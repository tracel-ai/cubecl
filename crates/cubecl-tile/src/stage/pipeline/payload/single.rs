//! The one-operand payload.

use cubecl::prelude::*;

use crate::*;

use super::base::{Payload, PayloadExpand, StageOperand, StageSpec, bring_if_refilled, stage_one};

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
