//! The two-operand payload: what a contraction's slots hold.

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
use crate::stage::pipeline::base::ring_fill_of;

/// Which operands of a contraction its slots stage. One not staged is read where it lies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StagedOperands {
    Both,
    Lhs,
    Rhs,
}

impl StagedOperands {
    /// Whether the lhs is staged.
    pub fn lhs(self) -> bool {
        match self {
            Self::Both | Self::Lhs => true,
            Self::Rhs => false,
        }
    }

    /// Whether the rhs is staged.
    pub fn rhs(self) -> bool {
        match self {
            Self::Both | Self::Rhs => true,
            Self::Lhs => false,
        }
    }
}

/// Two operands a walk takes together, each staged or read where it lies; `Clone` duplicates
/// handles, not buffers.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct OperandPair {
    pub lhs: Tile,
    pub rhs: Tile,
    #[cube(comptime)]
    pub staged: StagedOperands,
}

/// `operand` in a slot whose refill of it is `refill`: a stage of its own, the one `first` slot
/// holds, or the operand itself, read where it lies.
#[cube]
fn staged_operand(
    operand: &Tile,
    first: &Tile,
    #[comptime] spec: StageSpec,
    #[comptime] refill: Refill,
) -> Tile {
    match refill {
        Refill::EveryRegion | Refill::Once => stage_one(operand, spec),
        Refill::Shared => first.clone(),
        Refill::InPlace => operand.clone(),
    }
}

/// `held` as its reader takes it at `region`, `src` the operand it was made from.
#[cube]
fn operand_at(held: &Tile, src: &Tile, region: &Region, #[comptime] refill: Refill) -> Tile {
    match refill {
        Refill::EveryRegion | Refill::Once | Refill::Shared => held.clone(),
        Refill::InPlace => src.at(region),
    }
}

/// `operand`, where it is `staged`: the operand a slot's refills stage.
fn operand_where_staged(staged: bool, operand: StageOperand) -> Option<StageOperand> {
    if staged { Some(operand) } else { None }
}

/// `operand` moved by the engine the Lowering chooses, where it is `staged`.
#[cube]
fn moved_if_staged(
    operand: &Tile,
    #[comptime] staged: bool,
    #[comptime] level: &Level,
    #[comptime] request: &StageRequest,
    #[comptime] owner: StageOwner,
) -> Tile {
    if staged {
        moved_by_lowering(operand, level, request, owner)
    } else {
        operand.clone()
    }
}

/// What the units hold of `stage`'s fill from `src` ([`ring_fill_of`]); a copy where the operand
/// is not `staged`, which leaves the other operand's fill the slot's.
#[cube]
fn fill_or_unstaged(
    stage: &Tile,
    src: &Tile,
    #[comptime] staged: bool,
) -> comptime_type!(RingFill) {
    if staged {
        ring_fill_of(stage, src)
    } else {
        comptime!(RingFill::Copied)
    }
}

/// The bytes `stage` takes where it is `staged`.
#[cube]
fn bytes_if_staged(stage: &Tile, #[comptime] staged: bool) -> comptime_type!(usize) {
    if staged {
        stage_bytes_of(stage)
    } else {
        comptime!(0usize)
    }
}

/// Free `operand`'s stage where it is `staged`.
#[cube]
fn free_if_staged(operand: &Tile, #[comptime] staged: bool) {
    if staged {
        operand.free_stage();
    }
}

#[cube]
impl Payload<OperandPair> for OperandPair {
    fn operands(&self) -> comptime_type!(Vec<Option<StageOperand>>) {
        let lhs = self.lhs.stage_operand();
        let rhs = self.rhs.stage_operand();
        // The scales a stage keeps beside its values come after both operands, so each operand
        // keeps its place in the slot's refills.
        let lhs_scales = self.lhs.scale_operands();
        let rhs_scales = self.rhs.scale_operands();
        comptime!({
            let values = [
                operand_where_staged(self.staged.lhs(), lhs),
                operand_where_staged(self.staged.rhs(), rhs),
            ];
            let lhs_scales = lhs_scales.into_iter().filter(|_| self.staged.lhs());
            let rhs_scales = rhs_scales.into_iter().filter(|_| self.staged.rhs());
            let scales = lhs_scales.chain(rhs_scales).map(Some);
            values.into_iter().chain(scales).collect()
        })
    }

    fn staged(
        &self,
        first: &OperandPair,
        #[comptime] spec: StageSpec,
        #[comptime] refills: Vec<Refill>,
    ) -> OperandPair {
        OperandPair {
            lhs: staged_operand(&self.lhs, &first.lhs, spec.clone(), refills[0]),
            rhs: staged_operand(&self.rhs, &first.rhs, comptime!(spec), refills[1]),
            staged: comptime!(self.staged),
        }
    }

    fn free(&self) {
        free_if_staged(&self.lhs, comptime!(self.staged.lhs()));
        free_if_staged(&self.rhs, comptime!(self.staged.rhs()));
    }

    fn moved_by_lowering(
        &self,
        #[comptime] level: Level,
        #[comptime] request: StageRequest,
        #[comptime] owner: StageOwner,
    ) -> OperandPair {
        OperandPair {
            lhs: moved_if_staged(
                &self.lhs,
                comptime!(self.staged.lhs()),
                &level,
                &request,
                owner,
            ),
            rhs: moved_if_staged(
                &self.rhs,
                comptime!(self.staged.rhs()),
                &level,
                &request,
                owner,
            ),
            staged: comptime!(self.staged),
        }
    }

    fn ring_fill(&self, src: &OperandPair) -> comptime_type!(RingFill) {
        let lhs = fill_or_unstaged(&self.lhs, &src.lhs, comptime!(self.staged.lhs()));
        let rhs = fill_or_unstaged(&self.rhs, &src.rhs, comptime!(self.staged.rhs()));
        comptime!(lhs.beside(rhs))
    }

    fn stage_bytes(&self) -> comptime_type!(usize) {
        let lhs = bytes_if_staged(&self.lhs, comptime!(self.staged.lhs()));
        let rhs = bytes_if_staged(&self.rhs, comptime!(self.staged.rhs()));
        comptime!(lhs + rhs)
    }

    fn placed_at(
        &self,
        src: &OperandPair,
        region: &Region,
        #[comptime] refills: Vec<Refill>,
    ) -> OperandPair {
        OperandPair {
            lhs: operand_at(&self.lhs, &src.lhs, region, refills[0]),
            rhs: operand_at(&self.rhs, &src.rhs, region, refills[1]),
            staged: comptime!(self.staged),
        }
    }

    fn inside_runs(&self) -> OperandPair {
        OperandPair {
            lhs: self.lhs.inside_run(),
            rhs: self.rhs.inside_run(),
            staged: comptime!(self.staged),
        }
    }

    fn bring(
        &mut self,
        src: &OperandPair,
        meeting: &Meeting,
        region: &Region,
        #[comptime] refills: Vec<Refill>,
        #[comptime] only: Refill,
    ) {
        bring_if_refilled(
            &mut self.lhs,
            &src.lhs,
            meeting,
            region,
            comptime!(refills[0] == only),
        );
        bring_if_refilled(
            &mut self.rhs,
            &src.rhs,
            meeting,
            region,
            comptime!(refills[1] == only),
        );
    }
}
