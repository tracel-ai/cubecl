//! What a walk that contracts its stages step by step asks of the kernel at each step.

use cubecl::ir::Scope;

use super::payload::pair::OperandPair;
use crate::*;

/// How a kernel contracts each stage step by step ([`Stages::walk_steps`]), so the walk can load
/// the operand its stages do not hold a step ahead of the contraction that reads it
/// ([`Prefetch::StepAhead`]). Where the walk cannot lead the steps, it contracts each stage whole
/// ([`contract_stage`](Self::contract_stage)).
///
/// # Assumptions
///
/// - [`steps`](Self::steps) answers at expansion, the same for every region of one walk.
/// - [`load`](Self::load) reads only the operand the stages do not hold, never a stage: the walk
///   loads step 0 before the stage it is contracted with is filled.
///
/// # Guarantees
///
/// - [`contract_stage`](Self::contract_stage), and [`contract`](Self::contract) of every step
///   with the tile [`load`](Self::load) of that step returned, each add the region's product
///   once, in whatever order the steps' loads and contractions interleave, each contraction
///   after its load.
pub trait StepContractor {
    /// Contract the stage `slot` holds for `region`, reading it whole.
    fn contract_stage(
        &mut self,
        scope: &Scope,
        slot: &mut SlotExpand<OperandPair>,
        region: &RegionExpand,
    );

    /// The steps it contracts `region` in, one at a time.
    fn steps(&mut self, scope: &Scope, region: &RegionExpand) -> usize;

    /// Load step `step` of the operand the stages do not hold, out of `lhs` and `rhs` placed at
    /// `region`.
    fn load(
        &mut self,
        scope: &Scope,
        lhs: &TileExpand,
        rhs: &TileExpand,
        region: &RegionExpand,
        step: usize,
    ) -> TileExpand;

    /// Contract step `step` of `region` with `held`, what [`load`](Self::load) returned for it,
    /// out of `lhs` and `rhs` placed at `region`.
    fn contract(
        &mut self,
        scope: &Scope,
        lhs: &TileExpand,
        rhs: &TileExpand,
        region: &RegionExpand,
        step: usize,
        held: TileExpand,
    );
}

/// Any [`StepContractor`], as [`Stages::walk_steps`] takes it. A kernel hands the walk its
/// contractor as it would any argument, which converts it into this.
pub struct BoxedStepContractor<'a>(Box<dyn StepContractor + 'a>);

impl<'a, C: StepContractor + 'a> From<C> for BoxedStepContractor<'a> {
    fn from(contractor: C) -> Self {
        Self(Box::new(contractor))
    }
}

impl BoxedStepContractor<'_> {
    pub(crate) fn contract_stage(
        &mut self,
        scope: &Scope,
        slot: &mut SlotExpand<OperandPair>,
        region: &RegionExpand,
    ) {
        self.0.contract_stage(scope, slot, region)
    }

    pub(crate) fn steps(&mut self, scope: &Scope, region: &RegionExpand) -> usize {
        self.0.steps(scope, region)
    }

    pub(crate) fn load(
        &mut self,
        scope: &Scope,
        lhs: &TileExpand,
        rhs: &TileExpand,
        region: &RegionExpand,
        step: usize,
    ) -> TileExpand {
        self.0.load(scope, lhs, rhs, region, step)
    }

    pub(crate) fn contract(
        &mut self,
        scope: &Scope,
        lhs: &TileExpand,
        rhs: &TileExpand,
        region: &RegionExpand,
        step: usize,
        held: TileExpand,
    ) {
        self.0.contract(scope, lhs, rhs, region, step, held)
    }
}
