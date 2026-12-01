//! What a walk does with each stage it reads.

use cubecl::ir::Scope;

use super::payload::pair::OperandPair;
use crate::*;

/// How a walk contracts the stages it reads ([`Stages::walk`]): each stage whole, or step by step,
/// the operand its stages read where it lies loaded a step ahead of the contraction that reads it
/// ([`Prefetch::StepAhead`]).
///
/// A contractor that only contracts stages whole, as [`WholeStage`] does, has no steps, and the
/// walk never asks it to load or contract one.
///
/// # Assumptions
///
/// - [`steps`](Self::steps) answers at expansion, the same for every region of one walk.
/// - [`load`](Self::load) reads only the operand the stages read where it lies, never a stage: a
///   lead of steps loads it before the stage it is contracted with is filled.
/// - [`steps`](Self::steps), [`load`](Self::load) and [`contract`](Self::contract) are asked
///   only of a contractor that [`leads_steps`](Self::leads_steps).
///
/// # Guarantees
///
/// - [`contract_stage`](Self::contract_stage), and [`contract`](Self::contract) of every step
///   with the tile [`load`](Self::load) of that step held, each add the region's product once,
///   in whatever order the steps' loads and contractions interleave, each contraction after its
///   load.
pub trait StepContractor {
    /// Contract the stage `slot` holds for `region`, reading it whole.
    fn contract_stage(
        &mut self,
        scope: &Scope,
        slot: &mut SlotExpand<OperandPair>,
        region: &RegionExpand,
    );

    /// Whether it contracts a stage step by step, which a lead of steps asks of it.
    fn leads_steps(&self) -> bool;

    /// The steps it contracts `region` in, one at a time.
    fn steps(&mut self, scope: &Scope, region: &RegionExpand) -> usize;

    /// Load step `step` of `region`'s operand read where it lies, out of `lhs` and `rhs` placed
    /// at `region`.
    fn load(
        &mut self,
        scope: &Scope,
        lhs: &TileExpand,
        rhs: &TileExpand,
        region: &RegionExpand,
        step: usize,
    ) -> TileExpand;

    /// Contract step `step` of `region` with `held`, out of `lhs` and `rhs` placed at `region`.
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

/// Any [`StepContractor`], as [`Stages::walk`] takes it: a kernel hands the walk its contractor
/// as it would any argument, converted into this.
pub struct StageContractor<'a>(Box<dyn StepContractor + 'a>);

impl<'a, C: StepContractor + 'a> From<C> for StageContractor<'a> {
    fn from(contractor: C) -> Self {
        Self(Box::new(contractor))
    }
}

impl StageContractor<'_> {
    pub(crate) fn contract_stage(
        &mut self,
        scope: &Scope,
        slot: &mut SlotExpand<OperandPair>,
        region: &RegionExpand,
    ) {
        self.0.contract_stage(scope, slot, region)
    }

    pub(crate) fn leads_steps(&self) -> bool {
        self.0.leads_steps()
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

/// A closure that contracts each stage whole: what a walk whose stages are read whole hands
/// [`Stages::walk`].
pub struct WholeStage;

impl WholeStage {
    /// The contractor running `contract` on each stage a walk reads, with the stage's slot and
    /// region.
    pub fn new(_contract: impl FnMut(&mut Slot<OperandPair>, &Region)) -> WholeStage {
        cubecl::unexpanded!()
    }

    pub fn __expand_new<F>(_scope: &Scope, contract: F) -> WholeStageExpand<F>
    where
        F: FnMut(&Scope, &mut SlotExpand<OperandPair>, &RegionExpand),
    {
        WholeStageExpand(contract)
    }
}

/// [`WholeStage`] as a kernel expands it.
pub struct WholeStageExpand<F>(F);

impl<F> StepContractor for WholeStageExpand<F>
where
    F: FnMut(&Scope, &mut SlotExpand<OperandPair>, &RegionExpand),
{
    fn contract_stage(
        &mut self,
        scope: &Scope,
        slot: &mut SlotExpand<OperandPair>,
        region: &RegionExpand,
    ) {
        (self.0)(scope, slot, region)
    }

    fn leads_steps(&self) -> bool {
        false
    }

    fn steps(&mut self, _: &Scope, _: &RegionExpand) -> usize {
        unreachable!("WholeStage: a walk should ask a whole-stage contractor for no step")
    }

    fn load(
        &mut self,
        _: &Scope,
        _: &TileExpand,
        _: &TileExpand,
        _: &RegionExpand,
        _: usize,
    ) -> TileExpand {
        unreachable!("WholeStage: a walk should ask a whole-stage contractor for no step")
    }

    fn contract(
        &mut self,
        _: &Scope,
        _: &TileExpand,
        _: &TileExpand,
        _: &RegionExpand,
        _: usize,
        _: TileExpand,
    ) {
        unreachable!("WholeStage: a walk should ask a whole-stage contractor for no step")
    }
}
