//! [`StepWalker`]: a walk whose stages a [`StepContractor`] contracts step by step.

use cubecl::prelude::*;

use super::ring::walk_pair;
use crate::space::region::Region;
use crate::space::walk::base::Walk;
use crate::stage::pipeline::base::Stages;
use crate::stage::pipeline::payload::pair::OperandPair;
use crate::stage::pipeline::pipelining::PipelineBoundary;
use crate::stage::pipeline::slot::Slot;
use crate::stage::pipeline::step_contractor::{StepContractor, StepContractorExpand};
use crate::tile::base::Tile;

/// Walks stages whose every stage a [`StepContractor`] contracts: step by step, the operand read
/// where it lies loaded a step ahead, where more than one stage is in flight and the stages hold
/// one operand alone; whole otherwise.
pub struct StepWalker;

#[cube]
impl StepWalker {
    /// Walk `walk`'s regions over `stages`, `contractor` contracting each.
    pub fn walk<C: StepContractor>(stages: &mut Stages<OperandPair>, walk: Walk, contractor: &C) {
        let ring = stages.ring();
        let pipelining = stages.pipelining();
        let loads_ahead = stages.reads_one_where_it_lies();
        let boundary = comptime!(pipelining.boundary());
        if comptime!(ring.in_flight > 1 && loads_ahead) {
            walk_pair(stages, walk, |slot, region| {
                StepWalker::contract_steps_ahead::<C>(contractor, slot, region, boundary)
            });
        } else {
            walk_pair(stages, walk, |slot, region| {
                slot.consume(|lhs, rhs| contractor.contract_stage(region, lhs, rhs))
            });
        }
    }

    /// Contract the stage `slot` holds for `region` step by step, pipelined through registers:
    /// each step's operand read where it lies is loaded while the step before it is contracted,
    /// the next step's loads, the pipelining's [`boundary`](crate::stage::pipeline::pipelining::Pipelining::boundary),
    /// the current step's contraction, the boundary.
    fn contract_steps_ahead<C: StepContractor>(
        contractor: &C,
        slot: &mut Slot<OperandPair>,
        region: &Region,
        boundary: PipelineBoundary,
    ) {
        let steps = contractor.steps(region);
        let placed = slot.data().clone();
        // What each step's load read, by step.
        let mut loaded = Sequence::<Tile>::new();
        loaded.push(contractor.load(region, &placed.lhs, &placed.rhs, 0usize));
        slot.consume(|lhs, rhs| {
            #[unroll]
            for step in 0..steps {
                if comptime!(step + 1 < steps) {
                    loaded.push(contractor.load(region, lhs, rhs, step + 1));
                }
                boundary.mark();
                contractor.contract(region, lhs, rhs, step, loaded.index(step));
                boundary.mark();
            }
        });
    }
}
