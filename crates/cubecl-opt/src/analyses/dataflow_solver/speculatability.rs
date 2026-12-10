use alloc::format;
use core::{cell::RefCell, fmt};
use itertools::Itertools;

use cubecl_ir::{
    dialect::OperationExt,
    interfaces::side_effects::{ConditionallySpeculatable, Speculatability},
    prelude::*,
};
use pliron::{
    opts::dce::SideEffects,
    printable::{self, Printable},
    utils::table::HMap,
};

use crate::{
    BitSetExt, SparseBitSet,
    analyses::LazyBitSet,
    analyses::dataflow_solver::{
        ChangeResult, DataflowSolver, ProgramPoint, ReadRef, WriteRef,
        dense::{
            DenseBackward, DenseBackwardDataflowAnalysis, DenseLattice, LatticeValue,
            segment_ops_rev,
        },
        pre::{SegmentSummary, values_computed_by},
        value_numbering::ValueNumberLattice,
    },
};

/// Complement of speculatability, because computing it directly would require a defined universe set
#[derive(PartialEq, Eq, Default)]
pub struct NotSpeculatableSet(pub LazyBitSet);

impl Printable for NotSpeculatableSet {
    fn fmt(&self, _: &Context, _: &printable::State, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let set = self.0.iter().map(|i| format!("e{i}")).join(", ");
        write!(f, "NotSpeculatable({{{}}})", set)
    }
}

impl LatticeValue for NotSpeculatableSet {
    fn meet(&mut self, rhs: &Self) -> ChangeResult {
        self.0.unite_changed(&rhs.0)
    }
}

pub type SpeculatableAnalysis = DenseBackward<SpeculatableBackward>;
pub type NotSpeculatable = DenseLattice<NotSpeculatableSet>;

pub struct SpeculatableBackward {
    /// From [`collect_expression_dependents`](super::pre::collect_expression_dependents): Keyed Usage.
    expression_dependents: HMap<u64, SparseBitSet>,
    /// Cached backward transfer summary of each straight-line segment by its start point: Keyed Usage.
    segment_summaries: RefCell<HMap<ProgramPoint, SegmentSummary>>,
}

impl SpeculatableBackward {
    pub fn new(expression_dependents: HMap<u64, SparseBitSet>) -> SpeculatableAnalysis {
        DenseBackward::new(Self {
            expression_dependents,
            segment_summaries: Default::default(),
        })
    }

    fn compute_segment_summary(
        &self,
        solver: &DataflowSolver,
        ctx: &Context,
        start: ProgramPoint,
        end: ProgramPoint,
    ) -> SegmentSummary {
        let mut generated = SparseBitSet::new();
        let mut killed = SparseBitSet::new();
        for op in segment_ops_rev(ctx, start, end) {
            let computes = values_computed_by(solver, ctx, op).unwrap_or_default();
            let has_side_effects = op
                .cast::<dyn SideEffects>(ctx)
                .is_none_or(|op| op.has_side_effects(ctx));
            if !has_side_effects && is_speculatable(ctx, op) {
                killed.unite(&computes);
                generated = generated.difference(&computes).into();
            } else {
                let dependents = self.expression_kill_set(solver, op.deref(ctx).results());
                generated.unite(&computes);
                generated.unite(&dependents);
            }
        }
        SegmentSummary {
            generated: LazyBitSet::new(generated),
            killed: LazyBitSet::new(killed),
        }
    }

    /// The expressions using a value equal to one of `values`. The set holds expressions, not
    /// values, so an expression enters it with every expression using it, whichever value that
    /// use reads.
    fn expression_kill_set(
        &self,
        solver: &DataflowSolver,
        values: impl Iterator<Item = Value>,
    ) -> SparseBitSet {
        let mut out = SparseBitSet::new();
        for value in values {
            let dependents = solver
                .lookup_state::<ValueNumberLattice>(value)
                .and_then(|it| it.deref().value().value())
                .and_then(|number| self.expression_dependents.get(&number));
            if let Some(dependents) = dependents {
                out.unite(dependents);
            }
        }
        out
    }
}

impl DenseBackwardDataflowAnalysis for SpeculatableBackward {
    type LatticeValue = NotSpeculatableSet;

    const SEGMENT_LEVEL: bool = true;

    fn visit_operation(
        this: &DenseBackward<Self>,
        solver: &DataflowSolver,
        ctx: &Context,
        op: Ptr<Operation>,
        after: &ReadRef<DenseLattice<Self::LatticeValue>>,
        before: &WriteRef<DenseLattice<Self::LatticeValue>>,
    ) -> Result<()> {
        let computes = values_computed_by(solver, ctx, op).unwrap_or_default();

        if after == before {
            Self::set_to_exit_state(this, solver, ctx, before);
            return Ok(());
        }

        let after = after.deref().value().0.to_set();

        let has_side_effects = op
            .cast::<dyn SideEffects>(ctx)
            .is_none_or(|op| op.has_side_effects(ctx));
        let is_speculatable = !has_side_effects && is_speculatable(ctx, op);

        let before_set = if is_speculatable {
            after.difference(&computes).into()
        } else {
            let dependents = this.expression_kill_set(solver, op.deref(ctx).results());
            after.union(&computes).union(&dependents).into()
        };
        solver.update_state(ctx, before, |before| {
            before.meet(&NotSpeculatableSet(LazyBitSet::new(before_set)))
        });
        Ok(())
    }

    fn visit_segment(
        this: &DenseBackward<Self>,
        solver: &DataflowSolver,
        ctx: &Context,
        start: ProgramPoint,
        end: ProgramPoint,
    ) -> Result<()> {
        let before = this.get_lattice_mut(solver, start);
        let after = this.get_lattice_for(solver, start, end);

        let mut summaries = this.segment_summaries.borrow_mut();
        let summary = summaries
            .entry(start)
            .or_insert_with(|| this.compute_segment_summary(solver, ctx, start, end));

        let mut before_set = after.deref().value().0.to_set();
        if let Some(killed) = summary.killed.as_set() {
            before_set = before_set.difference(killed).into();
        }
        if let Some(generated) = summary.generated.as_set() {
            before_set.unite(generated);
        }
        drop(summaries);

        solver.update_state(ctx, &before, |before| {
            before.meet(&NotSpeculatableSet(LazyBitSet::new(before_set)))
        });
        Ok(())
    }

    fn visit_control_flow_transfer(
        this: &DenseBackward<Self>,
        solver: &DataflowSolver,
        ctx: &Context,
        _: ProgramPoint,
        successors: &[ReadRef<DenseLattice<Self::LatticeValue>>],
        before: &WriteRef<DenseLattice<Self::LatticeValue>>,
    ) -> Result<()> {
        for successor in successors {
            let anchor = successor.deref().anchor();
            let mut succ_not_speculatable = successor.deref().value().0.to_set();
            if anchor.is_block_start(ctx) {
                let block = anchor.block().unwrap().deref(ctx);
                let args = block.arguments();
                succ_not_speculatable.unite(&this.expression_kill_set(solver, args));
            }
            solver.update_state(ctx, before, |it| {
                it.meet(&NotSpeculatableSet(LazyBitSet::new(succ_not_speculatable)))
            });
        }
        Ok(())
    }

    fn set_to_exit_state(
        _: &DenseBackward<Self>,
        solver: &DataflowSolver,
        ctx: &Context,
        lattice: &WriteRef<DenseLattice<Self::LatticeValue>>,
    ) {
        solver.update_state(ctx, lattice, |it| it.meet(&Default::default()));
    }
}

fn is_speculatable(ctx: &Context, op: Ptr<Operation>) -> bool {
    let speculatable = match op.cast::<dyn ConditionallySpeculatable>(ctx) {
        Some(op) => op.speculatability(ctx),
        None => Speculatability::NotSpeculatable,
    };
    match speculatable {
        Speculatability::NotSpeculatable => false,
        Speculatability::Speculatable => true,
        Speculatability::RecursivelySpeculatable => is_recursively_speculatable(ctx, op),
    }
}

fn is_recursively_speculatable(ctx: &Context, op: Ptr<Operation>) -> bool {
    for op in op.deref(ctx).immediately_nested_ops(ctx) {
        if !is_speculatable(ctx, op) {
            return false;
        }
    }
    true
}
