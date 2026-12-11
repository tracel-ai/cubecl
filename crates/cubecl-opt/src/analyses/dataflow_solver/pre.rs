//! Partial Redundancy Elimination, using techniques from:
//! * [GVN-PRE; Vandrunen, Thomas & Hosking, Antony. (2004). Value-Based Partial Redundancy
//!   Elimination.](https://doi.org/10.1007/978-3-540-24723-4_12)
//! * LLVM's `MemorySSA`, adapted to the region-based IR and expanded with interprocedural support
//! * Speculative Code Motion, loosely based on
//!   [Fukuhara, Junji and Munehiro Takimoto. “Branch Divergence Reduction Based on Code Motion.” J.
//!   Inf. Process. 28 (2020): 302-309.](https://doi.org/10.2197/ipsjjip.28.302)
//!

use core::{
    cell::{Cell, Ref, RefCell},
    fmt,
};

use alloc::{format, rc::Rc};
use cubecl_ir::{
    dialect::{BlockPtrExt, RegionPtrExt, branch::LIKELY_UNIFORM_ATTR},
    interfaces::{
        Deterministic,
        control_flow::{
            CallableOpInterface, MutableRegionBranchOpInterface, RegionBranchOpInterface,
            RegionPredecessor, RegionSuccessor,
        },
        memory_slot::MemoryValue,
        uniformity::{
            UniformBranchOpInterface, UniformRegionOpInterface, UniformRegionTerminatorOpInterface,
            Uniformity,
        },
    },
    prelude::*,
    rewrite::WALKCONFIG_ANY,
};
use derive_more::{Deref, DerefMut};
use hi_sparse_bitset::ops;
use itertools::Itertools;
use pliron::{
    basic_block::BasicBlock,
    builtin::attributes::UnitAttr,
    graph::{ControlFlowGraph, walkers::uninterruptible::immutable::walk_op},
    linked_list::LinkedList,
    printable::{self, Printable},
    utils::table::{HMap, IMap},
};
use smallvec::SmallVec;

use crate::{
    BitSetExt, BitsetLatticeExt, SparseBitSet,
    analyses::{
        LazyBitSet, MaybeUninitBitset,
        dataflow_solver::{
            DataflowAnalysis, ProgramPoint, SmallPtrVec, SolverConfig,
            dead_code::{Executable, PredecessorState, is_block_live},
            dense::{
                DenseBackwardDataflowAnalysis, DenseForwardDataflowAnalysis, DenseLattice,
                LatticeValue, is_segment_barrier, segment_ops, segment_ops_rev,
            },
            speculatability::{NotSpeculatable, SpeculatableAnalysis, SpeculatableBackward},
            value_dependents::{DependentsLattice, ValueDependentsAnalysis},
            value_numbering::{ValueNumberLattice, ValueNumberingAnalysis},
            value_uniformity::{DynamicUniformityAnalysis, DynamicUniformityLattice},
        },
        memory_ssa::MemorySSA,
    },
    reduce_bitset,
};

use super::{
    ChangeResult, DataflowSolver, ReadRef, WriteRef,
    dense::{DenseBackward, DenseForward},
};

/// Mode for computing anticipated sets
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AnticipatedMode {
    /// Expressions are only anticipated if they're computed on all paths, should be used on CPU
    Classical,
    /// Speculative Code Motion, uses `Classical` for uniform branches but anticipates expressions
    /// computed on *any* path for divergent branches, as long as they're speculatable.
    Speculative,
}

/// Mode for computing insertions
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum InsertMode {
    /// Lazy insertions minimize register lifetime but can cause divergence and code size to increase.
    /// Should probably be used on CPU.
    Lazy,
    /// Approximation of Sparse Code Motion, can increase register lifetime but reduces divergence
    /// and code size. Should be used on GPU.
    Sparse,
}

pub fn compute_lcm_analyses(
    ctx: &Context,
    op: Ptr<Operation>,
    mode: AnticipatedMode,
) -> Result<DataflowSolver> {
    // Value numbering is somewhat unstable because of how expressions interact with changing merge
    // values. So we run it to convergence first.
    let mut solver = DataflowSolver::new(SolverConfig::default());
    solver.load(ValueNumberingAnalysis::default());
    solver.initialize_and_run(ctx, op)?;

    solver.load(ValueDependentsAnalysis::default());
    solver.initialize_filtered_and_run(ctx, op, |analysis| {
        analysis.is::<ValueDependentsAnalysis>()
    })?;

    let finished_analyses = solver.loaded_analyses().to_vec();
    let memory_kill_sets = Rc::new(collect_memory_kill_sets(ctx, &solver, op));

    let should_init =
        |analysis: &dyn DataflowAnalysis| !finished_analyses.contains(&analysis.type_id());

    if mode == AnticipatedMode::Speculative {
        solver.load(SpeculatableBackward::new(collect_expression_dependents(
            &solver,
        )));
        solver.load(DynamicUniformityAnalysis::default());
    }

    solver.load(AvailableAnalysis::default());
    solver.load(AnticipatedBackwards::new(Rc::clone(&memory_kill_sets)));
    solver.initialize_filtered_and_run(ctx, op, should_init)?;

    if mode == AnticipatedMode::Speculative {
        // Standard anticipated runs a most fixpoint starting with `U` and intersecting,
        // so it cannot converge together with the speculative anticipated which runs a least fixpoint
        // starting with ∅ and unioning. So we split it into the seed rounds that only seed speculative
        // anticipation and then reset and re-run the standard anticipated with the speculatively
        // transferred sets merged into the transfer function. This can require more than one iteration
        // to converge because speculative expressions may become strictly anticipated in an outer branch
        // and then become speculatively available on another edge.
        let mut n_iters = 0;
        let rerun_antic = |analysis: &dyn DataflowAnalysis| analysis.is::<AnticipatedAnalysis>();
        while seed_speculative(ctx, &solver, op, &memory_kill_sets)? == ChangeResult::Changed {
            solver.clear_states_of_type::<Anticipated>();
            solver.initialize_filtered_and_run(ctx, op, rerun_antic)?;
            // Safety shutoff because I don't have a mathematical proof of convergence
            n_iters += 1;
            if n_iters > 10 {
                break;
            }
        }
    }

    release_anticipation(&mut solver);
    Ok(solver)
}

/// Drops the analyses and states only anticipation reads, keeping the anticipated sets.
///
/// Nothing the insertion phase changes is read by anticipation, so it never runs again. Unloading
/// it also keeps a later visit from reading the cleared dependents as empty kill sets.
fn release_anticipation(solver: &mut DataflowSolver) {
    solver.unload::<AnticipatedAnalysis>();
    solver.unload::<ValueDependentsAnalysis>();
    solver.unload::<SpeculatableAnalysis>();
    solver.unload::<DynamicUniformityAnalysis>();
    solver.clear_states_of_type::<DependentsLattice>();
    solver.clear_states_of_type::<SpeculativelyAnticipated>();
    solver.clear_states_of_type::<NotSpeculatable>();
    solver.clear_states_of_type::<DynamicUniformityLattice>();
}

/// Drops the analyses and states only the insertion phase reads, keeping the available sets, the
/// value numbers and liveness that placing leaders reads.
pub fn release_insertion(solver: &mut DataflowSolver) {
    solver.unload::<InsertedAnalysis>();
    solver.unload::<SparseInsertedAnalysis>();
    solver.clear_states_of_type::<Anticipated>();
    solver.clear_states_of_type::<Inserted>();
    solver.clear_states_of_type::<DenseLattice<ComputedOnImmediateEdge>>();
}

pub fn compute_pruned_insertion_points(
    ctx: &Context,
    op: Ptr<Operation>,
    solver: &mut DataflowSolver,
    mode: InsertMode,
) -> Result<IMap<ProgramPoint, SparseBitSet>> {
    let finished_analyses = solver.loaded_analyses().to_vec();
    let should_init =
        |analysis: &dyn DataflowAnalysis| !finished_analyses.contains(&analysis.type_id());

    let insert_changed = Rc::new(Cell::new(ChangeResult::Unchanged));
    solver.load(InsertedLazy::new(insert_changed.clone()));
    if mode == InsertMode::Sparse {
        solver.load(InsertedSparse::new(insert_changed.clone()));
    }
    solver.initialize_filtered_and_run(ctx, op, should_init)?;

    while insert_changed.get() == ChangeResult::Changed {
        insert_changed.set(ChangeResult::Unchanged);
        // Rerun available because it can't grow but we need to prune based on new availability facts
        // post insertion
        let reinit_avail = |analysis: &dyn DataflowAnalysis| analysis.is::<AvailableAnalysis>();
        solver.clear_states_of_type::<Available>();
        solver.initialize_filtered_and_run(ctx, op, reinit_avail)?;
        // Only run after avail has reconverged
        solver.initialize_filtered_and_run(ctx, op, should_init)?;
    }

    let mut out = IMap::default();
    let inserted = solver.states_of_type::<Inserted>();
    for inserted in inserted {
        let point = inserted.deref().anchor();
        let mut inserted = inserted.deref().value().0.to_set();
        // Clean up inserts that were later made redundant
        if let Some(op) = point.prev_op(ctx)
            && let Some(avail) = available_at_point(solver, ctx, ProgramPoint::before_op(ctx, op))
        {
            inserted = inserted.difference(&avail).into();
        }
        if !inserted.is_empty() {
            out.insert(point, inserted);
        }
    }
    Ok(out)
}

/// Returns the available value numbers at `point`, reconstructing them from the enclosing
/// straight-line segment's start boundary when `point` lies inside a segment.
fn available_at_point(
    solver: &DataflowSolver,
    ctx: &Context,
    point: ProgramPoint,
) -> Option<SparseBitSet> {
    if let Some(avail) = solver.lookup_state::<Available>(point) {
        return avail.deref().value().0.initialized().cloned();
    }
    let mut seg_first = point.prev_op(ctx)?;
    while let Some(prev) = seg_first.deref(ctx).get_prev() {
        if is_segment_barrier(ctx, prev) {
            break;
        }
        seg_first = prev;
    }
    let seg_start = ProgramPoint::before_op(ctx, seg_first);
    let mut avail = solver
        .lookup_state::<Available>(seg_start)?
        .deref()
        .value()
        .0
        .initialized()?
        .clone();
    for op in segment_ops(ctx, seg_start, point) {
        if let Some(computes) = values_computed_by(solver, ctx, op) {
            avail.unite(&computes);
        }
    }
    Some(avail)
}

/// The value numbers of `op`'s results, or `None` when its block is dead or one of its results has
/// no number.
///
/// Value numbering and dead code have converged before this is read, so readers register no
/// dependency on them.
pub fn values_computed_by(
    solver: &DataflowSolver,
    ctx: &Context,
    op: Ptr<Operation>,
) -> Option<SparseBitSet> {
    let block_is_live = op.deref(ctx).get_parent_block().is_none_or(|block| {
        solver
            .lookup_state::<Executable>(block.into())
            .is_some_and(|executable| executable.deref().is_live())
    });
    if !block_is_live {
        return None;
    }
    op.deref(ctx)
        .results()
        .map(|result| {
            let number = solver.lookup_state::<ValueNumberLattice>(result)?;
            let number = number.deref().value().value()?;
            Some(number as usize)
        })
        .collect()
}

#[derive(Deref, DerefMut, PartialEq, Eq, Default)]
pub struct AvailableSet(pub MaybeUninitBitset);

impl Printable for AvailableSet {
    fn fmt(&self, _: &Context, _: &printable::State, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            MaybeUninitBitset::Uninitialized => write!(f, "Available(Uninitialized)"),
            MaybeUninitBitset::Initialized(set) => {
                let set = set.iter().map(|i| format!("e{i}")).join(", ");
                write!(f, "Available({{{}}})", set)
            }
        }
    }
}

impl LatticeValue for AvailableSet {
    fn join(&mut self, rhs: &Self) -> ChangeResult {
        self.intersect(rhs)
    }
}

pub type Available = DenseLattice<AvailableSet>;
pub type AvailableAnalysis = DenseForward<AvailableForward>;

/// Forward and backward transfer summary of a straight-line segment.
pub(crate) struct SegmentSummary {
    pub generated: LazyBitSet,
    pub killed: LazyBitSet,
}

impl SegmentSummary {
    /// Applies `(after \ killed) ∪ generated` to `after`.
    pub(crate) fn apply(&self, after: &SparseBitSet) -> SparseBitSet {
        let mut out: SparseBitSet = match self.killed.as_set() {
            Some(killed) => after.difference(killed).into(),
            None => after.clone(),
        };
        if let Some(generated) = self.generated.as_set() {
            out.unite(generated);
        }
        out
    }
}

/// Union of all value numbers computed by straight-line operations in `[start, end)`.
fn segment_computed_values(
    solver: &DataflowSolver,
    ctx: &Context,
    start: ProgramPoint,
    end: ProgramPoint,
) -> LazyBitSet {
    let mut generated = SparseBitSet::new();
    for op in segment_ops(ctx, start, end) {
        if let Some(computes) = values_computed_by(solver, ctx, op) {
            generated.unite(&computes);
        }
    }
    LazyBitSet::new(generated)
}

#[derive(Default)]
pub struct AvailableForward {
    /// Cached value numbers computed in each straight-line segment, keyed by segment end: Keyed Usage.
    segment_gens: RefCell<HMap<ProgramPoint, LazyBitSet>>,
}

impl AvailableForward {
    fn extend_from_values(
        solver: &DataflowSolver,
        point: ProgramPoint,
        set: &mut SparseBitSet,
        values: impl IntoIterator<Item = Value>,
    ) {
        for arg in values {
            let value_number =
                solver.get_or_create_for::<AvailableAnalysis, ValueNumberLattice>(point, arg);
            if let Some(value_number) = value_number.deref().value().value() {
                set.insert(value_number as usize);
            }
        }
    }
}

impl DenseForwardDataflowAnalysis for AvailableForward {
    type LatticeValue = AvailableSet;

    const SEGMENT_LEVEL: bool = true;

    fn on_load(&self, solver: &mut DataflowSolver) {
        solver.ensure_loaded(ValueNumberingAnalysis::default);
    }

    fn visit_operation(
        this: &DenseForward<Self>,
        solver: &DataflowSolver,
        ctx: &Context,
        op: Ptr<Operation>,
        before: &ReadRef<DenseLattice<Self::LatticeValue>>,
        after: &WriteRef<DenseLattice<Self::LatticeValue>>,
    ) -> Result<()> {
        let point = ProgramPoint::after_op(ctx, op);
        let computes = values_computed_by(solver, ctx, op).unwrap_or_default();
        let inserted = solver.get_or_create_for::<AvailableAnalysis, Inserted>(point, point);

        if after == before {
            Self::set_to_entry_state(this, solver, ctx, after);
            return Ok(());
        }

        let before = before.deref();
        let MaybeUninitBitset::Initialized(before) = &before.value().0 else {
            return Ok(());
        };

        let union = inserted
            .deref()
            .value()
            .0
            .added_to(before.union(&computes).into());
        solver.update_state(ctx, after, |it| {
            it.join(&AvailableSet(MaybeUninitBitset::Initialized(union)))
        });
        Ok(())
    }

    fn visit_segment(
        this: &DenseForward<Self>,
        solver: &DataflowSolver,
        ctx: &Context,
        start: ProgramPoint,
        end: ProgramPoint,
    ) -> Result<()> {
        let after = this.get_lattice_mut(solver, end);
        let before = this.get_lattice_for(solver, end, start);
        let inserted = solver.get_or_create_for::<AvailableAnalysis, Inserted>(end, end);

        let before = before.deref();
        let MaybeUninitBitset::Initialized(before) = &before.value().0 else {
            return Ok(());
        };

        let mut gens = this.segment_gens.borrow_mut();
        let generated = gens
            .entry(end)
            .or_insert_with(|| segment_computed_values(solver, ctx, start, end));
        let union = inserted
            .deref()
            .value()
            .0
            .added_to(generated.added_to(before.clone()));
        drop(gens);

        solver.update_state(ctx, &after, |it| {
            it.join(&AvailableSet(MaybeUninitBitset::Initialized(union)))
        });
        Ok(())
    }

    fn visit_block(
        this: &DenseForward<Self>,
        solver: &DataflowSolver,
        ctx: &Context,
        block: Ptr<BasicBlock>,
    ) {
        let point = ProgramPoint::at_block_start(ctx, block);
        if !is_block_live::<AvailableAnalysis>(solver, point) {
            return;
        }

        if block.is_entry_block(ctx) {
            let parent_region = block.deref(ctx).get_parent_region().unwrap();
            let parent_op = block.deref(ctx).get_parent_op(ctx).unwrap();

            if parent_op.impls::<dyn RegionBranchOpInterface>(ctx) {
                return this.visit_block(solver, ctx, block);
            }

            if let Some(callable) = parent_op.cast::<dyn CallableOpInterface>(ctx)
                && callable.callable_region(ctx) == Some(parent_region)
            {
                let callsites = solver.get_or_create_for::<AvailableAnalysis, PredecessorState>(
                    point,
                    ProgramPoint::after_op(ctx, parent_op),
                );
                if callsites.deref().all_predecessors_known() && solver.config().is_interprocedural
                {
                    return this.visit_block(solver, ctx, block);
                }
            }

            // No op computes anything before a block's first op.
            let inserted = solver.get_or_create_for::<AvailableAnalysis, Inserted>(point, point);
            let mut init = inserted.deref().value().0.to_set();
            Self::extend_from_values(solver, point, &mut init, block.deref(ctx).arguments());
            let available = this.get_lattice_mut(solver, point);
            solver.update_state(ctx, &available, |it| {
                it.join(&AvailableSet(MaybeUninitBitset::Initialized(init)))
            });
        } else {
            this.visit_block(solver, ctx, block);
        }
    }

    fn visit_region_branch_control_flow_transfer(
        this: &DenseForward<Self>,
        solver: &DataflowSolver,
        ctx: &Context,
        branch: &dyn RegionBranchOpInterface,
        point: ProgramPoint,
        predecessors: &[ReadRef<DenseLattice<Self::LatticeValue>>],
        after: &WriteRef<DenseLattice<Self::LatticeValue>>,
    ) {
        let branch_op = branch.get_operation();
        if branch_op.impls::<dyn MutableRegionBranchOpInterface>(ctx) {
            Self::visit_control_flow_transfer(this, solver, ctx, point, predecessors, after);
        } else if branch_op.impls::<dyn IsolatedFromAboveInterface>(ctx)
            && point != ProgramPoint::after_op(ctx, branch_op)
        {
            let mut before = SparseBitSet::new();
            let args = point.block().unwrap().arguments(ctx);
            Self::extend_from_values(solver, point, &mut before, args);
            solver.update_state(ctx, after, |it| {
                it.join(&AvailableSet(MaybeUninitBitset::Initialized(before)))
            });
        } else {
            // Nested regions are discarded and only things before the region are made available
            // because we can't thread new values out of them
            let before =
                this.get_lattice_for(solver, point, ProgramPoint::before_op(ctx, branch_op));
            let before = before.deref();
            let MaybeUninitBitset::Initialized(mut before) = before.value().0.clone() else {
                return;
            };
            if point == ProgramPoint::after_op(ctx, branch_op) {
                Self::extend_from_values(solver, point, &mut before, branch_op.results(ctx));
            } else if point.is_block_start(ctx) {
                let args = point.block().unwrap().arguments(ctx);
                Self::extend_from_values(solver, point, &mut before, args);
            }
            solver.update_state(ctx, after, |it| {
                it.join(&AvailableSet(MaybeUninitBitset::Initialized(before)))
            });
        }
    }

    fn visit_control_flow_transfer(
        _: &DenseForward<Self>,
        solver: &DataflowSolver,
        ctx: &Context,
        point: ProgramPoint,
        predecessors: &[ReadRef<DenseLattice<Self::LatticeValue>>],
        after: &WriteRef<DenseLattice<Self::LatticeValue>>,
    ) {
        let mut extra = SparseBitSet::new();
        if let Some(op) = point.prev_op(ctx) {
            Self::extend_from_values(solver, point, &mut extra, op.deref(ctx).results());
        } else if point.is_block_start(ctx) {
            let block = point.block().unwrap();
            Self::extend_from_values(solver, point, &mut extra, block.deref(ctx).arguments());
        }
        for predecessor in predecessors {
            let pred = predecessor.deref();
            let MaybeUninitBitset::Initialized(pred) = &pred.value().0 else {
                continue;
            };

            let point = predecessor.deref().anchor();
            let computes = point
                .prev_op(ctx)
                .and_then(|op| values_computed_by(solver, ctx, op))
                .unwrap_or_default();
            let inserted = solver.get_or_create_for::<AvailableAnalysis, Inserted>(point, point);
            let union = inserted
                .deref()
                .value()
                .0
                .added_to(pred.union(&computes).union(&extra).into());
            solver.update_state(ctx, after, |it| {
                it.join(&AvailableSet(MaybeUninitBitset::Initialized(union)))
            });
        }
    }

    fn visit_callee_control_flow_transfer(
        _: &DenseForward<Self>,
        solver: &DataflowSolver,
        ctx: &Context,
        callable: &dyn CallableOpInterface,
        _: &[ReadRef<DenseLattice<Self::LatticeValue>>],
        after: &WriteRef<DenseLattice<Self::LatticeValue>>,
    ) {
        // Maybe add callable interface later that allows adding args
        let Some(region) = callable.callable_region(ctx) else {
            return;
        };
        let Some(entry) = region.deref(ctx).get_entry_block() else {
            return;
        };
        let point = ProgramPoint::at_block_start(ctx, entry);
        let mut before = SparseBitSet::new();
        let args = callable.callable_region(ctx).unwrap().arguments(ctx);
        Self::extend_from_values(solver, point, &mut before, args);
        solver.update_state(ctx, after, |it| {
            it.join(&AvailableSet(MaybeUninitBitset::Initialized(before)))
        });
    }

    fn visit_return_control_flow_transfer(
        this: &DenseForward<Self>,
        solver: &DataflowSolver,
        ctx: &Context,
        call: &dyn CallOpInterface,
        _: &[ReadRef<DenseLattice<Self::LatticeValue>>],
        after: &WriteRef<DenseLattice<Self::LatticeValue>>,
    ) {
        let call_op = call.get_operation();
        let point = ProgramPoint::after_op(ctx, call_op);
        // Maybe add call interface later that allows adding args
        let before = this.get_lattice_for(solver, point, ProgramPoint::before_op(ctx, call_op));
        let before = before.deref();
        let MaybeUninitBitset::Initialized(mut before) = before.value().0.clone() else {
            return;
        };
        Self::extend_from_values(solver, point, &mut before, call_op.deref(ctx).results());
        solver.update_state(ctx, after, |it| {
            it.join(&AvailableSet(MaybeUninitBitset::Initialized(before)))
        });
    }

    fn set_to_entry_state(
        _: &DenseForward<Self>,
        solver: &DataflowSolver,
        ctx: &Context,
        lattice: &WriteRef<DenseLattice<Self::LatticeValue>>,
    ) {
        solver.update_state(ctx, lattice, |it| {
            it.join(&AvailableSet(MaybeUninitBitset::empty_init()))
        });
    }
}

pub(crate) fn collect_memory_kill_sets(
    ctx: &Context,
    solver: &DataflowSolver,
    root: Ptr<Operation>,
) -> HMap<MemoryValue, SparseBitSet> {
    solver
        .require_loaded::<ValueNumberingAnalysis>()
        .expect("Missing value numbers");
    solver
        .require_loaded::<ValueDependentsAnalysis>()
        .expect("Missing `Dependents` state");

    let mut out = HMap::new();

    walk_op(
        ctx,
        &mut (solver, &mut out, root),
        &WALKCONFIG_ANY,
        root,
        |ctx, (solver, out, root), node| {
            let IRNode::Operation(op) = node else {
                return;
            };
            let mut analyses = solver.analyses();
            let mut memory_ssa = analyses.get_analysis_mut::<MemorySSA>(*root, ctx).unwrap();

            let Some(mem_val) = memory_ssa
                .op_memory_def(op)
                .or_else(|| memory_ssa.optimized_use(ctx, op))
            else {
                return;
            };
            let current = out.get(&mem_val);
            let Some(computes) = values_computed_by(solver, ctx, op) else {
                return;
            };

            let mut dependents = op_transitive_kill_set(solver, &computes, op.deref(ctx).results());
            if let Some(current) = current {
                dependents.unite(current);
            }

            out.insert(mem_val, dependents);
        },
    );

    out
}

/// The expressions that transitively use each expression. Equal values can have different
/// users, so this is the union over every value the expression numbers.
pub(super) fn collect_expression_dependents(solver: &DataflowSolver) -> HMap<u64, SparseBitSet> {
    let mut out = HMap::<u64, SparseBitSet>::new();
    for dependents in solver.states_of_type::<DependentsLattice>() {
        let dependents = dependents.deref();
        if dependents.value().0.is_empty() {
            continue;
        }
        let Some(number) = solver
            .lookup_state::<ValueNumberLattice>(dependents.anchor())
            .and_then(|it| it.deref().value().value())
        else {
            continue;
        };
        out.entry(number).or_default().unite(&dependents.value().0);
    }
    out
}

fn op_transitive_kill_set(
    solver: &DataflowSolver,
    computes: &SparseBitSet,
    values: impl Iterator<Item = Value>,
) -> SparseBitSet {
    let mut res = values_transitive_kill_set(solver, values);
    res.unite(computes);
    res
}

fn values_transitive_kill_set(
    solver: &DataflowSolver,
    values: impl Iterator<Item = Value>,
) -> SparseBitSet {
    // Really annoying workaround because `Ref` does not implement `Clone` for collision
    // reasons, but that makes `Chain` not `Clone` and `reduce` requires `Clone`...
    let dependents = values
        .filter_map(|res| solver.lookup_state::<DependentsLattice>(res))
        .collect::<SmallVec<[_; 4]>>();
    let dependents = dependents
        .iter()
        .map(|it| Ref::map(it.deref(), |it| &it.value().0))
        .collect::<SmallVec<[_; 4]>>();

    reduce_bitset(ops::Or, dependents.iter().map(|it| &**it)).unwrap_or_default()
}

#[derive(Deref, DerefMut, PartialEq, Eq, Default)]
pub struct AnticipatedSet(MaybeUninitBitset);

impl Printable for AnticipatedSet {
    fn fmt(&self, _: &Context, _: &printable::State, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let set = self.0.iter().map(|i| format!("e{i}")).join(", ");
        write!(f, "Anticipated({{{}}})", set)
    }
}

impl LatticeValue for AnticipatedSet {
    fn meet(&mut self, rhs: &Self) -> ChangeResult {
        self.intersect(rhs)
    }
}

#[derive(Deref, DerefMut, PartialEq, Eq, Default)]
pub struct SpeculativelyAnticipatedSet(SparseBitSet);

impl Printable for SpeculativelyAnticipatedSet {
    fn fmt(&self, _: &Context, _: &printable::State, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let set = self.0.iter().map(|i| format!("e{i}")).join(", ");
        write!(f, "SpeculativelyAnticipated({{{}}})", set)
    }
}

impl LatticeValue for SpeculativelyAnticipatedSet {
    fn meet(&mut self, rhs: &Self) -> ChangeResult {
        self.unite_changed(rhs)
    }
}

pub type SpeculativelyAnticipated = DenseLattice<SpeculativelyAnticipatedSet>;
pub type Anticipated = DenseLattice<AnticipatedSet>;
pub type AnticipatedAnalysis = DenseBackward<AnticipatedBackwards>;

pub struct AnticipatedBackwards {
    memory_kill_sets: Rc<HMap<MemoryValue, SparseBitSet>>,
    /// Cached backward transfer summary of each straight-line segment by its start point: Keyed Usage.
    segment_summaries: RefCell<HMap<ProgramPoint, SegmentSummary>>,
}

impl AnticipatedBackwards {
    pub fn new(memory_kill_sets: Rc<HMap<MemoryValue, SparseBitSet>>) -> AnticipatedAnalysis {
        DenseBackward::new(Self {
            memory_kill_sets,
            segment_summaries: Default::default(),
        })
    }
}

impl AnticipatedBackwards {
    fn compute_segment_summary(
        &self,
        solver: &DataflowSolver,
        ctx: &Context,
        start: ProgramPoint,
        end: ProgramPoint,
    ) -> Result<SegmentSummary> {
        let mut analyses = solver.analyses();
        let memory_ssa = analyses.get_analysis::<MemorySSA>(solver.root().unwrap(), ctx)?;

        let mut generated = SparseBitSet::new();
        let mut killed = SparseBitSet::new();
        for op in segment_ops_rev(ctx, start, end) {
            if op.impls::<dyn Deterministic>(ctx) {
                if let Some(computes) = values_computed_by(solver, ctx, op) {
                    generated.unite(&computes);
                }
            } else {
                let deps = values_transitive_kill_set(solver, op.deref(ctx).results());
                killed.unite(&deps);
                generated = generated.difference(&deps).into();
            }

            if let Some(def) = memory_ssa.op_memory_def(op)
                && let Some(kill_set) = self.memory_kill_sets.get(&def)
            {
                killed.unite(kill_set);
                generated = generated.difference(kill_set).into();
            }
        }
        Ok(SegmentSummary {
            generated: LazyBitSet::new(generated),
            killed: LazyBitSet::new(killed),
        })
    }
}

impl DenseBackwardDataflowAnalysis for AnticipatedBackwards {
    type LatticeValue = AnticipatedSet;

    const SEGMENT_LEVEL: bool = true;

    fn on_load(&self, solver: &mut DataflowSolver) {
        solver.ensure_loaded(ValueNumberingAnalysis::default);
    }

    fn visit_operation(
        this: &DenseBackward<Self>,
        solver: &DataflowSolver,
        ctx: &Context,
        op: Ptr<Operation>,
        after: &ReadRef<DenseLattice<Self::LatticeValue>>,
        before: &WriteRef<DenseLattice<Self::LatticeValue>>,
    ) -> Result<()> {
        let mut analyses = solver.analyses();
        let memory_ssa = analyses.get_analysis::<MemorySSA>(solver.root().unwrap(), ctx)?;

        if after == before {
            Self::set_to_exit_state(this, solver, ctx, before);
            return Ok(());
        }

        let after = after.deref();
        let MaybeUninitBitset::Initialized(after) = &after.value().0 else {
            return Ok(());
        };

        let is_deterministic = op.impls::<dyn Deterministic>(ctx);
        let computes = values_computed_by(solver, ctx, op).unwrap_or_default();
        // An expression over a result of `op` is anticipated before `op` only with `op` itself, so
        // insertion can compute that result first. A non-deterministic `op` is never anticipated,
        // so nothing that uses its results is either.
        let before_set: SparseBitSet = match is_deterministic {
            true => after.union(&computes).into(),
            false => after
                .difference(&values_transitive_kill_set(solver, op.deref(ctx).results()))
                .into(),
        };

        let before_set = if let Some(def) = memory_ssa.op_memory_def(op)
            && let Some(kill_set) = this.memory_kill_sets.get(&def)
        {
            before_set.difference(kill_set).into()
        } else {
            MaybeUninitBitset::Initialized(before_set)
        };
        let _ = after;

        solver.update_state(ctx, before, |it| it.meet(&AnticipatedSet(before_set)));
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

        let after = after.deref();
        let MaybeUninitBitset::Initialized(after) = &after.value().0 else {
            return Ok(());
        };

        let mut summaries = this.segment_summaries.borrow_mut();
        if !summaries.contains_key(&start) {
            let computed = this.compute_segment_summary(solver, ctx, start, end)?;
            summaries.insert(start, computed);
        }
        let before_set = summaries[&start].apply(after);
        drop(summaries);
        let _ = after;

        solver.update_state(ctx, &before, |it| {
            it.meet(&AnticipatedSet(MaybeUninitBitset::Initialized(before_set)))
        });
        Ok(())
    }

    fn visit_control_flow_transfer(
        this: &DenseBackward<Self>,
        solver: &DataflowSolver,
        ctx: &Context,
        point: ProgramPoint,
        succs: &[ReadRef<DenseLattice<Self::LatticeValue>>],
        before: &WriteRef<DenseLattice<Self::LatticeValue>>,
    ) -> Result<()> {
        let mut analyses = solver.analyses();
        let memory_ssa = analyses.get_analysis::<MemorySSA>(solver.root().unwrap(), ctx)?;

        let speculative = solver.get_or_create::<SpeculativelyAnticipated>(point);
        let speculative = speculative.deref();
        let speculative = &speculative.value().0;

        for succ in succs {
            let point = succ.deref().anchor();
            let def = match point.prev_op(ctx) {
                Some(op) => memory_ssa.op_memory_def(op),
                None => memory_ssa.block_memory_def(point.block().unwrap()),
            };
            let arg_kills = successor_args_kill(ctx, solver, point);
            let succ = succ.deref();
            let MaybeUninitBitset::Initialized(succ) = &succ.value().0 else {
                continue;
            };
            let succ = succ.difference(&arg_kills);
            if let Some(def) = def
                && let Some(kill_set) = this.memory_kill_sets.get(&def)
            {
                let succ = succ.union(speculative).difference(kill_set).into();
                solver.update_state(ctx, before, |it| it.meet(&AnticipatedSet(succ)));
            } else {
                let succ = succ.union(speculative).into();
                solver.update_state(ctx, before, |it| it.meet(&AnticipatedSet(succ)));
            }
        }

        Ok(())
    }

    fn set_to_exit_state(
        _: &DenseBackward<Self>,
        solver: &DataflowSolver,
        ctx: &Context,
        lattice: &WriteRef<DenseLattice<Self::LatticeValue>>,
    ) {
        solver.update_state(ctx, lattice, |it| {
            it.meet(&AnticipatedSet(MaybeUninitBitset::empty_init()))
        });
    }
}

fn successor_args_kill(
    ctx: &Context,
    solver: &DataflowSolver,
    after: ProgramPoint,
) -> SparseBitSet {
    if let Some(op) = after.prev_op(ctx) {
        values_transitive_kill_set(solver, op.deref(ctx).results())
    } else {
        let block = after.block().unwrap();
        values_transitive_kill_set(solver, block.deref(ctx).arguments())
    }
}

fn seed_speculative(
    ctx: &Context,
    solver: &DataflowSolver,
    op: Ptr<Operation>,
    memory_kill_sets: &HMap<MemoryValue, SparseBitSet>,
) -> Result<ChangeResult> {
    struct Updater<'a> {
        memory_ssa: Ref<'a, MemorySSA>,
        memory_kill_sets: &'a HMap<MemoryValue, SparseBitSet>,
    }

    impl Updater<'_> {
        fn update_from(
            &self,
            ctx: &Context,
            solver: &DataflowSolver,
            before: &WriteRef<SpeculativelyAnticipated>,
            succ_point: ProgramPoint,
        ) -> ChangeResult {
            let not_speculatable = solver.lookup_state::<NotSpeculatable>(succ_point).unwrap();
            let arg_kills = successor_args_kill(ctx, solver, succ_point);
            let excluded = not_speculatable.deref().value().0.added_to(arg_kills);
            let antic = solver.lookup_state::<Anticipated>(succ_point).unwrap();
            let antic = antic.deref();
            let antic = antic.value().0.unwrap();
            let spec_antic_succ = antic.difference(&excluded);

            let def = match succ_point.is_block_start(ctx) {
                true => self
                    .memory_ssa
                    .block_memory_def(succ_point.block().unwrap()),
                false => self
                    .memory_ssa
                    .op_memory_def(succ_point.prev_op(ctx).unwrap()),
            };

            let spec_antic_succ = if let Some(def) = def
                && let Some(kill) = self.memory_kill_sets.get(&def)
            {
                spec_antic_succ.difference(kill).into()
            } else {
                spec_antic_succ.into()
            };
            let mut changed = ChangeResult::Unchanged;
            solver.update_state(ctx, before, |it| {
                changed = it.meet(&SpeculativelyAnticipatedSet(spec_antic_succ));
                changed
            });
            changed
        }
    }

    let mut analyses = solver.analyses();
    let memory_ssa = analyses.get_analysis::<MemorySSA>(op, ctx)?;
    let updater = Updater {
        memory_ssa,
        memory_kill_sets,
    };

    let mut changed = ChangeResult::Unchanged;
    walk_op(
        ctx,
        &mut (solver, &updater, &mut changed),
        &WALKCONFIG_ANY,
        op,
        |ctx, (solver, updater, changed), op| {
            let IRNode::Operation(op) = op else {
                return;
            };
            let Some(block) = op.deref(ctx).get_parent_block() else {
                return;
            };
            let executable = solver.lookup_state::<Executable>(block.into());
            if let Some(executable) = executable
                && !executable.deref().is_live()
            {
                return;
            }
            if let Some(branch) = op.cast::<dyn UniformBranchOpInterface>(ctx)
                && is_branch_divergent(ctx, solver, &*branch)
            {
                let before = ProgramPoint::at_block_end(ctx, block);
                let spec_antic = solver.get_or_create_mut::<SpeculativelyAnticipated>(before);
                for succ in op.deref(ctx).successors() {
                    let succ_point = ProgramPoint::at_block_start(ctx, succ);
                    let executable = solver.lookup_state::<Executable>(succ.into());
                    if let Some(executable) = executable
                        && !executable.deref().is_live()
                    {
                        continue;
                    }
                    **changed |= updater.update_from(ctx, solver, &spec_antic, succ_point);
                }
                return;
            }
            let (region_op, before, successors) = if let Some(region_op) =
                op.cast::<dyn UniformRegionOpInterface>(ctx)
                && is_region_op_divergent(ctx, solver, &*region_op)
            {
                let before = ProgramPoint::before_op(ctx, op);
                let successors = region_op.successor_regions(ctx, RegionPredecessor::Parent);
                (op, before, successors)
            } else if let Some(term) = op.cast::<dyn UniformRegionTerminatorOpInterface>(ctx)
                && let Some(region_op) = term.get_operation().deref(ctx).get_parent_op(ctx)
                && !is_likely_uniform(ctx, region_op)
                && is_region_terminator_divergent(ctx, solver, &*term)
            {
                let before = ProgramPoint::after_op(ctx, op);
                let successors = term.all_successor_regions(ctx);
                (region_op, before, successors)
            } else {
                return;
            };

            let spec_antic = solver.get_or_create_mut::<SpeculativelyAnticipated>(before);
            for succ in successors {
                let (succ_point, cfg_anchor) = match succ {
                    RegionSuccessor::Region(region) if let Some(entry) = region.entry_node(ctx) => {
                        (ProgramPoint::at_block_start(ctx, entry), entry.into())
                    }
                    RegionSuccessor::Region(_) | RegionSuccessor::AfterOp => {
                        (ProgramPoint::after_op(ctx, op), region_op.into())
                    }
                };
                let executable = solver.lookup_state::<Executable>(cfg_anchor);
                if let Some(executable) = executable
                    && !executable.deref().is_live()
                {
                    continue;
                }
                **changed |= updater.update_from(ctx, solver, &spec_antic, succ_point);
            }
        },
    );
    Ok(changed)
}

fn is_branch_divergent(
    ctx: &Context,
    solver: &DataflowSolver,
    branch: &dyn UniformBranchOpInterface,
) -> bool {
    let branch_op = branch.get_operation();
    let mut operands = SmallPtrVec::new();
    for opd in branch_op.deref(ctx).operands() {
        let Some(lattice) = solver.lookup_state::<DynamicUniformityLattice>(opd) else {
            panic!("Dynamic uniformity should be converged before anticipated sets are run")
        };
        operands.push(lattice.deref().value().0);
    }
    branch.successor_uniformity(ctx, &operands) <= Uniformity::None
}

/// Whether the kernel hints that this control-flow operation is likely uniform across a plane.
fn is_likely_uniform(ctx: &Context, op: Ptr<Operation>) -> bool {
    op.get_attr::<UnitAttr>(ctx, &LIKELY_UNIFORM_ATTR).is_some()
}

fn is_region_op_divergent(
    ctx: &Context,
    solver: &DataflowSolver,
    region_op: &dyn UniformRegionOpInterface,
) -> bool {
    let op = region_op.get_operation();
    if is_likely_uniform(ctx, op) {
        return false;
    }
    let mut operands = SmallPtrVec::new();
    for opd in op.deref(ctx).operands() {
        let Some(lattice) = solver.lookup_state::<DynamicUniformityLattice>(opd) else {
            panic!("Dynamic uniformity should be converged before anticipated sets are run")
        };
        operands.push(lattice.deref().value().0);
    }
    region_op.entry_successor_region_uniformity(ctx, &operands) <= Uniformity::None
}

fn is_region_terminator_divergent(
    ctx: &Context,
    solver: &DataflowSolver,
    term: &dyn UniformRegionTerminatorOpInterface,
) -> bool {
    let mut operands = SmallPtrVec::new();
    for opd in term.get_operation().deref(ctx).operands() {
        let Some(lattice) = solver.lookup_state::<DynamicUniformityLattice>(opd) else {
            panic!("Dynamic uniformity should be converged before anticipated sets are run")
        };
        operands.push(lattice.deref().value().0);
    }
    term.successor_region_uniformity(ctx, &operands) <= Uniformity::None
}

/// The expressions inserted at a point. Most points insert none.
#[derive(PartialEq, Eq, Default)]
pub struct InsertedSet(pub LazyBitSet);

impl Printable for InsertedSet {
    fn fmt(&self, _: &Context, _: &printable::State, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let set = self.0.iter().map(|i| format!("e{i}")).join(", ");
        write!(f, "Inserted({{{}}})", set)
    }
}

impl LatticeValue for InsertedSet {
    fn join(&mut self, rhs: &Self) -> ChangeResult {
        self.0.unite_changed(&rhs.0)
    }
}

pub type Inserted = DenseLattice<InsertedSet>;
pub type InsertedAnalysis = DenseForward<InsertedLazy>;

pub struct InsertedLazy {
    changed: Rc<Cell<ChangeResult>>,
}

impl InsertedLazy {
    pub fn new(changed: Rc<Cell<ChangeResult>>) -> InsertedAnalysis {
        DenseForward::new(Self { changed })
    }

    fn update_inserted(
        &self,
        ctx: &Context,
        solver: &DataflowSolver,
        state: &WriteRef<DenseLattice<InsertedSet>>,
        new_insert: SparseBitSet,
    ) {
        solver.update_state(ctx, state, |it| {
            let changed = it.join(&InsertedSet(LazyBitSet::new(new_insert)));
            self.changed.update(|it| it | changed);
            changed
        });
    }

    fn insert_in_preds(
        this: &InsertedAnalysis,
        ctx: &Context,
        solver: &DataflowSolver,
        point: ProgramPoint,
        predecessors: &[ReadRef<Inserted>],
        is_immutable_region_op: bool,
    ) {
        if predecessors.len() <= 1 {
            return;
        }

        let predecessors = predecessors
            .iter()
            .map(|it| it.deref().anchor())
            .collect::<SmallVec<[_; 4]>>();
        let available_preds = predecessors
            .iter()
            .map(|&pred| solver.get_or_create_for::<InsertedAnalysis, Available>(point, pred))
            .collect::<SmallVec<[_; 4]>>();
        let available_preds = available_preds
            .iter()
            .map(|it| Ref::map(it.deref(), |it| it.value().0.unwrap()))
            .collect::<SmallVec<[_; 4]>>();

        let avail = solver.get_or_create_for::<InsertedAnalysis, Available>(point, point);
        let antic = solver.get_or_create_for::<InsertedAnalysis, Anticipated>(point, point);
        let available_anywhere: SparseBitSet =
            reduce_bitset(ops::Or, available_preds.iter().map(|it| &**it))
                .unwrap()
                .intersection(antic.deref().value().0.unwrap())
                .difference(avail.deref().value().0.unwrap())
                .into();

        let mut new_inserted = SmallVec::<[_; 4]>::new();

        for (&pred, available) in predecessors.iter().zip(available_preds) {
            let antic_pred = solver.get_or_create_for::<InsertedAnalysis, Anticipated>(point, pred);
            let insert: SparseBitSet = available_anywhere
                .intersection(antic_pred.deref().value().0.unwrap())
                .difference(&*available)
                .into();

            if is_immutable_region_op && pred.is_block_end(ctx) {
                return;
            }

            if !insert.is_empty() {
                new_inserted.push((pred, insert));
            }
        }

        for (pred, inserted) in new_inserted {
            let lattice = this.get_lattice_mut(solver, pred);
            this.update_inserted(ctx, solver, &lattice, inserted);
        }
    }
}

impl DenseForwardDataflowAnalysis for InsertedLazy {
    type LatticeValue = InsertedSet;

    const SEGMENT_LEVEL: bool = true;

    fn visit_operation(
        _: &DenseForward<Self>,
        _: &DataflowSolver,
        _: &Context,
        _: Ptr<Operation>,
        _: &ReadRef<Inserted>,
        _: &WriteRef<Inserted>,
    ) -> Result<()> {
        Ok(())
    }

    fn visit_segment(
        _: &DenseForward<Self>,
        _: &DataflowSolver,
        _: &Context,
        _: ProgramPoint,
        _: ProgramPoint,
    ) -> Result<()> {
        Ok(())
    }

    fn visit_block_transfer(
        this: &DenseForward<Self>,
        solver: &DataflowSolver,
        ctx: &Context,
        _: Ptr<BasicBlock>,
        point: ProgramPoint,
        predecessors: &[ReadRef<Inserted>],
        _: &WriteRef<Inserted>,
    ) {
        Self::insert_in_preds(this, ctx, solver, point, predecessors, false);
    }

    fn visit_region_branch_control_flow_transfer(
        this: &DenseForward<Self>,
        solver: &DataflowSolver,
        ctx: &Context,
        branch: &dyn RegionBranchOpInterface,
        point: ProgramPoint,
        predecessors: &[ReadRef<Inserted>],
        _: &WriteRef<Inserted>,
    ) {
        let immutable = !branch
            .get_operation()
            .impls::<dyn MutableRegionBranchOpInterface>(ctx);
        Self::insert_in_preds(this, ctx, solver, point, predecessors, immutable);
    }

    // Unhandled only
    fn visit_control_flow_transfer(
        _: &DenseForward<Self>,
        _: &DataflowSolver,
        _: &Context,
        _: ProgramPoint,
        _: &[ReadRef<Inserted>],
        _: &WriteRef<Inserted>,
    ) {
    }

    fn set_to_entry_state(
        _: &DenseForward<Self>,
        _: &DataflowSolver,
        _: &Context,
        _: &WriteRef<Inserted>,
    ) {
    }
}

/// `Computed` propagated backwards through single-successor single-predecessor points.
/// Used to hoist computations that are computed on any direct successor edges, i.e. in the `then`
/// or `else` branches, but not computations that are after the `if` entirely.
#[derive(PartialEq, Eq, Default)]
pub struct ComputedOnImmediateEdge(pub LazyBitSet);

impl Printable for ComputedOnImmediateEdge {
    fn fmt(&self, _: &Context, _: &printable::State, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let set = self.0.iter().map(|i| format!("e{i}")).join(", ");
        write!(f, "ComputedOnImmediateEdge({{{}}})", set)
    }
}

impl LatticeValue for ComputedOnImmediateEdge {
    fn meet(&mut self, rhs: &Self) -> ChangeResult {
        self.0.unite_changed(&rhs.0)
    }
}

pub type SparseInsertedAnalysis = DenseBackward<InsertedSparse>;

// Approximation of sparse code motion
pub struct InsertedSparse {
    changed: Rc<Cell<ChangeResult>>,
    /// Cached value numbers computed in each straight-line segment, keyed by segment start: Keyed Usage.
    segment_gens: RefCell<HMap<ProgramPoint, LazyBitSet>>,
}

impl InsertedSparse {
    pub fn new(changed: Rc<Cell<ChangeResult>>) -> SparseInsertedAnalysis {
        DenseBackward::new(Self {
            changed,
            segment_gens: Default::default(),
        })
    }

    fn update_inserted(
        &self,
        ctx: &Context,
        solver: &DataflowSolver,
        state: &WriteRef<DenseLattice<InsertedSet>>,
        new_insert: &SparseBitSet,
    ) {
        solver.update_state(ctx, state, |it| {
            let changed = it.join(&InsertedSet(LazyBitSet::new(new_insert.clone())));
            self.changed.update(|it| it | changed);
            changed
        });
    }

    fn insert_in_pred(
        &self,
        solver: &DataflowSolver,
        ctx: &Context,
        point: ProgramPoint,
        successors: &[ReadRef<DenseLattice<ComputedOnImmediateEdge>>],
        before: &WriteRef<DenseLattice<ComputedOnImmediateEdge>>,
    ) {
        // Hoist all expressions that are computed on any successors, are anticipated, and not available
        let avail = solver.get_or_create_for::<SparseInsertedAnalysis, Available>(point, point);
        let antic = solver.get_or_create_for::<SparseInsertedAnalysis, Anticipated>(point, point);
        let computed_any_succs = successors.iter().fold(SparseBitSet::new(), |any, succ| {
            succ.deref().value().0.added_to(any)
        });
        let new_insert: SparseBitSet = computed_any_succs
            .intersection(antic.deref().value().0.unwrap())
            .difference(avail.deref().value().0.unwrap())
            .into();

        let insert = solver.get_or_create_mut::<Inserted>(point);

        self.update_inserted(ctx, solver, &insert, &new_insert);
        solver.update_state(ctx, before, |it| {
            it.meet(&ComputedOnImmediateEdge(LazyBitSet::new(new_insert)))
        });
    }
}

impl DenseBackwardDataflowAnalysis for InsertedSparse {
    type LatticeValue = ComputedOnImmediateEdge;

    const SEGMENT_LEVEL: bool = true;

    fn visit_operation(
        _: &DenseBackward<Self>,
        solver: &DataflowSolver,
        ctx: &Context,
        op: Ptr<Operation>,
        after: &ReadRef<DenseLattice<Self::LatticeValue>>,
        before: &WriteRef<DenseLattice<Self::LatticeValue>>,
    ) -> Result<()> {
        let before_op = ProgramPoint::before_op(ctx, op);
        let after_op = ProgramPoint::after_op(ctx, op);
        let computes = values_computed_by(solver, ctx, op).unwrap_or_default();
        let inserted =
            solver.get_or_create_for::<SparseInsertedAnalysis, Inserted>(before_op, after_op);
        let before_val = inserted
            .deref()
            .value()
            .0
            .added_to(after.deref().value().0.added_to(computes));
        solver.update_state(ctx, before, |it| {
            it.meet(&ComputedOnImmediateEdge(LazyBitSet::new(before_val)))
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
        let inserted = solver.get_or_create_for::<SparseInsertedAnalysis, Inserted>(start, end);

        let mut gens = this.segment_gens.borrow_mut();
        let generated = gens
            .entry(start)
            .or_insert_with(|| segment_computed_values(solver, ctx, start, end));
        let before_val = inserted
            .deref()
            .value()
            .0
            .added_to(after.deref().value().0.added_to(generated.to_set()));
        drop(gens);

        solver.update_state(ctx, &before, |it| {
            it.meet(&ComputedOnImmediateEdge(LazyBitSet::new(before_val)))
        });
        Ok(())
    }

    fn visit_block_transfer(
        this: &DenseBackward<Self>,
        solver: &DataflowSolver,
        ctx: &Context,
        _: Ptr<BasicBlock>,
        point: ProgramPoint,
        successors: &[ReadRef<DenseLattice<Self::LatticeValue>>],
        before: &WriteRef<DenseLattice<Self::LatticeValue>>,
    ) -> Result<()> {
        if successors.is_empty() {
            return Ok(());
        };
        if successors.len() == 1 {
            let succ = &successors[0];
            let block = succ.deref().anchor().block().unwrap();
            if block.num_preds(ctx) == 1 {
                this.meet(solver, ctx, before, succ);
            }
            return Ok(());
        }

        this.insert_in_pred(solver, ctx, point, successors, before);
        Ok(())
    }

    fn visit_region_branch_control_flow_transfer(
        this: &DenseBackward<Self>,
        solver: &DataflowSolver,
        ctx: &Context,
        branch: &dyn RegionBranchOpInterface,
        region_from: RegionPredecessor,
        point: ProgramPoint,
        successors: &[ReadRef<DenseLattice<Self::LatticeValue>>],
        before: &WriteRef<DenseLattice<Self::LatticeValue>>,
    ) -> Result<()> {
        if successors.is_empty() {
            return Ok(());
        };
        if successors.len() == 1 {
            let succ_point = successors[0].deref().anchor();
            let reg_successors = branch.successor_regions(ctx, region_from);
            let successor = reg_successors
                .iter()
                .find(|succ| match succ {
                    RegionSuccessor::Region(region)
                        if let Some(entry) = region.deref(ctx).get_entry_block() =>
                    {
                        succ_point == ProgramPoint::at_block_start(ctx, entry)
                    }
                    RegionSuccessor::Region(_) | RegionSuccessor::AfterOp => {
                        succ_point == ProgramPoint::after_op(ctx, branch.get_operation())
                    }
                })
                .expect("successor should be in successor list");
            if branch.predecessors(ctx, *successor).len() == 1 {
                this.meet(solver, ctx, before, &successors[0]);
            }
            return Ok(());
        }

        let branch_op = branch.get_operation();
        if point == ProgramPoint::before_op(ctx, branch_op)
            || branch_op.impls::<dyn MutableRegionBranchOpInterface>(ctx)
        {
            this.insert_in_pred(solver, ctx, point, successors, before);
        }
        Ok(())
    }

    fn visit_control_flow_transfer(
        _: &DenseBackward<Self>,
        _: &DataflowSolver,
        _: &Context,
        _: ProgramPoint,
        _: &[ReadRef<DenseLattice<Self::LatticeValue>>],
        _: &WriteRef<DenseLattice<Self::LatticeValue>>,
    ) -> Result<()> {
        // Unhandled control flow transfers nothing
        Ok(())
    }

    fn set_to_exit_state(
        _: &DenseBackward<Self>,
        _: &DataflowSolver,
        _: &Context,
        _: &WriteRef<DenseLattice<Self::LatticeValue>>,
    ) {
    }
}
