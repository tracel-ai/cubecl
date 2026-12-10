//! Backward dataflow analysis tracking live local pointer allocation roots.

use alloc::vec::Vec;
use core::{cell::RefCell, fmt};

use cubecl_environment::collections::HashMap;
use cubecl_ir::{
    AddressSpace,
    interfaces::{
        aliasing::PointerExt,
        control_flow::{RegionBranchOpInterface, RegionPredecessor},
    },
    prelude::{Operation, Result, Value, *},
    types::PointerType,
};
use derive_more::{Deref, DerefMut, From};
use pliron::{
    graph::walkers::uninterruptible::immutable::walk_op,
    opts::mem2reg::PromotableAllocationInterface,
    printable::{self, Printable},
};

use crate::{
    SparseBitSet,
    analyses::{
        LazyBitSet,
        dataflow_solver::{
            ChangeResult,
            dense::{
                DenseBackward, DenseBackwardDataflowAnalysis, DenseLattice, LatticeValue,
                segment_ops,
            },
        },
    },
};

use super::{DataflowSolver, ProgramPoint, ReadRef, WriteRef};

#[derive(Deref, DerefMut, PartialEq, Eq, Default, Clone, From)]
pub struct PointerLivenessSet(pub LazyBitSet);

impl PointerLivenessSet {
    /// Returns whether `root_id` is present in this liveness set.
    pub fn contains(&self, root_id: usize) -> bool {
        self.0.as_set().is_some_and(|set| set.contains(root_id))
    }
}

impl Printable for PointerLivenessSet {
    fn fmt(&self, _: &Context, _: &printable::State, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut first = true;
        write!(f, "Liveness({{")?;
        for root_id in self.0.iter() {
            if !first {
                write!(f, ", ")?;
            }
            first = false;
            write!(f, "{root_id}")?;
        }
        write!(f, "}})")
    }
}

impl LatticeValue for PointerLivenessSet {
    fn meet(&mut self, rhs: &Self) -> ChangeResult {
        self.0.unite_changed(&rhs.0)
    }
}

pub type LivenessLattice = DenseLattice<PointerLivenessSet>;
pub type PointerLivenessAnalysis = DenseBackward<PointerLiveness>;

type HMap<K, V> = HashMap<K, V>;
type OpPositionMap = HMap<Ptr<Operation>, (usize, u32)>;

/// Summary of local pointer root uses within one straight-line segment `[start, end)`.
pub(crate) struct SegmentLiveness {
    pub start: ProgramPoint,
    pub end: ProgramPoint,
    pub generated: LazyBitSet,
    pub last_unknown: Option<u32>,
    /// Last op position in `[start, end)` for each known root used in the segment: Keyed Usage.
    pub last_uses: HMap<usize, u32>,
}

/// Segment-level index built during backward pointer liveness solving.
#[derive(Default)]
pub(crate) struct SegmentIndex {
    /// Segment summaries indexed by dense segment id: Position Usage.
    pub segments: Vec<SegmentLiveness>,
    /// Dense segment id keyed by segment start point: Keyed Usage.
    pub by_start: HMap<ProgramPoint, usize>,
    /// `(segment_id, position_in_segment)` for every non-barrier op in a live segment: Keyed Usage.
    pub op_positions: OpPositionMap,
}

#[derive(Default)]
struct SegmentScanner {
    generated: SparseBitSet,
    uses_all: bool,
    last_unknown: Option<u32>,
    /// Last op position seen for each known root: Keyed Usage.
    last_uses: HMap<usize, u32>,
}

impl SegmentScanner {
    fn record_known(&mut self, root_idx: usize, pos: u32) {
        self.generated.insert(root_idx);
        self.last_uses.insert(root_idx, pos);
    }

    fn record_unknown(&mut self, pos: u32) {
        self.uses_all = true;
        self.last_unknown = Some(pos);
    }

    fn finish(self, all: &LazyBitSet) -> (LazyBitSet, Option<u32>, HMap<usize, u32>) {
        let generated = match self.uses_all {
            true => all.clone(),
            false => LazyBitSet::new(self.generated),
        };
        (generated, self.last_unknown, self.last_uses)
    }
}

#[derive(Default)]
pub struct PointerLiveness {
    all: LazyBitSet,
    /// Dense root index keyed by promotable allocation pointer value: Keyed Usage.
    pub roots: HMap<Value, usize>,
    pub(crate) segment_index: RefCell<SegmentIndex>,
}

impl PointerLiveness {
    pub(crate) fn refresh_segment(
        &self,
        ctx: &Context,
        seg_id: usize,
    ) -> (ProgramPoint, Vec<(usize, u32)>) {
        let mut index = self.segment_index.borrow_mut();
        let (start, end) = {
            let seg = &index.segments[seg_id];
            (seg.start, seg.end)
        };
        let (generated, last_unknown, last_uses) = self.scan_segment(ctx, start, end, None);
        let updated: Vec<(usize, u32)> = last_uses.into_iter().collect();
        let seg = &mut index.segments[seg_id];
        seg.generated = generated;
        seg.last_unknown = last_unknown;
        (start, updated)
    }

    fn get_or_build_segment(&self, ctx: &Context, start: ProgramPoint, end: ProgramPoint) -> usize {
        if let Some(&seg_id) = self.segment_index.borrow().by_start.get(&start) {
            return seg_id;
        }
        let mut index = self.segment_index.borrow_mut();
        let seg_id = index.segments.len();
        let (generated, last_unknown, last_uses) =
            self.scan_segment(ctx, start, end, Some((&mut index.op_positions, seg_id)));
        index.segments.push(SegmentLiveness {
            start,
            end,
            generated,
            last_unknown,
            last_uses,
        });
        index.by_start.insert(start, seg_id);
        seg_id
    }

    fn scan_segment(
        &self,
        ctx: &Context,
        start: ProgramPoint,
        end: ProgramPoint,
        mut record_positions: Option<(&mut OpPositionMap, usize)>,
    ) -> (LazyBitSet, Option<u32>, HMap<usize, u32>) {
        let mut scanner = SegmentScanner::default();

        for (pos, op) in segment_ops(ctx, start, end).enumerate() {
            let pos = pos as u32;
            if let Some((positions, seg_id)) = record_positions.as_mut() {
                positions.insert(op, (*seg_id, pos));
            }
            for_each_local_pointer_root(ctx, op, |ptr| match self.roots.get(&ptr) {
                Some(&root_idx) => scanner.record_known(root_idx, pos),
                None => scanner.record_unknown(pos),
            });
        }

        scanner.finish(&self.all)
    }

    fn op_used_roots(&self, ctx: &Context, op: Ptr<Operation>) -> LazyBitSet {
        let mut used = SparseBitSet::new();
        let mut uses_all = false;
        for_each_local_pointer_root(ctx, op, |ptr| match self.roots.get(&ptr) {
            Some(&root_idx) => used.insert(root_idx),
            None => uses_all = true,
        });
        match uses_all {
            true => self.all.clone(),
            false => LazyBitSet::new(used),
        }
    }

    fn propagate_backward(
        &self,
        solver: &DataflowSolver,
        ctx: &Context,
        before: &WriteRef<DenseLattice<PointerLivenessSet>>,
        after: &ReadRef<DenseLattice<PointerLivenessSet>>,
        generated: &LazyBitSet,
    ) {
        solver.update_state(ctx, before, |before_state| {
            let after_change = match before == after {
                true => ChangeResult::Unchanged,
                false => before_state.meet(after.deref().value()),
            };
            after_change | before_state.value_mut().0.unite_changed(generated)
        });
    }
}

fn for_each_local_pointer_root(ctx: &Context, op: Ptr<Operation>, mut f: impl FnMut(Value)) {
    let op_ref = op.deref(ctx);
    for opd in op_ref.operands() {
        let ty = opd.get_type(ctx).deref(ctx);
        let Some(ty) = ty.downcast_ref::<PointerType>() else {
            continue;
        };
        if matches!(ty.address_space, AddressSpace::Local) {
            f(opd.get_root_ptr(ctx));
        }
    }
}

impl DenseBackwardDataflowAnalysis for PointerLiveness {
    type LatticeValue = PointerLivenessSet;

    const SEGMENT_LEVEL: bool = true;

    fn initialize(
        this: &mut DenseBackward<Self>,
        _: &DataflowSolver,
        ctx: &Context,
        root: Ptr<Operation>,
    ) {
        let mut idx = 0usize;
        let mut all = SparseBitSet::new();
        let mut roots = HMap::new();

        walk_op(
            ctx,
            &mut (&mut idx, &mut all, &mut roots),
            &WALKCONFIG_PREORDER_FORWARD,
            root,
            |ctx, (idx, all, roots), node| {
                let IRNode::Operation(op) = node else {
                    return;
                };
                let Some(promotable) = op.cast::<dyn PromotableAllocationInterface>(ctx) else {
                    return;
                };
                let ptrs = promotable.alloc_info(ctx).into_iter().map(|it| it.ptr);
                for ptr in ptrs {
                    roots.insert(ptr, **idx);
                    all.insert(**idx);
                    **idx += 1;
                }
            },
        );

        this.all = LazyBitSet::new(all);
        this.roots = roots;
    }

    fn visit_operation(
        this: &DenseBackward<Self>,
        solver: &DataflowSolver,
        ctx: &Context,
        op: Ptr<Operation>,
        after: &ReadRef<DenseLattice<Self::LatticeValue>>,
        before: &WriteRef<DenseLattice<Self::LatticeValue>>,
    ) -> Result<()> {
        let used = match op.deref(ctx).num_regions() > 0 {
            true => this.all.clone(),
            false => this.op_used_roots(ctx, op),
        };
        this.propagate_backward(solver, ctx, before, after, &used);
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
        let seg_id = this.get_or_build_segment(ctx, start, end);
        let index = this.segment_index.borrow();
        let generated = &index.segments[seg_id].generated;
        this.propagate_backward(solver, ctx, &before, &after, generated);
        Ok(())
    }

    fn visit_region_branch_operation(
        this: &DenseBackward<Self>,
        solver: &DataflowSolver,
        ctx: &Context,
        point: ProgramPoint,
        branch: &dyn RegionBranchOpInterface,
        predecessor: RegionPredecessor,
        before: &WriteRef<DenseLattice<Self::LatticeValue>>,
    ) -> Result<()> {
        this.visit_region_branch_operation(solver, ctx, point, branch, predecessor, before)?;
        if matches!(predecessor, RegionPredecessor::Parent) {
            let used = this.op_used_roots(ctx, branch.get_operation());
            solver.update_state(ctx, before, |before_state| {
                before_state.value_mut().0.unite_changed(&used)
            });
        }
        Ok(())
    }

    fn visit_call_control_flow_transfer(
        this: &DenseBackward<Self>,
        solver: &DataflowSolver,
        ctx: &Context,
        call: &dyn CallOpInterface,
        after: &ReadRef<DenseLattice<Self::LatticeValue>>,
        before: &WriteRef<DenseLattice<Self::LatticeValue>>,
    ) -> Result<()> {
        let used = this.op_used_roots(ctx, call.get_operation());
        this.propagate_backward(solver, ctx, before, after, &used);
        Ok(())
    }

    fn visit_external_call(
        this: &DenseBackward<Self>,
        solver: &DataflowSolver,
        ctx: &Context,
        call: &dyn CallOpInterface,
        after: &ReadRef<DenseLattice<Self::LatticeValue>>,
        before: &WriteRef<DenseLattice<Self::LatticeValue>>,
    ) -> Result<()> {
        let used = this.op_used_roots(ctx, call.get_operation());
        this.propagate_backward(solver, ctx, before, after, &used);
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
