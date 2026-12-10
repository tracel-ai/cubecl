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
struct SegmentLiveness {
    pub start: ProgramPoint,
    pub end: ProgramPoint,
    pub generated: LazyBitSet,
    pub last_unknown: Option<u32>,
    /// Last op position in `[start, end)` for each known root used in the segment: Keyed Usage.
    pub last_uses: HMap<usize, u32>,
}

/// Segment-level index built during backward pointer liveness solving.
#[derive(Default)]
struct SegmentIndex {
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
    fn scan(
        &mut self,
        ctx: &Context,
        start: ProgramPoint,
        end: ProgramPoint,
        roots: &HMap<Value, usize>,
        mut record_positions: Option<(&mut OpPositionMap, usize)>,
    ) {
        for (pos, op) in segment_ops(ctx, start, end).enumerate() {
            let pos = pos as u32;
            if let Some((positions, seg_id)) = record_positions.as_mut() {
                positions.insert(op, (*seg_id, pos));
            }
            for_each_local_pointer_root(ctx, op, |ptr| match roots.get(&ptr) {
                Some(&root_idx) => self.record_known(root_idx, pos),
                None => self.record_unknown(pos),
            });
        }
    }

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
    roots: HMap<Value, usize>,
    /// Promotable allocation root values in dense index order: Position Usage.
    root_values: Vec<Value>,
    segment_index: RefCell<SegmentIndex>,
}

impl PointerLiveness {
    pub(crate) fn root_values(&self) -> &[Value] {
        &self.root_values
    }

    pub(crate) fn op_position(&self, op: Ptr<Operation>) -> Option<(usize, u32)> {
        self.segment_index.borrow().op_positions.get(&op).copied()
    }

    pub(crate) fn segment_exit_and_last_unknown(
        &self,
        seg_id: usize,
    ) -> (ProgramPoint, Option<u32>) {
        let index = self.segment_index.borrow();
        let seg = &index.segments[seg_id];
        (seg.end, seg.last_unknown)
    }

    pub(crate) fn drain_segment_last_uses(&self, mut f: impl FnMut(usize, usize, u32)) {
        let mut index = self.segment_index.borrow_mut();
        for (seg_id, seg) in index.segments.iter_mut().enumerate() {
            for (root_id, pos) in seg.last_uses.drain() {
                f(seg_id, root_id, pos);
            }
        }
    }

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
        record_positions: Option<(&mut OpPositionMap, usize)>,
    ) -> (LazyBitSet, Option<u32>, HMap<usize, u32>) {
        let mut scanner = SegmentScanner::default();
        scanner.scan(ctx, start, end, &self.roots, record_positions);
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
        let mut all = SparseBitSet::new();
        let mut roots = HMap::new();
        let mut root_values = Vec::new();

        walk_op(
            ctx,
            &mut (&mut all, &mut roots, &mut root_values),
            &WALKCONFIG_PREORDER_FORWARD,
            root,
            |ctx, (all, roots, root_values), node| {
                let IRNode::Operation(op) = node else {
                    return;
                };
                let Some(promotable) = op.cast::<dyn PromotableAllocationInterface>(ctx) else {
                    return;
                };
                for info in promotable.alloc_info(ctx) {
                    let idx = root_values.len();
                    roots.insert(info.ptr, idx);
                    root_values.push(info.ptr);
                    all.insert(idx);
                }
            },
        );

        this.all = LazyBitSet::new(all);
        this.roots = roots;
        this.root_values = root_values;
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
        if !matches!(predecessor, RegionPredecessor::Parent) {
            return Ok(());
        }
        let used = this.op_used_roots(ctx, branch.get_operation());
        solver.update_state(ctx, before, |before_state| {
            before_state.value_mut().0.unite_changed(&used)
        });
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
        let call_op = call.get_operation();
        let after_call = this.get_lattice_for(
            solver,
            ProgramPoint::before_op(ctx, call_op),
            ProgramPoint::after_op(ctx, call_op),
        );
        let used = this.op_used_roots(ctx, call_op);
        this.propagate_backward(solver, ctx, before, after, &used);
        this.propagate_backward(solver, ctx, before, &after_call, &LazyBitSet::default());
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
