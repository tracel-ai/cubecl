//! Backward dataflow analysis tracking live local pointer allocation roots.

use alloc::vec::Vec;
use core::{cell::RefCell, fmt};

use cubecl_environment::collections::HashMap;
use cubecl_ir::{
    AddressSpace,
    interfaces::{
        aliasing::PointerExt,
        control_flow::{CallableOpInterface, RegionBranchOpInterface, RegionPredecessor},
    },
    prelude::{Operation, Result, Value, *},
    types::PointerType,
};
use derive_more::{Deref, DerefMut, From};
use pliron::{
    basic_block::BasicBlock,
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
            dead_code::is_block_live,
            dense::{
                DenseBackward, DenseBackwardDataflowAnalysis, DenseLattice, LatticeValue,
                segment_ops,
            },
        },
    },
};

use super::{DataflowSolver, ProgramPoint, ReadRef, WriteRef};

#[derive(Deref, DerefMut, PartialEq, Eq, Default, Clone, From)]
pub struct PointerLivenessSet(
    /// Live promotable allocation root ids: Membership Usage.
    pub LazyBitSet,
);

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
pub type PointerLivenessAnalysis = DenseBackward<PointerLivenessCollector>;

type HMap<K, V> = HashMap<K, V>;
type OpPositionMap = HMap<Ptr<Operation>, (usize, u32)>;

/// Summary of local pointer root uses within one straight-line segment `[start, end)`.
struct SegmentLiveness {
    pub end: ProgramPoint,
    /// Known roots generated within `[start, end)`: Membership Usage.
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
    /// Known roots observed while scanning one segment: Membership Usage.
    generated: SparseBitSet,
    last_unknown: Option<u32>,
    /// Last op position seen for each known root: Keyed Usage.
    last_uses: HMap<usize, u32>,
}

impl SegmentScanner {
    /// Scans `[start, end)` in forward order, recording known and unknown local pointer root uses.
    ///
    /// # Assumptions
    ///
    /// `start` and `end` lie in the same basic block with `start` at or before `end`, and the
    /// segment contains at most `u32::MAX` operations.
    pub fn scan(
        &mut self,
        ctx: &Context,
        start: ProgramPoint,
        end: ProgramPoint,
        roots: &HMap<Value, usize>,
        mut record_positions: Option<(&mut OpPositionMap, usize)>,
    ) {
        for (pos, op) in segment_ops(ctx, start, end).enumerate() {
            let pos = u32::try_from(pos).expect("segment operation count should fit in u32");
            if let Some((positions, seg_id)) = record_positions.as_mut() {
                positions.insert(op, (*seg_id, pos));
            }
            for_each_local_pointer_root(ctx, op, |ptr| match roots.get(&ptr) {
                Some(&root_idx) => self.record_known(root_idx, pos),
                None => self.record_unknown_at_pos(pos),
            });
        }
    }
}

impl SegmentScanner {
    fn record_known(&mut self, root_idx: usize, pos: u32) {
        self.generated.insert(root_idx);
        self.last_uses.insert(root_idx, pos);
    }

    fn record_unknown_at_pos(&mut self, pos: u32) {
        self.last_unknown = Some(pos);
    }

    fn finish(self, all: &LazyBitSet) -> (LazyBitSet, Option<u32>, HMap<usize, u32>) {
        let generated = match self.last_unknown.is_some() {
            true => all.clone(),
            false => LazyBitSet::new(self.generated),
        };
        (generated, self.last_unknown, self.last_uses)
    }
}

#[derive(Default)]
pub struct PointerLivenessCollector {
    /// All promotable allocation root ids in the analyzed IR: Membership Usage.
    all: LazyBitSet,
    /// Dense root index keyed by promotable allocation pointer value: Keyed Usage.
    roots: HMap<Value, usize>,
    /// Promotable allocation root values in dense index order: Position Usage.
    root_values: Vec<Value>,
    segment_index: RefCell<SegmentIndex>,
}

impl PointerLivenessCollector {
    pub fn root_values(&self) -> &[Value] {
        &self.root_values
    }

    /// Returns `(segment_id, position_in_segment)` when `op` belongs to a live non-barrier segment.
    ///
    /// # Assumptions
    ///
    /// No mutable borrow of `segment_index` is active.
    pub fn op_position(&self, op: Ptr<Operation>) -> Option<(usize, u32)> {
        self.segment_index.borrow().op_positions.get(&op).copied()
    }

    /// Returns the exit point and last unknown-pointer position of segment `seg_id`.
    ///
    /// # Assumptions
    ///
    /// `seg_id` was returned by [`op_position`](Self::op_position) for this collector, and no
    /// mutable borrow of `segment_index` is active.
    pub fn segment_exit_and_last_unknown(&self, seg_id: usize) -> (ProgramPoint, Option<u32>) {
        let index = self.segment_index.borrow();
        let seg = &index.segments[seg_id];
        (seg.end, seg.last_unknown)
    }

    /// Collects and drains per-segment last-use entries gathered during solving into `f`.
    ///
    /// # Assumptions
    ///
    /// Called once after initial solving completes, with no active borrow of `segment_index`.
    pub fn collect_segment_last_uses(&self, mut f: impl FnMut(usize, usize, u32)) {
        let mut index = self.segment_index.borrow_mut();
        index.by_start.clear();
        for (seg_id, seg) in index.segments.iter_mut().enumerate() {
            for (root_id, pos) in seg.last_uses.drain() {
                f(seg_id, root_id, pos);
            }
        }
    }
}

impl PointerLivenessCollector {
    /// Returns the cached segment id for `[start, end)`, scanning and indexing it on first visit.
    ///
    /// # Assumptions
    ///
    /// `start` and `end` delimit a valid straight-line segment in one basic block with `start` at
    /// or before `end`, and no borrow of `segment_index` is active.
    fn get_or_build_segment(&self, ctx: &Context, start: ProgramPoint, end: ProgramPoint) -> usize {
        if let Some(&seg_id) = self.segment_index.borrow().by_start.get(&start) {
            return seg_id;
        }
        let mut index = self.segment_index.borrow_mut();
        let seg_id = index.segments.len();
        let (generated, last_unknown, last_uses) =
            self.scan_segment(ctx, start, end, Some((&mut index.op_positions, seg_id)));
        index.segments.push(SegmentLiveness {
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
            let after_change = meet_if_distinct(before, after, before_state);
            after_change | before_state.value_mut().0.unite_changed(generated)
        });
    }

    fn propagate_call_backward(
        &self,
        solver: &DataflowSolver,
        ctx: &Context,
        before: &WriteRef<DenseLattice<PointerLivenessSet>>,
        after_callee: &ReadRef<DenseLattice<PointerLivenessSet>>,
        after_call: &ReadRef<DenseLattice<PointerLivenessSet>>,
        generated: &LazyBitSet,
    ) {
        solver.update_state(ctx, before, |before_state| {
            let callee_change = meet_if_distinct(before, after_callee, before_state);
            let call_change = meet_if_distinct(before, after_call, before_state);
            callee_change | call_change | before_state.value_mut().0.unite_changed(generated)
        });
    }

    fn mark_all_live(&self, solver: &DataflowSolver, ctx: &Context, point: ProgramPoint) {
        let before = solver.get_or_create_mut::<DenseLattice<PointerLivenessSet>>(point);
        solver.update_state(ctx, &before, |before_state| {
            before_state.value_mut().0.unite_changed(&self.all)
        });
    }
}

fn meet_if_distinct(
    before: &WriteRef<DenseLattice<PointerLivenessSet>>,
    after: &ReadRef<DenseLattice<PointerLivenessSet>>,
    before_state: &mut DenseLattice<PointerLivenessSet>,
) -> ChangeResult {
    match before == after {
        true => ChangeResult::Unchanged,
        false => before_state.meet(after.deref().value()),
    }
}

fn is_opaque_region_exit(
    this: &DenseBackward<PointerLivenessCollector>,
    ctx: &Context,
    block: Ptr<BasicBlock>,
    parent_op: Ptr<Operation>,
) -> bool {
    parent_op.deref(ctx).get_parent_block().is_some()
        && !parent_op.impls::<dyn CallableOpInterface>(ctx)
        && !parent_op.impls::<dyn RegionBranchOpInterface>(ctx)
        && this.is_exit_block(ctx, block)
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

impl DenseBackwardDataflowAnalysis for PointerLivenessCollector {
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

    fn visit_block(
        this: &DenseBackward<Self>,
        solver: &DataflowSolver,
        ctx: &Context,
        block: Ptr<BasicBlock>,
    ) -> Result<()> {
        let point = ProgramPoint::at_block_end(ctx, block);
        if !is_block_live::<DenseBackward<Self>>(solver, point) {
            return Ok(());
        }
        let parent_op = block
            .deref(ctx)
            .get_parent_op(ctx)
            .expect("block should have a parent operation");
        match is_opaque_region_exit(this, ctx, block, parent_op) {
            true => this.mark_all_live(solver, ctx, point),
            false => this.visit_block(solver, ctx, block)?,
        }
        Ok(())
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
        this.propagate_call_backward(solver, ctx, before, after, &after_call, &used);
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

#[cfg(test)]
mod tests {
    use alloc::format;

    use pliron::{
        derive::pliron_op, irfmt::parsers::spaced, linked_list::ContainsLinkedList,
        operation::verify_operation, parsable::parse_from_str, result::ExpectOk,
    };

    use super::*;
    use crate::analyses::dataflow_solver::SolverConfig;

    #[pliron_op(
        name = "test.opaque_region",
        format = "region($0)",
        interfaces = [NOpdsInterface<0>, NResultsInterface<0>, NRegionsInterface<1>],
        verifier = "succ"
    )]
    struct OpaqueRegionOp;

    #[pliron_op(
        name = "test.opaque_term",
        format = "",
        interfaces = [NOpdsInterface<0>, NResultsInterface<0>, NRegionsInterface<0>, IsTerminatorInterface],
        verifier = "succ"
    )]
    struct OpaqueTermOp;

    fn parse_op(ctx: &mut Context, input: &str) -> Result<Ptr<Operation>> {
        let root = parse_from_str(spaced(Operation::top_level_parser()), ctx, input).expect_ok(ctx);
        verify_operation(root, ctx)?;
        Ok(root)
    }

    #[test]
    fn pointer_liveness_set_formats_multiple_roots() {
        let ctx = Context::new();
        let mut set = SparseBitSet::new();
        set.insert(1);
        set.insert(3);
        let liveness = PointerLivenessSet(LazyBitSet::new(set));
        assert_eq!(format!("{}", liveness.disp(&ctx)), "Liveness({1, 3})");
    }

    #[test]
    fn pointer_liveness_omits_interior_segment_lattices() -> Result<()> {
        let input = r#"
          builtin.func @f: builtin.function <(cube.index) -> (cube.index)> [] {
            ^entry(x: cube.index):
              a = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
              b = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
              memory.store (a, x) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
              va = memory.load (a) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              memory.store (b, va) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
              vb = memory.load (b) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              branch.return vb
          }
        "#;

        let ctx = &mut Context::new();
        let root = parse_op(ctx, input)?;
        let mut solver = DataflowSolver::new(SolverConfig::default());
        solver.load(PointerLivenessAnalysis::default());
        solver.initialize_and_run(ctx, root)?;

        let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
        let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
        assert!(
            solver
                .lookup_state::<LivenessLattice>(ProgramPoint::at_block_start(ctx, entry))
                .is_some()
        );
        assert!(
            solver
                .lookup_state::<LivenessLattice>(ProgramPoint::at_block_end(ctx, entry))
                .is_some()
        );
        for &op in &ops[1..] {
            assert!(
                solver
                    .lookup_state::<LivenessLattice>(ProgramPoint::before_op(ctx, op))
                    .is_none()
            );
        }
        Ok(())
    }

    #[test]
    fn dead_block_creates_no_exit_lattice() -> Result<()> {
        let input = r#"
          builtin.func @f: builtin.function <(cube.index) -> (cube.index)> [] {
            ^entry(x: cube.index):
              a = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
              branch.return x
            ^dead():
              b = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
              vb = memory.load (b) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              branch.return vb
          }
        "#;

        let ctx = &mut Context::new();
        let root = parse_op(ctx, input)?;
        let mut solver = DataflowSolver::new(SolverConfig {
            is_interprocedural: false,
        });
        solver.load(PointerLivenessAnalysis::default());
        solver.initialize_and_run(ctx, root)?;

        let mut blocks = root.deref(ctx).get_region(0).deref(ctx).iter(ctx);
        let _entry = blocks.next().unwrap();
        let dead = blocks.next().unwrap();
        assert!(
            solver
                .lookup_state::<LivenessLattice>(ProgramPoint::at_block_end(ctx, dead))
                .is_none()
        );
        Ok(())
    }

    #[test]
    fn region_branch_op_marks_direct_local_pointer_operand_live() -> Result<()> {
        let input = r#"
          builtin.func @f: builtin.function <(cube.bool) -> (cube.index)> [] {
            ^entry(cond: cube.bool):
              a = memory.declare_variable cube.index Local, align = 4, init = cube.index 1;
              b = memory.declare_variable cube.index Local, align = 4, init = cube.index 2;
              c0 = builtin.constant <cube.index 0> : cube.index;
              y = scf.while a : cube.index {
                ^before(p: cube.ptr <cube.index, Local>):
                  branch.condition (cond, c0)
              } do {
                ^after(v: cube.index):
                  branch.yield (b)
              };
              branch.return y
          }
        "#;

        let ctx = &mut Context::new();
        let root = parse_op(ctx, input)?;
        let mut solver = DataflowSolver::new(SolverConfig {
            is_interprocedural: false,
        });
        solver.load(PointerLivenessAnalysis::default());
        solver.initialize_and_run(ctx, root)?;

        let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
        let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
        let while_op = ops[3];
        let before_while = solver
            .lookup_state::<LivenessLattice>(ProgramPoint::before_op(ctx, while_op))
            .expect("region branch op should have a pre-op lattice");
        let after_while = solver
            .lookup_state::<LivenessLattice>(ProgramPoint::after_op(ctx, while_op))
            .expect("region branch op should have a post-op lattice");

        assert!(
            before_while
                .deref()
                .value()
                .0
                .as_set()
                .is_some_and(|set| set.contains(0))
        );
        assert!(
            after_while
                .deref()
                .value()
                .0
                .as_set()
                .is_none_or(|set| !set.contains(0))
        );
        Ok(())
    }

    #[test]
    fn interprocedural_call_to_public_callee_preserves_post_call_liveness() -> Result<()> {
        let input = r#"
          builtin.module @root {
            ^module_block():
              builtin.func @caller: builtin.function <(cube.index) -> (cube.index)> [sym_visibility: cube.sym_visibility Public] {
                ^entry(x: cube.index):
                  a = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
                  memory.store (a, x) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
                  branch.call @callee () : () -> ();
                  va = memory.load (a) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
                  branch.return va
              };
              builtin.func @callee: builtin.function <() -> ()> [sym_visibility: cube.sym_visibility Public] {
                ^entry():
                  branch.return
              }
          }
        "#;

        let ctx = &mut Context::new();
        let module = parse_op(ctx, input)?;
        let module_block = module
            .deref(ctx)
            .get_region(0)
            .deref(ctx)
            .get_head()
            .unwrap();
        let caller = module_block.deref(ctx).iter(ctx).next().unwrap();
        let entry = caller
            .deref(ctx)
            .get_region(0)
            .deref(ctx)
            .get_head()
            .unwrap();
        let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
        let call_op = ops[2];

        let mut solver = DataflowSolver::new(SolverConfig {
            is_interprocedural: true,
        });
        solver.load(PointerLivenessAnalysis::default());
        solver.initialize_and_run(ctx, module)?;
        let before_call = solver
            .lookup_state::<LivenessLattice>(ProgramPoint::before_op(ctx, call_op))
            .expect("call op should have a pre-call liveness lattice");
        assert!(
            before_call
                .deref()
                .value()
                .0
                .as_set()
                .is_some_and(|set| set.contains(0))
        );
        Ok(())
    }

    #[test]
    fn interprocedural_call_to_external_callee_preserves_post_call_liveness() -> Result<()> {
        let input = r#"
          builtin.module @root {
            ^module_block():
              builtin.func @caller: builtin.function <(cube.index) -> (cube.index)> [sym_visibility: cube.sym_visibility Public] {
                ^entry(x: cube.index):
                  a = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
                  memory.store (a, x) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
                  branch.call @external_sink () : () -> ();
                  va = memory.load (a) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
                  branch.return va
              }
          }
        "#;

        let ctx = &mut Context::new();
        let module = parse_op(ctx, input)?;
        let module_block = module
            .deref(ctx)
            .get_region(0)
            .deref(ctx)
            .get_head()
            .unwrap();
        let caller = module_block.deref(ctx).iter(ctx).next().unwrap();
        let entry = caller
            .deref(ctx)
            .get_region(0)
            .deref(ctx)
            .get_head()
            .unwrap();
        let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
        let call_op = ops[2];

        let mut solver = DataflowSolver::new(SolverConfig {
            is_interprocedural: true,
        });
        solver.load(PointerLivenessAnalysis::default());
        solver.initialize_and_run(ctx, module)?;
        let before_call = solver
            .lookup_state::<LivenessLattice>(ProgramPoint::before_op(ctx, call_op))
            .expect("external call op should have a pre-call liveness lattice");
        assert!(
            before_call
                .deref()
                .value()
                .0
                .as_set()
                .is_some_and(|set| set.contains(0))
        );
        Ok(())
    }

    #[test]
    fn interprocedural_call_to_external_callee_marks_local_pointer_operand_live() -> Result<()> {
        let input = r#"
          builtin.module @root {
            ^module_block():
              builtin.func @caller: builtin.function <(cube.index) -> (cube.index)> [sym_visibility: cube.sym_visibility Public] {
                ^entry(x: cube.index):
                  b = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
                  branch.call @external_sink (b) : (cube.ptr <cube.index, Local>) -> ();
                  branch.return x
              }
          }
        "#;

        let ctx = &mut Context::new();
        let module = parse_op(ctx, input)?;
        let module_block = module
            .deref(ctx)
            .get_region(0)
            .deref(ctx)
            .get_head()
            .unwrap();
        let caller = module_block.deref(ctx).iter(ctx).next().unwrap();
        let entry = caller
            .deref(ctx)
            .get_region(0)
            .deref(ctx)
            .get_head()
            .unwrap();
        let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
        let call_op = ops[1];

        let mut solver = DataflowSolver::new(SolverConfig {
            is_interprocedural: true,
        });
        solver.load(PointerLivenessAnalysis::default());
        solver.initialize_and_run(ctx, module)?;
        let before_call = solver
            .lookup_state::<LivenessLattice>(ProgramPoint::before_op(ctx, call_op))
            .expect("external call op should have a pre-call liveness lattice");
        assert!(
            before_call
                .deref()
                .value()
                .0
                .as_set()
                .is_some_and(|set| set.contains(0))
        );
        Ok(())
    }

    #[test]
    fn opaque_region_op_marks_dead_post_op_root_conservatively_live_before_op() -> Result<()> {
        let input = r#"
          builtin.func @f: builtin.function <(cube.index) -> (cube.index)> [] {
            ^entry(x: cube.index):
              a = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
              memory.store (a, x) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
              test.opaque_region {
                ^body():
                  test.opaque_term
              };
              branch.return x
          }
        "#;

        let ctx = &mut Context::new();
        let root = parse_op(ctx, input)?;
        let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
        let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
        let opaque_op = ops[2];

        let mut solver = DataflowSolver::new(SolverConfig {
            is_interprocedural: false,
        });
        solver.load(PointerLivenessAnalysis::default());
        solver.initialize_and_run(ctx, root)?;

        let before_opaque = solver
            .lookup_state::<LivenessLattice>(ProgramPoint::before_op(ctx, opaque_op))
            .expect("opaque region op should have a pre-op lattice");
        assert!(
            before_opaque
                .deref()
                .value()
                .0
                .as_set()
                .is_some_and(|set| set.contains(0))
        );
        Ok(())
    }

    #[test]
    fn opaque_region_op_marks_interior_exit_conservatively_live() -> Result<()> {
        let input = r#"
          builtin.func @f: builtin.function <(cube.index) -> (cube.index)> [] {
            ^entry(x: cube.index):
              a = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
              memory.store (a, x) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
              test.opaque_region {
                ^body():
                  va_inner = memory.load (a) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
                  test.opaque_term
              };
              va = memory.load (a) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              branch.return va
          }
        "#;

        let ctx = &mut Context::new();
        let root = parse_op(ctx, input)?;
        let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
        let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
        let opaque_op = ops[2];
        let body = opaque_op
            .deref(ctx)
            .get_region(0)
            .deref(ctx)
            .get_head()
            .unwrap();

        let mut solver = DataflowSolver::new(SolverConfig {
            is_interprocedural: false,
        });
        solver.load(PointerLivenessAnalysis::default());
        solver.initialize_and_run(ctx, root)?;

        let body_exit = solver
            .lookup_state::<LivenessLattice>(ProgramPoint::at_block_end(ctx, body))
            .expect("opaque region exit block should have a lattice");
        assert!(
            body_exit
                .deref()
                .value()
                .0
                .as_set()
                .is_some_and(|set| set.contains(0))
        );
        Ok(())
    }
}
