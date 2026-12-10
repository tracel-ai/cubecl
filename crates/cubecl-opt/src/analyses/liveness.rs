use alloc::{boxed::Box, vec::Vec};
use cubecl_ir::{
    dialect::OperationPtrExt,
    interfaces::aliasing::PointerExt,
    prelude::{AnalysisManager, Context, Operation, Ptr, Result, pass_name},
};
use hashbrown::HashMap;
use pliron::{
    linked_list::ContainsLinkedList, opts::mem2reg::PromotableAllocationInterface, pass::Analysis,
    utils::table::SmallSet, value::Value,
};
use smallvec::SmallVec;

use crate::{
    SparseBitSet,
    analyses::{
        LazyBitSet,
        dataflow_solver::{
            DataflowSolver, ProgramPoint, SolverConfig, SolverWorkItem,
            dead_code::DeadCodeAnalysis,
            pointer_liveness::{LivenessLattice, PointerLivenessAnalysis},
        },
    },
};

/// Shared memory liveness analysis and allocation
pub mod shared {
    use core::{any::type_name, iter::successors};

    use alloc::vec::Vec;
    use cubecl_ir::{
        AddressSpace,
        dialect::{
            branch::{RangeLoopOp, WhileOp},
            general::FreeOp,
            memory::DeclareVariableOp,
            scf::{ForOp, WhileOp as ScfWhileOp},
            synchronization::{SyncOp, SyncScope},
        },
        interfaces::aliasing::PointerExt,
        prelude::{Context, OneResultInterface, Operation, Ptr, Result},
    };
    use pliron::{
        basic_block::BasicBlock,
        builtin::attr_interfaces::TypedAttrInterface,
        graph::walkers::{
            IRNode, WALKCONFIG_PREORDER_FORWARD, uninterruptible::immutable::walk_op,
        },
        pass::{Analysis, AnalysisManager},
        r#type::TypeHandle,
        utils::table::IMap,
        value::Value,
    };

    use crate::MemoryResource;

    use super::*;

    /// A specific allocation of shared memory at some `offset`
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct SmemAllocation {
        pub value: Value,
        /// The type of the value (not wrapped in a pointer)
        pub value_ty: TypeHandle,
        /// The shared memory being allocated
        pub smem: MemoryResource,
        /// The offset in the shared memory buffer
        pub offset: usize,
    }

    impl SmemAllocation {
        pub fn end(&self, ctx: &Context) -> usize {
            self.offset + self.smem.size(ctx)
        }
    }

    /// Shared liveness works the other way around from normal liveness, since shared memory lives
    /// forever by default. So any use (read or write) inserts it as live, while only `free` changes
    /// the state to dead.
    ///
    /// A `free` releases its memory to a later one only where every unit of the cube is done with
    /// it before any touches the later one: the `free` and a cube barrier after it each run on
    /// every path to the later memory's first use, and run once. Each sits directly in a block
    /// enclosing that use, and no loop encloses that block. A `free` inside a branch might not
    /// run; without the barrier, one unit could write the new memory while another still reads the
    /// freed one.
    ///
    /// Inside a loop, the same holds of one iteration, and the freed memory is used again on the
    /// next: a `free` and the barrier after it, both run once an iteration of the innermost loop
    /// enclosing them, release the memory to a later one only where the loop declares both, so
    /// neither outlives an iteration, and where a cube barrier run once an iteration comes before
    /// the freed memory's first use: no unit touches it again before every unit is done with the
    /// iteration before, and with the later memory in it.
    ///
    /// It also handles allocation of slices to each shared memory object, using the analyzed
    /// liveness. `allocations` contains a specific slice allocation for each shared memory, while
    /// ensuring no shared memories that exist at the same time can overlap.
    #[derive(Default, Clone)]
    pub struct SharedLiveness {
        /// Map of all shared memories by their ID. Populated during the first pass with all
        /// accessed shared memories.
        pub shared_memories: HashMap<Value, MemoryResource>,
        /// Map of allocations for each shared memory by its ID. Populated after the analysis, and
        /// should contain all memories from `shared_memories`.
        /// Iteration follows declaration order so lowering assigns stable names to the slices.
        pub allocations: IMap<Value, SmemAllocation>,
    }

    impl Analysis for SharedLiveness {
        fn name(&self) -> &str {
            type_name::<Self>()
        }

        fn compute(
            op: Ptr<Operation>,
            ctx: &Context,
            _analyses: &mut AnalysisManager,
        ) -> Result<Self>
        where
            Self: Sized,
        {
            let mut walk = Walk::default();
            walk_op(
                ctx,
                &mut walk,
                &WALKCONFIG_PREORDER_FORWARD,
                op,
                |ctx, walk, node| {
                    if let IRNode::Operation(op) = node {
                        walk.visit(ctx, op);
                    }
                },
            );
            let mut state = Self {
                shared_memories: walk.shared_memories.iter().copied().collect(),
                allocations: IMap::default(),
            };
            for &(root_ptr, smem) in &walk.shared_memories {
                let released = walk.released_to(root_ptr);
                let offset = state.allocate_slice(ctx, smem.size(ctx), smem.alignment, &released);
                state.allocations.insert(
                    root_ptr,
                    SmemAllocation {
                        value: root_ptr,
                        value_ty: smem.value_ty,
                        smem,
                        offset,
                    },
                );
            }
            Ok(state)
        }
    }

    impl SharedLiveness {
        /// Finds a valid offset for a specific slice, taking into account ranges that are already
        /// in use.
        ///
        /// Essentially the same as the global memory pool, looking for a free slice first, then
        /// extending the pool if there isn't one. Note that this linear algorithm isn't optimal
        /// for offline allocations where we know all allocations beforehand, but should be good
        /// enough for our current purposes. It may produce larger-than-required allocations in
        /// some cases. Optimal allocation would require a far more complex algorithm.
        fn allocate_slice(
            &mut self,
            ctx: &Context,
            size: usize,
            align: usize,
            released: &[Value],
        ) -> usize {
            let mut live_slices = self
                .allocations
                .values()
                .filter(|it| !released.contains(&it.value))
                .collect::<Vec<_>>();
            live_slices.sort_by_key(|it| it.offset);
            if live_slices.is_empty() {
                return 0;
            }

            for i in 0..live_slices.len() - 1 {
                let slice_0 = &live_slices[i];
                let slice_1 = &live_slices[i + 1];
                let end_0 = (slice_0.offset + slice_0.smem.size(ctx)).next_multiple_of(align);
                let gap = slice_1.offset.saturating_sub(end_0);
                if gap >= size {
                    return end_0;
                }
            }
            let last_slice = &live_slices[live_slices.len() - 1];
            (last_slice.offset + last_slice.smem.size(ctx)).next_multiple_of(align)
        }
    }

    /// Where an op sits: its block, its place in the walk, and the innermost loop enclosing it,
    /// whose every iteration runs it once where it sits directly in that loop's blocks.
    struct Place {
        block: Ptr<BasicBlock>,
        at: usize,
        looped: Option<Ptr<Operation>>,
    }

    /// What one walk of a kernel finds: its shared memories in the order they are declared, the
    /// innermost loop declaring each, where each is first used, and the frees and cube barriers.
    #[derive(Default)]
    struct Walk {
        shared_memories: Vec<(Value, MemoryResource)>,
        declared_in: HashMap<Value, Option<Ptr<Operation>>>,
        first_uses: HashMap<Value, (usize, Vec<Ptr<BasicBlock>>)>,
        frees: Vec<(Value, Place)>,
        barriers: Vec<Place>,
        ops: usize,
    }

    impl Walk {
        fn visit(&mut self, ctx: &Context, op: Ptr<Operation>) {
            self.ops += 1;
            let at = self.ops;
            let op_dyn = Operation::get_op_dyn(op, ctx);
            if let Some(declare) = op_dyn.downcast_ref::<DeclareVariableOp>()
                && declare.addr_space(ctx).0 == AddressSpace::Shared
            {
                let root_ptr = declare.get_result(ctx);
                let smem = MemoryResource {
                    address_space: AddressSpace::Shared,
                    value_ty: declare.value_ty(ctx).get_type(ctx),
                    alignment: declare.alignment(ctx).0,
                    root_ptr,
                };
                self.shared_memories.push((root_ptr, smem));
                let looped = op
                    .deref(ctx)
                    .get_parent_block()
                    .and_then(|block| innermost_loop(ctx, block));
                self.declared_in.insert(root_ptr, looped);
                return;
            }
            let parent = op.deref(ctx).get_parent_block();
            for operand in op.deref(ctx).operands() {
                let root = operand.get_root_ptr(ctx);
                if !self.first_uses.contains_key(&root)
                    && self
                        .shared_memories
                        .iter()
                        .any(|&(declared, _)| declared == root)
                {
                    let enclosing = parent
                        .into_iter()
                        .flat_map(|block| enclosing_blocks(ctx, block))
                        .collect();
                    self.first_uses.insert(root, (at, enclosing));
                }
            }
            let place = || {
                parent.map(|block| Place {
                    block,
                    at,
                    looped: innermost_loop(ctx, block),
                })
            };
            if Operation::is_op::<FreeOp>(op, ctx)
                && let Some(place) = place()
            {
                let memory = op.deref(ctx).get_operand(0).get_root_ptr(ctx);
                self.frees.push((memory, place));
            }
            if let Some(sync) = op_dyn.downcast_ref::<SyncOp>()
                && sync.scope(ctx).0 >= SyncScope::Cube
                && let Some(place) = place()
            {
                self.barriers.push(place);
            }
        }

        /// The memories freed for `root`: each freed, then a cube barrier passed, on every path to
        /// its first use, each once, or once an iteration of the loop declaring both, the freed
        /// memory first used again only past a cube barrier of the next iteration. Empty for a
        /// memory never used.
        fn released_to(&self, root: Value) -> Vec<Value> {
            let Some((used, enclosing)) = self.first_uses.get(&root) else {
                return Vec::new();
            };
            let runs_before_use =
                |place: &Place| enclosing.contains(&place.block) && place.at < *used;
            self.frees
                .iter()
                .filter(|(memory, free)| {
                    runs_before_use(free)
                        && self.barriers.iter().any(|barrier| {
                            runs_before_use(barrier)
                                && barrier.at > free.at
                                && barrier.looped == free.looped
                        })
                        && free.looped.is_none_or(|looped| {
                            self.declared_in(*memory) == Some(looped)
                                && self.declared_in(root) == Some(looped)
                                && self.met_before_first_use(*memory, looped)
                        })
                })
                .map(|&(memory, _)| memory)
                .collect()
        }

        /// The innermost loop declaring `memory`, if any does.
        fn declared_in(&self, memory: Value) -> Option<Ptr<Operation>> {
            self.declared_in.get(&memory).copied().flatten()
        }

        /// Whether a cube barrier run once an iteration of `looped` comes before `memory`'s first
        /// use, on every path to it: every unit is done with the iteration before.
        fn met_before_first_use(&self, memory: Value, looped: Ptr<Operation>) -> bool {
            let Some((used, enclosing)) = self.first_uses.get(&memory) else {
                return false;
            };
            self.barriers.iter().any(|barrier| {
                barrier.looped == Some(looped)
                    && enclosing.contains(&barrier.block)
                    && barrier.at < *used
            })
        }
    }

    /// `block` and the blocks enclosing it, innermost first.
    fn enclosing_blocks(
        ctx: &Context,
        block: Ptr<BasicBlock>,
    ) -> impl Iterator<Item = Ptr<BasicBlock>> + '_ {
        successors(Some(block), |block| {
            block
                .deref(ctx)
                .get_parent_op(ctx)
                .and_then(|op| op.deref(ctx).get_parent_block())
        })
    }

    /// The innermost loop enclosing `block`, whose iterations may run what it holds more than
    /// once.
    fn innermost_loop(ctx: &Context, block: Ptr<BasicBlock>) -> Option<Ptr<Operation>> {
        enclosing_blocks(ctx, block)
            .filter_map(|block| block.deref(ctx).get_parent_op(ctx))
            .find(|&op| {
                Operation::is_op::<RangeLoopOp>(op, ctx)
                    || Operation::is_op::<WhileOp>(op, ctx)
                    || Operation::is_op::<ForOp>(op, ctx)
                    || Operation::is_op::<ScfWhileOp>(op, ctx)
            })
    }
}

const INLINE_SEGMENT_COUNT: usize = 4;

#[derive(Default)]
enum RootMembers {
    #[default]
    Empty,
    Single(usize),
    Merged(Box<SparseBitSet>),
}

impl RootMembers {
    fn intersects(&self, live: &LazyBitSet) -> bool {
        let Some(live) = live.as_set() else {
            return false;
        };
        match self {
            Self::Empty => false,
            Self::Single(id) => live.contains(*id),
            Self::Merged(members) => !live.intersection(&**members).is_empty(),
        }
    }

    fn united(self, other: Self) -> Self {
        match (self, other) {
            (Self::Empty, rhs) => rhs,
            (lhs, Self::Empty) => lhs,
            (Self::Single(a), Self::Single(b)) if a == b => Self::Single(a),
            (Self::Single(a), Self::Single(b)) => Self::Merged(Box::new(bitset_of_two(a, b))),
            (Self::Merged(set), Self::Single(id)) | (Self::Single(id), Self::Merged(set)) => {
                Self::Merged(insert_into(set, id))
            }
            (Self::Merged(lhs), Self::Merged(rhs)) => Self::Merged(unite_bitsets(lhs, &rhs)),
        }
    }
}

fn bitset_of_two(first: usize, second: usize) -> SparseBitSet {
    let mut set = SparseBitSet::new();
    set.insert(first);
    set.insert(second);
    set
}

fn insert_into(mut set: Box<SparseBitSet>, id: usize) -> Box<SparseBitSet> {
    set.insert(id);
    set
}

fn unite_bitsets(mut lhs: Box<SparseBitSet>, rhs: &SparseBitSet) -> Box<SparseBitSet> {
    lhs.unite(rhs);
    lhs
}

enum SegmentLastUses {
    /// Inline `(segment_id, last_op_pos)` pairs for roots used in few segments: Keyed Usage.
    Small(SmallVec<[(usize, u32); INLINE_SEGMENT_COUNT]>),
    /// Map from segment id to last op position for roots used across many segments: Keyed Usage.
    Large(HashMap<usize, u32>),
}

impl Default for SegmentLastUses {
    fn default() -> Self {
        Self::Small(SmallVec::new())
    }
}

impl SegmentLastUses {
    fn len(&self) -> usize {
        match self {
            Self::Small(entries) => entries.len(),
            Self::Large(map) => map.len(),
        }
    }

    fn get(&self, seg_id: usize) -> Option<u32> {
        match self {
            Self::Small(entries) => entries
                .iter()
                .find_map(|&(id, pos)| (id == seg_id).then_some(pos)),
            Self::Large(map) => map.get(&seg_id).copied(),
        }
    }
}

fn record_segment_use(uses: &mut SegmentLastUses, seg_id: usize, pos: u32) {
    match uses {
        SegmentLastUses::Small(_) => record_segment_use_small(uses, seg_id, pos),
        SegmentLastUses::Large(map) => update_map_max(map, seg_id, pos),
    }
}

fn record_segment_use_small(uses: &mut SegmentLastUses, seg_id: usize, pos: u32) {
    let SegmentLastUses::Small(entries) = uses else {
        return;
    };
    if let Some((_, existing)) = entries.iter_mut().find(|(id, _)| *id == seg_id) {
        *existing = (*existing).max(pos);
        return;
    }
    let len = entries.len();
    if len < INLINE_SEGMENT_COUNT {
        entries.push((seg_id, pos));
        return;
    }
    let mut map: HashMap<usize, u32> = HashMap::with_capacity(len + 1);
    for &(id, p) in entries.iter() {
        map.insert(id, p);
    }
    map.insert(seg_id, pos);
    *uses = SegmentLastUses::Large(map);
}

fn merge_segment_uses(target: &mut SegmentLastUses, other: SegmentLastUses) {
    match other {
        SegmentLastUses::Small(entries) => record_segment_use_iter(target, entries),
        SegmentLastUses::Large(map) => record_segment_use_iter(target, map),
    }
}

fn record_segment_use_iter(
    target: &mut SegmentLastUses,
    entries: impl IntoIterator<Item = (usize, u32)>,
) {
    for (seg_id, pos) in entries {
        record_segment_use(target, seg_id, pos);
    }
}

fn update_map_max(map: &mut HashMap<usize, u32>, seg_id: usize, pos: u32) {
    map.entry(seg_id)
        .and_modify(|existing| *existing = (*existing).max(pos))
        .or_insert(pos);
}

#[derive(Default)]
struct RootClass {
    pub members: RootMembers,
    /// Last op position in each segment where any member of this class is used: Keyed Usage.
    pub segment_last_uses: SegmentLastUses,
}

impl RootClass {
    fn singleton(root_id: usize) -> Self {
        Self {
            members: RootMembers::Single(root_id),
            segment_last_uses: SegmentLastUses::default(),
        }
    }

    fn weight(&self) -> usize {
        self.segment_last_uses.len()
    }

    fn last_use_in(&self, seg_id: usize) -> Option<u32> {
        self.segment_last_uses.get(seg_id)
    }

    fn intersects(&self, live: &LazyBitSet) -> bool {
        self.members.intersects(live)
    }
}

fn absorb_root_class(target: &mut RootClass, other: RootClass) {
    target.members = core::mem::take(&mut target.members).united(other.members);
    merge_segment_uses(&mut target.segment_last_uses, other.segment_last_uses);
}

fn record_dirty_segment(dirty: &mut SmallSet<usize, 8>, seg_id: usize) {
    dirty.insert(seg_id);
}

/// Backward liveness of local promotable allocation root pointers.
///
/// # Assumptions
///
/// No operations are inserted, moved, or erased in the analyzed IR after [`PointerLiveness`] is
/// computed, and every query or update passes operations and values belonging to that IR.
///
/// # Guarantees
///
/// [`is_live_after`](Self::is_live_after) returns `true` whenever a reachable operation after `op`
/// may access `ptr`'s root allocation, and conservatively returns `true` for untracked pointers or
/// unreachable blocks.
pub struct PointerLiveness {
    root: Ptr<Operation>,
    solver: DataflowSolver,
    /// Maps each promotable root value to its active class (`Some`), or `None` once all its uses
    /// have been merged into another root: Keyed Usage.
    root_classes: HashMap<Value, Option<usize>>,
    /// Original promotable root value indexed by dense solver root id: Position Usage.
    root_values: Vec<Value>,
    /// Per-class liveness metadata indexed by class id: Position Usage.
    classes: Vec<RootClass>,
    has_roots: bool,
}

impl PointerLiveness {
    /// Returns whether `ptr`'s root allocation is live immediately after `op`.
    pub fn is_live_after(&self, ctx: &Context, op: Ptr<Operation>, ptr: Value) -> bool {
        if !self.has_roots {
            return true;
        }
        let Some(&class_slot) = self.root_classes.get(&ptr.get_root_ptr(ctx)) else {
            return true;
        };
        let Some(class_id) = class_slot else {
            return false;
        };
        let class = &self.classes[class_id];
        let analysis = self
            .solver
            .get_analysis::<PointerLivenessAnalysis>()
            .expect("PointerLivenessAnalysis should be loaded");

        let exit_point = match analysis.op_position(op) {
            Some((seg_id, pos)) => {
                match Self::segment_exit_if_not_used_after(analysis, class, seg_id, pos) {
                    Some(exit) => exit,
                    None => return true,
                }
            }
            None => ProgramPoint::after_op(ctx, op),
        };

        let Some(liveness) = self.solver.lookup_state::<LivenessLattice>(exit_point) else {
            return true;
        };
        class.intersects(&liveness.deref().value().0)
    }

    /// Updates liveness in constant amortized time after replacing all uses of `replaced` with
    /// `replacement`.
    ///
    /// # Assumptions
    ///
    /// `replaced` is a root pointer (`replaced == replaced.get_root_ptr(ctx)`) whose every use in
    /// the analyzed IR has been replaced with `replacement`.
    ///
    /// # Guarantees
    ///
    /// Subsequent [`is_live_after`](Self::is_live_after) queries for `replacement` include all
    /// uses formerly attributed to `replaced`, and queries for a tracked `replaced` root return
    /// `false`.
    ///
    /// # Panics
    ///
    /// Panics if `replaced` is not a root pointer (`replaced != replaced.get_root_ptr(ctx)`).
    pub fn merge_replaced_root(&mut self, ctx: &Context, replaced: Value, replacement: Value) {
        if !self.has_roots {
            return;
        }
        assert_eq!(
            replaced,
            replaced.get_root_ptr(ctx),
            "replaced pointer should be a root pointer"
        );
        let replacement_root = replacement.get_root_ptr(ctx);
        if replaced == replacement_root {
            return;
        }
        let Some(replaced_slot) = self.root_classes.get(&replaced).copied() else {
            self.root_classes.remove(&replacement_root);
            return;
        };
        let Some(replaced_class) = replaced_slot else {
            return;
        };
        let Some(replacement_slot) = self.root_classes.get(&replacement_root).copied() else {
            self.root_classes.insert(replaced, None);
            return;
        };
        let Some(replacement_class) = replacement_slot else {
            self.root_classes
                .insert(replacement_root, Some(replaced_class));
            self.root_classes.insert(replaced, None);
            return;
        };
        if replaced_class == replacement_class {
            self.root_classes.insert(replaced, None);
            return;
        }

        let (winner, loser) = match self.classes[replacement_class].weight()
            >= self.classes[replaced_class].weight()
        {
            true => (replacement_class, replaced_class),
            false => (replaced_class, replacement_class),
        };
        let loser_class = core::mem::take(&mut self.classes[loser]);
        absorb_root_class(&mut self.classes[winner], loser_class);
        self.root_classes.insert(replacement_root, Some(winner));
        self.root_classes.insert(replaced, None);
    }

    /// Recomputes liveness incrementally for segments and barrier operations containing
    /// `changed_ops`.
    ///
    /// # Assumptions
    ///
    /// Every operation whose local pointer operands were modified since the last update is
    /// included in `changed_ops`.
    ///
    /// # Guarantees
    ///
    /// Subsequent [`is_live_after`](Self::is_live_after) queries reflect all pointer uses added in
    /// `changed_ops` across intra-segment positions, branches, and loops.
    pub fn update_in_place(
        &mut self,
        ctx: &Context,
        changed_ops: impl IntoIterator<Item = Ptr<Operation>>,
    ) {
        if !self.has_roots {
            return;
        }
        let analysis_id = self.solver.analysis_id::<PointerLivenessAnalysis>();
        let mut dirty_segments = SmallSet::<usize, 8>::new();
        let mut work_items = Vec::<SolverWorkItem>::new();

        {
            let analysis = self
                .solver
                .get_analysis::<PointerLivenessAnalysis>()
                .expect("PointerLivenessAnalysis should be loaded");
            for op in changed_ops {
                match analysis.op_position(op) {
                    Some((seg_id, _)) => record_dirty_segment(&mut dirty_segments, seg_id),
                    None => work_items.push((ProgramPoint::before_op(ctx, op), analysis_id)),
                }
            }
        }

        for seg_id in dirty_segments {
            let (start, updated) = {
                let analysis = self
                    .solver
                    .get_analysis::<PointerLivenessAnalysis>()
                    .expect("PointerLivenessAnalysis should be loaded");
                analysis.refresh_segment(ctx, seg_id)
            };
            for (root_id, pos) in updated {
                if let Some(class_id) = self
                    .root_classes
                    .get(&self.root_values[root_id])
                    .copied()
                    .flatten()
                {
                    record_segment_use(&mut self.classes[class_id].segment_last_uses, seg_id, pos);
                }
            }
            work_items.push((start, analysis_id));
        }

        self.solver
            .recompute_from_program_points(ctx, self.root, work_items)
            .expect("PointerLiveness recomputation should succeed");
    }
}

impl PointerLiveness {
    fn segment_exit_if_not_used_after(
        analysis: &PointerLivenessAnalysis,
        class: &RootClass,
        seg_id: usize,
        pos: u32,
    ) -> Option<ProgramPoint> {
        let (end, last_unknown) = analysis.segment_exit_and_last_unknown(seg_id);
        let used_later = last_unknown.is_some_and(|last| last > pos)
            || class.last_use_in(seg_id).is_some_and(|last| last > pos);
        match used_later {
            true => None,
            false => Some(end),
        }
    }
}

fn has_promotable_alloc(ctx: &Context, op: Ptr<Operation>) -> bool {
    if op
        .cast::<dyn PromotableAllocationInterface>(ctx)
        .is_some_and(|alloc| !alloc.alloc_info(ctx).is_empty())
    {
        return true;
    }
    for region in op.deref(ctx).regions() {
        for block in region.deref(ctx).iter(ctx) {
            for child in block.deref(ctx).iter(ctx) {
                if has_promotable_alloc(ctx, child) {
                    return true;
                }
            }
        }
    }
    false
}

#[pass_name]
impl Analysis for PointerLiveness {
    fn compute(op: Ptr<Operation>, ctx: &Context, _: &mut AnalysisManager) -> Result<Self>
    where
        Self: Sized,
    {
        let mut solver = DataflowSolver::new(SolverConfig {
            is_interprocedural: false,
        });
        if !has_promotable_alloc(ctx, op) {
            return Ok(Self {
                root: op,
                solver,
                root_classes: HashMap::new(),
                root_values: Vec::new(),
                classes: Vec::new(),
                has_roots: false,
            });
        }

        solver.load(DeadCodeAnalysis::default());
        solver.initialize_and_run(ctx, op)?;
        solver.load(PointerLivenessAnalysis::default());
        solver.initialize_filtered_and_run(ctx, op, |analysis| {
            analysis.is::<PointerLivenessAnalysis>()
        })?;

        let (root_classes, root_values, classes) = {
            let analysis = solver
                .get_analysis::<PointerLivenessAnalysis>()
                .expect("PointerLivenessAnalysis should be loaded");
            let root_values = analysis.root_values().to_vec();
            let root_count = root_values.len();
            let mut root_classes = HashMap::with_capacity(root_count);
            let mut classes = (0..root_count)
                .map(RootClass::singleton)
                .collect::<Vec<_>>();
            for (root_id, &val) in root_values.iter().enumerate() {
                root_classes.insert(val, Some(root_id));
            }
            analysis.drain_segment_last_uses(|seg_id, root_id, pos| {
                record_segment_use(&mut classes[root_id].segment_last_uses, seg_id, pos);
            });
            (root_classes, root_values, classes)
        };

        Ok(Self {
            root: op,
            solver,
            root_classes,
            root_values,
            classes,
            has_roots: true,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pliron::{
        irfmt::parsers::spaced, operation::verify_operation, parsable::parse_from_str,
        result::ExpectOk,
    };

    fn parse_func(ctx: &mut Context, input: &str) -> Result<Ptr<Operation>> {
        let root = parse_from_str(spaced(Operation::top_level_parser()), ctx, input).expect_ok(ctx);
        verify_operation(root, ctx)?;
        Ok(root)
    }

    #[test]
    #[should_panic(expected = "replaced pointer should be a root pointer")]
    fn merge_replaced_root_panics_for_non_root_alias() {
        let input = r#"
          builtin.func @f: builtin.function <() -> (cube.index)> [] {
            ^entry():
              a = memory.declare_variable cube.index Local, align = 4, init = cube.index 1;
              b = memory.declare_variable cube.index Local, align = 4, init = cube.index 2;
              alias = cube.copy (b) [] []: <(cube.ptr <cube.index, Local>) -> (cube.ptr <cube.index, Local>)>;
              vb = memory.load (alias) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              branch.return vb
          }
        "#;
        let ctx = &mut Context::new();
        let root = parse_func(ctx, input).expect("IR should parse");
        let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
        let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
        let a = ops[0].deref(ctx).get_result(0);
        let alias = ops[2].deref(ctx).get_result(0);

        let mut liveness =
            PointerLiveness::compute(root, ctx, &mut AnalysisManager::default()).unwrap();
        liveness.merge_replaced_root(ctx, alias, a);
    }

    #[test]
    fn merge_replaced_root_with_untracked_root_marks_replacement_conservatively_live() -> Result<()>
    {
        let input = r#"
          builtin.func @f: builtin.function <(cube.ptr <cube.index, Local>) -> (cube.index)> [] {
            ^entry(ext: cube.ptr <cube.index, Local>):
              a = memory.declare_variable cube.index Local, align = 4, init = cube.index 1;
              va = memory.load (a) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              branch.return va
          }
        "#;
        let ctx = &mut Context::new();
        let root = parse_func(ctx, input)?;
        let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
        let ext = entry.deref(ctx).get_argument(0);
        let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
        let a = ops[0].deref(ctx).get_result(0);
        let load_a = ops[1];

        let mut liveness = PointerLiveness::compute(root, ctx, &mut AnalysisManager::default())?;
        assert!(!liveness.is_live_after(ctx, load_a, a));

        liveness.merge_replaced_root(ctx, ext, a);
        assert!(liveness.is_live_after(ctx, load_a, a));
        Ok(())
    }

    #[test]
    fn merge_replaced_root_absorbs_larger_replaced_class_across_many_segments() -> Result<()> {
        let input = r#"
          builtin.func @f: builtin.function <(cube.bool, cube.index) -> (cube.index)> [] {
            ^entry(cond: cube.bool, x: cube.index):
              a = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
              b = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
              va = memory.load (a) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              memory.store (b, va) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
              r0 = scf.if cond : cube.index then { ^t0(): branch.yield (x) } else { ^e0(): branch.yield (x) };
              vb0 = memory.load (b) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              r1 = scf.if cond : cube.index then { ^t1(): branch.yield (vb0) } else { ^e1(): branch.yield (r0) };
              vb1 = memory.load (b) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              r2 = scf.if cond : cube.index then { ^t2(): branch.yield (vb1) } else { ^e2(): branch.yield (r1) };
              vb2 = memory.load (b) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              r3 = scf.if cond : cube.index then { ^t3(): branch.yield (vb2) } else { ^e3(): branch.yield (r2) };
              vb3 = memory.load (b) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              r4 = scf.if cond : cube.index then { ^t4(): branch.yield (vb3) } else { ^e4(): branch.yield (r3) };
              vb4 = memory.load (b) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              sum = math.i_add (r4, vb4) [] []: <(cube.index, cube.index) -> (cube.index)>;
              branch.return sum
          }
        "#;
        let ctx = &mut Context::new();
        let root = parse_func(ctx, input)?;
        let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
        let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
        let a = ops[0].deref(ctx).get_result(0);
        let b = ops[1].deref(ctx).get_result(0);
        let if_r3 = ops[10];
        let load_vb4 = ops[13];

        let mut liveness = PointerLiveness::compute(root, ctx, &mut AnalysisManager::default())?;
        assert!(!liveness.is_live_after(ctx, if_r3, a));

        b.replace_all_uses_with(ctx, &a);
        liveness.merge_replaced_root(ctx, b, a);
        assert!(liveness.is_live_after(ctx, if_r3, a));
        assert!(!liveness.is_live_after(ctx, load_vb4, a));
        assert!(!liveness.is_live_after(ctx, if_r3, b));
        Ok(())
    }
}
