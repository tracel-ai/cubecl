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

const INLINE_SEGMENT_CAPACITY: usize = 4;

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

    fn unite(&mut self, other: Self) {
        match (core::mem::take(self), other) {
            (Self::Empty, rhs) => *self = rhs,
            (lhs, Self::Empty) => *self = lhs,
            (Self::Single(a), Self::Single(b)) if a == b => *self = Self::Single(a),
            (Self::Single(a), Self::Single(b)) => {
                *self = Self::Merged(Box::new(bitset_of_two(a, b)))
            }
            (Self::Merged(set), Self::Single(id)) | (Self::Single(id), Self::Merged(set)) => {
                *self = Self::Merged(insert_into(set, id))
            }
            (Self::Merged(lhs), Self::Merged(rhs)) => {
                *self = Self::Merged(unite_bitsets(lhs, &rhs))
            }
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
    Small(SmallVec<[(usize, u32); INLINE_SEGMENT_CAPACITY]>),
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

    fn update_max(&mut self, seg_id: usize, pos: u32) {
        match self {
            Self::Small(_) => self.update_max_small(seg_id, pos),
            Self::Large(map) => update_map_max(map, seg_id, pos),
        }
    }

    fn update_max_small(&mut self, seg_id: usize, pos: u32) {
        if let Self::Small(entries) = self {
            if let Some((_, existing)) = entries.iter_mut().find(|(id, _)| *id == seg_id) {
                *existing = (*existing).max(pos);
                return;
            }
            let len = entries.len();
            if len < INLINE_SEGMENT_CAPACITY {
                entries.push((seg_id, pos));
                return;
            }
            let mut map: HashMap<usize, u32> = HashMap::with_capacity(len + 1);
            for &(id, p) in entries.iter() {
                map.insert(id, p);
            }
            map.insert(seg_id, pos);
            *self = Self::Large(map);
        }
    }

    fn merge_max(&mut self, other: Self) {
        match other {
            Self::Small(entries) => {
                for (seg_id, pos) in entries {
                    self.update_max(seg_id, pos);
                }
            }
            Self::Large(map) => {
                for (seg_id, pos) in map {
                    self.update_max(seg_id, pos);
                }
            }
        }
    }
}

fn update_map_max(map: &mut HashMap<usize, u32>, seg_id: usize, pos: u32) {
    map.entry(seg_id)
        .and_modify(|existing| *existing = (*existing).max(pos))
        .or_insert(pos);
}

#[derive(Default)]
struct RootClass {
    members: RootMembers,
    /// Last op position in each segment where any member of this class is used: Keyed Usage.
    segment_last_uses: SegmentLastUses,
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

    fn absorb(&mut self, other: Self) {
        self.members.unite(other.members);
        self.segment_last_uses.merge_max(other.segment_last_uses);
    }
}

/// Backward liveness of local promotable allocation root pointers.
///
/// # Guarantees
///
/// [`is_live_after`](Self::is_live_after) returns `true` whenever a reachable op after `op` may
/// access `ptr`'s root allocation, and conservatively returns `true` for untracked pointers or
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
        let index = analysis.segment_index.borrow();

        let exit_point = match index.op_positions.get(&op) {
            Some(&(seg_id, pos)) => {
                let seg = &index.segments[seg_id];
                if seg.last_unknown.is_some_and(|last| last > pos)
                    || class.last_use_in(seg_id).is_some_and(|last| last > pos)
                {
                    return true;
                }
                seg.end
            }
            None => ProgramPoint::after_op(ctx, op),
        };
        drop(index);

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
    /// Every use of `replaced` in the analyzed IR has been replaced with `replacement`, and no
    /// operations were inserted, moved, or erased since this analysis was computed.
    ///
    /// # Guarantees
    ///
    /// Subsequent [`is_live_after`](Self::is_live_after) queries for `replacement` include all
    /// uses formerly attributed to `replaced`.
    pub fn merge_replaced_root(&mut self, ctx: &Context, replaced: Value, replacement: Value) {
        if !self.has_roots {
            return;
        }
        let replaced_root = replaced.get_root_ptr(ctx);
        let replacement_root = replacement.get_root_ptr(ctx);
        if replaced_root == replacement_root {
            return;
        }
        let Some(replaced_slot) = self.root_classes.get(&replaced_root).copied() else {
            self.root_classes.remove(&replacement_root);
            return;
        };
        let Some(replaced_class) = replaced_slot else {
            return;
        };
        let Some(replacement_slot) = self.root_classes.get(&replacement_root).copied() else {
            self.root_classes.insert(replaced_root, None);
            return;
        };
        let Some(replacement_class) = replacement_slot else {
            self.root_classes
                .insert(replacement_root, Some(replaced_class));
            self.root_classes.insert(replaced_root, None);
            return;
        };
        if replaced_class == replacement_class {
            self.root_classes.insert(replaced_root, None);
            return;
        }

        let (winner, loser) = match self.classes[replacement_class].weight()
            >= self.classes[replaced_class].weight()
        {
            true => (replacement_class, replaced_class),
            false => (replaced_class, replacement_class),
        };
        let loser_class = core::mem::take(&mut self.classes[loser]);
        self.classes[winner].absorb(loser_class);
        self.root_classes.insert(replacement_root, Some(winner));
        self.root_classes.insert(replaced_root, None);
    }

    /// Recomputes liveness incrementally for segments and barrier operations containing
    /// `changed_ops`.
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
            let index = analysis.segment_index.borrow();
            for op in changed_ops {
                match index.op_positions.get(&op) {
                    Some(&(seg_id, _)) => {
                        dirty_segments.insert(seg_id);
                    }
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
                    self.classes[class_id]
                        .segment_last_uses
                        .update_max(seg_id, pos);
                }
            }
            work_items.push((start, analysis_id));
        }

        self.solver
            .recompute_from_program_points(ctx, self.root, work_items)
            .expect("PointerLiveness recomputation should succeed");
    }
}

fn has_promotable_alloc(ctx: &Context, op: Ptr<Operation>) -> bool {
    if op.impls::<dyn PromotableAllocationInterface>(ctx) {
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
        let mut solver = DataflowSolver::new(SolverConfig::default());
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
            let root_count = analysis.roots.len();
            let mut root_classes = HashMap::with_capacity(root_count);
            let mut root_values = Vec::new();
            let mut classes = (0..root_count)
                .map(RootClass::singleton)
                .collect::<Vec<_>>();
            let mut ordered = Vec::with_capacity(root_count);
            for (&val, &root_id) in &analysis.roots {
                root_classes.insert(val, Some(root_id));
                ordered.push((root_id, val));
            }
            ordered.sort_unstable_by_key(|&(root_id, _)| root_id);
            root_values.extend(ordered.into_iter().map(|(_, val)| val));

            let mut index = analysis.segment_index.borrow_mut();
            for (seg_id, seg) in index.segments.iter_mut().enumerate() {
                for (root_id, pos) in seg.last_uses.drain() {
                    classes[root_id].segment_last_uses.update_max(seg_id, pos);
                }
            }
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
