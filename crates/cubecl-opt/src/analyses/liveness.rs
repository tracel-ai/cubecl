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

    fn for_segment(&self, seg_id: usize) -> Option<u32> {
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
    match entries.iter_mut().find(|(id, _)| *id == seg_id) {
        Some((_, existing)) => *existing = (*existing).max(pos),
        None => push_or_promote_segment_use(uses, seg_id, pos),
    }
}

fn push_or_promote_segment_use(uses: &mut SegmentLastUses, seg_id: usize, pos: u32) {
    let SegmentLastUses::Small(entries) = uses else {
        return;
    };
    match entries.len() < INLINE_SEGMENT_COUNT {
        true => entries.push((seg_id, pos)),
        false => promote_segment_uses(uses, seg_id, pos),
    }
}

fn promote_segment_uses(uses: &mut SegmentLastUses, seg_id: usize, pos: u32) {
    let SegmentLastUses::Small(entries) = uses else {
        return;
    };
    let mut map: HashMap<usize, u32> = HashMap::with_capacity(entries.len() + 1);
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
    fn for_root(root_id: usize) -> Self {
        Self {
            members: RootMembers::Single(root_id),
            segment_last_uses: SegmentLastUses::default(),
        }
    }

    fn weight(&self) -> usize {
        self.segment_last_uses.len()
    }

    fn last_use_in_segment(&self, seg_id: usize) -> Option<u32> {
        self.segment_last_uses.for_segment(seg_id)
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

struct RootLivenessTracker {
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

impl RootLivenessTracker {
    pub fn compute(op: Ptr<Operation>, ctx: &Context) -> Result<Self> {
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
            let mut classes = (0..root_count).map(RootClass::for_root).collect::<Vec<_>>();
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

    pub fn track_replaced_root(&mut self, ctx: &Context, replaced: Value, replacement: Value) {
        assert_eq!(
            replaced,
            replaced.get_root_ptr(ctx),
            "replaced pointer should be a root pointer"
        );
        if !self.has_roots {
            return;
        }
        let replacement_root = replacement.get_root_ptr(ctx);
        if replaced == replacement_root {
            return;
        }
        let replaced_slot = self.root_classes.get(&replaced).copied();
        let replacement_slot = self.root_classes.get(&replacement_root).copied();
        match (replaced_slot, replacement_slot) {
            (None, _) => self.invalidate_root(replacement_root),
            (Some(None), _) => {}
            (Some(Some(_)), None) => self.invalidate_other_roots(replaced),
            (Some(Some(replaced_class)), Some(None)) => {
                self.reassign_class(replaced, replacement_root, replaced_class)
            }
            (Some(Some(replaced_class)), Some(Some(replacement_class))) => self
                .merge_active_classes(
                    replaced,
                    replacement_root,
                    replaced_class,
                    replacement_class,
                ),
        }
    }

    pub fn track_in_place_update(
        &mut self,
        ctx: &Context,
        changed_ops: impl IntoIterator<Item = Ptr<Operation>>,
    ) {
        if !self.has_roots {
            return;
        }
        let analysis_id = self.solver.analysis_id::<PointerLivenessAnalysis>();
        let (dirty_segments, mut work_items) =
            self.collect_dirty_points(ctx, changed_ops, analysis_id);
        self.refresh_dirty_segments(ctx, dirty_segments, analysis_id, &mut work_items);
        self.solver
            .recompute_from_program_points(ctx, self.root, work_items)
            .expect("PointerLiveness recomputation should succeed");
    }
}

impl RootLivenessTracker {
    /// Returns the segment exit point when neither an unknown pointer nor `class` is used after
    /// `pos` in `seg_id`, or `None` when a later use in the segment makes `class` live.
    ///
    /// # Assumptions
    ///
    /// `seg_id` is a valid segment id for `analysis`.
    fn segment_exit_if_not_used_after(
        analysis: &PointerLivenessAnalysis,
        class: &RootClass,
        seg_id: usize,
        pos: u32,
    ) -> Option<ProgramPoint> {
        let (end, last_unknown) = analysis.segment_exit_and_last_unknown(seg_id);
        let used_later = last_unknown.is_some_and(|last| last > pos)
            || class
                .last_use_in_segment(seg_id)
                .is_some_and(|last| last > pos);
        match used_later {
            true => None,
            false => Some(end),
        }
    }

    fn invalidate_root(&mut self, root: Value) {
        self.root_classes.remove(&root);
    }

    fn invalidate_other_roots(&mut self, dead_root: Value) {
        self.root_classes.retain(|&root, _| root == dead_root);
        self.root_classes.insert(dead_root, None);
        self.classes.clear();
    }

    fn reassign_class(&mut self, replaced: Value, replacement_root: Value, class_id: usize) {
        self.root_classes.insert(replacement_root, Some(class_id));
        self.root_classes.insert(replaced, None);
    }

    /// Merges two distinct active root classes using small-to-large union.
    ///
    /// # Assumptions
    ///
    /// `replaced != replacement_root`, and `replaced_class` and `replacement_class` are distinct
    /// valid indices into `self.classes`.
    fn merge_active_classes(
        &mut self,
        replaced: Value,
        replacement_root: Value,
        replaced_class: usize,
        replacement_class: usize,
    ) {
        debug_assert_ne!(
            replaced_class, replacement_class,
            "distinct active roots should own distinct classes"
        );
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

    fn collect_dirty_points(
        &self,
        ctx: &Context,
        changed_ops: impl IntoIterator<Item = Ptr<Operation>>,
        analysis_id: crate::analyses::dataflow_solver::AnalysisId,
    ) -> (SmallSet<usize, 8>, Vec<SolverWorkItem>) {
        let mut dirty_segments = SmallSet::<usize, 8>::new();
        let mut work_items = Vec::<SolverWorkItem>::new();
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
        (dirty_segments, work_items)
    }

    fn refresh_dirty_segments(
        &mut self,
        ctx: &Context,
        dirty_segments: SmallSet<usize, 8>,
        analysis_id: crate::analyses::dataflow_solver::AnalysisId,
        work_items: &mut Vec<SolverWorkItem>,
    ) {
        for seg_id in dirty_segments {
            let (start, updated) = {
                let analysis = self
                    .solver
                    .get_analysis::<PointerLivenessAnalysis>()
                    .expect("PointerLivenessAnalysis should be loaded");
                analysis.scan_segment_refresh(ctx, seg_id)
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
    }
}

/// Backward liveness of local promotable allocation root pointers.
///
/// # Assumptions
///
/// The analyzed IR keeps its operations and control-flow structure unchanged after
/// [`PointerLiveness`] is computed, and every query or update passes operations and values
/// belonging to that IR.
pub struct PointerLiveness {
    tracker: RootLivenessTracker,
}

impl PointerLiveness {
    /// Returns whether `ptr`'s root allocation is live immediately after `op`.
    ///
    /// # Guarantees
    ///
    /// Returns `true` whenever a reachable operation after `op` may access `ptr`'s root
    /// allocation, and conservatively returns `true` for untracked pointers or unmerged roots in
    /// unreachable blocks.
    ///
    /// # Panics
    ///
    /// Panics if `op` or `ptr` does not belong to `ctx`, violating [`PointerLiveness`]'s
    /// IR-ownership assumption.
    pub fn is_live_after(&self, ctx: &Context, op: Ptr<Operation>, ptr: Value) -> bool {
        self.tracker.is_live_after(ctx, op, ptr)
    }

    /// Updates liveness in amortized logarithmic time after replacing all uses of `replaced` with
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
    /// uses formerly attributed to `replaced`, queries for a tracked `replaced` root return
    /// `false`, and replacing a tracked root with an untracked pointer conservatively marks all
    /// other roots live.
    ///
    /// # Panics
    ///
    /// Panics if `replaced` is not a root pointer (`replaced != replaced.get_root_ptr(ctx)`).
    pub fn merge_replaced_root(&mut self, ctx: &Context, replaced: Value, replacement: Value) {
        self.tracker.track_replaced_root(ctx, replaced, replacement);
    }

    /// Recomputes liveness incrementally for segments and barrier operations containing
    /// `changed_ops`.
    ///
    /// # Assumptions
    ///
    /// Every operation whose local pointer operands or resolved root pointers changed since the
    /// last update is included in `changed_ops`.
    ///
    /// # Guarantees
    ///
    /// Subsequent [`is_live_after`](Self::is_live_after) queries reflect all pointer uses added in
    /// `changed_ops` across intra-segment positions, branches, and loops.
    ///
    /// # Panics
    ///
    /// Panics if any operation in `changed_ops` does not belong to the analyzed IR or if
    /// incremental recomputation fails after a violated IR-immutability assumption.
    pub fn update_in_place(
        &mut self,
        ctx: &Context,
        changed_ops: impl IntoIterator<Item = Ptr<Operation>>,
    ) {
        self.tracker.track_in_place_update(ctx, changed_ops);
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
        Ok(Self {
            tracker: RootLivenessTracker::compute(op, ctx)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyses::slices::get_value_transitive_users;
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
    fn straight_line_liveness_distinguishes_before_and_after_last_use() -> Result<()> {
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
        let root = parse_func(ctx, input)?;
        let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
        let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
        let a = ops[0].deref(ctx).get_result(0);
        let b = ops[1].deref(ctx).get_result(0);
        let store_a = ops[2];
        let load_a = ops[3];
        let store_b = ops[4];
        let load_b = ops[5];

        let liveness = PointerLiveness::compute(root, ctx, &mut AnalysisManager::default())?;
        assert!(liveness.is_live_after(ctx, store_a, a));
        assert!(!liveness.is_live_after(ctx, load_a, a));
        assert!(liveness.is_live_after(ctx, load_a, b));
        assert!(liveness.is_live_after(ctx, store_b, b));
        assert!(!liveness.is_live_after(ctx, load_b, b));
        Ok(())
    }

    #[test]
    fn scf_if_propagates_post_branch_liveness() -> Result<()> {
        let input = r#"
          builtin.func @f: builtin.function <(cube.bool, cube.index) -> (cube.index)> [] {
            ^entry(cond: cube.bool, x: cube.index):
              c = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
              memory.store (c, x) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
              r = scf.if cond : cube.index then {
                ^then():
                  branch.yield (x)
              } else {
                ^else():
                  branch.yield (x)
              };
              vc = memory.load (c) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              sum = math.i_add (r, vc) [] []: <(cube.index, cube.index) -> (cube.index)>;
              branch.return sum
          }
        "#;

        let ctx = &mut Context::new();
        let root = parse_func(ctx, input)?;
        let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
        let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
        let c = ops[0].deref(ctx).get_result(0);
        let if_op = ops[2];
        let then_block = if_op
            .deref(ctx)
            .get_region(0)
            .deref(ctx)
            .get_head()
            .unwrap();
        let then_yield = then_block.deref(ctx).iter(ctx).next().unwrap();

        let liveness = PointerLiveness::compute(root, ctx, &mut AnalysisManager::default())?;
        assert!(liveness.is_live_after(ctx, then_yield, c));
        assert!(liveness.is_live_after(ctx, if_op, c));
        Ok(())
    }

    #[test]
    fn scf_if_does_not_leak_liveness_between_arms() -> Result<()> {
        let input = r#"
          builtin.func @f: builtin.function <(cube.bool, cube.index) -> (cube.index)> [] {
            ^entry(cond: cube.bool, x: cube.index):
              a = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
              b = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
              memory.store (a, x) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
              r = scf.if cond : cube.index then {
                ^then():
                  va = memory.load (a) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
                  memory.store (b, va) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
                  vb = memory.load (b) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
                  branch.yield (vb)
              } else {
                ^else():
                  va_else = memory.load (a) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
                  branch.yield (va_else)
              };
              branch.return r
          }
        "#;

        let ctx = &mut Context::new();
        let root = parse_func(ctx, input)?;
        let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
        let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
        let a = ops[0].deref(ctx).get_result(0);
        let if_op = ops[3];
        let then_block = if_op
            .deref(ctx)
            .get_region(0)
            .deref(ctx)
            .get_head()
            .unwrap();
        let then_load_a = then_block.deref(ctx).iter(ctx).next().unwrap();

        let liveness = PointerLiveness::compute(root, ctx, &mut AnalysisManager::default())?;
        assert!(!liveness.is_live_after(ctx, then_load_a, a));
        assert!(!liveness.is_live_after(ctx, if_op, a));
        Ok(())
    }

    #[test]
    fn scf_for_keeps_loop_carried_source_live_across_iterations() -> Result<()> {
        let input = r#"
          builtin.func @f: builtin.function <(cube.index, cube.index, cube.index) -> (cube.index)> [] {
            ^entry(start: cube.index, end: cube.index, step: cube.index):
              a = memory.declare_variable cube.index Local, align = 4, init = cube.index 7;
              b = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
              scf.for start to end step step iter_args() {
                ^body(i: cube.index):
                  va = memory.load (a) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
                  memory.store (b, va) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
                  memory.store (b, i) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
                  branch.yield ()
              };
              vb = memory.load (b) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              branch.return vb
          }
        "#;

        let ctx = &mut Context::new();
        let root = parse_func(ctx, input)?;
        let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
        let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
        let a = ops[0].deref(ctx).get_result(0);
        let for_op = ops[2];
        let body = for_op
            .deref(ctx)
            .get_region(0)
            .deref(ctx)
            .get_head()
            .unwrap();
        let load_a = body.deref(ctx).iter(ctx).next().unwrap();

        let liveness = PointerLiveness::compute(root, ctx, &mut AnalysisManager::default())?;
        assert!(liveness.is_live_after(ctx, load_a, a));
        Ok(())
    }

    #[test]
    fn scf_while_keeps_condition_pointer_live_across_body() -> Result<()> {
        let input = r#"
          builtin.func @f: builtin.function <(cube.bool, cube.index) -> (cube.index)> [] {
            ^entry(cond: cube.bool, x: cube.index):
              a = memory.declare_variable cube.index Local, align = 4, init = cube.index 1;
              b = memory.declare_variable cube.index Local, align = 4, init = cube.index 2;
              y = scf.while x : cube.index {
                ^before(v: cube.index):
                  va = memory.load (a) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
                  sum = math.i_add (v, va) [] []: <(cube.index, cube.index) -> (cube.index)>;
                  branch.condition (cond, sum)
              } do {
                ^after(v2: cube.index):
                  memory.store (b, v2) [] []: <(cube.ptr <cube.index, Local>, cube.index) -> ()>;
                  vb = memory.load (b) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
                  branch.yield (vb)
              };
              branch.return y
          }
        "#;

        let ctx = &mut Context::new();
        let root = parse_func(ctx, input)?;
        let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
        let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
        let a = ops[0].deref(ctx).get_result(0);
        let while_op = ops[2];
        let after_block = while_op
            .deref(ctx)
            .get_region(1)
            .deref(ctx)
            .get_head()
            .unwrap();
        let after_store_b = after_block.deref(ctx).iter(ctx).next().unwrap();

        let liveness = PointerLiveness::compute(root, ctx, &mut AnalysisManager::default())?;
        assert!(liveness.is_live_after(ctx, after_store_b, a));
        Ok(())
    }

    #[test]
    fn shared_only_function_stays_conservatively_live() -> Result<()> {
        let input = r#"
          builtin.func @f: builtin.function <(cube.index) -> (cube.index)> [] {
            ^entry(x: cube.index):
              s = memory.declare_variable cube.index Shared, align = 4, init = ;
              memory.store (s, x) [] []: <(cube.ptr <cube.index, Shared>, cube.index) -> ()>;
              vs = memory.load (s) [] []: <(cube.ptr <cube.index, Shared>) -> (cube.index)>;
              branch.return vs
          }
        "#;

        let ctx = &mut Context::new();
        let root = parse_func(ctx, input)?;
        let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
        let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
        let shared = ops[0].deref(ctx).get_result(0);
        let load_shared = ops[2];

        let liveness = PointerLiveness::compute(root, ctx, &mut AnalysisManager::default())?;
        assert!(liveness.is_live_after(ctx, load_shared, shared));
        Ok(())
    }

    #[test]
    fn unreachable_block_reports_conservative_liveness() -> Result<()> {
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
        let root = parse_func(ctx, input)?;
        let mut blocks = root.deref(ctx).get_region(0).deref(ctx).iter(ctx);
        let _entry = blocks.next().unwrap();
        let dead = blocks.next().unwrap();
        let dead_ops: Vec<Ptr<Operation>> = dead.deref(ctx).iter(ctx).collect();
        let b = dead_ops[0].deref(ctx).get_result(0);
        let dead_load = dead_ops[1];

        let liveness = PointerLiveness::compute(root, ctx, &mut AnalysisManager::default())?;
        assert!(liveness.is_live_after(ctx, dead_load, b));
        Ok(())
    }

    #[test]
    fn unknown_local_pointer_marks_all_roots_live_before_its_use() -> Result<()> {
        let input = r#"
          builtin.func @f: builtin.function <(cube.ptr <cube.index, Local>) -> (cube.index)> [] {
            ^entry(ext: cube.ptr <cube.index, Local>):
              a = memory.declare_variable cube.index Local, align = 4, init = cube.index 1;
              va = memory.load (a) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              ve = memory.load (ext) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              sum = math.i_add (va, ve) [] []: <(cube.index, cube.index) -> (cube.index)>;
              branch.return sum
          }
        "#;

        let ctx = &mut Context::new();
        let root = parse_func(ctx, input)?;
        let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
        let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
        let a = ops[0].deref(ctx).get_result(0);
        let load_a = ops[1];
        let load_ext = ops[2];

        let liveness = PointerLiveness::compute(root, ctx, &mut AnalysisManager::default())?;
        assert!(liveness.is_live_after(ctx, load_a, a));
        assert!(!liveness.is_live_after(ctx, load_ext, a));
        Ok(())
    }

    #[test]
    fn intraprocedural_call_preserves_post_call_liveness() -> Result<()> {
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
        let module = parse_func(ctx, input)?;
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
        let a = ops[0].deref(ctx).get_result(0);
        let store_a = ops[1];

        let liveness = PointerLiveness::compute(module, ctx, &mut AnalysisManager::default())?;
        assert!(liveness.is_live_after(ctx, store_a, a));
        Ok(())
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
    #[should_panic(expected = "replaced pointer should be a root pointer")]
    fn merge_replaced_root_panics_for_non_root_when_no_promotable_roots() {
        let input = r#"
          builtin.func @f: builtin.function <(cube.ptr <cube.index, Shared>) -> (cube.index)> [] {
            ^entry(s: cube.ptr <cube.index, Shared>):
              alias = cube.copy (s) [] []: <(cube.ptr <cube.index, Shared>) -> (cube.ptr <cube.index, Shared>)>;
              vs = memory.load (alias) [] []: <(cube.ptr <cube.index, Shared>) -> (cube.index)>;
              branch.return vs
          }
        "#;
        let ctx = &mut Context::new();
        let root = parse_func(ctx, input).expect("IR should parse");
        let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
        let s = entry.deref(ctx).get_argument(0);
        let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
        let alias = ops[0].deref(ctx).get_result(0);

        let mut liveness =
            PointerLiveness::compute(root, ctx, &mut AnalysisManager::default()).unwrap();
        liveness.merge_replaced_root(ctx, alias, s);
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
    fn merge_replaced_root_with_untracked_replacement_invalidates_other_roots() -> Result<()> {
        let input = r#"
          builtin.func @f: builtin.function <(cube.bool) -> (cube.index)> [] {
            ^entry(cond: cube.bool):
              a = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
              b = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
              c = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
              ext = scf.if cond : cube.ptr <cube.index, Local> then {
                ^t():
                  branch.yield (c)
              } else {
                ^e():
                  branch.yield (b)
              };
              vc = memory.load (c) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              va = memory.load (a) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              sum = math.i_add (vc, va) [] []: <(cube.index, cube.index) -> (cube.index)>;
              branch.return sum
          }
        "#;
        let ctx = &mut Context::new();
        let root = parse_func(ctx, input)?;
        let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
        let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
        let a = ops[0].deref(ctx).get_result(0);
        let c = ops[2].deref(ctx).get_result(0);
        let ext = ops[3].deref(ctx).get_result(0);
        let load_c = ops[4];

        let mut liveness = PointerLiveness::compute(root, ctx, &mut AnalysisManager::default())?;
        assert!(!liveness.is_live_after(ctx, load_c, c));

        a.replace_all_uses_with(ctx, &ext);
        liveness.merge_replaced_root(ctx, a, ext);
        assert!(liveness.is_live_after(ctx, load_c, c));
        assert!(!liveness.is_live_after(ctx, load_c, a));
        Ok(())
    }

    #[test]
    fn merge_replaced_root_ignores_self_replacement() -> Result<()> {
        let input = r#"
          builtin.func @f: builtin.function <() -> (cube.index)> [] {
            ^entry():
              a = memory.declare_variable cube.index Local, align = 4, init = cube.index 1;
              va = memory.load (a) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              branch.return va
          }
        "#;
        let ctx = &mut Context::new();
        let root = parse_func(ctx, input)?;
        let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
        let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
        let a = ops[0].deref(ctx).get_result(0);
        let decl_a = ops[0];

        let mut liveness = PointerLiveness::compute(root, ctx, &mut AnalysisManager::default())?;
        liveness.merge_replaced_root(ctx, a, a);
        assert!(liveness.is_live_after(ctx, decl_a, a));
        Ok(())
    }

    #[test]
    fn merge_replaced_root_ignores_already_replaced_root() -> Result<()> {
        let input = r#"
          builtin.func @f: builtin.function <() -> (cube.index)> [] {
            ^entry():
              a = memory.declare_variable cube.index Local, align = 4, init = cube.index 1;
              b = memory.declare_variable cube.index Local, align = 4, init = cube.index 2;
              c = memory.declare_variable cube.index Local, align = 4, init = cube.index 3;
              va = memory.load (a) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              vb = memory.load (b) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              sum = math.i_add (va, vb) [] []: <(cube.index, cube.index) -> (cube.index)>;
              branch.return sum
          }
        "#;
        let ctx = &mut Context::new();
        let root = parse_func(ctx, input)?;
        let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
        let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
        let a = ops[0].deref(ctx).get_result(0);
        let b = ops[1].deref(ctx).get_result(0);
        let c = ops[2].deref(ctx).get_result(0);
        let decl_c = ops[2];

        let mut liveness = PointerLiveness::compute(root, ctx, &mut AnalysisManager::default())?;
        b.replace_all_uses_with(ctx, &a);
        liveness.merge_replaced_root(ctx, b, a);
        liveness.merge_replaced_root(ctx, b, c);
        assert!(!liveness.is_live_after(ctx, decl_c, c));
        Ok(())
    }

    #[test]
    fn merge_replaced_root_restores_previously_replaced_target_class() -> Result<()> {
        let input = r#"
          builtin.func @f: builtin.function <() -> (cube.index)> [] {
            ^entry():
              a = memory.declare_variable cube.index Local, align = 4, init = cube.index 1;
              b = memory.declare_variable cube.index Local, align = 4, init = cube.index 2;
              c = memory.declare_variable cube.index Local, align = 4, init = cube.index 3;
              vc = memory.load (c) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              branch.return vc
          }
        "#;
        let ctx = &mut Context::new();
        let root = parse_func(ctx, input)?;
        let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
        let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
        let a = ops[0].deref(ctx).get_result(0);
        let b = ops[1].deref(ctx).get_result(0);
        let c = ops[2].deref(ctx).get_result(0);
        let decl_c = ops[2];

        let mut liveness = PointerLiveness::compute(root, ctx, &mut AnalysisManager::default())?;
        b.replace_all_uses_with(ctx, &a);
        liveness.merge_replaced_root(ctx, b, a);
        assert!(!liveness.is_live_after(ctx, decl_c, b));

        c.replace_all_uses_with(ctx, &b);
        liveness.merge_replaced_root(ctx, c, b);
        assert!(liveness.is_live_after(ctx, decl_c, b));
        assert!(!liveness.is_live_after(ctx, decl_c, c));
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

    #[test]
    fn merge_replaced_root_keeps_larger_replacement_class() -> Result<()> {
        let input = r#"
          builtin.func @f: builtin.function <(cube.bool, cube.index) -> (cube.index)> [] {
            ^entry(cond: cube.bool, x: cube.index):
              a = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
              b = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
              r0 = scf.if cond : cube.index then { ^t0(): branch.yield (x) } else { ^e0(): branch.yield (x) };
              va0 = memory.load (a) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              r1 = scf.if cond : cube.index then { ^t1(): branch.yield (va0) } else { ^e1(): branch.yield (r0) };
              va1 = memory.load (a) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              r2 = scf.if cond : cube.index then { ^t2(): branch.yield (va1) } else { ^e2(): branch.yield (r1) };
              vb = memory.load (b) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              sum = math.i_add (r2, vb) [] []: <(cube.index, cube.index) -> (cube.index)>;
              branch.return sum
          }
        "#;
        let ctx = &mut Context::new();
        let root = parse_func(ctx, input)?;
        let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
        let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
        let a = ops[0].deref(ctx).get_result(0);
        let b = ops[1].deref(ctx).get_result(0);
        let if_r2 = ops[6];
        let load_vb = ops[7];

        let mut liveness = PointerLiveness::compute(root, ctx, &mut AnalysisManager::default())?;
        assert!(!liveness.is_live_after(ctx, if_r2, a));

        b.replace_all_uses_with(ctx, &a);
        liveness.merge_replaced_root(ctx, b, a);
        assert!(liveness.is_live_after(ctx, if_r2, a));
        assert!(!liveness.is_live_after(ctx, load_vb, a));
        assert!(!liveness.is_live_after(ctx, if_r2, b));
        Ok(())
    }

    #[test]
    fn update_in_place_propagates_new_use_across_segments_and_branches() -> Result<()> {
        let input = r#"
          builtin.func @f: builtin.function <(cube.bool) -> (cube.index)> [] {
            ^entry(cond: cube.bool):
              a = memory.declare_variable cube.index Local, align = 4, init = cube.index 1;
              b = memory.declare_variable cube.index Local, align = 4, init = cube.index 2;
              r = scf.if cond : cube.index then {
                ^then():
                  vb = memory.load (b) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
                  branch.yield (vb)
              } else {
                ^else():
                  c0 = builtin.constant <cube.index 0> : cube.index;
                  branch.yield (c0)
              };
              branch.return r
          }
        "#;

        let ctx = &mut Context::new();
        let root = parse_func(ctx, input)?;
        let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
        let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
        let a = ops[0].deref(ctx).get_result(0);
        let b = ops[1].deref(ctx).get_result(0);
        let decl_b = ops[1];

        let mut liveness = PointerLiveness::compute(root, ctx, &mut AnalysisManager::default())?;
        assert!(!liveness.is_live_after(ctx, decl_b, a));

        let affected = get_value_transitive_users(ctx, b);
        b.replace_all_uses_with(ctx, &a);
        liveness.update_in_place(ctx, affected);
        assert!(liveness.is_live_after(ctx, decl_b, a));
        Ok(())
    }

    #[test]
    fn update_in_place_on_barrier_op_propagates_new_local_pointer_operand() -> Result<()> {
        let input = r#"
          builtin.func @f: builtin.function <() -> (cube.index)> [] {
            ^entry():
              a = memory.declare_variable cube.index Local, align = 4, init = cube.index 1;
              b = memory.declare_variable cube.index Local, align = 4, init = cube.index 2;
              c0 = builtin.constant <cube.index 0> : cube.index;
              branch.call @sink (b) : (cube.ptr <cube.index, Local>) -> ();
              branch.return c0
          }
        "#;

        let ctx = &mut Context::new();
        let root = parse_func(ctx, input)?;
        let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
        let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
        let a = ops[0].deref(ctx).get_result(0);
        let b = ops[1].deref(ctx).get_result(0);
        let c0 = ops[2];
        let call_op = ops[3];

        let mut liveness = PointerLiveness::compute(root, ctx, &mut AnalysisManager::default())?;
        assert!(!liveness.is_live_after(ctx, c0, a));

        b.replace_all_uses_with(ctx, &a);
        liveness.update_in_place(ctx, [call_op]);
        assert!(liveness.is_live_after(ctx, c0, a));
        Ok(())
    }

    #[test]
    fn update_in_place_updates_uses_of_aliased_pointer() -> Result<()> {
        let input = r#"
          builtin.func @f: builtin.function <() -> (cube.index)> [] {
            ^entry():
              a = memory.declare_variable cube.index Local, align = 4, init = cube.index 7;
              b = memory.declare_variable cube.index Local, align = 4, init = cube.index 0;
              alias = cube.copy (b) [] []: <(cube.ptr <cube.index, Local>) -> (cube.ptr <cube.index, Local>)>;
              value = memory.load (alias) [] []: <(cube.ptr <cube.index, Local>) -> (cube.index)>;
              branch.return value
          }
        "#;

        let ctx = &mut Context::new();
        let root = parse_func(ctx, input)?;
        let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
        let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
        let from = ops[0].deref(ctx).get_result(0);
        let to = ops[1].deref(ctx).get_result(0);
        let alias = ops[2];

        let mut liveness = PointerLiveness::compute(root, ctx, &mut AnalysisManager::default())?;
        assert!(!liveness.is_live_after(ctx, alias, from));

        let affected = get_value_transitive_users(ctx, to);
        to.replace_all_uses_with(ctx, &from);
        liveness.update_in_place(ctx, affected);
        assert!(liveness.is_live_after(ctx, alias, from));
        Ok(())
    }

    #[test]
    fn update_in_place_is_noop_without_promotable_roots() -> Result<()> {
        let input = r#"
          builtin.func @f: builtin.function <(cube.index) -> (cube.index)> [] {
            ^entry(x: cube.index):
              s = memory.declare_variable cube.index Shared, align = 4, init = ;
              memory.store (s, x) [] []: <(cube.ptr <cube.index, Shared>, cube.index) -> ()>;
              vs = memory.load (s) [] []: <(cube.ptr <cube.index, Shared>) -> (cube.index)>;
              branch.return vs
          }
        "#;

        let ctx = &mut Context::new();
        let root = parse_func(ctx, input)?;
        let entry = root.deref(ctx).get_region(0).deref(ctx).get_head().unwrap();
        let ops: Vec<Ptr<Operation>> = entry.deref(ctx).iter(ctx).collect();
        let shared = ops[0].deref(ctx).get_result(0);
        let load_shared = ops[2];

        let mut liveness = PointerLiveness::compute(root, ctx, &mut AnalysisManager::default())?;
        liveness.update_in_place(ctx, [load_shared]);
        assert!(liveness.is_live_after(ctx, load_shared, shared));
        Ok(())
    }
}
