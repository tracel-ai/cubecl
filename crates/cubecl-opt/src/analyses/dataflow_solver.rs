use core::{
    any::{TypeId, type_name},
    cell::RefCell,
    hash::{BuildHasher, Hash, Hasher},
    marker::PhantomData,
    ops::{BitOr, BitOrAssign},
};

use alloc::{boxed::Box, collections::VecDeque, rc::Rc, vec::Vec};
use cubecl_ir::prelude::*;
use downcast_rs::{Downcast, impl_downcast};
use foldhash::fast::FixedState;
use pliron::{
    basic_block::BasicBlock,
    graph::HasLabel,
    irbuild::inserter::OpInsertionPoint,
    linked_list::{ContainsLinkedList, LinkedList},
    operation::OpDbg,
    printable::Printable,
    value::DefiningEntity,
    verify_err_noloc,
};

use smallvec::SmallVec;
pub use solver::*;

pub mod control_flow_uniformity;
pub mod dead_code;
pub mod dense;
pub(crate) mod pointer_liveness;
pub mod pre;
pub mod sccp;
pub mod sparse;
pub mod speculatability;
pub mod value_dependents;
pub mod value_numbering;
pub mod value_uniformity;

pub type SmallPtrVec<T> = SmallVec<[T; 8]>;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum ChangeResult {
    Changed,
    Unchanged,
}

impl BitOr for ChangeResult {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self::Output {
        if matches!(rhs, ChangeResult::Changed) {
            ChangeResult::Changed
        } else {
            self
        }
    }
}

impl BitOrAssign for ChangeResult {
    fn bitor_assign(&mut self, rhs: Self) {
        if matches!(rhs, ChangeResult::Changed) {
            *self = ChangeResult::Changed;
        }
    }
}

/// Nested module to ensure none of the unsafe abstractions leave this scope.
mod solver {
    use core::cell::{Ref, RefMut};

    use pliron::{
        printable::indented_nl,
        utils::table::{HSet, IMap},
    };

    use super::*;

    /// An analysis loaded into one solver, numbered in the order it was loaded.
    ///
    /// It stands for the analysis's `TypeId` in every work item and dependency a state records,
    /// which keeps a dependency at 24 bytes instead of 40.
    #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
    pub struct AnalysisId(u8);

    pub type SolverWorkItem = (ProgramPoint, AnalysisId);

    struct Worklist<T = SolverWorkItem> {
        queue: VecDeque<T>,
        queued: HSet<T>,
    }

    impl<T> Default for Worklist<T> {
        fn default() -> Self {
            Self {
                queue: VecDeque::new(),
                queued: HSet::default(),
            }
        }
    }

    impl<T: Copy + Eq + Hash> Worklist<T> {
        fn push(&mut self, item: T) {
            if self.queued.insert(item) {
                self.queue.push_back(item);
            }
        }

        fn pop_front(&mut self) -> Option<T> {
            let item = self.queue.pop_front()?;
            self.queued.remove(&item);
            Some(item)
        }

        fn extend(&mut self, items: impl IntoIterator<Item = T>) {
            for item in items {
                self.push(item);
            }
        }
    }

    /// Read-only ref, can read but not update state.
    pub struct ReadRef<'a, T: PrintableState> {
        value: Rc<RefCell<dyn PrintableState>>,
        _ty: PhantomData<&'a T>,
    }

    impl<T: PrintableState> ReadRef<'_, T> {
        #[track_caller]
        pub fn deref(&self) -> Ref<'_, T> {
            Ref::map(self.value.borrow(), |value| {
                value.downcast_ref::<T>().unwrap()
            })
        }
    }

    /// Write-only ref, required for soundness in cases where multiple aliasing lattice elements are
    /// referenced at the same time. Mutation is only allowed through `update_state`.
    pub struct WriteRef<'a, T: PrintableState> {
        value: Rc<RefCell<dyn PrintableState>>,
        _ty: PhantomData<&'a T>,
    }

    impl<T: PrintableState> WriteRef<'_, T> {
        #[track_caller]
        fn deref(&self) -> RefMut<'_, T> {
            RefMut::map(self.value.borrow_mut(), |value| {
                value.downcast_mut::<T>().unwrap()
            })
        }
    }

    impl<T: PrintableState> PartialEq<WriteRef<'_, T>> for ReadRef<'_, T> {
        fn eq(&self, other: &WriteRef<'_, T>) -> bool {
            Rc::ptr_eq(&self.value, &other.value)
        }
    }

    impl<T: PrintableState> PartialEq<ReadRef<'_, T>> for WriteRef<'_, T> {
        fn eq(&self, other: &ReadRef<'_, T>) -> bool {
            Rc::ptr_eq(&self.value, &other.value)
        }
    }

    pub struct SolverConfig {
        pub is_interprocedural: bool,
    }

    impl Default for SolverConfig {
        fn default() -> Self {
            Self {
                is_interprocedural: true,
            }
        }
    }

    type AnalysisStates = IMap<(u64, TypeId), StateEntry>;
    type StateEntry = Rc<RefCell<dyn PrintableState>>;

    pub struct DataflowSolver {
        root: Option<Ptr<Operation>>,
        /// Analyses that have been given to `load` but may still be in the pre-load phase.
        preloaded_analyses: Vec<TypeId>,
        unloaded_analyses: Vec<TypeId>,
        child_analyses: IMap<TypeId, Box<dyn DataflowAnalysis>>,
        worklist: RefCell<Worklist>,
        anchor_hash: FixedState,
        analysis_states: RefCell<AnalysisStates>,
        /// Non-solver analyses
        analysis_cache: RefCell<AnalysisManager>,
        config: SolverConfig,
    }

    impl DataflowSolver {
        pub fn new(config: SolverConfig) -> Self {
            Self {
                root: Default::default(),
                preloaded_analyses: Default::default(),
                unloaded_analyses: Default::default(),
                child_analyses: Default::default(),
                worklist: Default::default(),
                anchor_hash: Default::default(),
                analysis_states: Default::default(),
                analysis_cache: RefCell::new(AnalysisManager::default()),
                config,
            }
        }

        #[track_caller]
        pub fn update_state<A: AnalysisState>(
            &self,
            ctx: &Context,
            state: &WriteRef<A>,
            update: impl FnOnce(&mut A) -> ChangeResult,
        ) {
            let mut state = state.deref();
            let changed = update(&mut state);
            if changed == ChangeResult::Changed {
                state.on_update(ctx, self);
            }
        }

        pub fn get_or_create<T: AnalysisState>(&self, anchor: T::Anchor) -> ReadRef<'_, T> {
            let anchor_hash = self.hash_anchor(&anchor);
            let mut states = self.analysis_states.borrow_mut();
            let state = states
                .entry((anchor_hash, TypeId::of::<T>()))
                .or_insert_with(|| Rc::new(RefCell::new(T::create(anchor))))
                .clone();
            ReadRef {
                value: state,
                _ty: PhantomData,
            }
        }

        pub fn get_or_create_mut<T: AnalysisState>(&self, anchor: T::Anchor) -> WriteRef<'_, T> {
            let anchor_hash = self.hash_anchor(&anchor);
            let mut states = self.analysis_states.borrow_mut();
            let state = states
                .entry((anchor_hash, TypeId::of::<T>()))
                .or_insert_with(|| Rc::new(RefCell::new(T::create(anchor))))
                .clone();
            WriteRef {
                value: state,
                _ty: PhantomData,
            }
        }

        pub fn get_or_create_for<A: 'static, T: AnalysisState>(
            &self,
            dependent: ProgramPoint,
            anchor: T::Anchor,
        ) -> ReadRef<'_, T> {
            let is_equivalent = self.is_equivalent::<T>(&anchor, dependent);
            let state = self.get_or_create::<T>(anchor);
            if !is_equivalent {
                state
                    .deref()
                    .add_dependency((dependent, self.analysis_id::<A>()));
            }
            state
        }

        pub fn lookup_state<T: AnalysisState>(&self, anchor: T::Anchor) -> Option<ReadRef<'_, T>> {
            let anchor_hash = self.hash_anchor(&anchor);
            let states = self.analysis_states.borrow();
            let state = states.get(&(anchor_hash, TypeId::of::<T>()))?.clone();
            Some(ReadRef {
                value: state,
                _ty: PhantomData,
            })
        }

        pub fn states_of_type<T: AnalysisState>(&self) -> Vec<ReadRef<'_, T>> {
            let states = self.analysis_states.borrow();
            states
                .iter()
                .filter(|((_, t), _)| t == &TypeId::of::<T>())
                .map(|(_, state)| ReadRef {
                    value: state.clone(),
                    _ty: PhantomData,
                })
                .collect()
        }

        pub fn clear_states_of_type<T: AnalysisState>(&mut self) {
            let mut states = self.analysis_states.borrow_mut();
            states.retain(|(_, t), _| t != &TypeId::of::<T>());
        }

        pub fn get_analysis<T: DataflowAnalysis>(&self) -> Option<&T> {
            self.child_analyses.get(&TypeId::of::<T>())?.downcast_ref()
        }

        pub fn get_analysis_mut<T: DataflowAnalysis>(&mut self) -> Option<&mut T> {
            self.child_analyses
                .get_mut(&TypeId::of::<T>())?
                .downcast_mut()
        }
    }

    impl DataflowSolver {
        pub fn load<A: DataflowAnalysis>(&mut self, analysis: A) {
            let key = TypeId::of::<A>();
            // `on_load` is called before actually loading, because we generally want to initialize
            // dependencies before their dependents to ensure as much state can be propagated during
            // the first initialization pass as possible.
            // However, we also need to track which analyses have been registered to allow resolving
            // cyclic dependencies. So there's a separate list of analyses that have been passed to
            // load but not yet loaded and treat them as present in `ensure_loaded`.
            assert!(
                self.preloaded_analyses.len() <= usize::from(u8::MAX),
                "a solver should load at most 256 analyses"
            );
            self.preloaded_analyses.push(key);
            analysis.on_load(self);
            self.child_analyses.insert(key, Box::new(analysis));
        }

        pub fn is_loaded<A: DataflowAnalysis>(&self) -> bool {
            self.preloaded_analyses.contains(&TypeId::of::<A>())
        }

        pub fn ensure_loaded<A: DataflowAnalysis>(&mut self, analysis: impl FnOnce() -> A) {
            if !self.is_loaded::<A>() {
                self.load(analysis());
            }
        }

        pub fn require_loaded<A: DataflowAnalysis>(&self) -> Result<()> {
            if !self.child_analyses.contains_key(&TypeId::of::<A>()) {
                return verify_err_noloc!(
                    "Missing required dataflow analysis {}",
                    type_name::<A>()
                );
            }
            Ok(())
        }

        pub fn loaded_analyses(&self) -> &[TypeId] {
            &self.preloaded_analyses
        }

        /// The id of analysis `A`, as its states record it.
        ///
        /// # Panics
        ///
        /// When `A` was never given to [`load`](Self::load).
        pub fn analysis_id<A: 'static>(&self) -> AnalysisId {
            let index = self
                .preloaded_analyses
                .iter()
                .position(|loaded| *loaded == TypeId::of::<A>())
                .unwrap_or_else(|| {
                    panic!("{} should be loaded before it is named", type_name::<A>())
                });
            AnalysisId(index as u8)
        }

        /// Drops analysis `A`, keeping its states. Nothing visits it again.
        pub fn unload<A: DataflowAnalysis>(&mut self) {
            let key = TypeId::of::<A>();
            self.child_analyses.shift_remove(&key);
            self.unloaded_analyses.push(key);
        }

        pub fn initialize_and_run(&mut self, ctx: &Context, root: Ptr<Operation>) -> Result<()> {
            self.initialize_filtered_and_run(ctx, root, |_| true)
        }

        pub fn initialize_filtered_and_run(
            &mut self,
            ctx: &Context,
            root: Ptr<Operation>,
            should_initialize: impl Fn(&dyn DataflowAnalysis) -> bool,
        ) -> Result<()> {
            self.root = Some(root);

            let is_interprocedural = self.config.is_interprocedural;
            if is_interprocedural && !root.impls::<dyn SymbolTableInterface>(ctx) {
                self.config.is_interprocedural = false;
            }

            // Take it temporarily so we get mutable access without borrowing self
            let mut child_analyses = core::mem::take(&mut self.child_analyses);

            // Initialize equivalent lattice anchors.
            for analysis in child_analyses.values() {
                if !should_initialize(&**analysis)
                    || self.unloaded_analyses.contains(&analysis.type_id())
                {
                    continue;
                }
                analysis.initialize_equivalent_lattice_anchor(self, ctx, root);
            }

            // Initialize the analyses.
            for analysis in child_analyses.values_mut() {
                if !should_initialize(&**analysis)
                    || self.unloaded_analyses.contains(&analysis.type_id())
                {
                    continue;
                }
                if let Err(err) = analysis.initialize(self, ctx, root) {
                    self.root = None;
                    self.child_analyses = child_analyses;
                    self.config.is_interprocedural = is_interprocedural;
                    return Err(err);
                }
            }

            self.child_analyses = child_analyses;

            while let Some((point, analysis)) = {
                let mut worklist = self.worklist.borrow_mut();
                worklist.pop_front()
            } {
                let analysis = self.preloaded_analyses[usize::from(analysis.0)];
                if self.unloaded_analyses.contains(&analysis) {
                    continue;
                }
                let analysis = self.child_analyses.get(&analysis).expect("Should exist");
                if let Err(err) = analysis.visit(self, ctx, point) {
                    self.root = None;
                    self.config.is_interprocedural = is_interprocedural;
                    return Err(err);
                }
            }

            self.root = None;
            self.config.is_interprocedural = is_interprocedural;
            Ok(())
        }

        fn adjust_interprocedural(&mut self, ctx: &Context, root: Ptr<Operation>) -> bool {
            let is_interprocedural = self.config.is_interprocedural;
            if is_interprocedural && !root.impls::<dyn SymbolTableInterface>(ctx) {
                self.config.is_interprocedural = false;
            }
            is_interprocedural
        }

        fn run_worklist(&mut self, ctx: &Context) -> Result<()> {
            while let Some((point, analysis)) = {
                let mut worklist = self.worklist.borrow_mut();
                worklist.pop_front()
            } {
                let analysis = self.preloaded_analyses[usize::from(analysis.0)];
                if self.unloaded_analyses.contains(&analysis) {
                    continue;
                }
                let analysis = self.child_analyses.get(&analysis).expect("Should exist");
                analysis.visit(self, ctx, point)?;
            }
            Ok(())
        }

        pub fn analyses(&self) -> RefMut<'_, AnalysisManager> {
            self.analysis_cache.borrow_mut()
        }

        pub fn enqueue(&self, work_item: SolverWorkItem) {
            self.worklist.borrow_mut().push(work_item);
        }

        /// Recompute starting from a set of program points, can be used for incremental updates
        pub fn recompute_from_program_points(
            &mut self,
            ctx: &Context,
            root: Ptr<Operation>,
            work_item: impl IntoIterator<Item = SolverWorkItem>,
        ) -> Result<()> {
            let is_interprocedural = self.adjust_interprocedural(ctx, root);
            self.root = Some(root);
            self.worklist.borrow_mut().extend(work_item);
            let res = self.run_worklist(ctx);
            self.root = None;
            self.config.is_interprocedural = is_interprocedural;
            res
        }

        pub fn config(&self) -> &SolverConfig {
            &self.config
        }

        pub fn root(&self) -> Option<Ptr<Operation>> {
            self.root
        }

        pub fn is_equivalent<T: AnalysisState>(
            &self,
            _lhs: &T::Anchor,
            _rhs: ProgramPoint,
        ) -> bool {
            // TODO: Support equivalence classes
            false
        }

        // Includes `TypeID` so different anchor types hash to different values even if the inner data
        // is the same.
        fn hash_anchor<T: Clone + Printable + Hash + 'static>(&self, anchor: &T) -> u64 {
            let mut hasher = self.anchor_hash.build_hasher();
            TypeId::of::<T>().hash(&mut hasher);
            anchor.hash(&mut hasher);
            hasher.finish()
        }
    }

    impl Printable for DataflowSolver {
        fn fmt(
            &self,
            ctx: &Context,
            state: &pliron::printable::State,
            f: &mut core::fmt::Formatter<'_>,
        ) -> core::fmt::Result {
            state.set_indent_width(4);
            write!(f, "DataflowSolver {{")?;
            {
                let _indent = state.indent();
                let states = self.analysis_states.borrow();
                let mut entries = states.iter().collect::<Vec<_>>();
                entries.sort_by_key(|((_, t), _)| t);

                for (_, entry) in entries {
                    write!(f, "{}", indented_nl(state))?;
                    entry.borrow().fmt(ctx, state, f)?;
                }
            }

            writeln!(f, "{}}}", indented_nl(state))
        }
    }

    #[cfg(test)]
    mod tests {
        use super::Worklist;

        #[test]
        fn deduplicates_queued_items_and_allows_reenqueue_after_pop() {
            let mut worklist = Worklist::default();
            worklist.push(1);
            worklist.push(1);
            worklist.push(2);
            worklist.push(1);
            assert_eq!(worklist.pop_front(), Some(1));
            worklist.push(1);
            assert_eq!(worklist.pop_front(), Some(2));
            assert_eq!(worklist.pop_front(), Some(1));
            assert_eq!(worklist.pop_front(), None);

            worklist.extend([3, 3, 4, 3]);
            assert_eq!(worklist.pop_front(), Some(3));
            assert_eq!(worklist.pop_front(), Some(4));
            assert_eq!(worklist.pop_front(), None);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ProgramPoint {
    Operation(Ptr<Operation>),
    BeforeOpInBlock(Ptr<BasicBlock>, Ptr<Operation>),
    EndOfBlock(Ptr<BasicBlock>),
}

impl From<ProgramPoint> for OpInsertionPoint {
    fn from(val: ProgramPoint) -> Self {
        match val {
            ProgramPoint::Operation(_) => OpInsertionPoint::Unset,
            ProgramPoint::BeforeOpInBlock(_, op) => OpInsertionPoint::BeforeOperation(op),
            ProgramPoint::EndOfBlock(block) => OpInsertionPoint::AtBlockEnd(block),
        }
    }
}

impl Printable for ProgramPoint {
    fn fmt(
        &self,
        ctx: &Context,
        _state: &pliron::printable::State,
        f: &mut core::fmt::Formatter<'_>,
    ) -> core::fmt::Result {
        match self {
            ProgramPoint::Operation(op) => {
                write!(f, "ProgramPoint::Operation({})", OpDbg { op: *op, ctx })
            }
            ProgramPoint::BeforeOpInBlock(block, _) if self.is_block_start(ctx) => {
                write!(f, "ProgramPoint::StartOfBlock({})", block.label(ctx))
            }
            ProgramPoint::BeforeOpInBlock(block, op) => {
                write!(
                    f,
                    "ProgramPoint::BeforeOpInBlock({}, {})",
                    block.label(ctx),
                    OpDbg { op: *op, ctx }
                )
            }
            ProgramPoint::EndOfBlock(block) => {
                write!(f, "ProgramPoint::EndOfBlock({})", block.label(ctx))
            }
        }
    }
}

impl ProgramPoint {
    pub fn before_op(ctx: &Context, op: Ptr<Operation>) -> ProgramPoint {
        if let Some(block) = op.deref(ctx).get_parent_block() {
            ProgramPoint::BeforeOpInBlock(block, op)
        } else {
            ProgramPoint::Operation(op)
        }
    }

    pub fn at_block_start(ctx: &Context, block: Ptr<BasicBlock>) -> ProgramPoint {
        if let Some(first) = block.deref(ctx).iter(ctx).next() {
            ProgramPoint::BeforeOpInBlock(block, first)
        } else {
            ProgramPoint::EndOfBlock(block)
        }
    }

    pub fn after_op(ctx: &Context, op: Ptr<Operation>) -> ProgramPoint {
        if let Some(block) = op.deref(ctx).get_parent_block() {
            if let Some(next) = op.deref(ctx).get_next() {
                ProgramPoint::BeforeOpInBlock(block, next)
            } else {
                ProgramPoint::EndOfBlock(block)
            }
        } else {
            ProgramPoint::Operation(op)
        }
    }

    pub fn at_block_end(_ctx: &Context, block: Ptr<BasicBlock>) -> ProgramPoint {
        ProgramPoint::EndOfBlock(block)
    }

    pub fn after_value(ctx: &Context, value: Value) -> ProgramPoint {
        match value.defining_entity() {
            DefiningEntity::Op(op) => ProgramPoint::after_op(ctx, op),
            DefiningEntity::Block(block) => ProgramPoint::at_block_start(ctx, block),
        }
    }

    pub fn next_op(&self, _ctx: &Context) -> Option<Ptr<Operation>> {
        match self {
            ProgramPoint::Operation(op) => Some(*op),
            ProgramPoint::BeforeOpInBlock(_, op) => Some(*op),
            ProgramPoint::EndOfBlock(_) => None,
        }
    }

    pub fn prev_op(&self, ctx: &Context) -> Option<Ptr<Operation>> {
        match self {
            ProgramPoint::Operation(op) => Some(*op),
            ProgramPoint::BeforeOpInBlock(_, op) => op.deref(ctx).get_prev(),
            ProgramPoint::EndOfBlock(block) => block.deref(ctx).get_tail(),
        }
    }

    pub fn is_block_start(&self, ctx: &Context) -> bool {
        match self {
            ProgramPoint::Operation(_) => false,
            // true if no preceding op
            ProgramPoint::BeforeOpInBlock(_, op) => op.deref(ctx).get_prev().is_none(),
            // true if Empty block
            ProgramPoint::EndOfBlock(ptr) => ptr.deref(ctx).get_head().is_none(),
        }
    }

    pub fn is_block_end(&self, _ctx: &Context) -> bool {
        match self {
            ProgramPoint::Operation(_) | ProgramPoint::BeforeOpInBlock(..) => false,
            ProgramPoint::EndOfBlock(_) => true,
        }
    }

    pub fn block(&self) -> Option<Ptr<BasicBlock>> {
        match self {
            ProgramPoint::Operation(_) => None,
            ProgramPoint::BeforeOpInBlock(block, _) => Some(*block),
            ProgramPoint::EndOfBlock(block) => Some(*block),
        }
    }
}

pub trait AnalysisState: PrintableState + Sized + 'static {
    type Anchor: Printable + Clone + Hash + 'static;

    fn create(anchor: Self::Anchor) -> Self;
    fn add_dependency(&self, dependent: SolverWorkItem);
    fn on_update(&self, ctx: &Context, solver: &DataflowSolver);
}

pub trait DataflowAnalysis: Downcast {
    /// Called before loading an analysis, to load dependency analyses
    fn on_load(&self, solver: &mut DataflowSolver) {
        let _ = solver;
    }

    /// Verify analysis can be run on the solver. Should be used to verify required analyses are
    /// loaded.
    fn verify(&self, solver: &DataflowSolver, ctx: &Context, root: Ptr<Operation>) -> Result<()> {
        let _ = (solver, ctx, root);
        Ok(())
    }

    #[allow(clippy::result_unit_err)]
    fn initialize(
        &mut self,
        solver: &DataflowSolver,
        ctx: &Context,
        root: Ptr<Operation>,
    ) -> Result<()>;

    #[allow(clippy::result_unit_err)]
    fn visit(&self, solver: &DataflowSolver, ctx: &Context, point: ProgramPoint) -> Result<()>;

    fn initialize_equivalent_lattice_anchor(
        &self,
        solver: &DataflowSolver,
        ctx: &Context,
        root: Ptr<Operation>,
    ) {
        let _ = (solver, ctx, root);
    }
}
impl_downcast!(DataflowAnalysis);

pub trait PrintableState: Printable + Downcast {}
impl<T: Printable + 'static> PrintableState for T {}
impl_downcast!(PrintableState);
