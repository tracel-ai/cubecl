//! Crate-private per-scope deduplicator, reusable-source coordinator, and post-load persister.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::{Drain, Vec};
use core::sync::atomic::{AtomicBool, Ordering};

use cubecl_common::hash::StableHasher;
use cubecl_common::profile::Instant;
use cubecl_common::sync::Mutex;
use cubecl_environment::collections::{HashMap, HashSet};
use cubecl_environment::environment::BuildStamp;
use cubecl_environment::persistence::StoreValue;

use super::super::{
    ArtifactCompiler, ArtifactId, CompilationError, CompilationOutcome, CompilationRecording,
    CompilationTrace, DevicePreparer, KernelCacheKey, SharedKernel, SpillReport,
};
use super::{
    ArtifactStorer, BatchReceiver, CompilationReceipt, CompletedItem, CompletionSender,
    InFlightKernelKey, InFlightSourceKey, SubmissionOptions, TaskDispatcher,
};
use crate::kernel::CubeKernel;
use crate::logging::ServerLogger;
use crate::server::LaunchError;

/// Completed device-independent artifact payload shared across all subscribers of a slot.
#[derive(Debug)]
struct ReadyArtifact<A> {
    pub artifact: Arc<A>,
    pub source: Option<Arc<str>>,
    pub spill: Option<SpillReport>,
}

impl<A> Clone for ReadyArtifact<A> {
    fn clone(&self) -> Self {
        Self {
            artifact: Arc::clone(&self.artifact),
            source: self.source.clone(),
            spill: self.spill,
        }
    }
}

/// State of an active reusable-source slot in [`ScopeArbitrator`].
enum SourceSlotState<A> {
    Compiling,
    Ready(ReadyArtifact<A>),
    Failed(LaunchError),
}

type ReadyDelivery<A, S> = (ReadyArtifact<A>, CompilationReceipt<A, S>, CompilationTrace);
type ReadyBox<A, S> = Box<ReadyDelivery<A, S>>;

/// Terminal delivery payload passed to a subscriber's delivery closure.
enum DeliveryPayload<A, S> {
    Ready(ReadyBox<A, S>),
    Failed(LaunchError),
    RetryLocally,
}

type DeliverFn<A, S> =
    Box<dyn FnOnce(DeliveryPayload<A, S>, &Arc<TaskDispatcher>) + Send + 'static>;
type FallbackFn<A, S> =
    Box<dyn FnOnce(Arc<ScopeTracker<A, S>>, &Arc<TaskDispatcher>) + Send + 'static>;
type SourceWaiter<A, S> = (InFlightKernelKey, CompilationTrace, WaiterNotifier<A, S>);
type ReadyDeliveryItem<A, S> = (WaiterNotifier<A, S>, DeliveryPayload<A, S>);

/// Decision produced by [`ScopeArbitrator::arbitrate_kernel`].
enum KernelArbitration<A, S, T, R> {
    Hit {
        ready: ReadyArtifact<A>,
        receipt: CompilationReceipt<A, S>,
        payload: T,
    },
    Attached(R),
    Compile {
        kernel_key: InFlightKernelKey,
        payload: T,
    },
}

/// Decision produced by [`ScopeArbitrator::arbitrate_source`].
enum SourceArbitration<A, T, R> {
    Hit(ReadyArtifact<A>, T),
    FailedHit(LaunchError, T),
    Attached(R),
    Finalize(T),
}

/// Outcome of the inline permit section of borrowed compilation, settled after releasing the
/// inline execution permit.
enum BorrowedPermitOutcome<A, S, P> {
    Compiled {
        source_key: Option<InFlightSourceKey>,
        ready: ReadyArtifact<A>,
        recording: CompilationRecording,
        outcome: CompilationOutcome,
    },
    Failed {
        source_key: Option<InFlightSourceKey>,
        error: LaunchError,
    },
    AwaitSource(BatchReceiver<A, S, P>),
}

/// One subscriber attached to an active kernel or source compilation slot.
struct WaiterNotifier<A, S> {
    deliver_fn: DeliverFn<A, S>,
    fallback: Option<FallbackFn<A, S>>,
    cancelled: Arc<AtomicBool>,
}

impl<A, S> WaiterNotifier<A, S> {
    pub fn notify(self, payload: DeliveryPayload<A, S>, dispatcher: &Arc<TaskDispatcher>) {
        (self.deliver_fn)(payload, dispatcher);
    }
}

impl<A, S> WaiterNotifier<A, S> {
    fn new(
        deliver_fn: DeliverFn<A, S>,
        fallback: Option<FallbackFn<A, S>>,
        cancelled: Arc<AtomicBool>,
    ) -> Self {
        Self {
            deliver_fn,
            fallback,
            cancelled,
        }
    }

    fn is_live(&self) -> bool {
        !self.cancelled.load(Ordering::Acquire)
    }

    fn is_live_fallback(&self) -> bool {
        self.is_live() && self.fallback.is_some()
    }

    fn into_fallback(self) -> Option<FallbackFn<A, S>> {
        self.fallback
    }
}

/// Manages the state, waiting subscribers, live receipts, and persisted generations for one
/// active kernel slot.
struct KernelSlotKeeper<A, S> {
    ready: Option<ReadyArtifact<A>>,
    /// Waiting subscribers while compiling. Arrival Usage: pushed on attach, drained on settle;
    /// Position Usage: indexed and removed by position on fallback promotion.
    notifiers: Vec<WaiterNotifier<A, S>>,
    active_receipt_count: usize,
    /// Environment generations already persisted for this slot. Membership Usage: tested on
    /// `confirm_loaded`.
    persisted_generations: HashSet<u32>,
}

impl<A, S> KernelSlotKeeper<A, S> {
    pub fn keep_notifier(&mut self, notifier: WaiterNotifier<A, S>) {
        self.notifiers.push(notifier);
    }
}

impl<A, S> KernelSlotKeeper<A, S> {
    fn new() -> Self {
        Self {
            ready: None,
            notifiers: Vec::new(),
            active_receipt_count: 0,
            persisted_generations: HashSet::new(),
        }
    }

    fn complete_ready(&mut self, ready: ReadyArtifact<A>) -> Drain<'_, WaiterNotifier<A, S>> {
        self.ready = Some(ready);
        self.notifiers.drain(..)
    }

    fn drain_notifiers(&mut self) -> Drain<'_, WaiterNotifier<A, S>> {
        self.notifiers.drain(..)
    }

    fn take_live_fallback(&mut self) -> Option<FallbackFn<A, S>> {
        let index = self
            .notifiers
            .iter()
            .position(WaiterNotifier::is_live_fallback)?;
        self.notifiers.remove(index).into_fallback()
    }

    fn is_generation_persisted(&self, generation: u32) -> bool {
        self.persisted_generations.contains(&generation)
    }

    fn mark_generation_persisted(&mut self, generation: u32) -> bool {
        self.persisted_generations.insert(generation)
    }

    fn increment_receipt_count(&mut self, added_count: usize) {
        self.active_receipt_count += added_count;
    }

    fn decrement_receipts(&mut self) -> usize {
        self.active_receipt_count = self.active_receipt_count.saturating_sub(1);
        self.active_receipt_count
    }
}

/// Manages active reusable-source continuations and keeps the finalized artifact or deterministic
/// failure available while any receipt referencing this exact slot instance remains live.
struct SourceSlotKeeper<A, S> {
    slot_id: u64,
    state: SourceSlotState<A>,
    /// Attached source continuations while finalizing. Arrival Usage: pushed on attach, drained on
    /// settle; Position Usage: indexed and removed by position on fallback promotion.
    waiters: Vec<SourceWaiter<A, S>>,
    active_receipt_count: usize,
}

impl<A, S> SourceSlotKeeper<A, S> {
    pub fn keep_waiter(&mut self, waiter: SourceWaiter<A, S>) {
        self.waiters.push(waiter);
    }
}

impl<A, S> SourceSlotKeeper<A, S> {
    fn with_slot_id(slot_id: u64) -> Self {
        Self {
            slot_id,
            state: SourceSlotState::Compiling,
            waiters: Vec::new(),
            active_receipt_count: 0,
        }
    }

    fn complete_ready(&mut self, ready: ReadyArtifact<A>) -> Drain<'_, SourceWaiter<A, S>> {
        self.state = SourceSlotState::Ready(ready);
        self.waiters.drain(..)
    }

    fn complete_failed(&mut self, error: LaunchError) -> Drain<'_, SourceWaiter<A, S>> {
        self.state = SourceSlotState::Failed(error);
        self.waiters.drain(..)
    }

    fn take_live_fallback(&mut self) -> Option<FallbackFn<A, S>> {
        let index = self
            .waiters
            .iter()
            .position(|(_, _, waiter)| waiter.is_live_fallback())?;
        self.waiters.remove(index).2.into_fallback()
    }

    fn release_receipt_for_slot_id(&mut self, expected_slot_id: u64) -> bool {
        // `active_receipt_count` is always zero while `Compiling`, so checking it guards both
        // active finalizations and stale releases.
        if self.slot_id != expected_slot_id || self.active_receipt_count == 0 {
            return false;
        }
        self.active_receipt_count -= 1;
        self.active_receipt_count == 0
    }
}

/// Transactional state machine inside [`Mutex`] coordinating store lookups, active kernel slots,
/// reusable source slots, and persistence.
struct ScopeArbitrator<A, S> {
    storer: ArtifactStorer<S>,
    /// Active kernel slots keyed by generation and cache key. Keyed Usage.
    kernels: HashMap<InFlightKernelKey, KernelSlotKeeper<A, S>>,
    /// Active reusable-source finalizations keyed by generation and source hash. Keyed Usage.
    sources: HashMap<InFlightSourceKey, SourceSlotKeeper<A, S>>,
    next_source_slot_id: u64,
}

impl<A: Send + Sync + 'static, S: StoreValue + Send + Sync + 'static> ScopeArbitrator<A, S> {
    pub fn arbitrate_kernel<C, T, R>(
        &mut self,
        tracker: &Arc<ScopeTracker<A, S>>,
        id: &ArtifactId<C::Variant>,
        cache_key: KernelCacheKey,
        compiler: &C,
        payload: T,
        build_notifier: impl FnOnce(InFlightKernelKey, T) -> (WaiterNotifier<A, S>, R),
    ) -> KernelArbitration<A, S, T, R>
    where
        C: ArtifactCompiler<Artifact = A, Stored = S>,
    {
        let kernel_key = self.kernel_key(cache_key);
        if let Some(slot) = self.kernels.get_mut(&kernel_key) {
            return attach_or_hit_slot(
                slot,
                &mut self.sources,
                tracker,
                kernel_key,
                payload,
                build_notifier,
            );
        }
        if let Some(ready) = self.take_valid_stored(id, &cache_key, compiler) {
            return KernelArbitration::Hit {
                ready,
                receipt: CompilationReceipt::noop(),
                payload,
            };
        }
        self.kernels.insert(kernel_key, KernelSlotKeeper::new());
        KernelArbitration::Compile {
            kernel_key,
            payload,
        }
    }

    pub fn arbitrate_source<C, T, R>(
        &mut self,
        id: &ArtifactId<C::Variant>,
        source_key: InFlightSourceKey,
        source: &Arc<str>,
        compiler: &C,
        payload: T,
        build_waiter: impl FnOnce(T) -> (SourceWaiter<A, S>, R),
    ) -> SourceArbitration<A, T, R>
    where
        C: ArtifactCompiler<Artifact = A, Stored = S>,
    {
        if let Some(slot) = self.sources.get_mut(&source_key) {
            return match &slot.state {
                SourceSlotState::Ready(ready) => SourceArbitration::Hit(ready.clone(), payload),
                SourceSlotState::Failed(error) => {
                    SourceArbitration::FailedHit(error.clone(), payload)
                }
                SourceSlotState::Compiling => attach_source_waiter(slot, payload, build_waiter),
            };
        }
        if let Some(ready) = self.take_valid_stored_by_source(id, source, compiler) {
            return SourceArbitration::Hit(ready, payload);
        }
        let slot_id = self.allocate_source_slot_id();
        self.sources
            .insert(source_key, SourceSlotKeeper::with_slot_id(slot_id));
        SourceArbitration::Finalize(payload)
    }
}

impl<A: Send + Sync + 'static, S: StoreValue + Send + Sync + 'static> ScopeArbitrator<A, S> {
    fn new(storer: ArtifactStorer<S>) -> Self {
        Self {
            storer,
            kernels: HashMap::new(),
            sources: HashMap::new(),
            next_source_slot_id: 1,
        }
    }

    fn complete_kernel(
        &mut self,
        tracker: &Arc<ScopeTracker<A, S>>,
        kernel_key: InFlightKernelKey,
        ready: &ReadyArtifact<A>,
        deliveries: &mut Vec<ReadyDeliveryItem<A, S>>,
    ) -> CompilationReceipt<A, S> {
        let Some(slot) = self.kernels.get_mut(&kernel_key) else {
            return CompilationReceipt::noop();
        };
        let peers: Vec<WaiterNotifier<A, S>> = slot
            .complete_ready(ready.clone())
            .filter(WaiterNotifier::is_live)
            .collect();
        let receipt_count = 1 + peers.len();
        slot.increment_receipt_count(receipt_count);
        let source_hold = hold_source_receipts(
            &mut self.sources,
            &kernel_key,
            ready.source.as_deref(),
            receipt_count,
        );
        for peer in peers {
            let receipt = make_receipt(tracker, kernel_key, ready, source_hold);
            deliveries.push((
                peer,
                ready_payload(ready.clone(), receipt, CompilationTrace::loaded()),
            ));
        }
        make_receipt(tracker, kernel_key, ready, source_hold)
    }

    fn complete_source(
        &mut self,
        tracker: &Arc<ScopeTracker<A, S>>,
        source_key: InFlightSourceKey,
        ready: &ReadyArtifact<A>,
        deliveries: &mut Vec<ReadyDeliveryItem<A, S>>,
    ) {
        let Some(source_slot) = self.sources.get_mut(&source_key) else {
            return;
        };
        let waiters: Vec<_> = source_slot.complete_ready(ready.clone()).collect();
        for (kernel_key, trace, waiter) in waiters {
            let receipt = self.complete_kernel(tracker, kernel_key, ready, deliveries);
            deliveries.push((waiter, ready_payload(ready.clone(), receipt, trace)));
        }
    }

    fn fail_kernel_deterministic(
        &mut self,
        kernel_key: &InFlightKernelKey,
        failed: &mut Vec<WaiterNotifier<A, S>>,
    ) {
        if let Some(mut slot) = self.kernels.remove(kernel_key) {
            failed.extend(slot.drain_notifiers());
        }
    }

    fn fail_source_deterministic(
        &mut self,
        tracker: &Arc<ScopeTracker<A, S>>,
        source_key: InFlightSourceKey,
        error: &LaunchError,
        hold_for_batch: bool,
        failed: &mut Vec<WaiterNotifier<A, S>>,
    ) -> CompilationReceipt<A, S> {
        let Some(source_slot) = self.sources.get_mut(&source_key) else {
            return CompilationReceipt::noop();
        };
        let waiters: Vec<_> = source_slot.complete_failed(error.clone()).collect();
        let receipt = match hold_for_batch {
            true => self.hold_source_failure(tracker, source_key),
            false => self.drop_source_failure(&source_key),
        };
        for (kernel_key, _trace, waiter) in waiters {
            failed.push(waiter);
            self.fail_kernel_deterministic(&kernel_key, failed);
        }
        receipt
    }

    fn fail_kernel_local(
        &mut self,
        kernel_key: &InFlightKernelKey,
        fallbacks: &mut Vec<FallbackFn<A, S>>,
        retries: &mut Vec<WaiterNotifier<A, S>>,
    ) {
        if let Some(slot) = self.kernels.get_mut(kernel_key)
            && let Some(fallback) = slot.take_live_fallback()
        {
            fallbacks.push(fallback);
            return;
        }
        self.fail_kernel_deterministic(kernel_key, retries);
    }

    fn fail_source_local(
        &mut self,
        source_key: &InFlightSourceKey,
        fallbacks: &mut Vec<FallbackFn<A, S>>,
        retries: &mut Vec<WaiterNotifier<A, S>>,
    ) {
        if let Some(slot) = self.sources.get_mut(source_key)
            && let Some(fallback) = slot.take_live_fallback()
        {
            fallbacks.push(fallback);
            return;
        }
        let Some(source_slot) = self.sources.remove(source_key) else {
            return;
        };
        for (kernel_key, _trace, waiter) in source_slot.waiters {
            retries.push(waiter);
            self.fail_kernel_local(&kernel_key, fallbacks, retries);
        }
    }

    fn persist_kernel(
        &mut self,
        key: InFlightKernelKey,
        artifact: Arc<A>,
        source: Option<Arc<str>>,
        encode: impl FnOnce(&A) -> Option<S>,
    ) -> bool {
        if !self.storer.persists() {
            return false;
        }
        let current_generation = cubecl_environment::environment::generation();
        let already_persisted = self
            .kernels
            .get(&key)
            .is_some_and(|slot| slot.is_generation_persisted(current_generation));
        if already_persisted {
            return false;
        }
        self.write_and_mark(
            key,
            current_generation,
            &artifact,
            source.as_deref(),
            encode,
        )
    }

    fn allocate_source_slot_id(&mut self) -> u64 {
        let id = self.next_source_slot_id;
        self.next_source_slot_id = self.next_source_slot_id.wrapping_add(1);
        id
    }

    fn kernel_key(&self, cache_key: KernelCacheKey) -> InFlightKernelKey {
        InFlightKernelKey {
            environment_generation: self
                .storer
                .persists()
                .then(cubecl_environment::environment::generation),
            cache_key,
        }
    }

    fn decode_or_purge<C: ArtifactCompiler<Artifact = A, Stored = S>>(
        &mut self,
        id: &ArtifactId<C::Variant>,
        compiler: &C,
        stored: S,
        purge: impl FnOnce(&mut ArtifactStorer<S>),
    ) -> Option<A> {
        let Some(artifact) = compiler.decode_stored(id, stored) else {
            purge(&mut self.storer);
            return None;
        };
        Some(artifact)
    }

    fn take_valid_stored<C>(
        &mut self,
        id: &ArtifactId<C::Variant>,
        cache_key: &KernelCacheKey,
        compiler: &C,
    ) -> Option<ReadyArtifact<A>>
    where
        C: ArtifactCompiler<Artifact = A, Stored = S>,
    {
        let stored = self.storer.take(cache_key)?;
        let artifact = self.decode_or_purge(id, compiler, stored, |s| s.purge(cache_key))?;
        Some(make_ready_artifact::<C>(artifact, None))
    }

    fn take_valid_stored_by_source<C>(
        &mut self,
        id: &ArtifactId<C::Variant>,
        source: &Arc<str>,
        compiler: &C,
    ) -> Option<ReadyArtifact<A>>
    where
        C: ArtifactCompiler<Artifact = A, Stored = S>,
    {
        let (key, stored) = self.storer.take_by_source(source)?;
        let artifact =
            self.decode_or_purge(id, compiler, stored, |s| s.purge_source(source, &key))?;
        Some(make_ready_artifact::<C>(artifact, Some(Arc::clone(source))))
    }

    fn hold_source_failure(
        &mut self,
        tracker: &Arc<ScopeTracker<A, S>>,
        source_key: InFlightSourceKey,
    ) -> CompilationReceipt<A, S> {
        let Some(source_slot) = self.sources.get_mut(&source_key) else {
            return CompilationReceipt::noop();
        };
        let slot_id = source_slot.slot_id;
        source_slot.active_receipt_count += 1;
        CompilationReceipt::source_failure(Arc::clone(tracker), source_key, slot_id)
    }

    fn drop_source_failure(&mut self, source_key: &InFlightSourceKey) -> CompilationReceipt<A, S> {
        self.sources.remove(source_key);
        CompilationReceipt::noop()
    }

    fn write_and_mark(
        &mut self,
        key: InFlightKernelKey,
        generation: u32,
        artifact: &A,
        source: Option<&str>,
        encode: impl FnOnce(&A) -> Option<S>,
    ) -> bool {
        let Some(encoded) = encode(artifact) else {
            return false;
        };
        if !self.storer.store(key.cache_key, encoded, source) {
            return false;
        }
        if let Some(slot) = self.kernels.get_mut(&key) {
            slot.mark_generation_persisted(generation);
        }
        true
    }
}

impl<A, S> ScopeArbitrator<A, S> {
    fn release_receipt(
        &mut self,
        key: InFlightKernelKey,
        source_hold: Option<(InFlightSourceKey, u64)>,
    ) {
        if let Some((source_key, slot_id)) = source_hold {
            self.release_source_failure(source_key, slot_id);
        }
        self.release_kernel_receipt(&key);
    }

    fn release_kernel_receipt(&mut self, key: &InFlightKernelKey) {
        let should_remove = self
            .kernels
            .get_mut(key)
            .is_some_and(|slot| slot.decrement_receipts() == 0);
        if should_remove {
            self.kernels.remove(key);
        }
    }

    fn release_source_failure(&mut self, source_key: InFlightSourceKey, slot_id: u64) {
        let should_remove = self
            .sources
            .get_mut(&source_key)
            .is_some_and(|slot| slot.release_receipt_for_slot_id(slot_id));
        if should_remove {
            self.sources.remove(&source_key);
        }
    }
}

/// RAII unwind handle guaranteeing that an unexpected panic during worker or inline compilation
/// fails waiting peers and any leader notifier so no receiver hangs.
struct InFlightGuard<'a, A: Send + Sync + 'static, S: StoreValue + Send + Sync + 'static> {
    tracker: &'a Arc<ScopeTracker<A, S>>,
    dispatcher: &'a Arc<TaskDispatcher>,
    kernel_key: Option<InFlightKernelKey>,
    source_key: Option<InFlightSourceKey>,
    leader: Option<WaiterNotifier<A, S>>,
}

impl<'a, A: Send + Sync + 'static, S: StoreValue + Send + Sync + 'static> InFlightGuard<'a, A, S> {
    fn new(
        tracker: &'a Arc<ScopeTracker<A, S>>,
        dispatcher: &'a Arc<TaskDispatcher>,
        kernel_key: InFlightKernelKey,
        source_key: Option<InFlightSourceKey>,
        leader: Option<WaiterNotifier<A, S>>,
    ) -> Self {
        Self {
            tracker,
            dispatcher,
            kernel_key: Some(kernel_key),
            source_key,
            leader,
        }
    }

    fn set_source_key(&mut self, source_key: InFlightSourceKey) {
        self.source_key = Some(source_key);
    }

    fn disarm(&mut self) {
        self.kernel_key = None;
        self.source_key = None;
        self.leader = None;
    }
}

impl<A: Send + Sync + 'static, S: StoreValue + Send + Sync + 'static> Drop
    for InFlightGuard<'_, A, S>
{
    fn drop(&mut self) {
        let Some(kernel_key) = self.kernel_key else {
            return;
        };
        self.tracker.abandon_on_unwind(
            kernel_key,
            self.source_key,
            self.leader.take(),
            self.dispatcher,
        );
    }
}

/// Behavior struct executing owned worker-pool and inline borrowed compilations, source
/// resolution, finalization, and per-device preparation for one request.
struct CompilationRunner<C: ArtifactCompiler, P: DevicePreparer> {
    request_index: usize,
    id: ArtifactId<C::Variant>,
    compiler: Arc<C>,
    preparer: Arc<P>,
    options: SubmissionOptions,
}

impl<C, P> CompilationRunner<C, P>
where
    C: ArtifactCompiler,
    P: DevicePreparer<Variant = C::Variant, Artifact = C::Artifact>,
{
    #[allow(clippy::too_many_arguments)]
    pub fn run_owned(
        self,
        kernel: SharedKernel,
        logger: Arc<ServerLogger>,
        sender: CompletionSender<C::Artifact, C::Stored, P::Prepared>,
        tracker: &Arc<ScopeTracker<C::Artifact, C::Stored>>,
        kernel_key: InFlightKernelKey,
        dispatcher: &Arc<TaskDispatcher>,
    ) {
        if sender.is_cancelled() {
            tracker.fail_local(kernel_key, None, dispatcher);
            return;
        }
        let mut guard = self.arm_guard(tracker, dispatcher, kernel_key, None, &sender);
        let (lowered, recording) = match self.lower(kernel.as_kernel(), &logger) {
            Ok(pair) => pair,
            Err(error) => {
                return self.fail_guarded(
                    &mut guard, tracker, kernel_key, None, error, sender, dispatcher,
                );
            }
        };
        let Some(reusable) = C::reusable_source(&lowered) else {
            guard.disarm();
            self.run_finalize(
                tracker, kernel_key, None, None, lowered, recording, sender, dispatcher,
            );
            return;
        };
        let source: Arc<str> = Arc::from(reusable);
        self.run_owned_resolve_source(
            tracker, &mut guard, kernel_key, source, lowered, recording, sender, dispatcher,
        );
    }

    pub fn run_borrowed(
        &self,
        kernel: &dyn CubeKernel,
        logger: &ServerLogger,
        tracker: &Arc<ScopeTracker<C::Artifact, C::Stored>>,
        cache_key: KernelCacheKey,
        dispatcher: &Arc<TaskDispatcher>,
    ) -> CompletedItem<C::Artifact, C::Stored, P::Prepared> {
        loop {
            match self.run_borrowed_once(kernel, logger, tracker, cache_key, dispatcher) {
                CompletedItem::RetryLocally { .. } => {}
                item => return item,
            }
        }
    }
}

impl<C, P> CompilationRunner<C, P>
where
    C: ArtifactCompiler,
    P: DevicePreparer<Variant = C::Variant, Artifact = C::Artifact>,
{
    fn new(
        request_index: usize,
        id: ArtifactId<C::Variant>,
        compiler: Arc<C>,
        preparer: Arc<P>,
        options: SubmissionOptions,
    ) -> Self {
        Self {
            request_index,
            id,
            compiler,
            preparer,
            options,
        }
    }

    fn clone_runner(&self) -> Self {
        Self {
            request_index: self.request_index,
            id: self.id.clone(),
            compiler: Arc::clone(&self.compiler),
            preparer: Arc::clone(&self.preparer),
            options: self.options,
        }
    }

    fn arm_guard<'a>(
        &self,
        tracker: &'a Arc<ScopeTracker<C::Artifact, C::Stored>>,
        dispatcher: &'a Arc<TaskDispatcher>,
        kernel_key: InFlightKernelKey,
        source_key: Option<InFlightSourceKey>,
        sender: &CompletionSender<C::Artifact, C::Stored, P::Prepared>,
    ) -> InFlightGuard<'a, C::Artifact, C::Stored> {
        let leader =
            WaiterNotifier::new(self.deliverer(sender.clone()), None, sender.cancel_flag());
        InFlightGuard::new(tracker, dispatcher, kernel_key, source_key, Some(leader))
    }

    fn needs_worker_prepare(&self, ready: &ReadyArtifact<C::Artifact>) -> bool {
        P::NEEDS_PREPARATION && !(self.options.skip_prepare_on_spill && ready.spill.is_some())
    }

    fn deliverer(
        &self,
        sender: CompletionSender<C::Artifact, C::Stored, P::Prepared>,
    ) -> DeliverFn<C::Artifact, C::Stored> {
        let runner = self.clone_runner();
        Box::new(move |payload, dispatcher| match payload {
            DeliveryPayload::Ready(boxed) => runner.deliver_async(sender, *boxed, dispatcher),
            DeliveryPayload::Failed(error) => sender.send(CompletedItem::Failed {
                request_index: runner.request_index,
                error,
                receipt: CompilationReceipt::noop(),
            }),
            DeliveryPayload::RetryLocally => sender.send(CompletedItem::RetryLocally {
                request_index: runner.request_index,
            }),
        })
    }

    fn deliver_async(
        self,
        sender: CompletionSender<C::Artifact, C::Stored, P::Prepared>,
        (ready, receipt, trace): ReadyDelivery<C::Artifact, C::Stored>,
        dispatcher: &Arc<TaskDispatcher>,
    ) {
        if sender.is_cancelled() {
            return;
        }
        if self.needs_worker_prepare(&ready) {
            dispatcher.dispatch(Box::new(move || {
                sender.send_if_live(|| self.prepare_on_current_thread(ready, receipt, trace));
            }));
            return;
        }
        sender.send_if_live(|| self.prepare_on_current_thread(ready, receipt, trace));
    }

    fn prepare_inline(
        &self,
        ready: ReadyArtifact<C::Artifact>,
        receipt: CompilationReceipt<C::Artifact, C::Stored>,
        trace: CompilationTrace,
        dispatcher: &TaskDispatcher,
    ) -> CompletedItem<C::Artifact, C::Stored, P::Prepared> {
        if self.needs_worker_prepare(&ready) {
            return dispatcher
                .dispatch_inline(|| self.prepare_on_current_thread(ready, receipt, trace));
        }
        self.prepare_on_current_thread(ready, receipt, trace)
    }

    fn prepare_on_current_thread(
        &self,
        ready: ReadyArtifact<C::Artifact>,
        receipt: CompilationReceipt<C::Artifact, C::Stored>,
        mut trace: CompilationTrace,
    ) -> CompletedItem<C::Artifact, C::Stored, P::Prepared> {
        if self.options.skip_prepare_on_spill
            && let Some(report) = ready.spill
        {
            drop(receipt);
            return CompletedItem::Spilled {
                request_index: self.request_index,
                report,
                outcome: trace.outcome,
            };
        }
        let started = Instant::now();
        let prepared = contain_compilation_panic(|| {
            self.preparer
                .prepare(&self.id, ready.artifact.as_ref())
                .map_err(LaunchError::from)
        });
        if P::NEEDS_PREPARATION {
            trace.work += started.elapsed();
        }
        match prepared {
            Ok(prepared) => CompletedItem::Ready {
                request_index: self.request_index,
                artifact: ready.artifact,
                prepared,
                spill: ready.spill,
                receipt,
                trace,
            },
            Err(error) => fail_prepared(receipt, self.request_index, error),
        }
    }

    fn lower(
        &self,
        kernel: &dyn CubeKernel,
        logger: &ServerLogger,
    ) -> Result<(C::Lowered, CompilationRecording), LaunchError> {
        let mut recording =
            CompilationRecording::for_worker_capturing_code(self.options.capture_code);
        let started = Instant::now();
        let lowered = contain_compilation_panic(|| {
            self.compiler
                .compile_ir(kernel, &self.id, &mut recording, logger)
        });
        recording.worked(started.elapsed());
        lowered.map(|lowered| (lowered, recording))
    }

    fn finalize_artifact(
        &self,
        source: Option<Arc<str>>,
        lowered: C::Lowered,
        recording: &mut CompilationRecording,
    ) -> Result<ReadyArtifact<C::Artifact>, LaunchError> {
        let started = Instant::now();
        let artifact =
            contain_compilation_panic(|| self.compiler.compile_artifact(&self.id, lowered));
        recording.worked(started.elapsed());
        artifact.map(|artifact| make_ready_artifact::<C>(artifact, source))
    }

    fn into_notifier(
        self,
        kernel: SharedKernel,
        logger: Arc<ServerLogger>,
        sender: CompletionSender<C::Artifact, C::Stored, P::Prepared>,
        kernel_key: InFlightKernelKey,
    ) -> WaiterNotifier<C::Artifact, C::Stored> {
        let cancelled = sender.cancel_flag();
        let deliverer = self.deliverer(sender.clone());
        let fallback: FallbackFn<C::Artifact, C::Stored> = Box::new(move |tracker, dispatcher| {
            self.dispatch_owned(kernel, logger, sender, &tracker, kernel_key, dispatcher);
        });
        WaiterNotifier::new(deliverer, Some(fallback), cancelled)
    }

    fn into_source_waiter(
        self,
        sender: CompletionSender<C::Artifact, C::Stored, P::Prepared>,
        kernel_key: InFlightKernelKey,
        source_key: InFlightSourceKey,
        source: Arc<str>,
        lowered: C::Lowered,
        lower_trace: CompilationTrace,
    ) -> SourceWaiter<C::Artifact, C::Stored> {
        let cancelled = sender.cancel_flag();
        let deliverer = self.deliverer(sender.clone());
        let trace_for_fallback = lower_trace.clone();
        let fallback: FallbackFn<C::Artifact, C::Stored> = Box::new(move |tracker, dispatcher| {
            let recording = CompilationRecording::from_worker_trace(
                self.options.capture_code,
                trace_for_fallback,
            );
            self.dispatch_finalize(
                &tracker, kernel_key, source_key, source, lowered, recording, sender, dispatcher,
            );
        });
        let waiter = WaiterNotifier::new(deliverer, Some(fallback), cancelled);
        (kernel_key, lower_trace, waiter)
    }

    fn dispatch_owned(
        self,
        kernel: SharedKernel,
        logger: Arc<ServerLogger>,
        sender: CompletionSender<C::Artifact, C::Stored, P::Prepared>,
        tracker: &Arc<ScopeTracker<C::Artifact, C::Stored>>,
        kernel_key: InFlightKernelKey,
        dispatcher: &Arc<TaskDispatcher>,
    ) {
        let tracker_clone = Arc::clone(tracker);
        let dispatcher_clone = Arc::clone(dispatcher);
        dispatcher.dispatch(Box::new(move || {
            self.run_owned(
                kernel,
                logger,
                sender,
                &tracker_clone,
                kernel_key,
                &dispatcher_clone,
            );
        }));
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_finalize(
        self,
        tracker: &Arc<ScopeTracker<C::Artifact, C::Stored>>,
        kernel_key: InFlightKernelKey,
        source_key: InFlightSourceKey,
        source: Arc<str>,
        lowered: C::Lowered,
        recording: CompilationRecording,
        sender: CompletionSender<C::Artifact, C::Stored, P::Prepared>,
        dispatcher: &Arc<TaskDispatcher>,
    ) {
        let tracker_clone = Arc::clone(tracker);
        let dispatcher_clone = Arc::clone(dispatcher);
        dispatcher.dispatch(Box::new(move || {
            self.run_finalize(
                &tracker_clone,
                kernel_key,
                Some(source_key),
                Some(source),
                lowered,
                recording,
                sender,
                &dispatcher_clone,
            );
        }));
    }

    #[allow(clippy::too_many_arguments)]
    fn run_owned_resolve_source(
        self,
        tracker: &Arc<ScopeTracker<C::Artifact, C::Stored>>,
        guard: &mut InFlightGuard<'_, C::Artifact, C::Stored>,
        kernel_key: InFlightKernelKey,
        source: Arc<str>,
        lowered: C::Lowered,
        recording: CompilationRecording,
        sender: CompletionSender<C::Artifact, C::Stored, P::Prepared>,
        dispatcher: &Arc<TaskDispatcher>,
    ) {
        let source_key = InFlightSourceKey {
            environment_generation: kernel_key.environment_generation,
            source_hash: StableHasher::hash_one(&source.as_ref()),
        };
        let decision = {
            let mut arbitrator = tracker.arbitrator.lock();
            let id = self.id.clone();
            let compiler = Arc::clone(&self.compiler);
            arbitrator.arbitrate_source(
                &id,
                source_key,
                &source,
                compiler.as_ref(),
                (self, lowered, recording, sender),
                |(runner, lowered, recording, sender)| {
                    let trace = recording.into_trace(CompilationOutcome::Rekeyed);
                    let waiter = runner.into_source_waiter(
                        sender,
                        kernel_key,
                        source_key,
                        Arc::clone(&source),
                        lowered,
                        trace,
                    );
                    (waiter, ())
                },
            )
        };
        guard.disarm();

        match decision {
            SourceArbitration::Hit(ready, (runner, _, recording, sender)) => runner
                .complete_and_send(
                    tracker,
                    kernel_key,
                    None,
                    ready,
                    recording,
                    CompilationOutcome::Rekeyed,
                    sender,
                    dispatcher,
                ),
            SourceArbitration::FailedHit(error, (runner, _, _, sender)) => {
                runner.run_source_failure(tracker, kernel_key, error, sender, dispatcher)
            }
            SourceArbitration::Attached(()) => {}
            SourceArbitration::Finalize((runner, lowered, recording, sender)) => runner
                .dispatch_finalize(
                    tracker, kernel_key, source_key, source, lowered, recording, sender, dispatcher,
                ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_finalize(
        self,
        tracker: &Arc<ScopeTracker<C::Artifact, C::Stored>>,
        kernel_key: InFlightKernelKey,
        source_key: Option<InFlightSourceKey>,
        source: Option<Arc<str>>,
        lowered: C::Lowered,
        mut recording: CompilationRecording,
        sender: CompletionSender<C::Artifact, C::Stored, P::Prepared>,
        dispatcher: &Arc<TaskDispatcher>,
    ) {
        let mut guard = self.arm_guard(tracker, dispatcher, kernel_key, source_key, &sender);
        let ready = self.finalize_artifact(source, lowered, &mut recording);
        guard.disarm();

        let ready = match ready {
            Ok(ready) => ready,
            Err(error) => {
                return self
                    .fail_sender(tracker, kernel_key, source_key, error, sender, dispatcher);
            }
        };
        self.complete_and_send(
            tracker,
            kernel_key,
            source_key,
            ready,
            recording,
            CompilationOutcome::Compiled,
            sender,
            dispatcher,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn complete_and_send(
        self,
        tracker: &Arc<ScopeTracker<C::Artifact, C::Stored>>,
        kernel_key: InFlightKernelKey,
        source_key: Option<InFlightSourceKey>,
        ready: ReadyArtifact<C::Artifact>,
        recording: CompilationRecording,
        outcome: CompilationOutcome,
        sender: CompletionSender<C::Artifact, C::Stored, P::Prepared>,
        dispatcher: &Arc<TaskDispatcher>,
    ) {
        let receipt = tracker.complete_kernel_and_notify_peers(
            kernel_key,
            source_key,
            ready.clone(),
            dispatcher,
        );
        let trace = recording.into_trace(outcome);
        sender.send_if_live(|| self.prepare_on_current_thread(ready, receipt, trace));
    }

    fn run_source_failure(
        self,
        tracker: &Arc<ScopeTracker<C::Artifact, C::Stored>>,
        kernel_key: InFlightKernelKey,
        error: LaunchError,
        sender: CompletionSender<C::Artifact, C::Stored, P::Prepared>,
        dispatcher: &Arc<TaskDispatcher>,
    ) {
        let _ =
            tracker.fail_deterministic(kernel_key, None, error.clone(), false, None, dispatcher);
        sender.send(CompletedItem::Failed {
            request_index: self.request_index,
            error,
            receipt: CompilationReceipt::noop(),
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn fail_guarded(
        self,
        guard: &mut InFlightGuard<'_, C::Artifact, C::Stored>,
        tracker: &Arc<ScopeTracker<C::Artifact, C::Stored>>,
        kernel_key: InFlightKernelKey,
        source_key: Option<InFlightSourceKey>,
        error: LaunchError,
        sender: CompletionSender<C::Artifact, C::Stored, P::Prepared>,
        dispatcher: &Arc<TaskDispatcher>,
    ) {
        guard.disarm();
        self.fail_sender(tracker, kernel_key, source_key, error, sender, dispatcher);
    }

    fn fail_sender(
        self,
        tracker: &Arc<ScopeTracker<C::Artifact, C::Stored>>,
        kernel_key: InFlightKernelKey,
        source_key: Option<InFlightSourceKey>,
        error: LaunchError,
        sender: CompletionSender<C::Artifact, C::Stored, P::Prepared>,
        dispatcher: &Arc<TaskDispatcher>,
    ) {
        let receipt = tracker.handle_leader_failure(kernel_key, source_key, &error, dispatcher);
        sender.send(CompletedItem::Failed {
            request_index: self.request_index,
            error,
            receipt,
        });
    }

    fn run_borrowed_once(
        &self,
        kernel: &dyn CubeKernel,
        logger: &ServerLogger,
        tracker: &Arc<ScopeTracker<C::Artifact, C::Stored>>,
        cache_key: KernelCacheKey,
        dispatcher: &Arc<TaskDispatcher>,
    ) -> CompletedItem<C::Artifact, C::Stored, P::Prepared> {
        let decision = tracker.arbitrator.lock().arbitrate_kernel(
            tracker,
            &self.id,
            cache_key,
            self.compiler.as_ref(),
            (),
            |_, ()| {
                let (sender, receiver) = BatchReceiver::channel_with_expected_count(1);
                let deliverer = self.deliverer(sender.clone());
                let notifier = WaiterNotifier::new(deliverer, None, sender.cancel_flag());
                (notifier, receiver)
            },
        );
        match decision {
            KernelArbitration::Hit { ready, receipt, .. } => {
                self.prepare_inline(ready, receipt, CompilationTrace::loaded(), dispatcher)
            }
            KernelArbitration::Attached(receiver) => {
                await_borrowed_receiver(self.request_index, receiver)
            }
            KernelArbitration::Compile { kernel_key, .. } => {
                self.compile_borrowed_leader(kernel, logger, tracker, kernel_key, dispatcher)
            }
        }
    }

    fn compile_borrowed_leader(
        &self,
        kernel: &dyn CubeKernel,
        logger: &ServerLogger,
        tracker: &Arc<ScopeTracker<C::Artifact, C::Stored>>,
        kernel_key: InFlightKernelKey,
        dispatcher: &Arc<TaskDispatcher>,
    ) -> CompletedItem<C::Artifact, C::Stored, P::Prepared> {
        // Keep `InFlightGuard` outside `dispatch_inline` so both normal completion notifications
        // and unwind abandonment run after the inline execution permit has been released.
        let mut guard = InFlightGuard::new(tracker, dispatcher, kernel_key, None, None);
        let outcome = dispatcher.dispatch_inline(|| {
            self.run_borrowed_inside_permit(kernel, logger, tracker, &mut guard, kernel_key)
        });
        match outcome {
            BorrowedPermitOutcome::Compiled {
                source_key,
                ready,
                recording,
                outcome,
            } => self.finish_borrowed_compiled(
                tracker, &mut guard, kernel_key, source_key, ready, recording, outcome, dispatcher,
            ),
            BorrowedPermitOutcome::Failed { source_key, error } => self.finish_borrowed_failed(
                tracker, &mut guard, kernel_key, source_key, error, dispatcher,
            ),
            BorrowedPermitOutcome::AwaitSource(receiver) => {
                await_borrowed_receiver(self.request_index, receiver)
            }
        }
    }

    fn run_borrowed_inside_permit(
        &self,
        kernel: &dyn CubeKernel,
        logger: &ServerLogger,
        tracker: &Arc<ScopeTracker<C::Artifact, C::Stored>>,
        guard: &mut InFlightGuard<'_, C::Artifact, C::Stored>,
        kernel_key: InFlightKernelKey,
    ) -> BorrowedPermitOutcome<C::Artifact, C::Stored, P::Prepared> {
        let (lowered, recording) = match self.lower(kernel, logger) {
            Ok(pair) => pair,
            Err(error) => {
                return BorrowedPermitOutcome::Failed {
                    source_key: None,
                    error,
                };
            }
        };
        let Some(reusable) = C::reusable_source(&lowered) else {
            return self.finalize_borrowed(None, None, lowered, recording);
        };
        let source: Arc<str> = Arc::from(reusable);
        self.resolve_borrowed_source(tracker, guard, kernel_key, source, lowered, recording)
    }

    fn resolve_borrowed_source(
        &self,
        tracker: &Arc<ScopeTracker<C::Artifact, C::Stored>>,
        guard: &mut InFlightGuard<'_, C::Artifact, C::Stored>,
        kernel_key: InFlightKernelKey,
        source: Arc<str>,
        lowered: C::Lowered,
        recording: CompilationRecording,
    ) -> BorrowedPermitOutcome<C::Artifact, C::Stored, P::Prepared> {
        let source_key = InFlightSourceKey {
            environment_generation: kernel_key.environment_generation,
            source_hash: StableHasher::hash_one(&source.as_ref()),
        };
        let decision = tracker.arbitrator.lock().arbitrate_source(
            &self.id,
            source_key,
            &source,
            self.compiler.as_ref(),
            (lowered, recording),
            |(lowered, recording)| {
                let (sender, receiver) = BatchReceiver::channel_with_expected_count(1);
                let trace = recording.into_trace(CompilationOutcome::Rekeyed);
                let waiter = self.clone_runner().into_source_waiter(
                    sender,
                    kernel_key,
                    source_key,
                    Arc::clone(&source),
                    lowered,
                    trace,
                );
                (waiter, receiver)
            },
        );
        match decision {
            SourceArbitration::Hit(ready, (_, recording)) => BorrowedPermitOutcome::Compiled {
                source_key: None,
                ready,
                recording,
                outcome: CompilationOutcome::Rekeyed,
            },
            SourceArbitration::FailedHit(error, _) => BorrowedPermitOutcome::Failed {
                source_key: None,
                error,
            },
            SourceArbitration::Attached(receiver) => finish_borrowed_attached(guard, receiver),
            SourceArbitration::Finalize((lowered, recording)) => {
                self.finalize_borrowed_source(guard, source_key, source, lowered, recording)
            }
        }
    }

    fn finalize_borrowed_source(
        &self,
        guard: &mut InFlightGuard<'_, C::Artifact, C::Stored>,
        source_key: InFlightSourceKey,
        source: Arc<str>,
        lowered: C::Lowered,
        recording: CompilationRecording,
    ) -> BorrowedPermitOutcome<C::Artifact, C::Stored, P::Prepared> {
        guard.set_source_key(source_key);
        self.finalize_borrowed(Some(source_key), Some(source), lowered, recording)
    }

    fn finalize_borrowed(
        &self,
        source_key: Option<InFlightSourceKey>,
        source: Option<Arc<str>>,
        lowered: C::Lowered,
        mut recording: CompilationRecording,
    ) -> BorrowedPermitOutcome<C::Artifact, C::Stored, P::Prepared> {
        match self.finalize_artifact(source, lowered, &mut recording) {
            Ok(ready) => BorrowedPermitOutcome::Compiled {
                source_key,
                ready,
                recording,
                outcome: CompilationOutcome::Compiled,
            },
            Err(error) => BorrowedPermitOutcome::Failed { source_key, error },
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_borrowed_compiled(
        &self,
        tracker: &Arc<ScopeTracker<C::Artifact, C::Stored>>,
        guard: &mut InFlightGuard<'_, C::Artifact, C::Stored>,
        kernel_key: InFlightKernelKey,
        source_key: Option<InFlightSourceKey>,
        ready: ReadyArtifact<C::Artifact>,
        recording: CompilationRecording,
        outcome: CompilationOutcome,
        dispatcher: &Arc<TaskDispatcher>,
    ) -> CompletedItem<C::Artifact, C::Stored, P::Prepared> {
        guard.disarm();
        let receipt = tracker.complete_kernel_and_notify_peers(
            kernel_key,
            source_key,
            ready.clone(),
            dispatcher,
        );
        self.prepare_inline(ready, receipt, recording.into_trace(outcome), dispatcher)
    }

    fn finish_borrowed_failed(
        &self,
        tracker: &Arc<ScopeTracker<C::Artifact, C::Stored>>,
        guard: &mut InFlightGuard<'_, C::Artifact, C::Stored>,
        kernel_key: InFlightKernelKey,
        source_key: Option<InFlightSourceKey>,
        error: LaunchError,
        dispatcher: &Arc<TaskDispatcher>,
    ) -> CompletedItem<C::Artifact, C::Stored, P::Prepared> {
        guard.disarm();
        let receipt = tracker.handle_leader_failure(kernel_key, source_key, &error, dispatcher);
        CompletedItem::Failed {
            request_index: self.request_index,
            error,
            receipt,
        }
    }
}

/// Per-scope compilation deduplicator, reusable-source coordinator, and post-load persister.
pub struct ScopeTracker<A, S> {
    arbitrator: Mutex<ScopeArbitrator<A, S>>,
}

impl<A: Send + Sync + 'static, S: StoreValue + Send + Sync + 'static> ScopeTracker<A, S> {
    /// Creates a new scope tracker owning `storer`.
    pub fn new(storer: ArtifactStorer<S>) -> Self {
        Self {
            arbitrator: Mutex::new(ScopeArbitrator::new(storer)),
        }
    }

    /// Submits an owned kernel request into this scope, hitting in-flight/store caches or
    /// scheduling compilation and preparation onto `dispatcher`.
    #[allow(clippy::too_many_arguments)]
    pub fn track_owned<C, P>(
        self: &Arc<Self>,
        request_index: usize,
        id: ArtifactId<C::Variant>,
        kernel: SharedKernel,
        compiler: Arc<C>,
        preparer: Arc<P>,
        logger: Arc<ServerLogger>,
        dispatcher: &Arc<TaskDispatcher>,
        options: SubmissionOptions,
        sender: CompletionSender<A, S, P::Prepared>,
    ) where
        C: ArtifactCompiler<Artifact = A, Stored = S>,
        P: DevicePreparer<Variant = C::Variant, Artifact = A>,
    {
        let cache_key = compiler.store_key(&id, BuildStamp::current());
        let runner = CompilationRunner::new(
            request_index,
            id.clone(),
            Arc::clone(&compiler),
            preparer,
            options,
        );
        let decision = self.arbitrator.lock().arbitrate_kernel(
            self,
            &id,
            cache_key,
            compiler.as_ref(),
            (runner, kernel, logger, sender),
            |kernel_key, (runner, kernel, logger, sender)| {
                (runner.into_notifier(kernel, logger, sender, kernel_key), ())
            },
        );
        match decision {
            KernelArbitration::Hit {
                ready,
                receipt,
                payload: (runner, _, _, sender),
            } => runner.deliver_async(
                sender,
                (ready, receipt, CompilationTrace::loaded()),
                dispatcher,
            ),
            KernelArbitration::Attached(()) => {}
            KernelArbitration::Compile {
                kernel_key,
                payload: (runner, kernel, logger, sender),
            } => runner.dispatch_owned(kernel, logger, sender, self, kernel_key, dispatcher),
        }
    }

    /// Resolves a borrowed kernel request synchronously on the calling thread, attaching to
    /// in-flight compilations without holding an execution permit and compiling inline with
    /// inline priority on a miss.
    #[allow(clippy::too_many_arguments)]
    pub fn track_borrowed<C, P>(
        self: &Arc<Self>,
        request_index: usize,
        id: ArtifactId<C::Variant>,
        kernel: &dyn CubeKernel,
        compiler: Arc<C>,
        preparer: Arc<P>,
        logger: Arc<ServerLogger>,
        dispatcher: &Arc<TaskDispatcher>,
        options: SubmissionOptions,
    ) -> CompletedItem<A, S, P::Prepared>
    where
        C: ArtifactCompiler<Artifact = A, Stored = S>,
        P: DevicePreparer<Variant = C::Variant, Artifact = A>,
    {
        let cache_key = compiler.store_key(&id, BuildStamp::current());
        let runner = CompilationRunner::new(request_index, id, compiler, preparer, options);
        runner.run_borrowed(kernel, &logger, self, cache_key, dispatcher)
    }

    /// Confirms post-load persistence for `key` under `encode`, keeping the receipt's hold until
    /// dropped.
    pub fn confirm_loaded(
        &self,
        key: InFlightKernelKey,
        artifact: Arc<A>,
        source: Option<Arc<str>>,
        encode: impl FnOnce(&A) -> Option<S>,
    ) -> bool {
        self.arbitrator
            .lock()
            .persist_kernel(key, artifact, source, encode)
    }
}

impl<A, S> ScopeTracker<A, S> {
    /// Releases an unconfirmed or confirmed receipt's hold on `key` and any counted source slot,
    /// retiring slots when their receipt count reaches zero.
    pub fn release_receipt(
        &self,
        key: InFlightKernelKey,
        source_hold: Option<(InFlightSourceKey, u64)>,
    ) {
        self.arbitrator.lock().release_receipt(key, source_hold);
    }

    /// Releases a deterministic source-failure batch hold on `(source_key, slot_id)`.
    pub fn release_source_failure(&self, source_key: InFlightSourceKey, slot_id: u64) {
        self.arbitrator
            .lock()
            .release_source_failure(source_key, slot_id);
    }
}

/// Snapshot of active kernel and reusable-source slot counts in [`ScopeTracker`].
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActiveSlotCounts {
    /// Number of active kernel slots.
    pub kernel_count: usize,
    /// Number of active reusable-source slots.
    pub source_count: usize,
}

#[cfg(test)]
impl<A: Send + Sync + 'static, S: StoreValue + Send + Sync + 'static> ScopeTracker<A, S> {
    pub fn active_slot_counts(&self) -> ActiveSlotCounts {
        let arbitrator = self.arbitrator.lock();
        ActiveSlotCounts {
            kernel_count: arbitrator.kernels.len(),
            source_count: arbitrator.sources.len(),
        }
    }

    pub fn insert_ready_slot_for_test(
        self: &Arc<Self>,
        key: InFlightKernelKey,
        artifact: Arc<A>,
        receipt_count: usize,
    ) -> (CompilationReceipt<A, S>, CompilationReceipt<A, S>) {
        let ready = ReadyArtifact {
            artifact,
            source: None,
            spill: None,
        };
        {
            let mut arbitrator = self.arbitrator.lock();
            let mut slot = KernelSlotKeeper::new();
            let _ = slot.complete_ready(ready.clone());
            slot.increment_receipt_count(receipt_count);
            arbitrator.kernels.insert(key, slot);
        }
        (
            make_receipt(self, key, &ready, None),
            make_receipt(self, key, &ready, None),
        )
    }

    pub fn insert_failed_source_slot_for_test(
        self: &Arc<Self>,
        source_key: InFlightSourceKey,
        error: LaunchError,
    ) -> CompilationReceipt<A, S> {
        let mut arbitrator = self.arbitrator.lock();
        let slot_id = arbitrator.allocate_source_slot_id();
        let mut slot = SourceSlotKeeper::with_slot_id(slot_id);
        let _ = slot.complete_failed(error);
        arbitrator.sources.insert(source_key, slot);
        arbitrator.hold_source_failure(self, source_key)
    }
}

impl<A: Send + Sync + 'static, S: StoreValue + Send + Sync + 'static> ScopeTracker<A, S> {
    fn complete_kernel_and_notify_peers(
        self: &Arc<Self>,
        kernel_key: InFlightKernelKey,
        source_key: Option<InFlightSourceKey>,
        ready: ReadyArtifact<A>,
        dispatcher: &Arc<TaskDispatcher>,
    ) -> CompilationReceipt<A, S> {
        let mut deliveries = Vec::new();
        // Transition the source slot to `Ready` before completing the leader's kernel slot so
        // `hold_source_receipts` sees `SourceSlotState::Ready` for both waiters and leader.
        let leader_receipt = {
            let mut arbitrator = self.arbitrator.lock();
            if let Some(key) = source_key {
                arbitrator.complete_source(self, key, &ready, &mut deliveries);
            }
            arbitrator.complete_kernel(self, kernel_key, &ready, &mut deliveries)
        };
        for (waiter, payload) in deliveries {
            waiter.notify(payload, dispatcher);
        }
        leader_receipt
    }

    fn handle_leader_failure(
        self: &Arc<Self>,
        kernel_key: InFlightKernelKey,
        source_key: Option<InFlightSourceKey>,
        error: &LaunchError,
        dispatcher: &Arc<TaskDispatcher>,
    ) -> CompilationReceipt<A, S> {
        if is_device_local_failure(error) {
            self.fail_local(kernel_key, source_key, dispatcher);
            return CompilationReceipt::noop();
        }
        self.fail_deterministic(
            kernel_key,
            source_key,
            error.clone(),
            true,
            None,
            dispatcher,
        )
    }

    fn fail_deterministic(
        self: &Arc<Self>,
        kernel_key: InFlightKernelKey,
        source_key: Option<InFlightSourceKey>,
        error: LaunchError,
        hold_source_for_batch: bool,
        leader: Option<WaiterNotifier<A, S>>,
        dispatcher: &Arc<TaskDispatcher>,
    ) -> CompilationReceipt<A, S> {
        let mut failed: Vec<WaiterNotifier<A, S>> = leader.into_iter().collect();
        let receipt = {
            let mut arbitrator = self.arbitrator.lock();
            arbitrator.fail_kernel_deterministic(&kernel_key, &mut failed);
            match source_key {
                Some(key) => arbitrator.fail_source_deterministic(
                    self,
                    key,
                    &error,
                    hold_source_for_batch,
                    &mut failed,
                ),
                None => CompilationReceipt::noop(),
            }
        };
        for waiter in failed {
            waiter.notify(DeliveryPayload::Failed(error.clone()), dispatcher);
        }
        receipt
    }

    fn fail_local(
        self: &Arc<Self>,
        kernel_key: InFlightKernelKey,
        source_key: Option<InFlightSourceKey>,
        dispatcher: &Arc<TaskDispatcher>,
    ) {
        let mut fallbacks = Vec::new();
        let mut retries = Vec::new();
        {
            let mut arbitrator = self.arbitrator.lock();
            arbitrator.fail_kernel_local(&kernel_key, &mut fallbacks, &mut retries);
            if let Some(key) = source_key {
                arbitrator.fail_source_local(&key, &mut fallbacks, &mut retries);
            }
        }
        for fallback in fallbacks {
            fallback(Arc::clone(self), dispatcher);
        }
        for waiter in retries {
            waiter.notify(DeliveryPayload::RetryLocally, dispatcher);
        }
    }

    fn abandon_on_unwind(
        self: &Arc<Self>,
        kernel_key: InFlightKernelKey,
        source_key: Option<InFlightSourceKey>,
        leader: Option<WaiterNotifier<A, S>>,
        dispatcher: &Arc<TaskDispatcher>,
    ) {
        let error = LaunchError::CompilationError(CompilationError::Generic {
            reason: String::from("compilation task aborted unexpectedly"),
            backtrace: cubecl_environment::backtrace::BackTrace::capture(),
        });
        let _ = self.fail_deterministic(kernel_key, source_key, error, false, leader, dispatcher);
    }
}

/// Builds a [`ReadyArtifact`] with the compiler's register-spill report filtered to active spills.
fn make_ready_artifact<C: ArtifactCompiler>(
    artifact: C::Artifact,
    source: Option<Arc<str>>,
) -> ReadyArtifact<C::Artifact> {
    ReadyArtifact {
        spill: C::spill_report(&artifact).filter(SpillReport::spills),
        artifact: Arc::new(artifact),
        source,
    }
}

/// Wraps a ready delivery payload for a subscriber's delivery closure.
fn ready_payload<A, S>(
    ready: ReadyArtifact<A>,
    receipt: CompilationReceipt<A, S>,
    trace: CompilationTrace,
) -> DeliveryPayload<A, S> {
    DeliveryPayload::Ready(Box::new((ready, receipt, trace)))
}

/// Increments a ready source slot's receipt count when `source` names a live ready slot.
fn hold_source_receipts<A, S>(
    sources: &mut HashMap<InFlightSourceKey, SourceSlotKeeper<A, S>>,
    kernel_key: &InFlightKernelKey,
    source: Option<&str>,
    added_count: usize,
) -> Option<(InFlightSourceKey, u64)> {
    let text = source?;
    let source_key = InFlightSourceKey {
        environment_generation: kernel_key.environment_generation,
        source_hash: StableHasher::hash_one(&text),
    };
    let slot = sources.get_mut(&source_key)?;
    if !matches!(slot.state, SourceSlotState::Ready(_)) {
        return None;
    }
    slot.active_receipt_count += added_count;
    Some((source_key, slot.slot_id))
}

/// Attaches a subscriber to a compiling slot or returns a ready snapshot and receipt.
fn attach_or_hit_slot<A, S, T, R>(
    slot: &mut KernelSlotKeeper<A, S>,
    sources: &mut HashMap<InFlightSourceKey, SourceSlotKeeper<A, S>>,
    tracker: &Arc<ScopeTracker<A, S>>,
    kernel_key: InFlightKernelKey,
    payload: T,
    build_notifier: impl FnOnce(InFlightKernelKey, T) -> (WaiterNotifier<A, S>, R),
) -> KernelArbitration<A, S, T, R> {
    if let Some(ready) = slot.ready.clone() {
        slot.increment_receipt_count(1);
        let source_hold = hold_source_receipts(sources, &kernel_key, ready.source.as_deref(), 1);
        return KernelArbitration::Hit {
            receipt: make_receipt(tracker, kernel_key, &ready, source_hold),
            ready,
            payload,
        };
    }
    let (notifier, attached) = build_notifier(kernel_key, payload);
    slot.keep_notifier(notifier);
    KernelArbitration::Attached(attached)
}

/// Attaches `build_waiter(payload)` to a compiling `slot` and returns
/// [`SourceArbitration::Attached`].
fn attach_source_waiter<A, S, T, R>(
    slot: &mut SourceSlotKeeper<A, S>,
    payload: T,
    build_waiter: impl FnOnce(T) -> (SourceWaiter<A, S>, R),
) -> SourceArbitration<A, T, R> {
    let (waiter, attached) = build_waiter(payload);
    slot.keep_waiter(waiter);
    SourceArbitration::Attached(attached)
}

/// Builds an armed [`CompilationReceipt`] for `ready` under `kernel_key`.
fn make_receipt<A, S>(
    tracker: &Arc<ScopeTracker<A, S>>,
    kernel_key: InFlightKernelKey,
    ready: &ReadyArtifact<A>,
    source_hold: Option<(InFlightSourceKey, u64)>,
) -> CompilationReceipt<A, S> {
    CompilationReceipt::new(
        Arc::clone(tracker),
        kernel_key,
        Arc::clone(&ready.artifact),
        ready.source.clone(),
        source_hold,
    )
}

/// Disarms `guard` and returns the receiver for a borrowed request attached to a source slot.
fn finish_borrowed_attached<A: Send + Sync + 'static, S: StoreValue + Send + Sync + 'static, P>(
    guard: &mut InFlightGuard<'_, A, S>,
    receiver: BatchReceiver<A, S, P>,
) -> BorrowedPermitOutcome<A, S, P> {
    guard.disarm();
    BorrowedPermitOutcome::AwaitSource(receiver)
}

/// Releases an unconfirmed receipt after per-device preparation failed and returns the failed item.
fn fail_prepared<A, S, P>(
    receipt: CompilationReceipt<A, S>,
    request_index: usize,
    error: LaunchError,
) -> CompletedItem<A, S, P> {
    drop(receipt);
    CompletedItem::Failed {
        request_index,
        error,
        receipt: CompilationReceipt::noop(),
    }
}

/// Awaits one completion item on a borrowed request's temporary receiver.
fn await_borrowed_receiver<A, S, P>(
    request_index: usize,
    mut receiver: BatchReceiver<A, S, P>,
) -> CompletedItem<A, S, P> {
    receiver
        .next_completed()
        .unwrap_or(CompletedItem::RetryLocally { request_index })
}

/// Whether `error` reflects a device-local failure that must not poison compatible peer devices.
fn is_device_local_failure(error: &LaunchError) -> bool {
    error.is_device_poisoned() || matches!(error, LaunchError::OutOfMemory { .. })
}

/// Runs one compiler or preparer step, converting any panic into [`CompilationError::Generic`]
/// so worker threads remain healthy and sibling kernels still compile.
fn contain_compilation_panic<R>(
    step: impl FnOnce() -> Result<R, LaunchError>,
) -> Result<R, LaunchError> {
    #[cfg(feature = "std")]
    {
        std::panic::catch_unwind(core::panic::AssertUnwindSafe(step)).unwrap_or_else(|payload| {
            let message = payload
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| payload.downcast_ref::<&str>().copied())
                .unwrap_or("no message");
            Err(LaunchError::CompilationError(CompilationError::Generic {
                reason: alloc::format!("the compiler panicked: {message}"),
                backtrace: cubecl_environment::backtrace::BackTrace::capture(),
            }))
        })
    }
    #[cfg(not(feature = "std"))]
    step()
}

#[cfg(test)]
mod tests {
    use super::super::super::PersistenceSpec;
    use super::*;
    use crate::id::KernelId;

    struct KernelA;
    struct KernelB;

    #[test]
    fn uncounted_source_receipt_drop_does_not_remove_compiling_source_slot() {
        let tracker = Arc::new(ScopeTracker::<u32, u32>::new(ArtifactStorer::open(
            &PersistenceSpec::Disabled,
        )));
        let key_a = InFlightKernelKey {
            environment_generation: None,
            cache_key: KernelCacheKey::new(&KernelId::new::<KernelA>(), BuildStamp::current()),
        };
        let key_b = InFlightKernelKey {
            environment_generation: None,
            cache_key: KernelCacheKey::new(&KernelId::new::<KernelB>(), BuildStamp::current()),
        };
        let source_key = InFlightSourceKey {
            environment_generation: None,
            source_hash: StableHasher::hash_one(&"shared"),
        };

        let (source_slot_id, receipt_a) = {
            let mut arbitrator = tracker.arbitrator.lock();
            // Fresh compiling source slot for `"shared"` owned by another kernel, with a waiting
            // waiter attached.
            let slot_id = arbitrator.allocate_source_slot_id();
            let mut source_slot = SourceSlotKeeper::with_slot_id(slot_id);
            let waiter =
                WaiterNotifier::new(Box::new(|_, _| {}), None, Arc::new(AtomicBool::new(false)));
            source_slot.keep_waiter((key_b, CompilationTrace::loaded(), waiter));
            arbitrator.sources.insert(source_key, source_slot);

            // Kernel A completes via StoreHit with reusable source text `"shared"` while the
            // fresh `Compiling` source slot exists.
            arbitrator.kernels.insert(key_a, KernelSlotKeeper::new());
            let mut deliveries = Vec::new();
            let receipt = arbitrator.complete_kernel(
                &tracker,
                key_a,
                &ReadyArtifact {
                    artifact: Arc::new(1),
                    source: Some(Arc::from("shared")),
                    spill: None,
                },
                &mut deliveries,
            );
            (slot_id, receipt)
        };

        assert_eq!(tracker.active_slot_counts().source_count, 1);
        drop(receipt_a);
        assert_eq!(
            tracker.active_slot_counts().kernel_count,
            0,
            "kernel A's slot should retire once its receipt drops"
        );
        assert_eq!(
            tracker.active_slot_counts().source_count,
            1,
            "dropping an uncounted StoreHit receipt must not remove a live Compiling source slot"
        );
        // Even a stale release carrying a mismatched slot_id or while Compiling leaves it intact.
        tracker.release_source_failure(source_key, source_slot_id);
        assert_eq!(tracker.active_slot_counts().source_count, 1);
    }

    #[test]
    fn cancelled_source_resumer_with_live_owned_peer_promotes_peer_on_local_failure() {
        let tracker = Arc::new(ScopeTracker::<u32, u32>::new(ArtifactStorer::open(
            &PersistenceSpec::Disabled,
        )));
        let dispatcher = Arc::new(TaskDispatcher::inline());
        let key_a = InFlightKernelKey {
            environment_generation: None,
            cache_key: KernelCacheKey::new(&KernelId::new::<KernelA>(), BuildStamp::current()),
        };
        let key_b = InFlightKernelKey {
            environment_generation: None,
            cache_key: KernelCacheKey::new(&KernelId::new::<KernelB>(), BuildStamp::current()),
        };
        let source_key = InFlightSourceKey {
            environment_generation: None,
            source_hash: StableHasher::hash_one(&"shared"),
        };

        let promoted = Arc::new(AtomicBool::new(false));
        let peer_received_retry = Arc::new(AtomicBool::new(false));
        let promoted_clone = Arc::clone(&promoted);
        let retry_clone = Arc::clone(&peer_received_retry);

        {
            let mut arbitrator = tracker.arbitrator.lock();
            arbitrator.kernels.insert(key_a, KernelSlotKeeper::new());

            // Kernel B has a live owned peer attached with a fallback compiler.
            let mut slot_b = KernelSlotKeeper::new();
            slot_b.keep_notifier(WaiterNotifier::new(
                Box::new(move |payload, _| {
                    if matches!(payload, DeliveryPayload::RetryLocally) {
                        retry_clone.store(true, Ordering::SeqCst);
                    }
                }),
                Some(Box::new(move |_, _| {
                    promoted_clone.store(true, Ordering::SeqCst);
                })),
                Arc::new(AtomicBool::new(false)),
            ));
            arbitrator.kernels.insert(key_b, slot_b);

            // Source slot has a cancelled source waiter for Kernel B.
            let slot_id = arbitrator.allocate_source_slot_id();
            let mut source_slot = SourceSlotKeeper::with_slot_id(slot_id);
            source_slot.keep_waiter((
                key_b,
                CompilationTrace::loaded(),
                WaiterNotifier::new(
                    Box::new(|_, _| {}),
                    Some(Box::new(|_, _| {
                        panic!("cancelled resumer fallback should not be promoted");
                    })),
                    Arc::new(AtomicBool::new(true)),
                ),
            ));
            arbitrator.sources.insert(source_key, source_slot);
        }

        // Source leader hits a device-local failure (DevicePoisoned).
        let poison = LaunchError::CompilationError(CompilationError::DevicePoisoned(
            crate::driver::DevicePoison::new("poisoned leader"),
        ));
        let _ = tracker.handle_leader_failure(key_a, Some(source_key), &poison, &dispatcher);

        assert!(
            promoted.load(Ordering::SeqCst),
            "live owned peer on K_B should be promoted instead of receiving RetryLocally"
        );
        assert!(
            !peer_received_retry.load(Ordering::SeqCst),
            "live owned peer on K_B should never receive RetryLocally"
        );
        assert_eq!(tracker.active_slot_counts().source_count, 0);
        assert_eq!(
            tracker.active_slot_counts().kernel_count,
            1,
            "K_B slot should remain active for the promoted peer"
        );
    }
}
