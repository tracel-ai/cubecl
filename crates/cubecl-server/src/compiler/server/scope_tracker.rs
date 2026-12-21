//! Crate-private per-scope deduplicator, reusable-source coordinator, and post-load persister.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::{Drain, Vec};
use core::sync::atomic::{AtomicBool, Ordering};

use cubecl_common::hash::StableHasher;
use cubecl_common::profile::Instant;
use cubecl_environment::collections::{HashMap, HashSet};
use cubecl_environment::environment::BuildStamp;
use cubecl_environment::persistence::StoreValue;

use super::super::{
    ArtifactCompiler, ArtifactId, CompilationError, CompilationOutcome, CompilationRecording,
    CompilationTrace, DevicePreparer, KernelCacheKey, SharedKernel, SpillReport,
};
use super::{
    ArtifactStorer, BatchReceiver, CompilationReceipt, CompletedItem, CompletionSender,
    InFlightKernelKey, InFlightSourceKey, ScopeLock, SubmissionOptions, TaskDispatcher,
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

/// State of an active compilation slot in [`ScopeArbitrator`].
enum KernelSlotState<A> {
    Compiling,
    Ready(ReadyArtifact<A>),
}

/// Boxed ready delivery payload carried inside [`DeliveryPayload::Ready`].
struct ReadyDelivery<A, S> {
    pub ready: ReadyArtifact<A>,
    pub receipt: CompilationReceipt<A, S>,
    pub trace: CompilationTrace,
}

/// Terminal delivery payload passed to a subscriber's [`CompletionDeliverer`].
enum DeliveryPayload<A, S> {
    Ready(Box<ReadyDelivery<A, S>>),
    Failed(LaunchError),
    RetryLocally,
}

type DeliverFn<A, S> =
    Box<dyn FnOnce(DeliveryPayload<A, S>, &Arc<TaskDispatcher>) + Send + 'static>;
type FallbackFn<A, S> =
    Box<dyn FnOnce(Arc<ScopeTracker<A, S>>, &Arc<TaskDispatcher>) + Send + 'static>;
type PeerDelivery<A, S> = (WaiterNotifier<A, S>, CompilationReceipt<A, S>);
type OptionalPeerDelivery<A, S> = (WaiterNotifier<A, S>, Option<CompilationReceipt<A, S>>);

/// Wraps one subscriber's per-device preparation and channel delivery closure.
struct CompletionDeliverer<A, S> {
    deliver_fn: DeliverFn<A, S>,
}

impl<A, S> CompletionDeliverer<A, S> {
    pub fn new(
        deliver_fn: impl FnOnce(DeliveryPayload<A, S>, &Arc<TaskDispatcher>) + Send + 'static,
    ) -> Self {
        Self {
            deliver_fn: Box::new(deliver_fn),
        }
    }

    pub fn deliver(self, payload: DeliveryPayload<A, S>, dispatcher: &Arc<TaskDispatcher>) {
        (self.deliver_fn)(payload, dispatcher);
    }
}

/// Wraps a waiting peer's fallback compilation closure promoted when a leader fails locally.
struct FallbackCompiler<A, S> {
    compile_fn: FallbackFn<A, S>,
}

impl<A, S> FallbackCompiler<A, S> {
    pub fn new(
        compile_fn: impl FnOnce(Arc<ScopeTracker<A, S>>, &Arc<TaskDispatcher>) + Send + 'static,
    ) -> Self {
        Self {
            compile_fn: Box::new(compile_fn),
        }
    }

    pub fn compile(self, tracker: Arc<ScopeTracker<A, S>>, dispatcher: &Arc<TaskDispatcher>) {
        (self.compile_fn)(tracker, dispatcher);
    }
}

/// One subscriber attached to an active kernel compilation slot.
struct WaiterNotifier<A, S> {
    deliverer: CompletionDeliverer<A, S>,
    fallback: Option<FallbackCompiler<A, S>>,
    cancelled: Arc<AtomicBool>,
}

impl<A, S> WaiterNotifier<A, S> {
    pub fn new(
        deliverer: CompletionDeliverer<A, S>,
        fallback: Option<FallbackCompiler<A, S>>,
        cancelled: Arc<AtomicBool>,
    ) -> Self {
        Self {
            deliverer,
            fallback,
            cancelled,
        }
    }

    pub fn is_live(&self) -> bool {
        !self.cancelled.load(Ordering::Acquire)
    }

    pub fn notify_ready(
        self,
        ready: ReadyArtifact<A>,
        receipt: CompilationReceipt<A, S>,
        dispatcher: &Arc<TaskDispatcher>,
    ) {
        self.deliverer.deliver(
            DeliveryPayload::Ready(Box::new(ReadyDelivery {
                ready,
                receipt,
                trace: CompilationTrace::loaded(),
            })),
            dispatcher,
        );
    }

    pub fn notify_failed(self, error: LaunchError, dispatcher: &Arc<TaskDispatcher>) {
        self.deliverer
            .deliver(DeliveryPayload::Failed(error), dispatcher);
    }

    pub fn notify_retry_locally(self, dispatcher: &Arc<TaskDispatcher>) {
        self.deliverer
            .deliver(DeliveryPayload::RetryLocally, dispatcher);
    }

    pub fn into_fallback(self) -> Option<FallbackCompiler<A, S>> {
        self.fallback
    }
}

impl<A, S> WaiterNotifier<A, S> {
    fn has_fallback(&self) -> bool {
        self.fallback.is_some()
    }
}

/// Non-blocking continuation for a kernel that lowered to a reusable source currently being
/// finalized by another kernel.
struct SourceResumer<A, S> {
    kernel_key: InFlightKernelKey,
    lower_trace: CompilationTrace,
    deliverer: CompletionDeliverer<A, S>,
    fallback: Option<FallbackCompiler<A, S>>,
    cancelled: Arc<AtomicBool>,
}

impl<A, S> SourceResumer<A, S> {
    pub fn new(
        kernel_key: InFlightKernelKey,
        lower_trace: CompilationTrace,
        deliverer: CompletionDeliverer<A, S>,
        fallback: Option<FallbackCompiler<A, S>>,
        cancelled: Arc<AtomicBool>,
    ) -> Self {
        Self {
            kernel_key,
            lower_trace,
            deliverer,
            fallback,
            cancelled,
        }
    }

    pub fn is_live(&self) -> bool {
        !self.cancelled.load(Ordering::Acquire)
    }

    pub fn resume_fallback(
        self,
        tracker: Arc<ScopeTracker<A, S>>,
        dispatcher: &Arc<TaskDispatcher>,
    ) {
        match self.fallback {
            Some(fallback) => fallback.compile(tracker, dispatcher),
            None => self
                .deliverer
                .deliver(DeliveryPayload::RetryLocally, dispatcher),
        }
    }

    pub fn into_parts(
        self,
    ) -> (
        InFlightKernelKey,
        CompilationTrace,
        CompletionDeliverer<A, S>,
    ) {
        (self.kernel_key, self.lower_trace, self.deliverer)
    }
}

impl<A, S> SourceResumer<A, S> {
    fn has_fallback(&self) -> bool {
        self.fallback.is_some()
    }
}

/// Manages the state, waiting subscribers, live receipts, and persisted generations for one
/// active kernel slot.
struct KernelSlotKeeper<A, S> {
    state: KernelSlotState<A>,
    /// Waiting subscribers while `Compiling`. Arrival Usage: pushed on attach, drained on settle.
    notifiers: Vec<WaiterNotifier<A, S>>,
    active_receipt_count: usize,
    /// Environment generations already persisted for this slot. Membership Usage: tested on
    /// `confirm_loaded`.
    persisted_generations: HashSet<u32>,
}

impl<A, S> KernelSlotKeeper<A, S> {
    pub fn new() -> Self {
        Self {
            state: KernelSlotState::Compiling,
            notifiers: Vec::new(),
            active_receipt_count: 0,
            persisted_generations: HashSet::new(),
        }
    }

    pub fn ready_snapshot(&self) -> Option<ReadyArtifact<A>> {
        match &self.state {
            KernelSlotState::Compiling => None,
            KernelSlotState::Ready(ready) => Some(ready.clone()),
        }
    }

    pub fn keep_notifier(&mut self, notifier: WaiterNotifier<A, S>) {
        self.notifiers.push(notifier);
    }

    pub fn complete_ready(&mut self, ready: ReadyArtifact<A>) -> Drain<'_, WaiterNotifier<A, S>> {
        self.state = KernelSlotState::Ready(ready);
        self.notifiers.drain(..)
    }

    pub fn drain_notifiers(&mut self) -> Drain<'_, WaiterNotifier<A, S>> {
        self.notifiers.drain(..)
    }

    pub fn take_live_fallback(&mut self) -> Option<FallbackCompiler<A, S>> {
        let index = self
            .notifiers
            .iter()
            .position(|notifier| notifier.is_live() && notifier.has_fallback())?;
        self.notifiers.remove(index).into_fallback()
    }

    pub fn mark_generation_persisted(&mut self, generation: u32) -> bool {
        self.persisted_generations.insert(generation)
    }

    pub fn increment_receipts(&mut self, added_count: usize) {
        self.active_receipt_count += added_count;
    }

    pub fn decrement_receipts(&mut self) -> usize {
        self.active_receipt_count = self.active_receipt_count.saturating_sub(1);
        self.active_receipt_count
    }
}

impl<A, S> KernelSlotKeeper<A, S> {
    fn is_generation_persisted(&self, generation: u32) -> bool {
        self.persisted_generations.contains(&generation)
    }
}

/// State of an active reusable-source slot in [`ScopeArbitrator`].
enum SourceSlotState<A> {
    Compiling,
    Ready(ReadyArtifact<A>),
    Failed(LaunchError),
}

/// Manages active reusable-source continuations and keeps the finalized artifact or deterministic
/// failure available while any receipt referencing this exact slot instance remains live.
struct SourceSlotKeeper<A, S> {
    slot_id: u64,
    state: SourceSlotState<A>,
    /// Attached source continuations while finalizing. Arrival Usage: pushed on attach, drained on
    /// settle.
    resumers: Vec<SourceResumer<A, S>>,
    active_receipt_count: usize,
}

impl<A, S> SourceSlotKeeper<A, S> {
    pub fn new(slot_id: u64) -> Self {
        Self {
            slot_id,
            state: SourceSlotState::Compiling,
            resumers: Vec::new(),
            active_receipt_count: 0,
        }
    }

    pub fn slot_id(&self) -> u64 {
        self.slot_id
    }

    pub fn is_ready(&self) -> bool {
        matches!(self.state, SourceSlotState::Ready(_))
    }

    pub fn keep_resumer(&mut self, resumer: SourceResumer<A, S>) {
        self.resumers.push(resumer);
    }

    pub fn complete_ready(&mut self, ready: ReadyArtifact<A>) -> Drain<'_, SourceResumer<A, S>> {
        self.state = SourceSlotState::Ready(ready);
        self.resumers.drain(..)
    }

    pub fn complete_failed(&mut self, error: LaunchError) -> Drain<'_, SourceResumer<A, S>> {
        self.state = SourceSlotState::Failed(error);
        self.resumers.drain(..)
    }

    pub fn take_live_fallback_resumer(&mut self) -> Option<SourceResumer<A, S>> {
        let index = self
            .resumers
            .iter()
            .position(|resumer| resumer.is_live() && resumer.has_fallback())?;
        Some(self.resumers.remove(index))
    }

    pub fn into_resumers(self) -> Vec<SourceResumer<A, S>> {
        self.resumers
    }

    pub fn increment_receipts(&mut self, added_count: usize) {
        self.active_receipt_count += added_count;
    }

    pub fn release_matching_receipt(&mut self, expected_slot_id: u64) -> bool {
        if self.slot_id != expected_slot_id
            || matches!(self.state, SourceSlotState::Compiling)
            || self.active_receipt_count == 0
        {
            return false;
        }
        self.active_receipt_count -= 1;
        self.active_receipt_count == 0
    }
}

/// Decision produced by [`ScopeArbitrator::arbitrate_kernel`].
enum KernelArbitration<A, S> {
    ReadyHit {
        ready: ReadyArtifact<A>,
        receipt: CompilationReceipt<A, S>,
    },
    StoreHit {
        ready: ReadyArtifact<A>,
    },
    Attached,
    Compile {
        kernel_key: InFlightKernelKey,
    },
}

/// Decision produced by [`ScopeArbitrator::arbitrate_source`].
enum SourceArbitration<A> {
    ReadyHit(ReadyArtifact<A>),
    FailedHit(LaunchError),
    StoreHit(A),
    Attached,
    Finalize,
}

/// Behavior struct applying a device-local failure or cancellation recovery on one kernel slot,
/// either promoting a live fallback compiler or notifying borrowed waiters to retry locally.
struct LocalKernelRecoverer<A, S> {
    promoted: Option<FallbackCompiler<A, S>>,
    /// Borrowed waiters notified to retry locally when no live fallback exists. Arrival Usage:
    /// collected on slot removal, drained on recovery.
    waiters: Vec<WaiterNotifier<A, S>>,
}

impl<A: Send + Sync + 'static, S: StoreValue + Send + Sync + 'static> LocalKernelRecoverer<A, S> {
    pub fn promoting(fallback: FallbackCompiler<A, S>) -> Self {
        Self {
            promoted: Some(fallback),
            waiters: Vec::new(),
        }
    }

    pub fn retrying(waiters: Vec<WaiterNotifier<A, S>>) -> Self {
        Self {
            promoted: None,
            waiters,
        }
    }

    pub fn recover(self, tracker: &Arc<ScopeTracker<A, S>>, dispatcher: &Arc<TaskDispatcher>) {
        if let Some(fallback) = self.promoted {
            fallback.compile(Arc::clone(tracker), dispatcher);
            return;
        }
        for waiter in self.waiters {
            waiter.notify_retry_locally(dispatcher);
        }
    }
}

/// Behavior struct recovering one detached source resumer and its own kernel slot after a
/// device-local failure on the source leader.
struct ResumerRecoverer<A, S> {
    deliverer: CompletionDeliverer<A, S>,
    kernel_recoverer: LocalKernelRecoverer<A, S>,
}

impl<A: Send + Sync + 'static, S: StoreValue + Send + Sync + 'static> ResumerRecoverer<A, S> {
    pub fn new(
        deliverer: CompletionDeliverer<A, S>,
        kernel_recoverer: LocalKernelRecoverer<A, S>,
    ) -> Self {
        Self {
            deliverer,
            kernel_recoverer,
        }
    }

    pub fn recover(self, tracker: &Arc<ScopeTracker<A, S>>, dispatcher: &Arc<TaskDispatcher>) {
        self.deliverer
            .deliver(DeliveryPayload::RetryLocally, dispatcher);
        self.kernel_recoverer.recover(tracker, dispatcher);
    }
}

/// Behavior struct applying device-local failure recovery on a reusable-source slot, either
/// promoting a live resumer fallback or recovering every detached resumer's kernel slot.
struct LocalSourceRecoverer<A, S> {
    promoted: Option<SourceResumer<A, S>>,
    /// Detached resumers recovered when no live fallback resumer exists. Arrival Usage: collected
    /// on slot removal, drained on recovery.
    resumers: Vec<ResumerRecoverer<A, S>>,
}

impl<A: Send + Sync + 'static, S: StoreValue + Send + Sync + 'static> LocalSourceRecoverer<A, S> {
    pub fn promoting(resumer: SourceResumer<A, S>) -> Self {
        Self {
            promoted: Some(resumer),
            resumers: Vec::new(),
        }
    }

    pub fn recovering(resumers: Vec<ResumerRecoverer<A, S>>) -> Self {
        Self {
            promoted: None,
            resumers,
        }
    }

    pub fn recover(self, tracker: &Arc<ScopeTracker<A, S>>, dispatcher: &Arc<TaskDispatcher>) {
        if let Some(resumer) = self.promoted {
            resumer.resume_fallback(Arc::clone(tracker), dispatcher);
            return;
        }
        for resumer in self.resumers {
            resumer.recover(tracker, dispatcher);
        }
    }
}

/// Behavior struct delivering a finalized source artifact or deterministic failure to one
/// attached [`SourceResumer`] and its waiting kernel peers.
struct ResumerDeliverer<A, S> {
    trace: CompilationTrace,
    deliverer: CompletionDeliverer<A, S>,
    receipt: Option<CompilationReceipt<A, S>>,
    /// Waiting peers attached to the resumer's kernel slot. Arrival Usage: collected on settle,
    /// drained on delivery.
    peers: Vec<OptionalPeerDelivery<A, S>>,
}

impl<A, S> ResumerDeliverer<A, S> {
    pub fn new(
        trace: CompilationTrace,
        deliverer: CompletionDeliverer<A, S>,
        receipt: Option<CompilationReceipt<A, S>>,
        peers: Vec<OptionalPeerDelivery<A, S>>,
    ) -> Self {
        Self {
            trace,
            deliverer,
            receipt,
            peers,
        }
    }

    pub fn deliver_ready(self, ready: &ReadyArtifact<A>, dispatcher: &Arc<TaskDispatcher>) {
        if let Some(receipt) = self.receipt {
            self.deliverer.deliver(
                DeliveryPayload::Ready(Box::new(ReadyDelivery {
                    ready: ready.clone(),
                    receipt,
                    trace: self.trace,
                })),
                dispatcher,
            );
        }
        for (peer, receipt) in self
            .peers
            .into_iter()
            .filter_map(|(peer, receipt)| Some((peer, receipt?)))
        {
            peer.notify_ready(ready.clone(), receipt, dispatcher);
        }
    }

    pub fn deliver_failed(self, error: &LaunchError, dispatcher: &Arc<TaskDispatcher>) {
        self.deliverer
            .deliver(DeliveryPayload::Failed(error.clone()), dispatcher);
        for (peer, _) in self.peers {
            peer.notify_failed(error.clone(), dispatcher);
        }
    }
}

/// Transactional state machine inside [`ScopeLock`] coordinating store lookups, active kernel
/// slots, reusable source slots, and persistence.
struct ScopeArbitrator<A, S> {
    storer: ArtifactStorer<S>,
    /// Active kernel slots keyed by generation and cache key. Keyed Usage.
    kernels: HashMap<InFlightKernelKey, KernelSlotKeeper<A, S>>,
    /// Active reusable-source finalizations keyed by generation and source hash. Keyed Usage.
    sources: HashMap<InFlightSourceKey, SourceSlotKeeper<A, S>>,
    next_source_slot_id: u64,
}

impl<A: Send + Sync + 'static, S: StoreValue + Send + Sync + 'static> ScopeArbitrator<A, S> {
    pub fn new(storer: ArtifactStorer<S>) -> Self {
        Self {
            storer,
            kernels: HashMap::new(),
            sources: HashMap::new(),
            next_source_slot_id: 1,
        }
    }

    pub fn arbitrate_kernel<C>(
        &mut self,
        tracker: &Arc<ScopeTracker<A, S>>,
        id: &ArtifactId<C::Variant>,
        cache_key: KernelCacheKey,
        compiler: &C,
        build_notifier: impl FnOnce(InFlightKernelKey) -> WaiterNotifier<A, S>,
    ) -> KernelArbitration<A, S>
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
                build_notifier,
            );
        }
        if let Some(ready) = self.take_valid_stored(id, &cache_key, compiler) {
            return KernelArbitration::StoreHit { ready };
        }
        self.kernels.insert(kernel_key, KernelSlotKeeper::new());
        KernelArbitration::Compile { kernel_key }
    }

    pub fn arbitrate_source<C>(
        &mut self,
        id: &ArtifactId<C::Variant>,
        source_key: InFlightSourceKey,
        source: &str,
        compiler: &C,
        build_resumer: impl FnOnce() -> SourceResumer<A, S>,
    ) -> SourceArbitration<A>
    where
        C: ArtifactCompiler<Artifact = A, Stored = S>,
    {
        if let Some(slot) = self.sources.get_mut(&source_key) {
            return attach_or_hit_source_slot(slot, build_resumer);
        }
        if let Some(artifact) = self.take_valid_stored_by_source(id, source, compiler) {
            return SourceArbitration::StoreHit(artifact);
        }
        let slot_id = self.allocate_source_slot_id();
        self.sources
            .insert(source_key, SourceSlotKeeper::new(slot_id));
        SourceArbitration::Finalize
    }

    pub fn complete_kernel(
        &mut self,
        tracker: &Arc<ScopeTracker<A, S>>,
        kernel_key: InFlightKernelKey,
        ready: ReadyArtifact<A>,
    ) -> (CompilationReceipt<A, S>, Vec<PeerDelivery<A, S>>) {
        let Some(slot) = self.kernels.get_mut(&kernel_key) else {
            return (CompilationReceipt::noop(), Vec::new());
        };
        let peers: Vec<WaiterNotifier<A, S>> = slot
            .complete_ready(ready.clone())
            .filter(WaiterNotifier::is_live)
            .collect();
        let receipt_count = 1 + peers.len();
        slot.increment_receipts(receipt_count);
        let source_hold = source_key_for(&kernel_key, ready.source.as_deref()).and_then(|key| {
            increment_source_receipts(&mut self.sources, key, receipt_count)
                .map(|slot_id| (key, slot_id))
        });
        let leader_receipt = make_receipt(tracker, kernel_key, &ready, source_hold);
        let peer_deliveries = peers
            .into_iter()
            .map(|peer| (peer, make_receipt(tracker, kernel_key, &ready, source_hold)))
            .collect();
        (leader_receipt, peer_deliveries)
    }

    pub fn complete_source(
        &mut self,
        tracker: &Arc<ScopeTracker<A, S>>,
        source_key: InFlightSourceKey,
        ready: &ReadyArtifact<A>,
    ) -> Vec<ResumerDeliverer<A, S>> {
        let Some(source_slot) = self.sources.get_mut(&source_key) else {
            return Vec::new();
        };
        let resumers: Vec<_> = source_slot.complete_ready(ready.clone()).collect();
        resumers
            .into_iter()
            .map(|resumer| self.complete_resumer(tracker, resumer, ready))
            .collect()
    }

    pub fn fail_kernel_deterministic(
        &mut self,
        kernel_key: &InFlightKernelKey,
    ) -> Vec<WaiterNotifier<A, S>> {
        self.kernels
            .remove(kernel_key)
            .map(|mut slot| slot.drain_notifiers().collect())
            .unwrap_or_default()
    }

    pub fn fail_source_deterministic(
        &mut self,
        tracker: &Arc<ScopeTracker<A, S>>,
        source_key: InFlightSourceKey,
        error: &LaunchError,
        hold_for_batch: bool,
    ) -> (CompilationReceipt<A, S>, Vec<ResumerDeliverer<A, S>>) {
        let Some(source_slot) = self.sources.get_mut(&source_key) else {
            return (CompilationReceipt::noop(), Vec::new());
        };
        let resumers: Vec<_> = source_slot.complete_failed(error.clone()).collect();
        let receipt = match hold_for_batch {
            true => self.hold_source_failure(tracker, source_key),
            false => self.drop_source_failure(&source_key),
        };
        let deliveries = resumers
            .into_iter()
            .map(|resumer| self.fail_resumer(resumer))
            .collect();
        (receipt, deliveries)
    }

    pub fn fail_kernel_local(
        &mut self,
        kernel_key: &InFlightKernelKey,
    ) -> LocalKernelRecoverer<A, S> {
        if let Some(slot) = self.kernels.get_mut(kernel_key)
            && let Some(fallback) = slot.take_live_fallback()
        {
            return LocalKernelRecoverer::promoting(fallback);
        }
        LocalKernelRecoverer::retrying(self.fail_kernel_deterministic(kernel_key))
    }

    pub fn fail_source_local(
        &mut self,
        source_key: &InFlightSourceKey,
    ) -> LocalSourceRecoverer<A, S> {
        if let Some(slot) = self.sources.get_mut(source_key)
            && let Some(resumer) = slot.take_live_fallback_resumer()
        {
            return LocalSourceRecoverer::promoting(resumer);
        }
        LocalSourceRecoverer::recovering(self.recover_source_resumers(source_key))
    }

    pub fn persist_kernel(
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
        match already_persisted {
            true => false,
            false => self.write_and_mark(
                key,
                current_generation,
                &artifact,
                source.as_deref(),
                encode,
            ),
        }
    }
}

impl<A, S> ScopeArbitrator<A, S> {
    pub fn release_receipt(
        &mut self,
        key: InFlightKernelKey,
        source_hold: Option<(InFlightSourceKey, u64)>,
    ) {
        if let Some((source_key, slot_id)) = source_hold {
            release_source_receipt(&mut self.sources, source_key, slot_id);
        }
        self.release_kernel_receipt(key);
    }

    pub fn release_source_failure(&mut self, source_key: InFlightSourceKey, slot_id: u64) {
        release_source_receipt(&mut self.sources, source_key, slot_id);
    }
}

impl<A, S> ScopeArbitrator<A, S> {
    fn release_kernel_receipt(&mut self, key: InFlightKernelKey) {
        let should_remove = self
            .kernels
            .get_mut(&key)
            .is_some_and(|slot| slot.decrement_receipts() == 0);
        if should_remove {
            self.kernels.remove(&key);
        }
    }
}

impl<A: Send + Sync + 'static, S: StoreValue + Send + Sync + 'static> ScopeArbitrator<A, S> {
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
        let Some(artifact) = compiler.decode_stored(id, stored) else {
            self.storer.purge(cache_key);
            return None;
        };
        let spill = C::spill_report(&artifact).filter(SpillReport::spills);
        Some(ReadyArtifact {
            artifact: Arc::new(artifact),
            source: None,
            spill,
        })
    }

    fn take_valid_stored_by_source<C>(
        &mut self,
        id: &ArtifactId<C::Variant>,
        source: &str,
        compiler: &C,
    ) -> Option<A>
    where
        C: ArtifactCompiler<Artifact = A, Stored = S>,
    {
        let (key, stored) = self.storer.take_by_source(source)?;
        let Some(artifact) = compiler.decode_stored(id, stored) else {
            self.storer.purge_source(source, &key);
            return None;
        };
        Some(artifact)
    }

    fn complete_resumer(
        &mut self,
        tracker: &Arc<ScopeTracker<A, S>>,
        resumer: SourceResumer<A, S>,
        ready: &ReadyArtifact<A>,
    ) -> ResumerDeliverer<A, S> {
        let (kernel_key, trace, deliverer) = resumer.into_parts();
        let (receipt, peers) = self.complete_kernel(tracker, kernel_key, ready.clone());
        ResumerDeliverer::new(
            trace,
            deliverer,
            Some(receipt),
            peers
                .into_iter()
                .map(|(peer, peer_receipt)| (peer, Some(peer_receipt)))
                .collect(),
        )
    }

    fn fail_resumer(&mut self, resumer: SourceResumer<A, S>) -> ResumerDeliverer<A, S> {
        let (kernel_key, trace, deliverer) = resumer.into_parts();
        let peers = self
            .fail_kernel_deterministic(&kernel_key)
            .into_iter()
            .map(|peer| (peer, None))
            .collect();
        ResumerDeliverer::new(trace, deliverer, None, peers)
    }

    fn recover_source_resumers(
        &mut self,
        source_key: &InFlightSourceKey,
    ) -> Vec<ResumerRecoverer<A, S>> {
        let Some(source_slot) = self.sources.remove(source_key) else {
            return Vec::new();
        };
        source_slot
            .into_resumers()
            .into_iter()
            .map(|resumer| self.recover_resumer(resumer))
            .collect()
    }

    fn recover_resumer(&mut self, resumer: SourceResumer<A, S>) -> ResumerRecoverer<A, S> {
        let (kernel_key, _trace, deliverer) = resumer.into_parts();
        let kernel_recoverer = self.fail_kernel_local(&kernel_key);
        ResumerRecoverer::new(deliverer, kernel_recoverer)
    }

    fn hold_source_failure(
        &mut self,
        tracker: &Arc<ScopeTracker<A, S>>,
        source_key: InFlightSourceKey,
    ) -> CompilationReceipt<A, S> {
        let Some(source_slot) = self.sources.get_mut(&source_key) else {
            return CompilationReceipt::noop();
        };
        let slot_id = source_slot.slot_id();
        source_slot.increment_receipts(1);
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

/// Computes the source key corresponding to a kernel slot's generation and reusable source text.
fn source_key_for(
    kernel_key: &InFlightKernelKey,
    source: Option<&str>,
) -> Option<InFlightSourceKey> {
    source.map(|text| InFlightSourceKey {
        environment_generation: kernel_key.environment_generation,
        source_hash: StableHasher::hash_one(&text),
    })
}

/// Increments a ready source slot's receipt count when present, returning its `slot_id`.
fn increment_source_receipts<A, S>(
    sources: &mut HashMap<InFlightSourceKey, SourceSlotKeeper<A, S>>,
    source_key: InFlightSourceKey,
    added_count: usize,
) -> Option<u64> {
    let slot = sources.get_mut(&source_key)?;
    if !slot.is_ready() {
        return None;
    }
    slot.increment_receipts(added_count);
    Some(slot.slot_id())
}

/// Decrements a matching non-compiling source slot's receipt count and retires it when no live
/// receipts remain.
fn release_source_receipt<A, S>(
    sources: &mut HashMap<InFlightSourceKey, SourceSlotKeeper<A, S>>,
    source_key: InFlightSourceKey,
    expected_slot_id: u64,
) {
    let should_remove = sources
        .get_mut(&source_key)
        .is_some_and(|slot| slot.release_matching_receipt(expected_slot_id));
    if should_remove {
        sources.remove(&source_key);
    }
}

/// Attaches a subscriber to a compiling slot or returns a ready snapshot and receipt.
fn attach_or_hit_slot<A, S>(
    slot: &mut KernelSlotKeeper<A, S>,
    sources: &mut HashMap<InFlightSourceKey, SourceSlotKeeper<A, S>>,
    tracker: &Arc<ScopeTracker<A, S>>,
    kernel_key: InFlightKernelKey,
    build_notifier: impl FnOnce(InFlightKernelKey) -> WaiterNotifier<A, S>,
) -> KernelArbitration<A, S> {
    if let Some(ready) = slot.ready_snapshot() {
        slot.increment_receipts(1);
        let source_hold = source_key_for(&kernel_key, ready.source.as_deref()).and_then(|key| {
            increment_source_receipts(sources, key, 1).map(|slot_id| (key, slot_id))
        });
        return KernelArbitration::ReadyHit {
            receipt: make_receipt(tracker, kernel_key, &ready, source_hold),
            ready,
        };
    }
    slot.keep_notifier(build_notifier(kernel_key));
    KernelArbitration::Attached
}

/// Attaches a resumer to a finalizing source slot or returns its ready/failed snapshot.
fn attach_or_hit_source_slot<A, S>(
    slot: &mut SourceSlotKeeper<A, S>,
    build_resumer: impl FnOnce() -> SourceResumer<A, S>,
) -> SourceArbitration<A> {
    match &slot.state {
        SourceSlotState::Ready(ready) => SourceArbitration::ReadyHit(ready.clone()),
        SourceSlotState::Failed(error) => SourceArbitration::FailedHit(error.clone()),
        SourceSlotState::Compiling => attach_source_resumer(slot, build_resumer),
    }
}

/// Attaches `build_resumer()` to a compiling `slot` and returns [`SourceArbitration::Attached`].
fn attach_source_resumer<A, S>(
    slot: &mut SourceSlotKeeper<A, S>,
    build_resumer: impl FnOnce() -> SourceResumer<A, S>,
) -> SourceArbitration<A> {
    slot.keep_resumer(build_resumer());
    SourceArbitration::Attached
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

/// RAII unwind guard on worker tasks guaranteeing that even an unexpected panic outside
/// [`contain_compilation_panic`] fails or promotes waiters so no receiver hangs.
struct TaskDeliverer<A: Send + Sync + 'static, S: StoreValue + Send + Sync + 'static> {
    tracker: Arc<ScopeTracker<A, S>>,
    dispatcher: Arc<TaskDispatcher>,
    kernel_key: InFlightKernelKey,
    source_key: Option<InFlightSourceKey>,
    deliverer: Option<CompletionDeliverer<A, S>>,
}

impl<A: Send + Sync + 'static, S: StoreValue + Send + Sync + 'static> TaskDeliverer<A, S> {
    pub fn new(
        tracker: Arc<ScopeTracker<A, S>>,
        dispatcher: Arc<TaskDispatcher>,
        kernel_key: InFlightKernelKey,
        source_key: Option<InFlightSourceKey>,
        deliverer: CompletionDeliverer<A, S>,
    ) -> Self {
        Self {
            tracker,
            dispatcher,
            kernel_key,
            source_key,
            deliverer: Some(deliverer),
        }
    }

    pub fn deliver(mut self) -> CompletionDeliverer<A, S> {
        self.deliverer
            .take()
            .expect("TaskDeliverer::deliver should only be called once while armed")
    }
}

impl<A: Send + Sync + 'static, S: StoreValue + Send + Sync + 'static> Drop for TaskDeliverer<A, S> {
    fn drop(&mut self) {
        let Some(deliverer) = self.deliverer.take() else {
            return;
        };
        let error = LaunchError::CompilationError(CompilationError::Generic {
            reason: String::from("compilation worker task aborted unexpectedly"),
            backtrace: cubecl_environment::backtrace::BackTrace::capture(),
        });
        deliverer.deliver(DeliveryPayload::Failed(error.clone()), &self.dispatcher);
        let _ = self.tracker.fail_deterministic(
            self.kernel_key,
            self.source_key,
            error,
            false,
            &self.dispatcher,
        );
    }
}

/// RAII handle abandoning an inline borrowed compilation if the caller unwinds unexpectedly.
struct InFlightGuard<'a, A: Send + Sync + 'static, S: StoreValue + Send + Sync + 'static> {
    tracker: &'a Arc<ScopeTracker<A, S>>,
    dispatcher: &'a Arc<TaskDispatcher>,
    kernel_key: Option<InFlightKernelKey>,
    source_key: Option<InFlightSourceKey>,
}

impl<'a, A: Send + Sync + 'static, S: StoreValue + Send + Sync + 'static> InFlightGuard<'a, A, S> {
    pub fn new(
        tracker: &'a Arc<ScopeTracker<A, S>>,
        dispatcher: &'a Arc<TaskDispatcher>,
        kernel_key: InFlightKernelKey,
    ) -> Self {
        Self {
            tracker,
            dispatcher,
            kernel_key: Some(kernel_key),
            source_key: None,
        }
    }

    pub fn set_source_key(&mut self, source_key: InFlightSourceKey) {
        self.source_key = Some(source_key);
    }

    pub fn disarm(&mut self) {
        self.kernel_key = None;
        self.source_key = None;
    }
}

impl<A: Send + Sync + 'static, S: StoreValue + Send + Sync + 'static> Drop
    for InFlightGuard<'_, A, S>
{
    fn drop(&mut self) {
        let Some(kernel_key) = self.kernel_key.take() else {
            return;
        };
        self.tracker
            .abandon_borrowed(kernel_key, self.source_key.take(), self.dispatcher);
    }
}

/// Behavior struct executing the finalize, source-resolution, and rekeyed completion phases of an
/// owned or source-resumed compilation without needing the original kernel handle.
struct FinalizeRunner<C: ArtifactCompiler, P: DevicePreparer> {
    request_index: usize,
    id: ArtifactId<C::Variant>,
    compiler: Arc<C>,
    preparer: Arc<P>,
    options: SubmissionOptions,
    sender: CompletionSender<C::Artifact, C::Stored, P::Prepared>,
}

impl<C, P> FinalizeRunner<C, P>
where
    C: ArtifactCompiler,
    P: DevicePreparer<Variant = C::Variant, Artifact = C::Artifact>,
{
    pub fn new(
        request_index: usize,
        id: ArtifactId<C::Variant>,
        compiler: Arc<C>,
        preparer: Arc<P>,
        options: SubmissionOptions,
        sender: CompletionSender<C::Artifact, C::Stored, P::Prepared>,
    ) -> Self {
        Self {
            request_index,
            id,
            compiler,
            preparer,
            options,
            sender,
        }
    }

    pub fn into_source_resumer(
        self,
        kernel_key: InFlightKernelKey,
        source_key: InFlightSourceKey,
        source: Arc<str>,
        lowered: C::Lowered,
        lower_trace: CompilationTrace,
    ) -> SourceResumer<C::Artifact, C::Stored> {
        let cancelled = self.sender.cancel_flag();
        let deliverer = self.build_deliverer();
        let trace_for_fallback = lower_trace.clone();
        let fallback = FallbackCompiler::new(move |tracker, dispatcher| {
            let recording = CompilationRecording::from_worker_trace(
                self.options.capture_code,
                trace_for_fallback,
            );
            let dispatcher_clone = Arc::clone(dispatcher);
            let tracker_clone = Arc::clone(&tracker);
            dispatcher.dispatch(Box::new(move || {
                self.run_finalize(
                    &tracker_clone,
                    kernel_key,
                    Some(source_key),
                    Some(source),
                    lowered,
                    recording,
                    &dispatcher_clone,
                );
            }));
        });
        SourceResumer::new(
            kernel_key,
            lower_trace,
            deliverer,
            Some(fallback),
            cancelled,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_resolve_source(
        self,
        tracker: &Arc<ScopeTracker<C::Artifact, C::Stored>>,
        guard: TaskDeliverer<C::Artifact, C::Stored>,
        kernel_key: InFlightKernelKey,
        source: Arc<str>,
        lowered: C::Lowered,
        recording: CompilationRecording,
        dispatcher: &Arc<TaskDispatcher>,
    ) {
        let source_key = InFlightSourceKey {
            environment_generation: kernel_key.environment_generation,
            source_hash: StableHasher::hash_one(&source.as_ref()),
        };
        let mut lowered_slot = Some(lowered);
        let mut recording_slot = Some(recording);
        let mut finalizer_slot = Some(self);
        let decision = tracker.lock.with(|arbitrator| {
            let runner_ref = finalizer_slot
                .as_ref()
                .expect("finalize runner should exist during source arbitration");
            let id = runner_ref.id.clone();
            let compiler = Arc::clone(&runner_ref.compiler);
            arbitrator.arbitrate_source(&id, source_key, &source, compiler.as_ref(), || {
                let runner = finalizer_slot
                    .take()
                    .expect("finalize runner should exist when attaching source resumer");
                let lowered = lowered_slot
                    .take()
                    .expect("lowered IR should exist when attaching source resumer");
                let trace = recording_slot
                    .take()
                    .expect("recording should exist when attaching source resumer")
                    .into_trace(CompilationOutcome::Rekeyed);
                runner.into_source_resumer(
                    kernel_key,
                    source_key,
                    Arc::clone(&source),
                    lowered,
                    trace,
                )
            })
        });

        let _ = guard.deliver();
        match decision {
            SourceArbitration::ReadyHit(ready) => finalizer_slot
                .take()
                .expect("finalize runner should exist on owned source ready hit")
                .run_rekeyed(
                    tracker,
                    kernel_key,
                    ready,
                    recording_slot
                        .take()
                        .expect("recording should exist on owned source ready hit"),
                    dispatcher,
                ),
            SourceArbitration::FailedHit(error) => finalizer_slot
                .take()
                .expect("finalize runner should exist on owned source failed hit")
                .run_source_failure(tracker, kernel_key, error, dispatcher),
            SourceArbitration::StoreHit(artifact) => finalizer_slot
                .take()
                .expect("finalize runner should exist on owned source store hit")
                .run_rekeyed(
                    tracker,
                    kernel_key,
                    ReadyArtifact {
                        spill: C::spill_report(&artifact).filter(SpillReport::spills),
                        artifact: Arc::new(artifact),
                        source: Some(source),
                    },
                    recording_slot
                        .take()
                        .expect("recording should exist on owned source store hit"),
                    dispatcher,
                ),
            SourceArbitration::Attached => {}
            SourceArbitration::Finalize => finalizer_slot
                .take()
                .expect("finalize runner should exist when scheduling source finalization")
                .dispatch_finalize(
                    tracker,
                    kernel_key,
                    source_key,
                    source,
                    lowered_slot
                        .take()
                        .expect("lowered IR should exist when scheduling source finalization"),
                    recording_slot
                        .take()
                        .expect("recording should exist when scheduling source finalization"),
                    dispatcher,
                ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_finalize(
        self,
        tracker: &Arc<ScopeTracker<C::Artifact, C::Stored>>,
        kernel_key: InFlightKernelKey,
        source_key: Option<InFlightSourceKey>,
        source: Option<Arc<str>>,
        lowered: C::Lowered,
        mut recording: CompilationRecording,
        dispatcher: &Arc<TaskDispatcher>,
    ) {
        let deliverer = self.build_deliverer();
        let guard = TaskDeliverer::new(
            Arc::clone(tracker),
            Arc::clone(dispatcher),
            kernel_key,
            source_key,
            deliverer,
        );

        let started = Instant::now();
        let artifact =
            contain_compilation_panic(|| self.compiler.compile_artifact(&self.id, lowered));
        recording.worked(started.elapsed());
        let _ = guard.deliver();

        let artifact = match artifact {
            Ok(artifact) => artifact,
            Err(error) => {
                return self.fail_finalize(tracker, kernel_key, source_key, error, dispatcher);
            }
        };

        let ready = ReadyArtifact {
            spill: C::spill_report(&artifact).filter(SpillReport::spills),
            artifact: Arc::new(artifact),
            source,
        };
        let receipt = tracker.complete_kernel_and_notify_peers(
            kernel_key,
            source_key,
            ready.clone(),
            dispatcher,
        );
        let trace = recording.into_trace(CompilationOutcome::Compiled);
        let item = prepare_ready_on_current_thread(
            self.request_index,
            &self.id,
            self.preparer.as_ref(),
            self.options,
            ready,
            receipt,
            trace,
        );
        self.sender.send(item);
    }

    pub fn run_rekeyed(
        self,
        tracker: &Arc<ScopeTracker<C::Artifact, C::Stored>>,
        kernel_key: InFlightKernelKey,
        ready: ReadyArtifact<C::Artifact>,
        recording: CompilationRecording,
        dispatcher: &Arc<TaskDispatcher>,
    ) {
        let receipt =
            tracker.complete_kernel_and_notify_peers(kernel_key, None, ready.clone(), dispatcher);
        let trace = recording.into_trace(CompilationOutcome::Rekeyed);
        let item = prepare_ready_on_current_thread(
            self.request_index,
            &self.id,
            self.preparer.as_ref(),
            self.options,
            ready,
            receipt,
            trace,
        );
        self.sender.send(item);
    }

    pub fn run_source_failure(
        self,
        tracker: &Arc<ScopeTracker<C::Artifact, C::Stored>>,
        kernel_key: InFlightKernelKey,
        error: LaunchError,
        dispatcher: &Arc<TaskDispatcher>,
    ) {
        let _ = tracker.fail_deterministic(kernel_key, None, error.clone(), false, dispatcher);
        self.sender.send(CompletedItem::Failed {
            request_index: self.request_index,
            error,
            receipt: CompilationReceipt::noop(),
        });
    }
}

impl<C, P> FinalizeRunner<C, P>
where
    C: ArtifactCompiler,
    P: DevicePreparer<Variant = C::Variant, Artifact = C::Artifact>,
{
    fn build_deliverer(&self) -> CompletionDeliverer<C::Artifact, C::Stored> {
        build_sender_deliverer(
            self.request_index,
            self.id.clone(),
            Arc::clone(&self.preparer),
            self.options,
            self.sender.clone(),
        )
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
                &dispatcher_clone,
            );
        }));
    }

    fn fail_finalize(
        self,
        tracker: &Arc<ScopeTracker<C::Artifact, C::Stored>>,
        kernel_key: InFlightKernelKey,
        source_key: Option<InFlightSourceKey>,
        error: LaunchError,
        dispatcher: &Arc<TaskDispatcher>,
    ) {
        let receipt = tracker.handle_leader_failure(kernel_key, source_key, &error, dispatcher);
        self.sender.send(CompletedItem::Failed {
            request_index: self.request_index,
            error,
            receipt,
        });
    }
}

/// Behavior struct executing an owned kernel compilation on the worker pool and building its
/// fallback notifier when attached to an existing compilation slot.
struct OwnedRunner<C: ArtifactCompiler, P: DevicePreparer> {
    request_index: usize,
    id: ArtifactId<C::Variant>,
    kernel: SharedKernel,
    compiler: Arc<C>,
    preparer: Arc<P>,
    logger: Arc<ServerLogger>,
    options: SubmissionOptions,
    sender: CompletionSender<C::Artifact, C::Stored, P::Prepared>,
}

impl<C, P> OwnedRunner<C, P>
where
    C: ArtifactCompiler,
    P: DevicePreparer<Variant = C::Variant, Artifact = C::Artifact>,
{
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        request_index: usize,
        id: ArtifactId<C::Variant>,
        kernel: SharedKernel,
        compiler: Arc<C>,
        preparer: Arc<P>,
        logger: Arc<ServerLogger>,
        options: SubmissionOptions,
        sender: CompletionSender<C::Artifact, C::Stored, P::Prepared>,
    ) -> Self {
        Self {
            request_index,
            id,
            kernel,
            compiler,
            preparer,
            logger,
            options,
            sender,
        }
    }

    pub fn into_notifier(
        self,
        kernel_key: InFlightKernelKey,
    ) -> WaiterNotifier<C::Artifact, C::Stored> {
        let cancelled = self.sender.cancel_flag();
        let deliverer = self.build_deliverer();
        let fallback = FallbackCompiler::new(move |tracker, dispatcher| {
            self.dispatch_compile(&tracker, kernel_key, dispatcher);
        });
        WaiterNotifier::new(deliverer, Some(fallback), cancelled)
    }

    pub fn dispatch_compile(
        self,
        tracker: &Arc<ScopeTracker<C::Artifact, C::Stored>>,
        kernel_key: InFlightKernelKey,
        dispatcher: &Arc<TaskDispatcher>,
    ) {
        let tracker_clone = Arc::clone(tracker);
        let dispatcher_clone = Arc::clone(dispatcher);
        dispatcher.dispatch(Box::new(move || {
            self.run_compile(&tracker_clone, kernel_key, &dispatcher_clone);
        }));
    }

    pub fn run_compile(
        self,
        tracker: &Arc<ScopeTracker<C::Artifact, C::Stored>>,
        kernel_key: InFlightKernelKey,
        dispatcher: &Arc<TaskDispatcher>,
    ) {
        if self.sender.is_cancelled() {
            tracker.handle_cancelled_leader(kernel_key, dispatcher);
            return;
        }
        let deliverer = self.build_deliverer();
        let guard = TaskDeliverer::new(
            Arc::clone(tracker),
            Arc::clone(dispatcher),
            kernel_key,
            None,
            deliverer,
        );

        let mut recording = CompilationRecording::for_worker(self.options.capture_code);
        let started = Instant::now();
        let lowered = contain_compilation_panic(|| {
            self.compiler.compile_ir(
                self.kernel.as_kernel(),
                &self.id,
                &mut recording,
                &self.logger,
            )
        });
        recording.worked(started.elapsed());
        let lowered = match lowered {
            Ok(lowered) => lowered,
            Err(error) => return fail_owned_lower(tracker, guard, kernel_key, error, dispatcher),
        };

        let finalizer = self.into_finalizer();
        let Some(reusable) = C::reusable_source(&lowered) else {
            let _ = guard.deliver();
            finalizer.run_finalize(
                tracker, kernel_key, None, None, lowered, recording, dispatcher,
            );
            return;
        };

        let source: Arc<str> = Arc::from(reusable);
        finalizer.run_resolve_source(
            tracker, guard, kernel_key, source, lowered, recording, dispatcher,
        );
    }
}

impl<C, P> OwnedRunner<C, P>
where
    C: ArtifactCompiler,
    P: DevicePreparer<Variant = C::Variant, Artifact = C::Artifact>,
{
    fn build_deliverer(&self) -> CompletionDeliverer<C::Artifact, C::Stored> {
        build_sender_deliverer(
            self.request_index,
            self.id.clone(),
            Arc::clone(&self.preparer),
            self.options,
            self.sender.clone(),
        )
    }

    fn into_finalizer(self) -> FinalizeRunner<C, P> {
        FinalizeRunner::new(
            self.request_index,
            self.id,
            self.compiler,
            self.preparer,
            self.options,
            self.sender,
        )
    }
}

/// Outcome of the inline permit section of [`BorrowedRunner::run_once`], settled after releasing
/// the inline execution permit.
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

/// Behavior struct executing a borrowed kernel request synchronously on the calling thread while
/// releasing inline execution permits before notifying peers or recovering failures.
struct BorrowedRunner<'k, C: ArtifactCompiler, P: DevicePreparer> {
    request_index: usize,
    id: ArtifactId<C::Variant>,
    kernel: &'k dyn CubeKernel,
    compiler: Arc<C>,
    preparer: Arc<P>,
    logger: Arc<ServerLogger>,
    options: SubmissionOptions,
}

impl<'k, C, P> BorrowedRunner<'k, C, P>
where
    C: ArtifactCompiler,
    P: DevicePreparer<Variant = C::Variant, Artifact = C::Artifact>,
{
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        request_index: usize,
        id: ArtifactId<C::Variant>,
        kernel: &'k dyn CubeKernel,
        compiler: Arc<C>,
        preparer: Arc<P>,
        logger: Arc<ServerLogger>,
        options: SubmissionOptions,
    ) -> Self {
        Self {
            request_index,
            id,
            kernel,
            compiler,
            preparer,
            logger,
            options,
        }
    }

    pub fn run_once(
        &self,
        tracker: &Arc<ScopeTracker<C::Artifact, C::Stored>>,
        cache_key: KernelCacheKey,
        dispatcher: &Arc<TaskDispatcher>,
    ) -> CompletedItem<C::Artifact, C::Stored, P::Prepared> {
        let mut waiting_receiver: Option<BatchReceiver<C::Artifact, C::Stored, P::Prepared>> = None;
        let decision = tracker.lock.with(|arbitrator| {
            arbitrator.arbitrate_kernel(
                tracker,
                &self.id,
                cache_key,
                self.compiler.as_ref(),
                |_| {
                    let receiver = BatchReceiver::with_expected_count(1);
                    let sender = receiver.sender();
                    waiting_receiver = Some(receiver);
                    let deliverer = build_sender_deliverer(
                        self.request_index,
                        self.id.clone(),
                        Arc::clone(&self.preparer),
                        self.options,
                        sender.clone(),
                    );
                    WaiterNotifier::new(deliverer, None, sender.cancel_flag())
                },
            )
        });
        match decision {
            KernelArbitration::ReadyHit { ready, receipt } => prepare_inline_item(
                self.request_index,
                &self.id,
                self.preparer.as_ref(),
                self.options,
                ready,
                receipt,
                CompilationTrace::loaded(),
                dispatcher,
            ),
            KernelArbitration::StoreHit { ready } => prepare_inline_item(
                self.request_index,
                &self.id,
                self.preparer.as_ref(),
                self.options,
                ready,
                CompilationReceipt::noop(),
                CompilationTrace::loaded(),
                dispatcher,
            ),
            KernelArbitration::Attached => await_borrowed_receiver(
                self.request_index,
                waiting_receiver
                    .expect("waiting receiver should exist when attached to compiling slot"),
            ),
            KernelArbitration::Compile { kernel_key } => {
                self.compile_leader(tracker, kernel_key, dispatcher)
            }
        }
    }
}

impl<C, P> BorrowedRunner<'_, C, P>
where
    C: ArtifactCompiler,
    P: DevicePreparer<Variant = C::Variant, Artifact = C::Artifact>,
{
    fn compile_leader(
        &self,
        tracker: &Arc<ScopeTracker<C::Artifact, C::Stored>>,
        kernel_key: InFlightKernelKey,
        dispatcher: &Arc<TaskDispatcher>,
    ) -> CompletedItem<C::Artifact, C::Stored, P::Prepared> {
        // Keep `InFlightGuard` outside `dispatch_inline` so both normal completion notifications
        // and unwind abandonment run after the inline execution permit has been released.
        let mut guard = InFlightGuard::new(tracker, dispatcher, kernel_key);
        let outcome =
            dispatcher.dispatch_inline(|| self.run_inside_permit(tracker, &mut guard, kernel_key));
        match outcome {
            BorrowedPermitOutcome::Compiled {
                source_key,
                ready,
                recording,
                outcome,
            } => self.finish_compiled(
                tracker, &mut guard, kernel_key, source_key, ready, recording, outcome, dispatcher,
            ),
            BorrowedPermitOutcome::Failed { source_key, error } => self.finish_failed(
                tracker, &mut guard, kernel_key, source_key, error, dispatcher,
            ),
            BorrowedPermitOutcome::AwaitSource(receiver) => {
                await_borrowed_receiver(self.request_index, receiver)
            }
        }
    }

    fn run_inside_permit(
        &self,
        tracker: &Arc<ScopeTracker<C::Artifact, C::Stored>>,
        guard: &mut InFlightGuard<'_, C::Artifact, C::Stored>,
        kernel_key: InFlightKernelKey,
    ) -> BorrowedPermitOutcome<C::Artifact, C::Stored, P::Prepared> {
        let mut recording = CompilationRecording::for_worker(self.options.capture_code);
        let started = Instant::now();
        let lowered = contain_compilation_panic(|| {
            self.compiler
                .compile_ir(self.kernel, &self.id, &mut recording, &self.logger)
        });
        recording.worked(started.elapsed());
        let lowered = match lowered {
            Ok(lowered) => lowered,
            Err(error) => {
                return BorrowedPermitOutcome::Failed {
                    source_key: None,
                    error,
                };
            }
        };

        let Some(reusable) = C::reusable_source(&lowered) else {
            return self.finalize_artifact(None, None, lowered, recording);
        };
        let source: Arc<str> = Arc::from(reusable);
        self.resolve_source(tracker, guard, kernel_key, source, lowered, recording)
    }

    fn resolve_source(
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
        let mut lowered_slot = Some(lowered);
        let mut recording_slot = Some(recording);
        let mut awaiting_receiver: Option<BatchReceiver<C::Artifact, C::Stored, P::Prepared>> =
            None;
        let decision = tracker.lock.with(|arbitrator| {
            arbitrator.arbitrate_source(
                &self.id,
                source_key,
                &source,
                self.compiler.as_ref(),
                || {
                    let receiver = BatchReceiver::with_expected_count(1);
                    let sender = receiver.sender();
                    awaiting_receiver = Some(receiver);
                    let lowered = lowered_slot
                        .take()
                        .expect("lowered IR should exist when attaching borrowed source resumer");
                    let trace = recording_slot
                        .take()
                        .expect("recording should exist when attaching borrowed source resumer")
                        .into_trace(CompilationOutcome::Rekeyed);
                    FinalizeRunner::new(
                        self.request_index,
                        self.id.clone(),
                        Arc::clone(&self.compiler),
                        Arc::clone(&self.preparer),
                        self.options,
                        sender,
                    )
                    .into_source_resumer(
                        kernel_key,
                        source_key,
                        Arc::clone(&source),
                        lowered,
                        trace,
                    )
                },
            )
        });

        match decision {
            SourceArbitration::ReadyHit(ready) => BorrowedPermitOutcome::Compiled {
                source_key: None,
                ready,
                recording: recording_slot
                    .take()
                    .expect("recording should exist on borrowed source ready hit"),
                outcome: CompilationOutcome::Rekeyed,
            },
            SourceArbitration::FailedHit(error) => BorrowedPermitOutcome::Failed {
                source_key: None,
                error,
            },
            SourceArbitration::StoreHit(artifact) => BorrowedPermitOutcome::Compiled {
                source_key: None,
                ready: ReadyArtifact {
                    spill: C::spill_report(&artifact).filter(SpillReport::spills),
                    artifact: Arc::new(artifact),
                    source: Some(source),
                },
                recording: recording_slot
                    .take()
                    .expect("recording should exist on borrowed source store hit"),
                outcome: CompilationOutcome::Rekeyed,
            },
            SourceArbitration::Attached => finish_borrowed_attached(
                guard,
                awaiting_receiver
                    .expect("awaiting receiver should exist when attached to source slot"),
            ),
            SourceArbitration::Finalize => self.finalize_source_leader(
                guard,
                source_key,
                source,
                lowered_slot
                    .take()
                    .expect("lowered IR should exist when finalizing borrowed source"),
                recording_slot
                    .take()
                    .expect("recording should exist when finalizing borrowed source"),
            ),
        }
    }

    fn finalize_source_leader(
        &self,
        guard: &mut InFlightGuard<'_, C::Artifact, C::Stored>,
        source_key: InFlightSourceKey,
        source: Arc<str>,
        lowered: C::Lowered,
        recording: CompilationRecording,
    ) -> BorrowedPermitOutcome<C::Artifact, C::Stored, P::Prepared> {
        guard.set_source_key(source_key);
        self.finalize_artifact(Some(source_key), Some(source), lowered, recording)
    }

    fn finalize_artifact(
        &self,
        source_key: Option<InFlightSourceKey>,
        source: Option<Arc<str>>,
        lowered: C::Lowered,
        mut recording: CompilationRecording,
    ) -> BorrowedPermitOutcome<C::Artifact, C::Stored, P::Prepared> {
        let started = Instant::now();
        let artifact =
            contain_compilation_panic(|| self.compiler.compile_artifact(&self.id, lowered));
        recording.worked(started.elapsed());
        let artifact = match artifact {
            Ok(artifact) => artifact,
            Err(error) => return BorrowedPermitOutcome::Failed { source_key, error },
        };
        BorrowedPermitOutcome::Compiled {
            source_key,
            ready: ReadyArtifact {
                spill: C::spill_report(&artifact).filter(SpillReport::spills),
                artifact: Arc::new(artifact),
                source,
            },
            recording,
            outcome: CompilationOutcome::Compiled,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_compiled(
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
        let trace = recording.into_trace(outcome);
        prepare_inline_item(
            self.request_index,
            &self.id,
            self.preparer.as_ref(),
            self.options,
            ready,
            receipt,
            trace,
            dispatcher,
        )
    }

    fn finish_failed(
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
    lock: ScopeLock<ScopeArbitrator<A, S>>,
}

impl<A: Send + Sync + 'static, S: StoreValue + Send + Sync + 'static> ScopeTracker<A, S> {
    /// Creates a new scope tracker owning `storer`.
    pub fn new(storer: ArtifactStorer<S>) -> Self {
        Self {
            lock: ScopeLock::new(ScopeArbitrator::new(storer)),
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
        let mut runner = Some(OwnedRunner::new(
            request_index,
            id.clone(),
            kernel,
            Arc::clone(&compiler),
            Arc::clone(&preparer),
            logger,
            options,
            sender.clone(),
        ));
        let decision = self.lock.with(|arbitrator| {
            arbitrator.arbitrate_kernel(self, &id, cache_key, compiler.as_ref(), |kernel_key| {
                runner
                    .take()
                    .expect("owned runner should be available when attaching notifier")
                    .into_notifier(kernel_key)
            })
        });
        match decision {
            KernelArbitration::ReadyHit { ready, receipt } => deliver_to_sender_async(
                request_index,
                id,
                preparer,
                options,
                sender,
                ready,
                receipt,
                CompilationTrace::loaded(),
                dispatcher,
            ),
            KernelArbitration::StoreHit { ready } => deliver_to_sender_async(
                request_index,
                id,
                preparer,
                options,
                sender,
                ready,
                CompilationReceipt::noop(),
                CompilationTrace::loaded(),
                dispatcher,
            ),
            KernelArbitration::Attached => {}
            KernelArbitration::Compile { kernel_key } => runner
                .take()
                .expect("owned runner should be available when compiling")
                .dispatch_compile(self, kernel_key, dispatcher),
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
        let runner = BorrowedRunner::new(
            request_index,
            id,
            kernel,
            compiler,
            preparer,
            logger,
            options,
        );
        loop {
            match runner.run_once(self, cache_key, dispatcher) {
                CompletedItem::RetryLocally { .. } => {}
                item => return item,
            }
        }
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
        self.lock
            .with(|arbitrator| arbitrator.persist_kernel(key, artifact, source, encode))
    }

    /// Abandons an in-flight borrowed compilation after an unexpected unwind, failing waiting
    /// peers so none hang.
    pub fn abandon_borrowed(
        self: &Arc<Self>,
        kernel_key: InFlightKernelKey,
        source_key: Option<InFlightSourceKey>,
        dispatcher: &Arc<TaskDispatcher>,
    ) {
        let error = LaunchError::CompilationError(CompilationError::Generic {
            reason: String::from("inline compilation aborted unexpectedly"),
            backtrace: cubecl_environment::backtrace::BackTrace::capture(),
        });
        let _ = self.fail_deterministic(kernel_key, source_key, error, false, dispatcher);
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
        self.lock
            .with(|arbitrator| arbitrator.release_receipt(key, source_hold));
    }

    /// Releases a deterministic source-failure batch hold on `(source_key, slot_id)`.
    pub fn release_source_failure(&self, source_key: InFlightSourceKey, slot_id: u64) {
        self.lock
            .with(|arbitrator| arbitrator.release_source_failure(source_key, slot_id));
    }
}

#[cfg(test)]
impl<A: Send + Sync + 'static, S: StoreValue + Send + Sync + 'static> ScopeTracker<A, S> {
    pub fn active_kernel_count(&self) -> usize {
        self.lock.with(|arbitrator| arbitrator.kernels.len())
    }

    pub fn active_source_count(&self) -> usize {
        self.lock.with(|arbitrator| arbitrator.sources.len())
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
        self.lock.with(|arbitrator| {
            let mut slot = KernelSlotKeeper::new();
            let _ = slot.complete_ready(ready.clone());
            slot.increment_receipts(receipt_count);
            arbitrator.kernels.insert(key, slot);
        });
        (
            make_receipt(self, key, &ready, None),
            make_receipt(self, key, &ready, None),
        )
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
        // Transition the source slot to `Ready` before completing the leader's kernel slot so
        // `increment_source_receipts` sees `SourceSlotState::Ready` for both resumers and leader.
        let (leader_receipt, peer_deliveries, source_deliveries) = self.lock.with(|arbitrator| {
            let source_deliveries = source_key
                .map(|key| arbitrator.complete_source(self, key, &ready))
                .unwrap_or_default();
            let (leader_receipt, peer_deliveries) =
                arbitrator.complete_kernel(self, kernel_key, ready.clone());
            (leader_receipt, peer_deliveries, source_deliveries)
        });
        for (peer, receipt) in peer_deliveries {
            peer.notify_ready(ready.clone(), receipt, dispatcher);
        }
        for delivery in source_deliveries {
            delivery.deliver_ready(&ready, dispatcher);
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
        self.fail_deterministic(kernel_key, source_key, error.clone(), true, dispatcher)
    }

    fn fail_deterministic(
        self: &Arc<Self>,
        kernel_key: InFlightKernelKey,
        source_key: Option<InFlightSourceKey>,
        error: LaunchError,
        hold_source_for_batch: bool,
        dispatcher: &Arc<TaskDispatcher>,
    ) -> CompilationReceipt<A, S> {
        let (peers, receipt, source_deliveries) = self.lock.with(|arbitrator| {
            let peers = arbitrator.fail_kernel_deterministic(&kernel_key);
            let (receipt, source_deliveries) = match source_key {
                Some(key) => {
                    arbitrator.fail_source_deterministic(self, key, &error, hold_source_for_batch)
                }
                None => (CompilationReceipt::noop(), Vec::new()),
            };
            (peers, receipt, source_deliveries)
        });
        for peer in peers {
            peer.notify_failed(error.clone(), dispatcher);
        }
        for delivery in source_deliveries {
            delivery.deliver_failed(&error, dispatcher);
        }
        receipt
    }

    fn fail_local(
        self: &Arc<Self>,
        kernel_key: InFlightKernelKey,
        source_key: Option<InFlightSourceKey>,
        dispatcher: &Arc<TaskDispatcher>,
    ) {
        let (kernel_recoverer, source_recoverer) = self.lock.with(|arbitrator| {
            let kernel_recoverer = arbitrator.fail_kernel_local(&kernel_key);
            let source_recoverer = source_key.map(|key| arbitrator.fail_source_local(&key));
            (kernel_recoverer, source_recoverer)
        });
        kernel_recoverer.recover(self, dispatcher);
        if let Some(recoverer) = source_recoverer {
            recoverer.recover(self, dispatcher);
        }
    }

    fn handle_cancelled_leader(
        self: &Arc<Self>,
        kernel_key: InFlightKernelKey,
        dispatcher: &Arc<TaskDispatcher>,
    ) {
        let recoverer = self
            .lock
            .with(|arbitrator| arbitrator.fail_kernel_local(&kernel_key));
        recoverer.recover(self, dispatcher);
    }
}

/// Completes a failed owned lowering phase, recovering peers and notifying the leader's deliverer.
fn fail_owned_lower<A: Send + Sync + 'static, S: StoreValue + Send + Sync + 'static>(
    tracker: &Arc<ScopeTracker<A, S>>,
    guard: TaskDeliverer<A, S>,
    kernel_key: InFlightKernelKey,
    error: LaunchError,
    dispatcher: &Arc<TaskDispatcher>,
) {
    let deliverer = guard.deliver();
    let _ = tracker.handle_leader_failure(kernel_key, None, &error, dispatcher);
    deliverer.deliver(DeliveryPayload::Failed(error), dispatcher);
}

/// Disarms `guard` and returns the receiver for a borrowed request attached to a source slot.
fn finish_borrowed_attached<A: Send + Sync + 'static, S: StoreValue + Send + Sync + 'static, P>(
    guard: &mut InFlightGuard<'_, A, S>,
    receiver: BatchReceiver<A, S, P>,
) -> BorrowedPermitOutcome<A, S, P> {
    guard.disarm();
    BorrowedPermitOutcome::AwaitSource(receiver)
}

/// Builds a [`CompletionDeliverer`] feeding `sender` and scheduling `preparer` when needed.
fn build_sender_deliverer<A, S, P>(
    request_index: usize,
    id: ArtifactId<P::Variant>,
    preparer: Arc<P>,
    options: SubmissionOptions,
    sender: CompletionSender<A, S, P::Prepared>,
) -> CompletionDeliverer<A, S>
where
    A: Send + Sync + 'static,
    S: StoreValue + Send + Sync + 'static,
    P: DevicePreparer<Artifact = A>,
{
    CompletionDeliverer::new(move |payload, dispatcher| match payload {
        DeliveryPayload::Ready(delivery) => deliver_to_sender_async(
            request_index,
            id,
            preparer,
            options,
            sender,
            delivery.ready,
            delivery.receipt,
            delivery.trace,
            dispatcher,
        ),
        DeliveryPayload::Failed(error) => sender.send(CompletedItem::Failed {
            request_index,
            error,
            receipt: CompilationReceipt::noop(),
        }),
        DeliveryPayload::RetryLocally => sender.send(CompletedItem::RetryLocally { request_index }),
    })
}

/// Prepares `ready` on `dispatcher` when `P::NEEDS_PREPARATION` and spill refusal does not skip
/// preparation, or sends it immediately otherwise.
#[allow(clippy::too_many_arguments)]
fn deliver_to_sender_async<A, S, P>(
    request_index: usize,
    id: ArtifactId<P::Variant>,
    preparer: Arc<P>,
    options: SubmissionOptions,
    sender: CompletionSender<A, S, P::Prepared>,
    ready: ReadyArtifact<A>,
    receipt: CompilationReceipt<A, S>,
    trace: CompilationTrace,
    dispatcher: &Arc<TaskDispatcher>,
) where
    A: Send + Sync + 'static,
    S: StoreValue + Send + Sync + 'static,
    P: DevicePreparer<Artifact = A>,
{
    if sender.is_cancelled() {
        return;
    }
    let skip_prepare = options.skip_prepare_on_spill && ready.spill.is_some();
    if P::NEEDS_PREPARATION && !skip_prepare {
        dispatcher.dispatch(Box::new(move || {
            if sender.is_cancelled() {
                return;
            }
            let item = prepare_ready_on_current_thread(
                request_index,
                &id,
                preparer.as_ref(),
                options,
                ready,
                receipt,
                trace,
            );
            sender.send(item);
        }));
        return;
    }
    let item = prepare_ready_on_current_thread(
        request_index,
        &id,
        preparer.as_ref(),
        options,
        ready,
        receipt,
        trace,
    );
    sender.send(item);
}

/// Prepares `ready` synchronously on the calling thread for a borrowed hit, acquiring an inline
/// execution permit when `P::NEEDS_PREPARATION` is true.
#[allow(clippy::too_many_arguments)]
fn prepare_inline_item<A, S, P>(
    request_index: usize,
    id: &ArtifactId<P::Variant>,
    preparer: &P,
    options: SubmissionOptions,
    ready: ReadyArtifact<A>,
    receipt: CompilationReceipt<A, S>,
    trace: CompilationTrace,
    dispatcher: &TaskDispatcher,
) -> CompletedItem<A, S, P::Prepared>
where
    P: DevicePreparer<Artifact = A>,
{
    let skip_prepare = options.skip_prepare_on_spill && ready.spill.is_some();
    if P::NEEDS_PREPARATION && !skip_prepare {
        return dispatcher.dispatch_inline(|| {
            prepare_ready_on_current_thread(
                request_index,
                id,
                preparer,
                options,
                ready,
                receipt,
                trace,
            )
        });
    }
    prepare_ready_on_current_thread(request_index, id, preparer, options, ready, receipt, trace)
}

/// Runs `preparer.prepare` (unless skipped on spill), records prepare work into `trace`, and
/// builds a [`CompletedItem`].
fn prepare_ready_on_current_thread<A, S, P>(
    request_index: usize,
    id: &ArtifactId<P::Variant>,
    preparer: &P,
    options: SubmissionOptions,
    ready: ReadyArtifact<A>,
    receipt: CompilationReceipt<A, S>,
    mut trace: CompilationTrace,
) -> CompletedItem<A, S, P::Prepared>
where
    P: DevicePreparer<Artifact = A>,
{
    if options.skip_prepare_on_spill && ready.spill.is_some() {
        return CompletedItem::Ready {
            request_index,
            artifact: ready.artifact,
            prepared: None,
            spill: ready.spill,
            receipt,
            trace,
        };
    }
    let started = Instant::now();
    let prepared = contain_compilation_panic(|| {
        preparer
            .prepare(id, ready.artifact.as_ref())
            .map_err(LaunchError::from)
    });
    if P::NEEDS_PREPARATION {
        trace.work += started.elapsed();
    }
    match prepared {
        Ok(prepared) => CompletedItem::Ready {
            request_index,
            artifact: ready.artifact,
            prepared: Some(prepared),
            spill: ready.spill,
            receipt,
            trace,
        },
        Err(error) => fail_prepared(receipt, request_index, error),
    }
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

        let mut source_slot_id = 0u64;
        let receipt_a = tracker.lock.with(|arbitrator| {
            // Fresh compiling source slot for `"shared"` owned by another kernel, with a waiting
            // resumer attached.
            let slot_id = arbitrator.allocate_source_slot_id();
            source_slot_id = slot_id;
            let mut source_slot = SourceSlotKeeper::new(slot_id);
            let resumer = SourceResumer::new(
                key_b,
                CompilationTrace::loaded(),
                CompletionDeliverer::new(|_, _| {}),
                None,
                Arc::new(AtomicBool::new(false)),
            );
            source_slot.keep_resumer(resumer);
            arbitrator.sources.insert(source_key, source_slot);

            // Kernel A completes via StoreHit with reusable source text `"shared"` while the
            // fresh `Compiling` source slot exists.
            arbitrator.kernels.insert(key_a, KernelSlotKeeper::new());
            let (receipt, _peers) = arbitrator.complete_kernel(
                &tracker,
                key_a,
                ReadyArtifact {
                    artifact: Arc::new(1),
                    source: Some(Arc::from("shared")),
                    spill: None,
                },
            );
            receipt
        });

        assert_eq!(tracker.active_source_count(), 1);
        drop(receipt_a);
        assert_eq!(
            tracker.active_kernel_count(),
            0,
            "kernel A's slot should retire once its receipt drops"
        );
        assert_eq!(
            tracker.active_source_count(),
            1,
            "dropping an uncounted StoreHit receipt must not remove a live Compiling source slot"
        );
        // Even a stale release carrying a mismatched slot_id or while Compiling leaves it intact.
        tracker.release_source_failure(source_key, source_slot_id);
        assert_eq!(tracker.active_source_count(), 1);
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

        tracker.lock.with(|arbitrator| {
            arbitrator.kernels.insert(key_a, KernelSlotKeeper::new());

            // Kernel B has a live owned peer attached with a fallback compiler.
            let mut slot_b = KernelSlotKeeper::new();
            slot_b.keep_notifier(WaiterNotifier::new(
                CompletionDeliverer::new(move |payload, _| {
                    if matches!(payload, DeliveryPayload::RetryLocally) {
                        retry_clone.store(true, Ordering::SeqCst);
                    }
                }),
                Some(FallbackCompiler::new(move |_, _| {
                    promoted_clone.store(true, Ordering::SeqCst);
                })),
                Arc::new(AtomicBool::new(false)),
            ));
            arbitrator.kernels.insert(key_b, slot_b);

            // Source slot has a cancelled SourceResumer for Kernel B.
            let slot_id = arbitrator.allocate_source_slot_id();
            let mut source_slot = SourceSlotKeeper::new(slot_id);
            source_slot.keep_resumer(SourceResumer::new(
                key_b,
                CompilationTrace::loaded(),
                CompletionDeliverer::new(|_, _| {}),
                Some(FallbackCompiler::new(|_, _| {
                    panic!("cancelled resumer fallback should not be promoted");
                })),
                Arc::new(AtomicBool::new(true)),
            ));
            arbitrator.sources.insert(source_key, source_slot);
        });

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
        assert_eq!(tracker.active_source_count(), 0);
        assert_eq!(
            tracker.active_kernel_count(),
            1,
            "K_B slot should remain active for the promoted peer"
        );
    }
}
