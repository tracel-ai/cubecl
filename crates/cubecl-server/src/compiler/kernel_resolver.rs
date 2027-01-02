//! Crate-private device-thread resolver backing [`KernelLoader`](super::KernelLoader).

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;

use cubecl_common::hash::StableHash;
use cubecl_common::profile::Instant;
use cubecl_environment::collections::HashMap;
use cubecl_environment::environment::WorkUses;
use cubecl_environment::records::{RecordLevel, Span};
use cubecl_runtime::execution::{
    KernelHandling, KernelOutcome, KernelRegistration, LaunchPurpose, SettledKernel,
    StatisticsRecorder,
};

use super::server::{
    ArtifactStorer, BatchReceiver, CompilationReceipt, CompletedItem, CompletionSender,
    ScopeTracker, SubmissionOptions,
};
use super::{
    ArtifactCompiler, ArtifactId, ArtifactOf, CompilationError, CompilationOutcome,
    CompilationRecording, CompilationService, CompilationTrace, CompilerOf, DeviceLoader,
    KernelCacher, KernelQueuer, LoadedKernel, LoaderQueueState, PreparedOf, PreparerOf,
    QueuedKernel, SharedKernel, SpillReport, StoredOf, TargetDescriptor, VariantOf,
};
use crate::config::{CubeClRuntimeConfig, RuntimeConfig};
use crate::id::KernelId;
use crate::kernel::{CubeKernel, KernelMetadata};
use crate::logging::ServerLogger;
use crate::server::LaunchError;

/// Which launches an artifact whose compiler reported a register spill is refused to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpillRefusal {
    /// Refuses spilling artifacts on every launch before device loading.
    pub everywhere: bool,
    /// Refuses spilling artifacts on autotune race warmups after loading and storing once.
    pub in_races: bool,
}

/// Per-request metadata retained on the device thread while the compilation server processes a
/// batch.
struct PendingBatchEntry<V> {
    pub id: ArtifactId<V>,
    pub kernel_name: &'static str,
    pub recording: CompilationRecording,
    pub registration: Option<KernelRegistration>,
    pub purpose: LaunchPurpose,
}

/// Maximum concurrent in-flight compilations per worker submitted at once during a batch so
/// workers stay saturated without hoarding hundreds of compiled artifacts ahead of device loading.
const IN_FLIGHT_WINDOW_PER_WORKER_COUNT: usize = 2;

/// Orchestrates hot-path cache hits, queueing, pipelined batch compilation, register-spill
/// refusal, work-use tracking, and statistics recording for one device.
pub struct KernelResolver<L: DeviceLoader> {
    compiler: Arc<CompilerOf<L>>,
    preparer: Arc<PreparerOf<L>>,
    loader: L,
    logger: Arc<ServerLogger>,
    service: CompilationService,
    scope: Arc<ScopeTracker<ArtifactOf<L>, StoredOf<L>>>,
    loaded: KernelCacher<VariantOf<L>, L::Loaded>,
    work: Option<WorkUses<StableHash>>,
    queue: KernelQueuer<VariantOf<L>>,
    /// Failures from the latest batch kept until reported by their own launch or cleared by the
    /// next batch. Keyed Usage: lookup, insert, remove, and clear.
    failed: HashMap<ArtifactId<VariantOf<L>>, LaunchError>,
    /// Reusable per-request metadata slots for the active compilation batch. Scratch Usage:
    /// cleared per batch; Position Usage: indexed by request index.
    batch_entries: Vec<Option<PendingBatchEntry<VariantOf<L>>>>,
    /// Reusable shared-source receipt holds kept until the active batch settles. Scratch Usage.
    batch_receipts: Vec<CompilationReceipt<ArtifactOf<L>, StoredOf<L>>>,
    spill_refusal: SpillRefusal,
}

impl<L: DeviceLoader> KernelResolver<L> {
    /// Opens a resolver bound to `service`, registering its scope and optional work-use store.
    pub fn open(
        compiler: Arc<CompilerOf<L>>,
        preparer: Arc<PreparerOf<L>>,
        loader: L,
        target: TargetDescriptor,
        logger: Arc<ServerLogger>,
        service: CompilationService,
    ) -> Self {
        let persists = target.persistence.is_active();
        let generation = persists.then(cubecl_environment::environment::generation);
        let scope = service.coordinator().coordinate_scope(&target);
        let work = ArtifactStorer::<()>::open_work_uses(&target.persistence);
        let config = CubeClRuntimeConfig::get();

        Self {
            compiler,
            preparer,
            loader,
            logger,
            service,
            scope,
            loaded: KernelCacher::new(generation),
            work,
            queue: KernelQueuer::new(),
            failed: HashMap::new(),
            batch_entries: Vec::new(),
            batch_receipts: Vec::new(),
            spill_refusal: SpillRefusal {
                everywhere: config.compilation.refuse_register_spills,
                in_races: config.compilation.refuse_register_spills_in_races,
            },
        }
    }

    /// Snapshot of pending queued kernels and service worker concurrency.
    #[inline]
    pub fn queue_state(&self) -> LoaderQueueState {
        LoaderQueueState {
            queued_count: self.queue.queued_count(),
            parallelism_count: self.service.worker_count(),
        }
    }

    /// Returns the loaded kernel for `id` when nothing is queued, without contacting the
    /// compilation service.
    #[inline]
    pub fn try_resolve_loaded(
        &mut self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<VariantOf<L>>,
    ) -> Option<Result<L::Loaded, LaunchError>> {
        if self.queue.queued_count() != 0 {
            return None;
        }
        self.launch_loaded(kernel, id)
    }

    /// Loads `kernel` under `id`, compiling any queued kernels and `kernel` first when needed.
    pub fn resolve(
        &mut self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<VariantOf<L>>,
    ) -> Result<L::Loaded, LaunchError> {
        if let Some(loaded) = self.try_resolve_loaded(kernel, id) {
            return loaded;
        }
        self.resolve_missing(kernel, id, |resolver, missing| {
            resolver.compile_queue_with_borrowed(kernel, id, missing);
        })
    }

    /// Loads an owned `kernel` under `id`, compiling on the service worker pool when needed.
    pub fn resolve_owned(
        &mut self,
        kernel: SharedKernel,
        id: &ArtifactId<VariantOf<L>>,
    ) -> Result<L::Loaded, LaunchError> {
        if let Some(loaded) = self.try_resolve_loaded(kernel.as_kernel(), id) {
            return loaded;
        }
        self.resolve_missing(kernel.as_kernel(), id, |resolver, missing| {
            resolver.compile_queue_with_owned(&kernel, id, missing);
        })
    }

    /// Enqueues a boxed `kernel` under `variant` for batch compilation.
    pub fn enqueue_kernel(&mut self, kernel: Box<dyn CubeKernel>, variant: VariantOf<L>) {
        let id = ArtifactId {
            kernel: kernel.id(),
            variant,
        };
        self.enqueue(SharedKernel::from(kernel), id);
    }

    /// Enqueues an owned `kernel` under `id` for batch compilation.
    pub fn enqueue(&mut self, kernel: SharedKernel, id: ArtifactId<VariantOf<L>>) {
        let purpose = LaunchPurpose::running();
        if purpose.is_works() {
            record_work_hash(&mut self.work, &id.kernel);
        }
        self.loaded.sync_environment();
        if self.loaded.contains(&id) || self.queue.join_purpose(&id, purpose) {
            return;
        }
        self.failed.remove(&id);
        self.queue.queue(QueuedKernel {
            id,
            kernel,
            registration: KernelRegistration::register(),
            purpose,
        });
    }

    /// Compiles every currently queued kernel in one pipelined batch.
    pub fn resolve_queued(&mut self) {
        if self.queue.queued_count() == 0 {
            return;
        }
        let queued: Vec<_> = self.queue.drain_all().collect();
        self.failed.clear();
        self.compile_batch(queued, None);
    }

    /// Evicts loaded kernels that were never launched by real work.
    pub fn evict_unrecorded(&mut self) {
        self.loaded.evict_unrecorded();
    }

    /// Drops every loaded kernel from the in-memory cache.
    pub fn clear(&mut self) {
        self.loaded.clear();
    }
}

#[cfg(test)]
impl<L: DeviceLoader> KernelResolver<L> {
    #[allow(clippy::too_many_arguments)]
    pub fn open_for_test(
        compiler: Arc<CompilerOf<L>>,
        preparer: Arc<PreparerOf<L>>,
        loader: L,
        scope: Option<super::CompilationScope>,
        storer: ArtifactStorer<StoredOf<L>>,
        work: Option<WorkUses<StableHash>>,
        spill_refusal: SpillRefusal,
        logger: Arc<ServerLogger>,
        service: CompilationService,
    ) -> Self {
        let generation = storer
            .persists()
            .then(cubecl_environment::environment::generation);
        let scope = service
            .coordinator()
            .coordinate_scope_with_storer(scope, storer);
        Self {
            compiler,
            preparer,
            loader,
            logger,
            service,
            scope,
            loaded: KernelCacher::new(generation),
            work,
            queue: KernelQueuer::new(),
            failed: HashMap::new(),
            batch_entries: Vec::new(),
            batch_receipts: Vec::new(),
            spill_refusal,
        }
    }

    pub fn loaded_kernel(&mut self, id: &ArtifactId<VariantOf<L>>) -> Option<&L::Loaded> {
        self.loaded.sync_environment();
        self.loaded.get_mut(id).map(|entry| &entry.kernel)
    }

    pub fn loader_mut(&mut self) -> &mut L {
        &mut self.loader
    }

    pub fn set_spill_refusal(&mut self, spill_refusal: SpillRefusal) {
        self.spill_refusal = spill_refusal;
    }

    #[cfg(multi_threading)]
    pub fn set_parallelism_count(&mut self, count: usize) {
        self.service = CompilationService::with_worker_count(count);
    }
}

impl<L: DeviceLoader> KernelResolver<L> {
    fn submission_options(&self) -> SubmissionOptions {
        SubmissionOptions {
            skip_prepare_on_spill: self.spill_refusal.everywhere,
            capture_code: cubecl_environment::records::level() == RecordLevel::Full,
        }
    }

    #[inline]
    fn launch_loaded(
        &mut self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<VariantOf<L>>,
    ) -> Option<Result<L::Loaded, LaunchError>> {
        self.loaded.sync_environment();
        let loaded = self.loaded.get_mut(id)?;
        if self.spill_refusal.in_races
            && let Some(report) = loaded.spill
            && LaunchPurpose::running() == LaunchPurpose::RaceWarmup
        {
            StatisticsRecorder::current()
                .inspect(|recorder| recorder.count_later::<KernelOutcome>(KernelHandling::Refused));
            return Some(Err(spill_refused(kernel.name(), report).into()));
        }
        if !loaded.recorded && LaunchPurpose::running().is_works() {
            record_work_use(loaded, &mut self.work, &id.kernel);
        }
        Some(Ok(loaded.kernel.clone()))
    }

    #[cold]
    fn resolve_missing(
        &mut self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<VariantOf<L>>,
        mut compile_step: impl FnMut(&mut Self, bool),
    ) -> Result<L::Loaded, LaunchError> {
        loop {
            self.loaded.sync_environment();
            let has_queued = self.queue.queued_count() != 0;
            let missing =
                !self.loaded.contains(id) && (has_queued || !self.failed.contains_key(id));
            if missing || has_queued {
                compile_step(self, missing);
            }
            if let Some(err) = self.take_reported_failure(id) {
                return Err(err);
            }
            if let Some(loaded) = self.launch_loaded(kernel, id) {
                return loaded;
            }
        }
    }

    fn take_reported_failure(&mut self, id: &ArtifactId<VariantOf<L>>) -> Option<LaunchError> {
        let err = self.failed.remove(id)?;
        if LaunchPurpose::running() == LaunchPurpose::Work
            && let Some(recorder) = StatisticsRecorder::current()
        {
            recorder.fail_work(&id.kernel, &err);
        }
        Some(err)
    }

    fn compile_queue_with_owned(
        &mut self,
        kernel: &SharedKernel,
        id: &ArtifactId<VariantOf<L>>,
        missing: bool,
    ) {
        let mut queued: Vec<_> = self.queue.drain_all().collect();
        self.failed.clear();
        if missing {
            merge_owned_request(&mut queued, kernel, id, LaunchPurpose::running());
        }
        self.compile_batch(queued, None);
    }

    fn compile_queue_with_borrowed(
        &mut self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<VariantOf<L>>,
        missing: bool,
    ) {
        let mut queued: Vec<_> = self.queue.drain_all().collect();
        self.failed.clear();
        if !missing {
            self.compile_batch(queued, None);
            return;
        }
        let asked_purpose = LaunchPurpose::running();
        if let Some(existing) = queued.iter_mut().find(|item| &item.id == id) {
            existing.purpose = existing.purpose.joined(asked_purpose);
            self.compile_batch(queued, None);
            return;
        }
        self.compile_batch(queued, Some((kernel, id, asked_purpose)));
    }

    fn compile_batch(
        &mut self,
        queued: Vec<QueuedKernel<VariantOf<L>>>,
        borrowed: Option<(&dyn CubeKernel, &ArtifactId<VariantOf<L>>, LaunchPurpose)>,
    ) {
        let queued_count = queued.len();
        let kernel_count = queued_count + usize::from(borrowed.is_some());
        if kernel_count == 0 {
            return;
        }
        let batch_span = Span::new();
        let options = self.submission_options();
        let (sender, mut receiver) = BatchReceiver::channel_with_expected_count(queued_count);
        let guard = BatchScratchGuard(self);
        guard.0.reset_batch_scratch_for_kernel_count(kernel_count);

        // Stream queued compilations through a bounded in-flight window so at most a small
        // multiple of `worker_count` artifacts sit in RAM at once while workers stay busy.
        let window_limit = guard
            .0
            .service
            .worker_count()
            .saturating_mul(IN_FLIGHT_WINDOW_PER_WORKER_COUNT)
            .max(1);
        let mut pending = queued.into_iter().enumerate();
        let mut sender = guard
            .0
            .submit_initial_window(&mut pending, window_limit, options, sender);
        let asked_completed = borrowed.map(|(kernel, id, purpose)| {
            guard
                .0
                .submit_borrowed_item(queued_count, kernel, id, purpose, options)
        });

        // Drain queued items before settling `asked_completed` so any shared reusable source
        // finalized by `asked` remains live in `ScopeTracker` for queued siblings even when
        // persistent caching is disabled.
        let mut stored = false;
        let mut compiled_count = 0usize;
        while let Some(completed) = receiver.next_completed() {
            guard
                .0
                .settle_and_accumulate(completed, &mut stored, &mut compiled_count);
            sender = guard.0.submit_next_queued(&mut pending, options, sender);
        }
        drop(sender);
        guard
            .0
            .settle_optional_item(asked_completed, &mut stored, &mut compiled_count);
        let thread_count = guard.0.service.worker_count().min(compiled_count).max(1);
        drop(guard);

        CompilationRecording::record_batch(batch_span, kernel_count, thread_count, stored);
    }

    fn reset_batch_scratch_for_kernel_count(&mut self, kernel_count: usize) {
        self.batch_entries.clear();
        self.batch_entries.resize_with(kernel_count, || None);
        self.batch_receipts.clear();
    }

    fn clear_batch_scratch(&mut self) {
        self.batch_entries.clear();
        self.batch_receipts.clear();
    }

    fn submit_initial_window(
        &mut self,
        pending: &mut core::iter::Enumerate<alloc::vec::IntoIter<QueuedKernel<VariantOf<L>>>>,
        window_limit: usize,
        options: SubmissionOptions,
        sender: CompletionSender<ArtifactOf<L>, StoredOf<L>, PreparedOf<L>>,
    ) -> Option<CompletionSender<ArtifactOf<L>, StoredOf<L>, PreparedOf<L>>> {
        for (request_index, item) in pending.by_ref().take(window_limit) {
            self.submit_queued_item(request_index, item, options, &sender);
        }
        (pending.len() != 0).then_some(sender)
    }

    fn submit_next_queued(
        &mut self,
        pending: &mut core::iter::Enumerate<alloc::vec::IntoIter<QueuedKernel<VariantOf<L>>>>,
        options: SubmissionOptions,
        sender: Option<CompletionSender<ArtifactOf<L>, StoredOf<L>, PreparedOf<L>>>,
    ) -> Option<CompletionSender<ArtifactOf<L>, StoredOf<L>, PreparedOf<L>>> {
        let sender = sender?;
        let (request_index, item) = pending.next()?;
        self.submit_queued_item(request_index, item, options, &sender);
        (pending.len() != 0).then_some(sender)
    }

    fn settle_optional_item(
        &mut self,
        completed: Option<CompletedItem<ArtifactOf<L>, StoredOf<L>, PreparedOf<L>>>,
        stored: &mut bool,
        compiled_count: &mut usize,
    ) {
        if let Some(completed) = completed {
            self.settle_and_accumulate(completed, stored, compiled_count);
        }
    }

    fn submit_queued_item(
        &mut self,
        request_index: usize,
        item: QueuedKernel<VariantOf<L>>,
        options: SubmissionOptions,
        sender: &CompletionSender<ArtifactOf<L>, StoredOf<L>, PreparedOf<L>>,
    ) {
        set_batch_entry(
            &mut self.batch_entries,
            request_index,
            item.id.clone(),
            item.kernel.name(),
            item.registration,
            item.purpose,
        );
        self.service.coordinator().coordinate_owned(
            &self.scope,
            request_index,
            item.id,
            item.kernel,
            Arc::clone(&self.compiler),
            Arc::clone(&self.preparer),
            Arc::clone(&self.logger),
            options,
            sender.clone(),
        );
    }

    fn submit_borrowed_item(
        &mut self,
        request_index: usize,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<VariantOf<L>>,
        purpose: LaunchPurpose,
        options: SubmissionOptions,
    ) -> CompletedItem<ArtifactOf<L>, StoredOf<L>, PreparedOf<L>> {
        set_batch_entry(
            &mut self.batch_entries,
            request_index,
            id.clone(),
            kernel.name(),
            KernelRegistration::register(),
            purpose,
        );
        self.service.coordinator().coordinate_borrowed(
            &self.scope,
            request_index,
            id.clone(),
            kernel,
            Arc::clone(&self.compiler),
            Arc::clone(&self.preparer),
            Arc::clone(&self.logger),
            options,
        )
    }

    fn settle_and_accumulate(
        &mut self,
        completed: CompletedItem<ArtifactOf<L>, StoredOf<L>, PreparedOf<L>>,
        stored: &mut bool,
        compiled_count: &mut usize,
    ) {
        let (item_stored, ran_compiler) = match completed {
            CompletedItem::Ready {
                request_index,
                artifact,
                prepared,
                spill,
                receipt,
                trace,
            } => self.settle_ready(request_index, artifact, prepared, spill, receipt, trace),
            CompletedItem::Spilled {
                request_index,
                report,
                outcome,
            } => self.settle_spilled(request_index, report, outcome),
            CompletedItem::Failed {
                request_index,
                error,
                receipt,
            } => self.settle_failed_item(request_index, error, receipt),
            CompletedItem::RetryLocally { request_index } => unreachable!(
                "RetryLocally should be handled inside ScopeTracker before reaching index {request_index}"
            ),
        };
        *stored |= item_stored;
        *compiled_count += usize::from(ran_compiler);
    }

    fn retain_shared_source_receipt(
        &mut self,
        receipt: CompilationReceipt<ArtifactOf<L>, StoredOf<L>>,
    ) {
        if receipt.holds_shared_source() {
            self.batch_receipts.push(receipt);
        }
    }

    fn settle_failed_item(
        &mut self,
        request_index: usize,
        error: LaunchError,
        receipt: CompilationReceipt<ArtifactOf<L>, StoredOf<L>>,
    ) -> (bool, bool) {
        let entry = take_entry(&mut self.batch_entries, request_index);
        self.retain_shared_source_receipt(receipt);
        if let Some(registration) = entry.registration {
            report_work_failure(
                &registration.settle(KernelOutcome::Failed),
                entry.purpose,
                &entry.id.kernel,
                &error,
            );
        }
        self.failed.insert(entry.id, error);
        (false, true)
    }

    fn settle_spilled(
        &mut self,
        request_index: usize,
        report: SpillReport,
        outcome: CompilationOutcome,
    ) -> (bool, bool) {
        let PendingBatchEntry {
            id,
            kernel_name,
            registration,
            purpose,
            ..
        } = take_entry(&mut self.batch_entries, request_index);
        let (settled, ran_compiler) = settle_entry_registration(registration, outcome);
        let error = spill_refused(kernel_name, report);
        self.record_load_refusal(id, purpose, settled, error, ran_compiler)
    }

    fn settle_ready(
        &mut self,
        request_index: usize,
        artifact: Arc<ArtifactOf<L>>,
        prepared: PreparedOf<L>,
        spill: Option<SpillReport>,
        mut receipt: CompilationReceipt<ArtifactOf<L>, StoredOf<L>>,
        trace: CompilationTrace,
    ) -> (bool, bool) {
        let PendingBatchEntry {
            id,
            mut recording,
            registration,
            purpose,
            ..
        } = take_entry(&mut self.batch_entries, request_index);
        let outcome = trace.outcome;
        let (settled, ran_compiler) = settle_entry_registration(registration, outcome);

        let started = Instant::now();
        let loaded = match self.loader.load(&id, prepared, artifact.as_ref()) {
            Ok(loaded) => loaded,
            Err(err) => {
                return self.refuse_after_load(receipt, id, purpose, settled, err, ran_compiler);
            }
        };
        let load_elapsed = started.elapsed();

        recording.apply_trace(trace);
        recording.worked(load_elapsed);
        let compiler = &self.compiler;
        let stored = receipt.confirm_loaded(|art| compiler.encode_stored(art));
        self.retain_shared_source_receipt(receipt);
        if stored && let Some(settled) = settled.as_ref() {
            settled.record(KernelHandling::Stored);
        }
        recording.close(outcome, stored);
        self.loaded.cache(
            id,
            LoadedKernel {
                kernel: loaded,
                recorded: false,
                spill: self.spill_refusal.in_races.then_some(spill).flatten(),
            },
        );
        (stored, ran_compiler)
    }

    fn refuse_after_load(
        &mut self,
        receipt: CompilationReceipt<ArtifactOf<L>, StoredOf<L>>,
        id: ArtifactId<VariantOf<L>>,
        purpose: LaunchPurpose,
        settled: Option<SettledKernel>,
        error: CompilationError,
        ran_compiler: bool,
    ) -> (bool, bool) {
        drop(receipt);
        self.record_load_refusal(id, purpose, settled, error, ran_compiler)
    }

    fn record_load_refusal(
        &mut self,
        id: ArtifactId<VariantOf<L>>,
        purpose: LaunchPurpose,
        settled: Option<SettledKernel>,
        error: CompilationError,
        ran_compiler: bool,
    ) -> (bool, bool) {
        let launch_error = LaunchError::from(error);
        record_refused_settlement(settled, purpose, &id.kernel, &launch_error);
        self.failed.insert(id, launch_error);
        (false, ran_compiler)
    }
}

/// RAII guard emptying a [`KernelResolver`]'s batch scratch vectors on normal return or unwind.
struct BatchScratchGuard<'a, L: DeviceLoader>(&'a mut KernelResolver<L>);

impl<L: DeviceLoader> Drop for BatchScratchGuard<'_, L> {
    fn drop(&mut self) {
        self.0.clear_batch_scratch();
    }
}

impl<L: DeviceLoader + core::fmt::Debug> core::fmt::Debug for KernelResolver<L> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("KernelResolver")
            .field("loader", &self.loader)
            .field("queued", &self.queue.queued_count())
            .field("failed", &self.failed.len())
            .field("worker_count", &self.service.worker_count())
            .finish_non_exhaustive()
    }
}

/// Records a pending device-thread batch entry at `request_index` with an opened environment
/// recording.
fn set_batch_entry<V>(
    entries: &mut [Option<PendingBatchEntry<V>>],
    request_index: usize,
    id: ArtifactId<V>,
    kernel_name: &'static str,
    registration: Option<KernelRegistration>,
    purpose: LaunchPurpose,
) {
    entries[request_index] = Some(PendingBatchEntry {
        recording: CompilationRecording::open(&id.kernel),
        kernel_name,
        id,
        registration,
        purpose,
    });
}

/// Settles `registration` for `outcome`, returning the settled handle and whether this outcome
/// ran the compiler.
fn settle_entry_registration(
    registration: Option<KernelRegistration>,
    outcome: CompilationOutcome,
) -> (Option<SettledKernel>, bool) {
    let (kernel_outcome, ran_compiler) = match outcome {
        CompilationOutcome::Compiled => (KernelOutcome::Compiled, true),
        CompilationOutcome::Rekeyed => (KernelOutcome::Loaded, true),
        CompilationOutcome::Loaded => (KernelOutcome::Loaded, false),
    };
    let settled = registration.map(|registration| registration.settle(kernel_outcome));
    (settled, ran_compiler)
}

/// Records a refused kernel outcome and reports work failure when launched for real work.
fn record_refused_settlement(
    settled: Option<SettledKernel>,
    purpose: LaunchPurpose,
    kernel_id: &KernelId,
    error: &LaunchError,
) {
    let Some(settled) = settled else {
        return;
    };
    settled.record(KernelHandling::Refused);
    report_work_failure(&settled, purpose, kernel_id, error);
}

/// Reports a kernel failure to `settled` when launched for real work.
fn report_work_failure(
    settled: &SettledKernel,
    purpose: LaunchPurpose,
    kernel_id: &KernelId,
    error: &LaunchError,
) {
    if purpose == LaunchPurpose::Work {
        settled.fail_work(kernel_id, error);
    }
}

/// Merges an owned load request into `queued`, reusing its queued registration if present.
fn merge_owned_request<V: Clone + Eq>(
    queued: &mut Vec<QueuedKernel<V>>,
    kernel: &SharedKernel,
    id: &ArtifactId<V>,
    purpose: LaunchPurpose,
) {
    if let Some(existing) = queued.iter_mut().find(|item| &item.id == id) {
        existing.purpose = existing.purpose.joined(purpose);
        return;
    }
    queued.push(QueuedKernel {
        id: id.clone(),
        kernel: kernel.clone(),
        registration: KernelRegistration::register(),
        purpose,
    });
}

/// Takes the pending entry for `request_index`.
fn take_entry<V>(
    entries: &mut [Option<PendingBatchEntry<V>>],
    request_index: usize,
) -> PendingBatchEntry<V> {
    entries
        .get_mut(request_index)
        .and_then(Option::take)
        .expect("each submitted request should complete exactly once")
}

/// Records `kernel_id`'s hash in `work` when work-use tracking is enabled.
fn record_work_hash(work: &mut Option<WorkUses<StableHash>>, kernel_id: &KernelId) {
    if let Some(work) = work.as_mut() {
        work.record(&kernel_id.stable_hash());
    }
}

/// Marks `loaded` as work-used and records its hash in `work` when enabled.
fn record_work_use<K>(
    loaded: &mut LoadedKernel<K>,
    work: &mut Option<WorkUses<StableHash>>,
    kernel_id: &KernelId,
) {
    loaded.recorded = true;
    record_work_hash(work, kernel_id);
}

/// Builds a register-spill refusal error for `kernel_name` and `report`.
fn spill_refused(kernel_name: &'static str, report: SpillReport) -> CompilationError {
    CompilationError::RegisterSpill {
        kernel: kernel_name.into(),
        report,
    }
}
