//! Crate-private device-thread resolver backing [`KernelLoader`](super::KernelLoader).

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;

use cubecl_common::hash::StableHash;
use cubecl_common::profile::Instant;
use cubecl_environment::collections::HashMap;
use cubecl_environment::environment::WorkUses;
use cubecl_environment::records::RecordLevel;
use cubecl_runtime::execution::{
    KernelHandling, KernelOutcome, KernelRegistration, LaunchPurpose, SettledKernel,
    StatisticsRecorder,
};

use super::server::{
    ArtifactStorer, BatchReceiver, CompilationReceipt, CompletedItem, ScopeTracker,
    SubmissionOptions,
};
use super::{
    ArtifactCompiler, ArtifactId, ArtifactOf, BatchOutcome, BatchRecorder, CompilationError,
    CompilationOutcome, CompilationRecording, CompilationService, CompilationTrace, CompilerOf,
    DeviceLoader, KernelCacher, KernelQueuer, LoadedKernel, LoaderQueueState, PreparedOf,
    PreparerOf, QueuedKernel, SharedKernel, SpillRefusal, SpillReport, StoredOf, TargetDescriptor,
    VariantOf,
};
use crate::config::{CubeClRuntimeConfig, RuntimeConfig};
use crate::kernel::{CubeKernel, KernelMetadata};
use crate::logging::ServerLogger;
use crate::server::LaunchError;

/// Per-request metadata retained on the device thread while the compilation server processes a
/// batch.
struct PendingBatchEntry<V> {
    pub id: ArtifactId<V>,
    pub kernel_name: &'static str,
    pub recording: CompilationRecording,
    pub registration: Option<KernelRegistration>,
    pub purpose: LaunchPurpose,
}

/// Summary of settling one completed batch item on the device thread.
#[derive(Clone, Copy)]
struct ItemSettlement {
    pub stored: bool,
    pub ran_compiler: bool,
}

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
        self.resolve_missing_borrowed(kernel, id)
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
        self.resolve_missing_owned(kernel, id)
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
        if purpose.is_works()
            && let Some(work) = self.work.as_mut()
        {
            work.record(&id.kernel.stable_hash());
        }
        self.loaded.sync_environment();
        if self.loaded.contains(&id) {
            return;
        }
        if self.queue.join_purpose(&id, purpose) {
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
        self.compile_owned_batch(queued);
    }

    /// Evicts loaded kernels that were never launched by real work.
    pub fn evict_unrecorded(&mut self) {
        self.loaded.evict_unrecorded();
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
        let refusal = self.spill_refusal;
        let loaded = self.loaded.get_mut(id)?;
        if let Some(report) = loaded.spill
            && refusal.in_races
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
    fn resolve_missing_borrowed(
        &mut self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<VariantOf<L>>,
    ) -> Result<L::Loaded, LaunchError> {
        loop {
            self.loaded.sync_environment();
            let reported = self.failed.contains_key(id) && self.queue.queued_count() == 0;
            let missing = !self.loaded.contains(id) && !reported;
            if missing || self.queue.queued_count() != 0 {
                self.compile_queue_with_borrowed(kernel, id, missing);
            }
            if let Some(err) = self.take_reported_failure(id) {
                return Err(err);
            }
            if let Some(loaded) = self.launch_loaded(kernel, id) {
                return loaded;
            }
        }
    }

    #[cold]
    fn resolve_missing_owned(
        &mut self,
        kernel: SharedKernel,
        id: &ArtifactId<VariantOf<L>>,
    ) -> Result<L::Loaded, LaunchError> {
        loop {
            self.loaded.sync_environment();
            let reported = self.failed.contains_key(id) && self.queue.queued_count() == 0;
            let missing = !self.loaded.contains(id) && !reported;
            if missing || self.queue.queued_count() != 0 {
                self.compile_queue_with_owned(&kernel, id, missing);
            }
            if let Some(err) = self.take_reported_failure(id) {
                return Err(err);
            }
            if let Some(loaded) = self.launch_loaded(kernel.as_kernel(), id) {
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
        self.compile_owned_batch(queued);
    }

    fn compile_queue_with_borrowed(
        &mut self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<VariantOf<L>>,
        missing: bool,
    ) {
        let mut queued: Vec<_> = self.queue.drain_all().collect();
        self.failed.clear();
        let asked_purpose = LaunchPurpose::running();
        if !missing {
            self.compile_owned_batch(queued);
            return;
        }
        if let Some(existing) = queued.iter_mut().find(|item| &item.id == id) {
            existing.purpose = existing.purpose.joined(asked_purpose);
            self.compile_owned_batch(queued);
            return;
        }
        self.compile_mixed_batch(queued, kernel, id, asked_purpose);
    }

    fn compile_owned_batch(&mut self, queued: Vec<QueuedKernel<VariantOf<L>>>) {
        if queued.is_empty() {
            return;
        }
        let batch = BatchRecorder::open();
        let kernel_count = queued.len();
        let options = self.submission_options();
        let mut receiver = BatchReceiver::with_expected_count(kernel_count);
        let sender = receiver.sender();
        let mut entries: Vec<Option<PendingBatchEntry<VariantOf<L>>>> =
            Vec::with_capacity(kernel_count);

        for (request_index, item) in queued.into_iter().enumerate() {
            entries.push(Some(PendingBatchEntry {
                recording: CompilationRecording::open(&item.id.kernel),
                kernel_name: item.kernel.name(),
                id: item.id.clone(),
                registration: item.registration,
                purpose: item.purpose,
            }));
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
        drop(sender);

        let mut stored = false;
        let mut compiled_count = 0usize;
        let mut batch_receipts = Vec::with_capacity(kernel_count);
        while let Some(completed) = receiver.next_completed() {
            let outcome = self.settle_completed(&mut entries, &mut batch_receipts, completed);
            stored |= outcome.stored;
            compiled_count += usize::from(outcome.ran_compiler);
        }
        drop(batch_receipts);
        let thread_count = self.service.worker_count().min(compiled_count).max(1);
        batch.record_batch(BatchOutcome {
            kernel_count,
            thread_count,
            stored,
        });
    }

    fn compile_mixed_batch(
        &mut self,
        queued: Vec<QueuedKernel<VariantOf<L>>>,
        asked_kernel: &dyn CubeKernel,
        asked_id: &ArtifactId<VariantOf<L>>,
        asked_purpose: LaunchPurpose,
    ) {
        let batch = BatchRecorder::open();
        let queued_count = queued.len();
        let kernel_count = queued_count + 1;
        let options = self.submission_options();
        let mut receiver = BatchReceiver::with_expected_count(queued_count);
        let sender = receiver.sender();
        let mut entries: Vec<Option<PendingBatchEntry<VariantOf<L>>>> =
            Vec::with_capacity(kernel_count);

        for (request_index, item) in queued.into_iter().enumerate() {
            entries.push(Some(PendingBatchEntry {
                recording: CompilationRecording::open(&item.id.kernel),
                kernel_name: item.kernel.name(),
                id: item.id.clone(),
                registration: item.registration,
                purpose: item.purpose,
            }));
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
        drop(sender);

        let asked_index = queued_count;
        entries.push(Some(PendingBatchEntry {
            recording: CompilationRecording::open(&asked_id.kernel),
            kernel_name: asked_kernel.name(),
            id: asked_id.clone(),
            registration: KernelRegistration::register(),
            purpose: asked_purpose,
        }));
        let asked_completed = self.service.coordinator().coordinate_borrowed(
            &self.scope,
            asked_index,
            asked_id.clone(),
            asked_kernel,
            Arc::clone(&self.compiler),
            Arc::clone(&self.preparer),
            Arc::clone(&self.logger),
            options,
        );

        // Drain queued items before settling `asked_completed` so any shared reusable source
        // finalized by `asked` remains live in `ScopeTracker` for queued siblings even when
        // persistent caching is disabled.
        let mut stored = false;
        let mut compiled_count = 0usize;
        let mut batch_receipts = Vec::with_capacity(kernel_count);
        while let Some(completed) = receiver.next_completed() {
            let outcome = self.settle_completed(&mut entries, &mut batch_receipts, completed);
            stored |= outcome.stored;
            compiled_count += usize::from(outcome.ran_compiler);
        }
        let asked_outcome =
            self.settle_completed(&mut entries, &mut batch_receipts, asked_completed);
        drop(batch_receipts);
        stored |= asked_outcome.stored;
        compiled_count += usize::from(asked_outcome.ran_compiler);

        let thread_count = self.service.worker_count().min(compiled_count).max(1);
        batch.record_batch(BatchOutcome {
            kernel_count,
            thread_count,
            stored,
        });
    }

    fn settle_completed(
        &mut self,
        entries: &mut [Option<PendingBatchEntry<VariantOf<L>>>],
        batch_receipts: &mut Vec<CompilationReceipt<ArtifactOf<L>, StoredOf<L>>>,
        completed: CompletedItem<ArtifactOf<L>, StoredOf<L>, PreparedOf<L>>,
    ) -> ItemSettlement {
        match completed {
            CompletedItem::Ready {
                request_index,
                artifact,
                prepared,
                spill,
                receipt,
                trace,
            } => self.settle_ready(
                take_entry(entries, request_index),
                artifact,
                prepared,
                spill,
                receipt,
                trace,
                batch_receipts,
            ),
            CompletedItem::Failed {
                request_index,
                error,
                receipt,
            } => self.settle_failed_item(
                take_entry(entries, request_index),
                error,
                receipt,
                batch_receipts,
            ),
            CompletedItem::RetryLocally { request_index } => unreachable!(
                "RetryLocally should be handled inside ScopeTracker before reaching index {request_index}"
            ),
        }
    }

    fn settle_failed_item(
        &mut self,
        entry: PendingBatchEntry<VariantOf<L>>,
        error: LaunchError,
        receipt: CompilationReceipt<ArtifactOf<L>, StoredOf<L>>,
        batch_receipts: &mut Vec<CompilationReceipt<ArtifactOf<L>, StoredOf<L>>>,
    ) -> ItemSettlement {
        batch_receipts.push(receipt);
        self.settle_failed(entry, error)
    }

    #[allow(clippy::too_many_arguments)]
    fn settle_ready(
        &mut self,
        mut entry: PendingBatchEntry<VariantOf<L>>,
        artifact: Arc<ArtifactOf<L>>,
        prepared: Option<PreparedOf<L>>,
        spill: Option<SpillReport>,
        mut receipt: CompilationReceipt<ArtifactOf<L>, StoredOf<L>>,
        trace: CompilationTrace,
        batch_receipts: &mut Vec<CompilationReceipt<ArtifactOf<L>, StoredOf<L>>>,
    ) -> ItemSettlement {
        let outcome = trace.outcome;
        let ran_compiler = !matches!(outcome, CompilationOutcome::Loaded);
        let kernel_outcome = match outcome {
            CompilationOutcome::Compiled => KernelOutcome::Compiled,
            CompilationOutcome::Loaded | CompilationOutcome::Rekeyed => KernelOutcome::Loaded,
        };
        let mut settled = entry
            .registration
            .take()
            .map(|registration| registration.settle(kernel_outcome));

        let effective_spill = self
            .spill_refusal
            .refuses_any()
            .then_some(spill)
            .flatten()
            .filter(SpillReport::spills);
        if self.spill_refusal.everywhere
            && let Some(report) = effective_spill
        {
            drop(receipt);
            let error = spill_refused(entry.kernel_name, report);
            return self.record_load_refusal(entry, settled.as_mut(), error, ran_compiler);
        }

        let started = Instant::now();
        let prepared = prepared
            .expect("prepared device object should be present when spill refusal did not skip it");
        let loaded = match self.loader.load(&entry.id, prepared, artifact.as_ref()) {
            Ok(loaded) => loaded,
            Err(err) => {
                return self.refuse_after_load(receipt, entry, settled.as_mut(), err, ran_compiler);
            }
        };
        let load_elapsed = started.elapsed();

        entry.recording.apply_trace(trace);
        entry.recording.worked(load_elapsed);
        let compiler = &self.compiler;
        let stored = receipt.confirm_loaded(|art| compiler.encode_stored(art));
        batch_receipts.push(receipt);
        if stored && let Some(settled) = settled.as_mut() {
            settled.record(KernelHandling::Stored);
        }
        entry.recording.close(outcome, stored);
        self.loaded.cache(
            entry.id,
            LoadedKernel {
                kernel: loaded,
                recorded: false,
                spill: effective_spill,
            },
        );
        ItemSettlement {
            stored,
            ran_compiler,
        }
    }

    fn refuse_after_load(
        &mut self,
        receipt: CompilationReceipt<ArtifactOf<L>, StoredOf<L>>,
        entry: PendingBatchEntry<VariantOf<L>>,
        settled: Option<&mut SettledKernel>,
        error: CompilationError,
        ran_compiler: bool,
    ) -> ItemSettlement {
        drop(receipt);
        self.record_load_refusal(entry, settled, error, ran_compiler)
    }

    fn record_load_refusal(
        &mut self,
        entry: PendingBatchEntry<VariantOf<L>>,
        settled: Option<&mut SettledKernel>,
        error: CompilationError,
        ran_compiler: bool,
    ) -> ItemSettlement {
        let launch_error = LaunchError::from(error);
        if let Some(settled) = settled {
            record_refused_settlement(settled, entry.purpose, &entry.id.kernel, &launch_error);
        }
        self.failed.insert(entry.id, launch_error);
        ItemSettlement {
            stored: false,
            ran_compiler,
        }
    }

    fn settle_failed(
        &mut self,
        mut entry: PendingBatchEntry<VariantOf<L>>,
        error: LaunchError,
    ) -> ItemSettlement {
        if let Some(registration) = entry.registration.take() {
            settle_failed_registration(registration, entry.purpose, &entry.id.kernel, &error);
        }
        self.failed.insert(entry.id, error);
        ItemSettlement {
            stored: false,
            ran_compiler: true,
        }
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

/// Marks `loaded` as work-used and records its hash in `work` when enabled.
fn record_work_use<K>(
    loaded: &mut LoadedKernel<K>,
    work: &mut Option<WorkUses<StableHash>>,
    kernel_id: &crate::id::KernelId,
) {
    loaded.recorded = true;
    if let Some(work) = work.as_mut() {
        work.record(&kernel_id.stable_hash());
    }
}

/// Records a refused kernel outcome and reports work failure when launched for real work.
fn record_refused_settlement(
    settled: &mut SettledKernel,
    purpose: LaunchPurpose,
    kernel_id: &crate::id::KernelId,
    error: &LaunchError,
) {
    settled.record(KernelHandling::Refused);
    if purpose == LaunchPurpose::Work {
        settled.fail_work(kernel_id, error);
    }
}

/// Settles a failed kernel registration and reports work failure when launched for real work.
fn settle_failed_registration(
    registration: KernelRegistration,
    purpose: LaunchPurpose,
    kernel_id: &crate::id::KernelId,
    error: &LaunchError,
) {
    let settled = registration.settle(KernelOutcome::Failed);
    if purpose == LaunchPurpose::Work {
        settled.fail_work(kernel_id, error);
    }
}

/// Builds a register-spill refusal error for `kernel_name` and `report`.
fn spill_refused(kernel_name: &'static str, report: SpillReport) -> CompilationError {
    CompilationError::RegisterSpill {
        kernel: kernel_name.into(),
        report,
    }
}
