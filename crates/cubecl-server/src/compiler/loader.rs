//! The kernels a device has loaded, and the one path that loads more.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::any::TypeId;

use cubecl_common::hash::StableHash;
use cubecl_common::profile::Instant;
use cubecl_environment::collections::{HashMap, HashSet};
use cubecl_environment::environment::{BuildStamp, UsedContent, WorkUses};
use cubecl_runtime::execution::{
    KernelHandling, KernelOutcome, KernelRegistration, LaunchPurpose, SettledKernel,
    StatisticsRecorder,
};
use cubecl_runtime::id::KernelId;

use super::limiter::CompilationLimiter;
use super::sharing::{
    ActiveCompilation, CompilationClaim, CompilationKey, CompilationTracker, PendingCompilation,
    WaitOutcome,
};
use super::{
    ArtifactCompiler, ArtifactId, ArtifactOf, BatchOutcome, CompilationBatchRecording,
    CompilationError, CompilationOutcome, CompilationRecording, CompilationTarget, KernelCacheKey,
    SpillReport, VariantOf, persistent_store,
};
use crate::config::RuntimeConfig;
use crate::kernel::CubeKernel;
use crate::logging::ServerLogger;
use crate::server::LaunchError;

/// Pending compilation backlog and concurrency configuration of a [`KernelLoader`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoaderQueueState {
    /// Unique unloaded kernels currently waiting to compile.
    pub queued_count: usize,
    /// Concurrent threads configured to compile queued kernels.
    pub parallelism_count: usize,
}

/// Every kernel a device has loaded, in front of the backend that compiles and
/// loads the ones it has not.
///
/// A kernel it does not hold is read from the compilation store, or failing
/// that compiled and stored, then loaded — in that order on every backend, and
/// recorded the same way: what differs between backends is the
/// [`CompilationTarget`] it is generic over.
///
/// Kernels can also be [queued](Self::enqueue) and compiled together: the
/// half of the work any thread can do then runs on as many threads as
/// there are kernels, up to the configured
/// [parallelism](crate::config::compilation::CompilationConfig::parallelism),
/// each taking the next kernel as it finishes one. However long the queue,
/// it compiles in one phase that lasts about as long as its slowest kernel.
pub struct KernelLoader<T: CompilationTarget> {
    target: T,
    loaded: CompilationCache<ArtifactId<VariantOf<T>>, LoadedKernel<T::Loaded>>,
    /// Where the kernels the work launches are recorded, by the stable hash
    /// of their id, whatever shape or variant they were launched for: kept
    /// only when the target keeps what it compiles, under the same switch,
    /// since with nothing compiled kept there is nothing to record either.
    work: Option<WorkUses<StableHash>>,
    /// The kernels queued and not compiled yet.
    queue: KernelQueue<VariantOf<T>>,
    /// Why each queued kernel of the latest batch that failed to compile
    /// failed, until its own launch reports it: the launch is where the
    /// failure has outputs to carry, and compiling the kernel again there
    /// would only fail again. The next batch drops what is left, so a kernel
    /// whose launch never came compiles again rather than keeping a stale
    /// error: what the launch is spared is one compile, not every later one.
    ///
    /// A kernel refused for spilling registers is kept here only where
    /// spills are refused to every launch: a race warmup refuses a loaded
    /// kernel.
    failed: HashMap<ArtifactId<VariantOf<T>>, LaunchError>,
    /// How many threads compile at once.
    parallelism: usize,
    /// Which launches an artifact whose compiler reported a register spill
    /// fails for rather than loads.
    spill_refusal: SpillRefusal,
    /// Tracks active kernel compilations across loaders sharing a target scope.
    compilations: Arc<CompilationTracker>,
    /// Caps total concurrent compiler invocations across all loaders in the process.
    limiter: Arc<CompilationLimiter>,
}

impl<T: CompilationTarget> KernelLoader<T> {
    /// A loader holding nothing yet, bound to the active environment exactly
    /// when `target` [persists](TargetInfo::persists) what it compiles.
    pub fn new(target: T) -> Self {
        let bound = target.info().persists;
        let loaded = CompilationCache::new(bound);
        let work = match bound {
            true => persistent_store(UsedContent::Kernels.namespace(BuildStamp::current()))
                .map(WorkUses::from_store),
            false => None,
        };
        let config = crate::config::CubeClRuntimeConfig::get();

        Self {
            target,
            loaded,
            work,
            queue: KernelQueue::new(),
            failed: HashMap::new(),
            parallelism: config.compilation.parallelism(),
            spill_refusal: SpillRefusal {
                everywhere: config.compilation.refuse_register_spills,
                in_races: config.compilation.refuse_register_spills_in_races,
            },
            compilations: CompilationTracker::global(),
            limiter: CompilationLimiter::global(),
        }
    }

    /// Snapshot of this loader's pending compilation backlog and concurrency configuration.
    ///
    /// # Guarantees
    ///
    /// - `queued_count` counts unique unloaded kernels currently waiting to compile.
    /// - `parallelism_count` is at least `1`.
    #[inline]
    pub fn queue_state(&self) -> LoaderQueueState {
        LoaderQueueState {
            queued_count: self.queue.len(),
            parallelism_count: self.parallelism,
        }
    }

    /// Returns the already-loaded kernel for `id` when nothing is queued, or `None` when the
    /// kernel must compile or queued kernels must compile first.
    ///
    /// # Guarantees
    ///
    /// Performs at most one cache lookup and never compiles or triggers driver module loads.
    #[inline]
    pub fn try_load_loaded(
        &mut self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<VariantOf<T>>,
    ) -> Option<Result<T::Loaded, LaunchError>> {
        self.queue
            .is_empty()
            .then(|| self.launch_loaded(kernel, id))
            .flatten()
    }

    /// The kernel loaded for `kernel`, under `id`, loading it first if it is
    /// not. A kernel is about to execute, so every queued kernel is compiled
    /// first — together with this one when it needs compiling.
    ///
    /// `id` is `kernel`'s, with what the launch adds to it: the launch already
    /// built the kernel's id, and building it again on every launch costs. A
    /// kernel already loaded, with nothing queued, costs one lookup and a
    /// clone of what was loaded, and a read of the launch's purpose when its
    /// compiler reported a spill; `id` is only cloned to compile. The first
    /// time the work's launch loads it, it is recorded as the work's.
    ///
    /// # Errors
    ///
    /// The validation, compilation or load of `kernel` that failed, now or
    /// when it was queued. The failure is reported once and not kept, so the
    /// next launch of the kernel tries again.
    ///
    /// [`CompilationError::RegisterSpill`] when `kernel`'s compiler reported
    /// one, for every launch where spills are refused everywhere, and else
    /// for a race's warmup where spills are refused in races: the kernel
    /// loads and is stored at once, so every other launch runs it without
    /// compiling.
    pub fn load(
        &mut self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<VariantOf<T>>,
        logger: &ServerLogger,
    ) -> Result<T::Loaded, LaunchError> {
        if let Some(loaded) = self.try_load_loaded(kernel, id) {
            return loaded;
        }
        self.load_missing(kernel, id, logger)
    }

    /// Compiles every queued kernel now, rather than inside the next
    /// [`load`](Self::load), so the launch that follows pays for its own
    /// kernel only. A queued kernel that fails reports it when it is launched.
    pub fn compile_queued(&mut self, logger: &ServerLogger) {
        self.compile_queue(None, logger);
    }

    /// Drops loaded kernels that were never launched by real work (for example, autotune
    /// candidates that did not win), releasing their driver pipelines while keeping every kernel
    /// launched by work resident in memory.
    pub fn evict_unrecorded(&mut self) {
        self.loaded.retain(|_, loaded| loaded.recorded);
    }

    /// Queues `kernel` under `variant`, to be compiled with the others when the
    /// next kernel is [loaded](Self::load) for a launch, and only then. One
    /// already loaded or queued is left alone; one that failed is tried again,
    /// its failure dropped.
    ///
    /// The queue does not compile on its own when it grows: one phase over
    /// everything queued lasts about as long as its slowest kernel, where
    /// two phases would each wait on theirs.
    pub fn enqueue(&mut self, kernel: Box<dyn CubeKernel>, variant: VariantOf<T>) {
        let id = ArtifactId {
            kernel: kernel.id(),
            variant,
        };
        self.enqueue_with_id(kernel, id);
    }

    /// Queues `kernel` under an already-built `id`, avoiding recomputing [`KernelMetadata::id`].
    ///
    /// # Assumptions
    ///
    /// `id.kernel` equals `kernel.id()`.
    pub fn enqueue_with_id(&mut self, kernel: Box<dyn CubeKernel>, id: ArtifactId<VariantOf<T>>) {
        let purpose = LaunchPurpose::running();
        // Before anything that leaves the kernel alone: a work's launch queued
        // in a compile-only pass is the work's, whoever queued it first.
        if purpose.is_works()
            && let Some(work) = self.work.as_mut()
        {
            work.record(&id.kernel.stable_hash());
        }
        if self.loaded.contains(&id) {
            return;
        }
        // Queued by a race first, a kernel the work queues too is the
        // work's: its failure is then the work's to hear.
        if self.queue.join(&id, purpose) {
            return;
        }
        self.failed.remove(&id);
        self.queue
            .push(id, kernel, KernelRegistration::register(), purpose);
    }
}

impl<T: CompilationTarget> KernelLoader<T> {
    /// Sets the compilation thread count, clamping `0` to `1`.
    #[cfg(all(test, multi_threading))]
    pub(crate) fn set_parallelism_count(&mut self, count: usize) {
        self.parallelism = count.max(1);
    }

    /// Replaces the compilation tracker and concurrency limiter with isolated test instances.
    #[cfg(all(test, multi_threading))]
    fn set_coordinators(
        &mut self,
        compilations: Arc<CompilationTracker>,
        limiter: Arc<CompilationLimiter>,
    ) {
        self.compilations = compilations;
        self.limiter = limiter;
    }

    /// The kernel loaded for `id`, if it is.
    #[cfg(test)]
    fn get(&mut self, id: &ArtifactId<VariantOf<T>>) -> Option<&T::Loaded> {
        self.loaded.get(id).map(|loaded| &loaded.kernel)
    }

    /// The kernel loaded for `id`, for the launch loading it on this thread,
    /// which is recorded when it is the work's first, or its refusal where it
    /// spills registers and the launch is a race warmup that refuses spills.
    fn launch_loaded(
        &mut self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<VariantOf<T>>,
    ) -> Option<Result<T::Loaded, LaunchError>> {
        let refusal = self.spill_refusal;
        let loaded = self.loaded.get_mut(id)?;
        // Only a kernel that spills reads the launch's purpose here, on
        // every launch of it: a race's warmup is refused it.
        if let Some(report) = loaded.spill
            && refusal.in_races
            && LaunchPurpose::running() == LaunchPurpose::RaceWarmup
        {
            StatisticsRecorder::current()
                .inspect(|recorder| recorder.count_later::<KernelOutcome>(KernelHandling::Refused));
            return Some(Err(spill_refused(kernel, report).into()));
        }
        // The per-launch fast path: once the work launched a kernel that
        // does not spill, a launch reads this flag and nothing else, neither
        // the launch's purpose nor the store. A race's launch leaves it unset, for the
        // work's first to record.
        if !loaded.recorded && LaunchPurpose::running().is_works() {
            loaded.recorded = true;
            if let Some(work) = self.work.as_mut() {
                work.record(&id.kernel.stable_hash());
            }
        }
        Some(Ok(loaded.kernel.clone()))
    }

    /// [`load`](Self::load) past its one lookup: the kernel is not loaded, or
    /// the queue has to compile first.
    #[cold]
    fn load_missing(
        &mut self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<VariantOf<T>>,
        logger: &ServerLogger,
    ) -> Result<T::Loaded, LaunchError> {
        loop {
            // A failure is reported as it stands only when nothing else is
            // queued: a batch drops it, and the kernel compiles in that batch.
            let reported = self.failed.contains_key(id) && self.queue.is_empty();
            let missing = !self.loaded.contains(id) && !reported;
            let asked = missing.then(|| Request {
                id: id.clone(),
                kernel,
                registration: None,
                purpose: LaunchPurpose::running(),
            });
            self.compile_queue(asked, logger);

            if let Some(err) = self.failed.remove(id) {
                // A launch of the work meeting a failure its batch kept lists
                // it, to the collector the launch counts to: the batch listed
                // it only when it compiled the kernel for the work, and only
                // to the collector that queued it.
                if LaunchPurpose::running() == LaunchPurpose::Work
                    && let Some(recorder) = StatisticsRecorder::current()
                {
                    recorder.fail_work(&id.kernel, &err);
                }
                return Err(err);
            }
            // An environment switch during the batch drops every kernel loaded
            // before it, this one too when it was: it loads again, from the
            // store of the environment switched to.
            if let Some(loaded) = self.launch_loaded(kernel, id) {
                return loaded;
            }
        }
    }

    /// Compiles the queue and `asked` together, keeping each kernel or why it
    /// failed.
    fn compile_queue(&mut self, asked: Option<Request<'_, VariantOf<T>>>, logger: &ServerLogger) {
        if self.queue.is_empty() && asked.is_none() {
            return;
        }
        let mut queue = self.queue.take();
        // A failure an earlier batch left unreported is dropped: its kernel
        // compiles again when it is launched or queued.
        self.failed.clear();
        // Asked for and queued, it takes the registration it was queued
        // with, and is the work's if either launch was; asked for alone, it
        // registers with the override open now.
        let asked = asked.map(|mut asked| {
            asked.registration = match queue.iter_mut().find(|queued| queued.id == asked.id) {
                Some(queued) => {
                    asked.purpose = asked.purpose.joined(queued.purpose);
                    queued.registration.take()
                }
                None => KernelRegistration::register(),
            };
            asked
        });
        let mut requests: Vec<Request<'_, VariantOf<T>>> = queue
            .iter_mut()
            .filter(|queued| asked.as_ref().is_none_or(|asked| queued.id != asked.id))
            .map(Queued::request)
            .collect();
        requests.extend(asked);
        for outcome in self.compile(requests, logger) {
            self.keep(outcome);
        }
    }

    /// Keeps a loaded kernel, or the reason it failed.
    fn keep(&mut self, outcome: JobOutcome<T>) {
        match outcome.result {
            Ok(kernel) => self.loaded.insert(
                outcome.id,
                LoadedKernel {
                    kernel,
                    recorded: false,
                    spill: outcome.spill,
                },
            ),
            Err(err) => {
                self.failed.insert(outcome.id, err);
            }
        }
    }

    /// Obtains each requested kernel's artifact from the store, an in-flight peer
    /// compilation, or the compiler, and loads it.
    ///
    /// The store and the loads are reached in order, on this thread; lowering
    /// and finalizing run on several threads at once when more than one
    /// kernel has that step to take, bounded globally by [`CompilationLimiter`].
    fn compile(
        &mut self,
        requests: Vec<Request<'_, VariantOf<T>>>,
        logger: &ServerLogger,
    ) -> Vec<JobOutcome<T>> {
        let batch = CompilationBatchRecording::new();
        let mut jobs: Vec<Job<'_, T>> = requests.into_iter().map(Job::new).collect();
        let jobs_len = jobs.len();
        let retired_before = self.compilations.retired_count();

        for job in jobs.iter_mut() {
            job.look_up(&mut self.target);
        }
        // Each kernel settles as the batch finishes with it, so a
        // collector's count moves while the batch runs: those the store held
        // now, those compiled as each thread finishes one.
        jobs.iter_mut().for_each(Job::settle);

        self.track_compilations(&mut jobs, retired_before);

        let compiling_count = missing_count(&jobs);
        let awaiting_peer_count = jobs.iter().filter(|job| job.is_awaiting_peer()).count();
        let threads = self.parallelism.min(compiling_count).max(1);
        log_compilation_batch(compiling_count, awaiting_peer_count, jobs_len, threads);

        self.compile_missing(&mut jobs, logger);

        // Load, store, and retire every local job before waiting on any peer compilation so every
        // active compilation claimed by this batch is published and retired before we block on
        // another loader.
        let (peers, local): (Vec<_>, Vec<_>) = jobs.into_iter().partition(Job::is_awaiting_peer);
        let refusal = self.spill_refusal;
        let limiter = &self.limiter;
        let parallelism = self.parallelism;
        let mut outcomes = Vec::with_capacity(jobs_len);
        for job in local {
            outcomes.push(job.load(&mut self.target, refusal, limiter, parallelism));
        }

        let mut threads = threads;
        outcomes.extend(self.resolve_peers(peers, logger, &mut threads));

        batch.close(BatchOutcome {
            kernels: jobs_len,
            threads,
            stored: outcomes.iter().any(|outcome| outcome.stored),
        });
        outcomes
    }

    /// Waits on peer compilations, compiles any abandoned jobs locally, and loads each peer job.
    ///
    /// # Assumptions
    ///
    /// Every job in `peers` is in `Step::AwaitingPeer`.
    fn resolve_peers(
        &mut self,
        mut peers: Vec<Job<'_, T>>,
        logger: &ServerLogger,
        threads: &mut usize,
    ) -> Vec<JobOutcome<T>> {
        for job in peers.iter_mut() {
            job.await_peer();
        }
        *threads = (*threads).max(self.compile_fallback(&mut peers, logger));
        let refusal = self.spill_refusal;
        let limiter = &self.limiter;
        let parallelism = self.parallelism;
        peers
            .into_iter()
            .map(|job| job.load(&mut self.target, refusal, limiter, parallelism))
            .collect()
    }

    /// Compiles peer jobs whose shared compilation was abandoned, returning the worker thread
    /// count used (or `0` when every peer job resolved without compiling).
    fn compile_fallback(&mut self, peers: &mut [Job<'_, T>], logger: &ServerLogger) -> usize {
        let fallback_count = missing_count(peers);
        if fallback_count == 0 {
            return 0;
        }
        self.compile_missing(peers, logger);
        self.parallelism.min(fallback_count).max(1)
    }

    /// Tracks missing jobs across peers sharing the same compilation scope, re-checking the store
    /// if a peer retired an entry while lookups ran.
    fn track_compilations(&mut self, jobs: &mut [Job<'_, T>], retired_before: u64) {
        let info = self.target.info();
        let Some(scope) = info.compilation_scope.map(String::from) else {
            return;
        };
        let persists = info.persists;
        let generation = persists.then(cubecl_environment::environment::generation);
        let built_by = BuildStamp::current();
        for job in missing_jobs(jobs) {
            job.track_compilation(&self.compilations, &scope, generation, built_by);
        }
        if !persists || self.compilations.retired_count() == retired_before {
            return;
        }
        for job in missing_jobs(jobs) {
            job.recheck_store(&mut self.target);
        }
    }

    /// Lowers, deduplicates by source, and finalizes every `Step::Missing` job in `jobs`,
    /// publishing each active compilation as soon as its artifact or error is ready.
    fn compile_missing(&mut self, jobs: &mut [Job<'_, T>], logger: &ServerLogger) {
        let info = self.target.info();
        let compiler = info.compiler;
        let reuses = info.persists;
        let limiter = &self.limiter;
        let parallelism = self.parallelism;
        let mut missing: Vec<&mut Job<'_, T>> = missing_jobs(jobs).collect();
        for_each_at_once(&mut missing, parallelism, limiter, |job| {
            job.lower(compiler, logger);
            // With no artifact to reuse it by, a kernel finalizes on the thread
            // that lowered it, without waiting for the rest of the batch to
            // lower: the batch lasts about as long as its slowest kernel, not
            // its slowest lowering plus its slowest finalizing.
            if job.is_lowered() && !(reuses && job.has_source()) {
                job.finalize(compiler);
            }
            job.publish_compilation();
            job.settle();
        });

        let mut finalizing = HashSet::new();
        for job in jobs.iter_mut() {
            job.reuse(&mut self.target, &mut finalizing);
            job.publish_compilation();
        }

        let leading: Vec<(usize, String)> = jobs
            .iter()
            .enumerate()
            .filter_map(|(index, job)| match &job.step {
                Step::Lowered {
                    source: Some(source),
                    ..
                } => Some((index, source.clone())),
                _ => None,
            })
            .collect();
        let compiler = self.target.info().compiler;
        // Those the store took by their source settle now; those waiting on
        // another kernel of the batch with the same source settle once it is
        // done, as they are loaded.
        jobs.iter_mut().for_each(Job::settle);
        let mut lowered: Vec<&mut Job<'_, T>> =
            jobs.iter_mut().filter(|job| job.is_lowered()).collect();
        for_each_at_once(&mut lowered, parallelism, limiter, |job| {
            job.finalize(compiler);
            job.publish_compilation();
            job.settle();
        });

        // A kernel waiting on a source that failed to finalize fails the same
        // way, rather than finalizing it again, one after another, on this
        // thread.
        let failed: HashMap<String, LaunchError> = leading
            .into_iter()
            .filter_map(|(index, source)| match &jobs[index].step {
                Step::Failed(err) => Some((source, err.clone())),
                _ => None,
            })
            .collect();
        for job in jobs.iter_mut() {
            job.fail_waiting(&failed);
        }
    }
}

impl<T: CompilationTarget + core::fmt::Debug> core::fmt::Debug for KernelLoader<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        // The loaded kernels are driver handles, which say nothing in a log.
        f.debug_struct("KernelLoader")
            .field("target", &self.target)
            .field("queued", &self.queue.len())
            .field("failed", &self.failed.len())
            .field("parallelism", &self.parallelism)
            .finish_non_exhaustive()
    }
}

/// Which launches a kernel that spills registers is refused to.
#[derive(Clone, Copy, Debug)]
struct SpillRefusal {
    /// Every launch: the kernel never loads.
    pub everywhere: bool,
    /// A race's warmups of a loaded kernel.
    pub in_races: bool,
}

impl SpillRefusal {
    /// Whether some launch may refuse a kernel that spills, so its spills are
    /// worth reading.
    fn refuses_any(self) -> bool {
        self.everywhere || self.in_races
    }
}

/// The refusal of `kernel`, whose compiler reported `report`.
fn spill_refused(kernel: &dyn CubeKernel, report: SpillReport) -> CompilationError {
    CompilationError::RegisterSpill {
        kernel: kernel.name().into(),
        report,
    }
}

/// How a [`Job`] ended: its kernel loaded, or why it was not.
struct JobOutcome<T: CompilationTarget> {
    id: ArtifactId<VariantOf<T>>,
    result: Result<T::Loaded, LaunchError>,
    /// Whether the compilation store took its artifact.
    stored: bool,
    /// What its compiler reported of its spills, where it spills and some
    /// launch may refuse it.
    spill: Option<SpillReport>,
}

/// A kernel a [`KernelLoader`] holds loaded, whether the work launched it
/// since — until it has, each launch of it reads the launch's purpose, and
/// after, only a launch of a kernel with a spill report does — and what its
/// compiler reported of its spills, where it spills and some launch may
/// refuse it.
#[derive(Debug)]
struct LoadedKernel<L> {
    kernel: L,
    recorded: bool,
    spill: Option<SpillReport>,
}

/// The kernels a [`KernelLoader`] holds loaded — pipelines, modules — in front
/// of the compilation store its target persists to.
///
/// Entries are dropped when the environment switches, because the map is bound
/// to an environment exactly as the store it mirrors is. One served after a
/// switch would describe the environment that is gone, and, worse, would never
/// be written to the new environment's store, so a bundle exported from that
/// environment would silently be missing that kernel. This is the same contract
/// a [`Store`](cubecl_environment::persistence::Store) applies to itself, for
/// the state a store cannot see — see
/// [`cubecl_environment::environment::generation`].
///
/// Every accessor resets before it answers, so the loader has nothing to
/// remember beyond using this in place of a plain map.
#[derive(Debug)]
struct CompilationCache<K, V> {
    entries: HashMap<K, V>,
    /// The generation the entries were built under, or `None` when the cache
    /// mirrors no store and so is unbound.
    generation: Option<u32>,
}

impl<K: Eq + core::hash::Hash, V> CompilationCache<K, V> {
    /// An empty cache, bound to the active environment when `bound`: when
    /// its artifacts persist in a store that a switch replaces. One with no
    /// persistent store to mirror is never reset — with nothing persisted, a
    /// switch changes nothing about what it holds, so resetting it would only
    /// buy a redundant compilation, the same reason the autotune cache
    /// survives a switch when its persistent cache is off.
    fn new(bound: bool) -> Self {
        Self {
            entries: HashMap::new(),
            generation: bound.then(cubecl_environment::environment::generation),
        }
    }

    /// The kernel loaded for `key`, if it is still valid.
    #[cfg(test)]
    fn get(&mut self, key: &K) -> Option<&V> {
        self.reset_if_switched();
        self.entries.get(key)
    }

    /// The kernel loaded for `key`, to update, if it is still valid.
    fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        self.reset_if_switched();
        self.entries.get_mut(key)
    }

    /// Whether a kernel is loaded for `key` and still valid.
    fn contains(&mut self, key: &K) -> bool {
        self.reset_if_switched();
        self.entries.contains_key(key)
    }

    /// Keeps a freshly loaded kernel.
    fn insert(&mut self, key: K, value: V) {
        self.reset_if_switched();
        self.entries.insert(key, value);
    }

    /// Retains only entries matching `keep`, resetting first if the environment switched.
    fn retain(&mut self, mut keep: impl FnMut(&K, &mut V) -> bool) {
        self.reset_if_switched();
        self.entries.retain(|k, v| keep(k, v));
    }

    /// Drops every entry when the environment switched since the last access,
    /// adopting the new generation so one switch costs one reset.
    fn reset_if_switched(&mut self) {
        let Some(generation) = self.generation else {
            return;
        };

        let current = cubecl_environment::environment::generation();
        if current == generation {
            return;
        }

        log::debug!("Environment switched, dropping the in-memory compilation cache");
        self.generation = Some(current);
        self.entries.clear();
    }
}

/// The kernels queued for compilation and not compiled yet, each once.
struct KernelQueue<V> {
    kernels: Vec<Queued<V>>,
    /// Their ids, so queuing one more costs a lookup rather than a scan.
    ids: HashSet<ArtifactId<V>>,
}

impl<V: Clone + Eq + core::hash::Hash> KernelQueue<V> {
    fn new() -> Self {
        Self {
            kernels: Vec::new(),
            ids: HashSet::new(),
        }
    }

    fn is_empty(&self) -> bool {
        self.kernels.is_empty()
    }

    fn len(&self) -> usize {
        self.kernels.len()
    }

    /// Queues `kernel` under `id`, which is not queued yet.
    fn push(
        &mut self,
        id: ArtifactId<V>,
        kernel: Box<dyn CubeKernel>,
        registration: Option<KernelRegistration>,
        purpose: LaunchPurpose,
    ) {
        self.ids.insert(id.clone());
        self.kernels.push(Queued {
            id,
            kernel,
            registration,
            purpose,
        });
    }

    /// Whether `id` is queued already, its purpose joined with `purpose`
    /// when it is.
    fn join(&mut self, id: &ArtifactId<V>, purpose: LaunchPurpose) -> bool {
        if !self.ids.contains(id) {
            return false;
        }
        if let Some(queued) = self.kernels.iter_mut().find(|queued| &queued.id == id) {
            queued.purpose = queued.purpose.joined(purpose);
        }
        true
    }

    /// Every queued kernel, leaving the queue empty.
    fn take(&mut self) -> Vec<Queued<V>> {
        self.ids.clear();
        core::mem::take(&mut self.kernels)
    }
}

/// A kernel queued for compilation.
struct Queued<V> {
    id: ArtifactId<V>,
    kernel: Box<dyn CubeKernel>,
    /// The registration it was queued with, handed to the batch that
    /// compiles it.
    registration: Option<KernelRegistration>,
    /// What the launches that queued it were issued for.
    purpose: LaunchPurpose,
}

impl<V: Clone> Queued<V> {
    fn request(&mut self) -> Request<'_, V> {
        Request {
            id: self.id.clone(),
            kernel: &*self.kernel,
            registration: self.registration.take(),
            purpose: self.purpose,
        }
    }
}

/// A kernel to compile, queued or asked for.
struct Request<'k, V> {
    id: ArtifactId<V>,
    kernel: &'k dyn CubeKernel,
    /// Its registration, if an override was open to register it.
    registration: Option<KernelRegistration>,
    /// What the launches asking for it were issued for.
    purpose: LaunchPurpose,
}

/// Pending peer compilation handle and active environment generation captured when a job started
/// waiting on a peer.
struct PeerCompilation {
    pub pending: PendingCompilation,
    pub generation: Option<u32>,
}

/// One kernel on its way through [`KernelLoader::compile`].
struct Job<'k, T: CompilationTarget> {
    id: ArtifactId<VariantOf<T>>,
    kernel: &'k dyn CubeKernel,
    recording: CompilationRecording,
    step: Step<T>,
    /// Active compilation handle kept until this job's artifact is stored so late peers reuse it.
    active: Option<ActiveCompilation>,
    /// Peer compilation handle retained after `await_peer` succeeds so `load` can persist the
    /// artifact if the environment switched or this loader wins the store claim.
    peer: Option<PeerCompilation>,
    /// Where it stands in its collector's count.
    count: JobCount,
    /// What the launches asking for it were issued for: a failure is the
    /// work's to hear only when one of them was the work's.
    purpose: LaunchPurpose,
}

/// Where a [`Job`] stands in the count of the collector it was registered
/// with.
enum JobCount {
    /// No override was open to register it.
    Uncounted,
    /// Registered, its outcome not known yet.
    Registered(KernelRegistration),
    /// Its outcome counted; what its load does is counted next.
    Settled(SettledKernel),
}

impl JobCount {
    /// Count what the job's load did, once it settled.
    fn record(&mut self, load: KernelHandling) {
        if let Self::Settled(settled) = self {
            settled.record(load);
        }
    }

    /// List the job's kernel as one the work could not obtain, once it
    /// settled.
    fn fail_work(&self, kernel: &KernelId, error: &LaunchError) {
        if let Self::Settled(settled) = self {
            settled.fail_work(kernel, error);
        }
    }
}

/// How far a [`Job`] got.
enum Step<T: CompilationTarget> {
    /// The store holds nothing for it: it has to be compiled.
    Missing,
    /// Another loader with the same target scope is already compiling it.
    AwaitingPeer(PeerCompilation),
    /// Lowered, with the text its artifact can be reused by.
    Lowered {
        lowered: <T::Compiler as ArtifactCompiler>::Lowered,
        source: Option<String>,
    },
    /// Lowered to the same source as an earlier kernel of the batch, whose
    /// artifact it reuses once that one is stored rather than finalizing the
    /// same text twice.
    Waiting {
        lowered: <T::Compiler as ArtifactCompiler>::Lowered,
        source: String,
    },
    /// An artifact to load, and how it was obtained.
    Ready {
        artifact: <T::Compiler as ArtifactCompiler>::Artifact,
        source: Option<String>,
        outcome: CompilationOutcome,
    },
    Failed(LaunchError),
}

impl<T: CompilationTarget> Step<T> {
    /// How the kernel ended, once it has: an artifact to load, compiled or
    /// taken from the store, or a failure.
    fn outcome(&self) -> Option<KernelOutcome> {
        match self {
            Self::Ready {
                outcome: CompilationOutcome::Compiled,
                ..
            } => Some(KernelOutcome::Compiled),
            Self::Ready {
                outcome: CompilationOutcome::Loaded | CompilationOutcome::Rekeyed,
                ..
            } => Some(KernelOutcome::Loaded),
            Self::Failed(_) => Some(KernelOutcome::Failed),
            Self::Missing | Self::AwaitingPeer(_) | Self::Lowered { .. } | Self::Waiting { .. } => {
                None
            }
        }
    }
}

impl<'k, T: CompilationTarget> Job<'k, T> {
    fn new(request: Request<'k, VariantOf<T>>) -> Self {
        Self {
            recording: CompilationRecording::new(&request.id.kernel),
            id: request.id,
            kernel: request.kernel,
            step: Step::Missing,
            active: None,
            peer: None,
            count: match request.registration {
                Some(registration) => JobCount::Registered(registration),
                None => JobCount::Uncounted,
            },
            purpose: request.purpose,
        }
    }

    /// Settle it where it was registered, once the batch has it — compiled,
    /// read from the store, or failed. It settles once, and a job still on
    /// its way settles nothing yet.
    fn settle(&mut self) {
        let Some(outcome) = self.step.outcome() else {
            return;
        };
        self.count = match core::mem::replace(&mut self.count, JobCount::Uncounted) {
            JobCount::Registered(registration) => JobCount::Settled(registration.settle(outcome)),
            count => count,
        };
    }

    fn is_missing(&self) -> bool {
        matches!(self.step, Step::Missing)
    }

    fn is_awaiting_peer(&self) -> bool {
        matches!(self.step, Step::AwaitingPeer(_))
    }

    fn is_lowered(&self) -> bool {
        matches!(self.step, Step::Lowered { .. })
    }

    /// Claims compilation of this kernel or attaches to an active peer compilation.
    fn track_compilation(
        &mut self,
        compilations: &Arc<CompilationTracker>,
        scope: &str,
        environment_generation: Option<u32>,
        built_by: BuildStamp,
    ) {
        let key = CompilationKey {
            scope: String::from(scope),
            environment_generation,
            artifact_type: TypeId::of::<ArtifactOf<T>>(),
            cache_key: KernelCacheKey::from_artifact_id(&self.id, built_by),
        };
        match compilations.track(key) {
            CompilationClaim::Compile(active) => self.active = Some(active),
            CompilationClaim::Wait(pending) => {
                self.step = Step::AwaitingPeer(PeerCompilation {
                    pending,
                    generation: environment_generation,
                });
            }
        }
    }

    /// Re-checks the store after claiming compilation when a peer retired during initial lookups,
    /// publishing and retiring the newly claimed slot on a store hit.
    fn recheck_store(&mut self, target: &mut T) {
        self.look_up(target);
        if self.is_missing() {
            return;
        }
        self.mark_compilation_stored();
        self.publish_compilation();
        self.active = None;
        self.settle();
    }

    /// Publishes this job's compiled artifact or error to any waiting peers once it owns an active
    /// compilation and reaches a terminal compilation state.
    fn publish_compilation(&mut self) {
        let Some(active) = self.active.as_mut() else {
            return;
        };
        if active.is_published() {
            return;
        }
        match &self.step {
            Step::Ready { artifact, .. } => match T::Compiler::share_artifact(artifact) {
                Some(shared) => active.publish_artifact(shared),
                None => active.abandon(),
            },
            Step::Failed(err) => publish_compilation_failure(active, err),
            Step::Missing | Step::AwaitingPeer(_) | Step::Lowered { .. } | Step::Waiting { .. } => {
            }
        }
    }

    /// Marks the active compilation as persisted in the compilation store.
    fn mark_compilation_stored(&self) {
        if let Some(active) = self.active.as_ref() {
            active.mark_stored();
        }
    }

    /// Records the peer compilation that produced `artifact` and returns the corresponding `Ready`
    /// step.
    fn accept_peer(&mut self, peer: PeerCompilation, artifact: ArtifactOf<T>) -> Step<T> {
        self.peer = Some(peer);
        Step::Ready {
            artifact,
            source: None,
            outcome: CompilationOutcome::Loaded,
        }
    }

    /// Waits for the peer compilation this job depends on, turning it into `Ready`, `Failed`, or
    /// `Missing` (for local fallback compilation) when the peer abandoned sharing.
    fn await_peer(&mut self) {
        let Step::AwaitingPeer(peer) = core::mem::replace(&mut self.step, Step::Missing) else {
            unreachable!("await_peer is called only on jobs awaiting a peer");
        };
        self.step = match peer.pending.wait(T::Compiler::share_artifact) {
            WaitOutcome::Ready(artifact) => self.accept_peer(peer, artifact),
            WaitOutcome::Failed(err) => Step::Failed(err),
            WaitOutcome::Abandoned => Step::Missing,
        };
        self.settle();
    }

    /// Propagates a shared-source finalization failure to a job waiting on that source.
    fn fail_waiting(&mut self, failed: &HashMap<String, LaunchError>) {
        let Step::Waiting { source, .. } = &self.step else {
            return;
        };
        let Some(err) = failed.get(source) else {
            return;
        };
        self.step = Step::Failed(err.clone());
        self.publish_compilation();
    }

    /// Whether it lowered to text an artifact can be reused by.
    fn has_source(&self) -> bool {
        matches!(
            self.step,
            Step::Lowered {
                source: Some(_),
                ..
            }
        )
    }

    /// Takes what the store holds for the kernel, if it holds anything.
    fn look_up(&mut self, target: &mut T) {
        if let Some(artifact) = target.stored(&self.id) {
            self.step = Step::Ready {
                artifact,
                source: None,
                outcome: CompilationOutcome::Loaded,
            };
        }
    }

    /// Lowers a kernel the store did not hold.
    fn lower(&mut self, compiler: &T::Compiler, logger: &ServerLogger) {
        let started = Instant::now();
        let (kernel, id, recording) = (self.kernel, &self.id, &mut self.recording);
        self.step = match contained(|| compiler.lower(kernel, id, recording, logger)) {
            Ok(lowered) => Step::Lowered {
                source: T::Compiler::source(&lowered).map(String::from),
                lowered,
            },
            Err(err) => Step::Failed(err),
        };
        self.recording.worked(started.elapsed());
    }

    /// Takes an artifact another kernel finalized from the same source, if
    /// the store holds one; or, when an earlier kernel of this batch already
    /// took that source or is about to finalize it, waits to take it from the
    /// store once that kernel is stored. `finalizing` is the sources the batch
    /// takes or finalizes so far. Without a store there is nothing to take or
    /// wait for, and every kernel finalizes its own.
    fn reuse(&mut self, target: &mut T, finalizing: &mut HashSet<String>) {
        let Step::Lowered {
            source: Some(source),
            ..
        } = &self.step
        else {
            return;
        };
        if !target.info().persists {
            return;
        }

        if finalizing.contains(source) {
            let Step::Lowered {
                lowered,
                source: Some(source),
            } = core::mem::replace(&mut self.step, Step::Missing)
            else {
                unreachable!("matched right above");
            };
            self.step = Step::Waiting { lowered, source };
            return;
        }

        finalizing.insert(source.clone());
        if let Some(artifact) = target.stored_for_source(source) {
            self.step = Step::Ready {
                artifact,
                source: Some(source.clone()),
                outcome: CompilationOutcome::Rekeyed,
            };
        }
    }

    /// Finalizes a lowered kernel nothing could be reused for.
    fn finalize(&mut self, compiler: &T::Compiler) {
        let Step::Lowered { lowered, source } = core::mem::replace(&mut self.step, Step::Missing)
        else {
            unreachable!("only lowered jobs are finalized");
        };

        let started = Instant::now();
        let id = &self.id;
        self.step = match contained(|| compiler.finalize(id, lowered)) {
            Ok(artifact) => Step::Ready {
                artifact,
                source,
                outcome: CompilationOutcome::Compiled,
            },
            Err(err) => Step::Failed(err),
        };
        self.recording.worked(started.elapsed());
    }

    /// Resolves a `Step::Waiting` job by taking the artifact its shared-source leader stored, or
    /// finalizing locally under `limiter` if no stored artifact is available.
    fn resolve_waiting(
        &mut self,
        target: &mut T,
        limiter: &CompilationLimiter,
        parallelism: usize,
    ) {
        if !matches!(self.step, Step::Waiting { .. }) {
            return;
        }
        let Step::Waiting { lowered, source } = core::mem::replace(&mut self.step, Step::Missing)
        else {
            unreachable!("checked above");
        };
        self.step = match target.stored_for_source(&source) {
            Some(artifact) => Step::Ready {
                artifact,
                source: Some(source),
                outcome: CompilationOutcome::Rekeyed,
            },
            None => Step::Lowered {
                lowered,
                source: Some(source),
            },
        };
        if self.is_lowered() {
            limiter.limit(parallelism, || self.finalize(target.info().compiler));
        }
        self.publish_compilation();
    }

    /// Persists a loaded artifact when needed and coordinates single-writer storage across
    /// concurrent peer compilations.
    fn store_loaded(
        &mut self,
        target: &mut T,
        artifact: ArtifactOf<T>,
        source: Option<&str>,
        outcome: CompilationOutcome,
    ) -> bool {
        match outcome {
            CompilationOutcome::Loaded => self.store_peer(target, artifact, source),
            CompilationOutcome::Compiled | CompilationOutcome::Rekeyed => {
                self.store_compiled(target, artifact, source)
            }
        }
    }

    /// Persists an artifact received from a peer compilation, either into a newly switched
    /// environment or as the winning store claimer for the compilation's generation.
    fn store_peer(
        &mut self,
        target: &mut T,
        artifact: ArtifactOf<T>,
        source: Option<&str>,
    ) -> bool {
        let Some(peer) = self.peer.as_ref() else {
            return false;
        };
        if !target.info().persists {
            return false;
        }
        let generation_switched = peer
            .generation
            .is_some_and(|claimed| claimed != cubecl_environment::environment::generation());
        if generation_switched {
            return persist_store(target, &self.id, &mut self.count, artifact, source);
        }
        if !peer.pending.try_claim_store() {
            return false;
        }
        if !persist_store(target, &self.id, &mut self.count, artifact, source) {
            peer.pending.release_store_claim();
            return false;
        }
        peer.pending.mark_stored();
        true
    }

    /// Persists a locally compiled or rekeyed artifact, coordinating with waiting peers when an
    /// active compilation exists without shared-source indexing.
    fn store_compiled(
        &mut self,
        target: &mut T,
        artifact: ArtifactOf<T>,
        source: Option<&str>,
    ) -> bool {
        let can_coordinate = source.is_none() && target.info().persists;
        if !can_coordinate {
            return self.persist_and_mark_compilation(target, artifact, source);
        }
        let Some(active) = self.active.as_ref() else {
            return self.persist_and_mark_compilation(target, artifact, source);
        };
        if !active.try_claim_store() {
            return false;
        }
        if !persist_store(target, &self.id, &mut self.count, artifact, source) {
            active.release_store_claim();
            return false;
        }
        active.mark_stored();
        true
    }

    /// Persists `artifact` directly and marks any active compilation as stored.
    fn persist_and_mark_compilation(
        &mut self,
        target: &mut T,
        artifact: ArtifactOf<T>,
        source: Option<&str>,
    ) -> bool {
        if !persist_store(target, &self.id, &mut self.count, artifact, source) {
            return false;
        }
        self.mark_compilation_stored();
        true
    }

    /// Evaluates register-spill refusal, loads `artifact` onto `target`, and persists it on
    /// success.
    fn load_ready(
        self,
        target: &mut T,
        refusal: SpillRefusal,
        artifact: ArtifactOf<T>,
        source: Option<String>,
        outcome: CompilationOutcome,
    ) -> JobOutcome<T> {
        let started = Instant::now();
        let spill = refusal
            .refuses_any()
            .then(|| T::Compiler::spill_report(&artifact))
            .flatten()
            .filter(SpillReport::spills);
        let refused = spill.filter(|_| refusal.everywhere);
        let loaded = match refused {
            Some(report) => Err(spill_refused(self.kernel, report)),
            None => target.load(&self.id, &artifact),
        };
        let mut job_outcome = match loaded {
            Ok(loaded) => self.finish_loaded(
                target,
                loaded,
                artifact,
                source.as_deref(),
                outcome,
                started,
            ),
            Err(err) => self.record_refusal(err),
        };
        job_outcome.spill = spill;
        job_outcome
    }

    /// Records load duration, persists the artifact if needed, and closes the compilation record.
    fn finish_loaded(
        mut self,
        target: &mut T,
        loaded: T::Loaded,
        artifact: ArtifactOf<T>,
        source: Option<&str>,
        outcome: CompilationOutcome,
        started: Instant,
    ) -> JobOutcome<T> {
        self.recording.worked(started.elapsed());
        let stored = self.store_loaded(target, artifact, source, outcome);
        self.recording.close(outcome, stored);
        JobOutcome {
            id: self.id,
            result: Ok(loaded),
            stored,
            spill: None,
        }
    }

    /// Records a device or spill refusal on the statistics collector and returns its failed
    /// outcome.
    fn record_refusal(mut self, err: CompilationError) -> JobOutcome<T> {
        // Settled as obtained before the device saw it: the refusal is counted on its own.
        self.count.record(KernelHandling::Refused);
        self.fail_outcome(err.into())
    }

    /// Returns a failed outcome, reporting the failure to the collector when issued for work.
    fn fail_outcome(self, err: LaunchError) -> JobOutcome<T> {
        // A race's candidate that fails is dropped from its race, silently;
        // the work's kernel that fails is one its launches can never run,
        // which a pass discarding them hears only here.
        if self.purpose == LaunchPurpose::Work {
            self.count.fail_work(&self.id.kernel, &err);
        }
        JobOutcome {
            id: self.id,
            result: Err(err),
            stored: false,
            spill: None,
        }
    }

    /// Loads the artifact on the device, keeps it in the store when it was
    /// not read from there, and closes the record.
    ///
    /// A waiting job takes what the kernel it waited for stored, now that the
    /// batch has stored it, and finalizes its own under `limiter` only when
    /// there is no store to take it from.
    ///
    /// An artifact whose compiler reported a spill, where `refusal` refuses
    /// spills everywhere, fails as one the device refused, before the device
    /// sees it, and is never stored. Elsewhere it loads, and a race's warmup
    /// is refused it once it is loaded.
    fn load(
        mut self,
        target: &mut T,
        refusal: SpillRefusal,
        limiter: &CompilationLimiter,
        parallelism: usize,
    ) -> JobOutcome<T> {
        self.resolve_waiting(target, limiter, parallelism);
        // Every job ends here, so none is left unsettled whatever step a
        // batch grows: a waiting one settles now, its source done.
        self.settle();

        let step = core::mem::replace(&mut self.step, Step::Missing);
        match step {
            Step::Ready {
                artifact,
                source,
                outcome,
            } => self.load_ready(target, refusal, artifact, source, outcome),
            Step::Failed(err) => self.fail_outcome(err),
            Step::Missing | Step::AwaitingPeer(_) | Step::Lowered { .. } | Step::Waiting { .. } => {
                unreachable!("every job is lowered, then finalized or reused, or failed")
            }
        }
    }
}

/// Counts jobs still awaiting compilation.
fn missing_count<T: CompilationTarget>(jobs: &[Job<'_, T>]) -> usize {
    jobs.iter().filter(|job| job.is_missing()).count()
}

/// Iterates mutably over jobs still awaiting compilation.
fn missing_jobs<'a, 'k, T: CompilationTarget>(
    jobs: &'a mut [Job<'k, T>],
) -> impl Iterator<Item = &'a mut Job<'k, T>> {
    jobs.iter_mut().filter(|job| job.is_missing())
}

/// Whether `error` reflects a failure local to the compiling device rather than a deterministic
/// compilation failure shared across compatible devices.
fn is_device_local_failure(error: &LaunchError) -> bool {
    error.is_device_poisoned() || matches!(error, LaunchError::OutOfMemory { .. })
}

/// Abandons `active` on device-local failures so healthy peers compile locally, and propagates
/// deterministic compilation errors otherwise.
fn publish_compilation_failure(active: &mut ActiveCompilation, error: &LaunchError) {
    match is_device_local_failure(error) {
        true => active.abandon(),
        false => active.publish_failure(error.clone()),
    }
}

/// Writes `artifact` to `target`'s store and records `KernelHandling::Stored` on success.
fn persist_store<T: CompilationTarget>(
    target: &mut T,
    id: &ArtifactId<VariantOf<T>>,
    count: &mut JobCount,
    artifact: ArtifactOf<T>,
    source: Option<&str>,
) -> bool {
    if !target.store(id, artifact, source) {
        return false;
    }
    count.record(KernelHandling::Stored);
    true
}

/// Runs one kernel's compiler step, a panic inside it becoming that kernel's
/// failure with the panic's message.
///
/// A batch compiles many kernels at once, and every launch of the batch
/// waits on it: left to unwind, one kernel the compiler cannot handle would
/// fail the load of every other kernel compiled beside it, and an autotune
/// round would blame each of its candidates for the one that broke.
fn contained<R>(step: impl FnOnce() -> Result<R, LaunchError>) -> Result<R, LaunchError> {
    #[cfg(feature = "std")]
    {
        std::panic::catch_unwind(core::panic::AssertUnwindSafe(step)).unwrap_or_else(|payload| {
            let message = payload
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| payload.downcast_ref::<&str>().copied())
                .unwrap_or("no message");
            Err(LaunchError::CompilationError(
                crate::compiler::CompilationError::Generic {
                    reason: alloc::format!("the compiler panicked: {message}"),
                    backtrace: cubecl_environment::backtrace::BackTrace::capture(),
                },
            ))
        })
    }
    #[cfg(not(feature = "std"))]
    step()
}

/// Logs batch compilation activity without emitting misleading info lines when every missing
/// kernel is already being compiled by another device.
fn log_compilation_batch(
    compiling_count: usize,
    awaiting_peer_count: usize,
    asked_count: usize,
    threads: usize,
) {
    match (compiling_count, awaiting_peer_count) {
        (2.., 1..) => log::info!(
            target: "cubecl::compilation",
            "Compiling {compiling_count} kernels together ({asked_count} asked, \
             {awaiting_peer_count} compiling on another device, the rest read from the store) on \
             {threads} threads",
        ),
        (2.., 0) => log::info!(
            target: "cubecl::compilation",
            "Compiling {compiling_count} kernels together ({asked_count} asked, the rest read \
             from the store) on {threads} threads",
        ),
        (0, 2..) => log::debug!(
            target: "cubecl::compilation",
            "Waiting on {awaiting_peer_count} kernels already compiling on another device \
             ({asked_count} asked)",
        ),
        _ => {}
    }
}

/// Claims and processes the next available job slot under `limiter`, returning `false` once no
/// slots remain.
#[cfg(multi_threading)]
fn run_next_slot<J>(
    slots: &[std::sync::Mutex<&mut J>],
    next: &core::sync::atomic::AtomicUsize,
    parallelism: usize,
    limiter: &CompilationLimiter,
    work: &(impl Fn(&mut J) + Sync),
) -> bool {
    use core::sync::atomic::Ordering;

    if next.load(Ordering::Relaxed) >= slots.len() {
        return false;
    }
    limiter.limit(parallelism, || {
        let Some(slot) = slots.get(next.fetch_add(1, Ordering::Relaxed)) else {
            return false;
        };
        // Each slot is taken by exactly one thread, so the lock never waits; it only proves that
        // to the compiler.
        work(
            &mut slot
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        true
    })
}

/// Runs `work` across `jobs` in parallel on scoped worker threads, bounded globally by `limiter`.
#[cfg(multi_threading)]
fn run_parallel<J: Send>(
    jobs: &mut [J],
    parallelism: usize,
    limiter: &CompilationLimiter,
    work: impl Fn(&mut J) + Sync,
) {
    use core::sync::atomic::AtomicUsize;

    let slots: Vec<std::sync::Mutex<&mut J>> = jobs.iter_mut().map(std::sync::Mutex::new).collect();
    let next = AtomicUsize::new(0);
    let panic = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..parallelism.min(slots.len()))
            .map(|_| {
                scope.spawn(|| {
                    cubecl_common::device_handle::ProcessCpus::get().spread_current_thread();
                    while run_next_slot(&slots, &next, parallelism, limiter, &work) {}
                })
            })
            .collect();
        // Every worker is joined, so the scope itself never panics: left
        // to it, a worker's panic comes out as "a scoped thread panicked",
        // its message gone.
        workers
            .into_iter()
            .fold(None, |first, worker| first.or(worker.join().err()))
    });
    // The first panic goes on with its own payload, as it would have
    // on one thread.
    if let Some(payload) = panic {
        std::panic::resume_unwind(payload);
    }
}

/// Runs `work` on every job, on up to `parallelism` threads at once, bounded across all loaders
/// by `limiter`, each taking the next job as it finishes one: kernels differ by orders of
/// magnitude in how long they take to compile, so a fixed split would leave threads idle behind
/// the slowest share.
fn for_each_at_once<J: Send>(
    jobs: &mut [J],
    parallelism: usize,
    limiter: &CompilationLimiter,
    work: impl Fn(&mut J) + Sync,
) {
    #[cfg(multi_threading)]
    if jobs.len() > 1 && parallelism > 1 {
        return run_parallel(jobs, parallelism, limiter, work);
    }

    for job in jobs.iter_mut() {
        limiter.limit(parallelism, || work(job));
    }
}

/// Every test is serial: one that records reads the session every other one
/// would write its compilations to.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::{CompilationError, TargetInfo};
    use crate::id::KernelId;
    use crate::kernel::{KernelDefinition, KernelMetadata};
    use alloc::collections::BTreeSet;
    use cubecl_runtime::execution::IssuedLaunch;
    // `serial_test`'s macro expands to `vec!`, which a `no_std` crate has to
    // bring in itself.
    use alloc::vec;
    use core::sync::atomic::{AtomicUsize, Ordering};
    use cubecl_environment::backtrace::BackTrace;
    use cubecl_environment::persistence::{CacheOption, Namespace, Store, StoreOptions};
    use std::sync::Mutex;

    /// Nothing compiles before something asks: queuing is free, and a load
    /// compiles the queue with the kernel it asked for.
    #[test]
    #[serial_test::serial(records)]
    fn a_load_compiles_the_queue() {
        let mut loader = loader(8);
        let logger = ServerLogger::default();
        for number in 0..3 {
            loader.enqueue(Box::new(Numbered(number)), ());
        }
        assert_eq!(
            loader.target.compiler.lowered(),
            0,
            "queuing compiles nothing"
        );

        assert_eq!(loader.load(&Numbered(3), &id(3), &logger).unwrap(), 3);
        assert_eq!(
            loader.target.compiler.lowered(),
            4,
            "the queue compiled with it"
        );
        for number in 0..3 {
            assert_eq!(loader.get(&id(number)), Some(&number));
        }
    }

    #[test]
    fn try_load_loaded_returns_none_when_missing() {
        let mut loader = loader(2);
        assert!(loader.try_load_loaded(&Numbered(1), &id(1)).is_none());
    }

    #[test]
    fn try_load_loaded_returns_loaded_kernel_when_queue_empty() {
        let mut loader = loader(2);
        let logger = ServerLogger::default();
        IssuedLaunch::unrecorded(LaunchPurpose::Work).run(|| {
            assert_eq!(loader.load(&Numbered(1), &id(1), &logger).unwrap(), 1);
            assert_eq!(
                loader
                    .try_load_loaded(&Numbered(1), &id(1))
                    .expect("loaded kernel should hit cache")
                    .expect("loaded kernel should succeed"),
                1
            );
        });
    }

    #[test]
    fn try_load_loaded_returns_none_when_queue_non_empty() {
        let mut loader = loader(2);
        let logger = ServerLogger::default();
        IssuedLaunch::unrecorded(LaunchPurpose::Work).run(|| {
            assert_eq!(loader.load(&Numbered(1), &id(1), &logger).unwrap(), 1);
            loader.enqueue(Box::new(Numbered(2)), ());
            assert_eq!(loader.queue_state().queued_count, 1);
            assert!(loader.try_load_loaded(&Numbered(1), &id(1)).is_none());
        });
    }

    #[test]
    fn queue_state_counts_unique_unloaded_kernels() {
        let mut loader = loader(2);
        let logger = ServerLogger::default();
        IssuedLaunch::unrecorded(LaunchPurpose::Work).run(|| {
            assert_eq!(loader.load(&Numbered(1), &id(1), &logger).unwrap(), 1);
            loader.enqueue(Box::new(Numbered(1)), ());
            loader.enqueue(Box::new(Numbered(2)), ());
            loader.enqueue(Box::new(Numbered(2)), ());
            loader.enqueue(Box::new(Numbered(3)), ());
            assert_eq!(loader.queue_state().queued_count, 2);

            loader.compile_queued(&logger);
            assert_eq!(loader.queue_state().queued_count, 0);
        });
    }

    #[test]
    fn queue_state_reports_configured_parallelism() {
        let loader = loader(7);
        assert_eq!(loader.queue_state().parallelism_count, 7);
    }

    /// A collector registers each kernel as it is queued under one of its
    /// overrides, or as a launch asks for it unqueued, and every one of them
    /// settles once the batch has it — under a later override too. A kernel
    /// queued with no override open counts nowhere.
    #[test]
    #[serial_test::serial(records)]
    fn a_batch_settles_every_kernel_to_the_collector_that_registered_it() {
        use cubecl_runtime::execution::{ProcessMode, ProcessModeOverride, StatisticsCollector};

        let mut loader = loader(2);
        let logger = ServerLogger::default();
        loader.enqueue(Box::new(Numbered(9)), ());
        let collector = StatisticsCollector::new();
        let compile = ProcessModeOverride::new(ProcessMode::CompileOnly, &collector);
        for number in 0..5 {
            loader.enqueue(Box::new(Numbered(number)), ());
        }
        // Queued twice, registered once.
        loader.enqueue(Box::new(Numbered(0)), ());
        core::mem::drop(compile);
        let queued = collector.statistics().compilation;
        assert_eq!((queued.registered_count, queued.settled_count()), (5, 0));

        let tune = ProcessModeOverride::new(ProcessMode::CompileAndAutotune, &collector);
        loader.load(&Numbered(5), &id(5), &logger).unwrap();
        let batch = collector.statistics().compilation;
        assert_eq!(
            (
                batch.registered_count,
                batch.settled_count(),
                batch.failed_count
            ),
            (6, 6, 0),
            "the kernel queued with no override open counts nowhere"
        );
        assert_eq!(batch.compiled_count + batch.loaded_count, 6);

        loader.load(&Numbered(5), &id(5), &logger).unwrap();
        assert_eq!(
            collector.statistics().compilation,
            batch,
            "a loaded kernel is not registered again"
        );
        core::mem::drop(tune);
    }

    /// The compilation statistics of `collector`, as (registered, compiled,
    /// loaded, failed, refused).
    fn counted(
        collector: &cubecl_runtime::execution::StatisticsCollector,
    ) -> (usize, usize, usize, usize, usize) {
        let statistics = collector.statistics().compilation;
        (
            statistics.registered_count,
            statistics.compiled_count,
            statistics.loaded_count,
            statistics.failed_count,
            statistics.refused_count,
        )
    }

    /// A kernel that fails to compile settles as failed, is not registered
    /// again while its failure is reported, and registers again each time
    /// it is tried again.
    #[test]
    #[serial_test::serial(records)]
    fn a_failure_settles_as_failed_and_a_retry_registers_again() {
        use cubecl_runtime::execution::{ProcessMode, ProcessModeOverride, StatisticsCollector};

        let collector = StatisticsCollector::new();
        let tune = ProcessModeOverride::new(ProcessMode::CompileAndAutotune, &collector);
        let mut loader = loader(4);
        loader.target.compiler.failing = Some(1);
        let logger = ServerLogger::default();
        for number in 0..3 {
            loader.enqueue(Box::new(Numbered(number)), ());
        }
        loader.load(&Numbered(3), &id(3), &logger).unwrap();
        assert_eq!(counted(&collector), (4, 3, 0, 1, 0));

        assert!(loader.load(&Numbered(1), &id(1), &logger).is_err());
        assert_eq!(counted(&collector), (4, 3, 0, 1, 0), "reported, not tried");
        assert!(loader.load(&Numbered(1), &id(1), &logger).is_err());
        assert_eq!(counted(&collector), (5, 3, 0, 2, 0), "tried again");

        loader.target.compiler.failing = None;
        loader.load(&Numbered(1), &id(1), &logger).unwrap();
        assert_eq!(counted(&collector), (6, 4, 0, 2, 0));
        core::mem::drop(tune);
    }

    /// Kernels of a batch that share a source settle with it: the one that
    /// finalizes it as compiled, those that take its artifact as loaded, or
    /// every one of them as failed when it fails.
    #[test]
    #[serial_test::serial(records)]
    fn kernels_sharing_a_source_settle_with_it() {
        use cubecl_runtime::execution::{ProcessMode, ProcessModeOverride, StatisticsCollector};

        let logger = ServerLogger::default();
        for (refusing, expected) in [(false, (4, 1, 3, 0, 0)), (true, (4, 0, 0, 4, 0))] {
            let collector = StatisticsCollector::new();
            let tune = ProcessModeOverride::new(ProcessMode::CompileAndAutotune, &collector);
            let mut loader = loader(4);
            loader.target.compiler.shared_source = true;
            loader.target.compiler.refusing = refusing;
            for number in 0..3 {
                loader.enqueue(Box::new(Numbered(number)), ());
            }
            let _ = loader.load(&Numbered(3), &id(3), &logger);
            assert_eq!(counted(&collector), expected, "refusing: {refusing}");
            // What the store keeps is what it is given by source: every kernel
            // of a source that finalized, none of one that failed.
            let stored = collector.statistics().compilation.stored_count;
            assert_eq!(stored, if refusing { 0 } else { 4 }, "refusing: {refusing}");
            core::mem::drop(tune);
        }
    }

    /// A kernel the device refuses was already counted as compiled: the
    /// refusal is counted beside it.
    #[test]
    #[serial_test::serial(records)]
    fn a_refused_kernel_is_counted_beside_its_outcome() {
        use cubecl_runtime::execution::{ProcessMode, ProcessModeOverride, StatisticsCollector};

        let collector = StatisticsCollector::new();
        let tune = ProcessModeOverride::new(ProcessMode::CompileAndAutotune, &collector);
        let mut loader = loader(4);
        loader.target.rejecting = Some(1);
        let logger = ServerLogger::default();
        for number in 0..3 {
            loader.enqueue(Box::new(Numbered(number)), ());
        }
        loader.load(&Numbered(3), &id(3), &logger).unwrap();
        assert_eq!(loader.get(&id(1)), None);
        assert_eq!(counted(&collector), (4, 4, 0, 0, 1));
        assert_eq!(
            collector.statistics().compilation.stored_count,
            0,
            "a store keeps by source, and these kernels have none"
        );
        core::mem::drop(tune);
    }

    /// A batch with a kernel that panics settles every kernel of it, the one
    /// that panicked as failed and every other one as it would have.
    #[test]
    #[serial_test::serial(records)]
    fn a_panicking_batch_settles_every_kernel() {
        use cubecl_runtime::execution::{ProcessMode, ProcessModeOverride, StatisticsCollector};

        let collector = StatisticsCollector::new();
        let tune = ProcessModeOverride::new(ProcessMode::CompileAndAutotune, &collector);
        let mut loader = loader(4);
        loader.target.compiler.panicking = Some(2);
        let logger = ServerLogger::default();
        for number in 0..4 {
            loader.enqueue(Box::new(Numbered(number)), ());
        }
        loader.load(&Numbered(4), &id(4), &logger).unwrap();
        let statistics = collector.statistics().compilation;
        assert_eq!(statistics.registered_count, 5);
        assert_eq!(statistics.settled_count(), 5);
        assert_eq!(statistics.failed_count, 1, "only the kernel that panicked");
        assert_eq!(statistics.abandoned_count, 0);
        core::mem::drop(tune);
    }

    /// Asked to, the queue compiles without a launch, and the launch that
    /// follows pays a lookup.
    #[test]
    #[serial_test::serial(records)]
    fn the_queue_compiles_when_asked() {
        let mut loader = loader(8);
        let logger = ServerLogger::default();
        for number in 0..3 {
            loader.enqueue(Box::new(Numbered(number)), ());
        }
        loader.compile_queued(&logger);
        assert_eq!(loader.target.compiler.lowered(), 3);
        assert_eq!(loader.load(&Numbered(0), &id(0), &logger).unwrap(), 0);
        assert_eq!(
            loader.target.compiler.lowered(),
            3,
            "nothing left to compile"
        );
    }

    /// A queue longer than the threads compiling it waits for its launch, and
    /// then compiles whole.
    #[test]
    #[serial_test::serial(records)]
    fn a_long_queue_compiles_in_one_phase() {
        let mut loader = loader(2);
        let logger = ServerLogger::default();
        for number in 0..5 {
            loader.enqueue(Box::new(Numbered(number)), ());
        }
        assert_eq!(loader.target.compiler.lowered(), 0, "the queue waits");
        loader.load(&Numbered(5), &id(5), &logger).unwrap();
        assert_eq!(
            loader.target.compiler.lowered(),
            6,
            "with the kernel launched"
        );
    }

    /// A kernel queued twice, or queued once loaded, compiles once.
    #[test]
    #[serial_test::serial(records)]
    fn a_kernel_compiles_once() {
        let mut loader = loader(8);
        let logger = ServerLogger::default();
        loader.enqueue(Box::new(Numbered(0)), ());
        loader.load(&Numbered(0), &id(0), &logger).unwrap();
        loader.enqueue(Box::new(Numbered(0)), ());
        loader.load(&Numbered(0), &id(0), &logger).unwrap();
        assert_eq!(loader.target.compiler.lowered(), 1);
    }

    /// A queued kernel that fails does not take the others with it, and its
    /// launch reports the failure without compiling it again; the launch after
    /// that tries again.
    #[test]
    #[serial_test::serial(records)]
    fn a_failure_is_reported_by_its_own_launch() {
        let mut loader = loader(8);
        loader.target.compiler.failing = Some(1);
        let logger = ServerLogger::default();
        for number in 0..3 {
            loader.enqueue(Box::new(Numbered(number)), ());
        }
        loader.load(&Numbered(3), &id(3), &logger).unwrap();
        assert_eq!(loader.get(&id(0)), Some(&0));
        assert_eq!(loader.get(&id(1)), None);
        assert_eq!(loader.get(&id(2)), Some(&2));
        assert_eq!(loader.target.compiler.lowered(), 4);

        assert!(loader.load(&Numbered(1), &id(1), &logger).is_err());
        assert_eq!(
            loader.target.compiler.lowered(),
            4,
            "reported, not compiled again"
        );
        assert!(loader.load(&Numbered(1), &id(1), &logger).is_err());
        assert_eq!(
            loader.target.compiler.lowered(),
            5,
            "the next launch tries again"
        );
    }

    /// With spills refused, a kernel whose compiler reports one fails with
    /// the report the compiler gave.
    #[test]
    #[serial_test::serial(records)]
    fn a_spilling_kernel_is_refused_when_spills_are_refused() {
        let mut loader = loader(1);
        loader.spill_refusal.everywhere = true;
        let logger = ServerLogger::default();

        let refused = loader.load(&Numbered(SPILLING), &id(SPILLING), &logger);

        assert!(matches!(
            refused,
            Err(LaunchError::CompilationError(
                CompilationError::RegisterSpill { report: SPILL, .. }
            ))
        ));
    }

    #[test]
    #[serial_test::serial(records)]
    fn a_spilling_kernel_loads_when_spills_are_accepted() {
        let mut loader = loader(1);
        loader.spill_refusal.everywhere = false;
        let logger = ServerLogger::default();

        let loaded = loader.load(&Numbered(SPILLING), &id(SPILLING), &logger);

        assert_eq!(loaded.unwrap(), SPILLING);
    }

    #[test]
    #[serial_test::serial(records)]
    fn a_refused_kernel_is_not_stored() {
        let mut loader = loader(1);
        loader.spill_refusal.everywhere = true;
        loader.target.compiler.shared_source = true;
        let logger = ServerLogger::default();

        let refused = loader.load(&Numbered(SPILLING), &id(SPILLING), &logger);

        assert!(refused.is_err());
        assert!(loader.target.by_source.is_empty(), "nothing was stored");
    }

    /// An artifact the store gives, here one another kernel finalized from
    /// the same source, is checked as one just compiled is.
    #[test]
    #[serial_test::serial(records)]
    fn a_spilling_kernel_from_the_store_is_refused() {
        let mut loader = loader(1);
        loader.spill_refusal.everywhere = true;
        loader.target.compiler.shared_source = true;
        loader.target.by_source.insert("shared".into(), SPILLING);
        let logger = ServerLogger::default();

        let refused = loader.load(&Numbered(1), &id(1), &logger);

        assert!(matches!(
            refused,
            Err(LaunchError::CompilationError(
                CompilationError::RegisterSpill { .. }
            ))
        ));
    }

    /// A compiler that reports nothing, as wgpu's, Metal's and the CPU's,
    /// never has a kernel refused.
    #[test]
    #[serial_test::serial(records)]
    fn a_kernel_without_a_report_loads_when_spills_are_refused() {
        let mut loader = loader(1);
        loader.spill_refusal.everywhere = true;
        let logger = ServerLogger::default();

        let loaded = loader.load(&Numbered(UNREPORTED), &id(UNREPORTED), &logger);

        assert_eq!(loaded.unwrap(), UNREPORTED);
    }

    /// A load for `purpose`, as the launch issued for it loads its kernel.
    fn load_for(
        loader: &mut KernelLoader<Fake>,
        purpose: LaunchPurpose,
        number: u32,
    ) -> Result<u32, LaunchError> {
        let logger = ServerLogger::default();
        IssuedLaunch::new(purpose).run(|| loader.load(&Numbered(number), &id(number), &logger))
    }

    fn is_spill_refusal(result: &Result<u32, LaunchError>) -> bool {
        matches!(
            result,
            Err(LaunchError::CompilationError(
                CompilationError::RegisterSpill { report: SPILL, .. }
            ))
        )
    }

    /// Spills refused to race warmups where `in_races`, and nowhere else.
    fn refusing_races(in_races: bool) -> KernelLoader<Fake> {
        let mut loader = loader(1);
        loader.spill_refusal = SpillRefusal {
            everywhere: false,
            in_races,
        };
        loader
    }

    /// Each race warmup is refused a spilling kernel, compiled once, and every
    /// other race launch runs it.
    #[test]
    #[serial_test::serial(records)]
    fn a_race_warmup_is_refused_a_spilling_kernel_a_race_runs_it() {
        let mut loader = refusing_races(true);

        for _ in 0..2 {
            let refused = load_for(&mut loader, LaunchPurpose::RaceWarmup, SPILLING);
            assert!(is_spill_refusal(&refused));
        }
        let loaded = load_for(&mut loader, LaunchPurpose::Race, SPILLING);

        assert_eq!(loaded.unwrap(), SPILLING);
        assert_eq!(loader.target.compiler.lowered(), 1, "compiled once");
    }

    #[test]
    #[serial_test::serial(records)]
    fn a_race_warmup_loads_a_spilling_kernel_when_races_accept_spills() {
        let mut loader = refusing_races(false);

        let loaded = load_for(&mut loader, LaunchPurpose::RaceWarmup, SPILLING);

        assert_eq!(loaded.unwrap(), SPILLING);
    }

    #[test]
    #[serial_test::serial(records)]
    fn the_work_loads_a_spilling_kernel_when_only_races_refuse_spills() {
        let mut loader = refusing_races(true);

        let loaded = load_for(&mut loader, LaunchPurpose::Work, SPILLING);

        assert_eq!(loaded.unwrap(), SPILLING);
    }

    /// A spilling kernel a race warmup refused is stored, as the work will
    /// load it.
    #[test]
    #[serial_test::serial(records)]
    fn a_kernel_refused_to_a_race_warmup_is_stored() {
        let mut loader = refusing_races(true);
        loader.target.compiler.shared_source = true;

        load_for(&mut loader, LaunchPurpose::RaceWarmup, SPILLING).unwrap_err();

        assert!(
            !loader.target.by_source.is_empty(),
            "the artifact should be stored"
        );
    }

    /// A race's gathering only queues its kernels: the batch that compiles
    /// them refuses nothing, and the race's warmup is the launch refused.
    #[test]
    #[serial_test::serial(records)]
    fn a_queued_kernel_is_refused_to_its_race_s_warmup() {
        let mut loader = refusing_races(true);
        let logger = ServerLogger::default();
        IssuedLaunch::new(LaunchPurpose::Race)
            .run(|| loader.enqueue(Box::new(Numbered(SPILLING)), ()));
        loader.compile_queued(&logger);

        let refused = load_for(&mut loader, LaunchPurpose::RaceWarmup, SPILLING);

        assert!(is_spill_refusal(&refused));
        assert_eq!(loader.target.compiler.lowered(), 1, "compiled once");
    }

    /// A spilling kernel the work loaded is still refused to a race warmup.
    #[test]
    #[serial_test::serial(records)]
    fn a_spilling_kernel_the_work_loaded_is_refused_to_a_race_warmup() {
        let mut loader = refusing_races(true);
        load_for(&mut loader, LaunchPurpose::Work, SPILLING).unwrap();

        let refused = load_for(&mut loader, LaunchPurpose::RaceWarmup, SPILLING);

        assert!(is_spill_refusal(&refused));
    }

    /// The work still runs the kernel it loaded after a race warmup refused it.
    #[test]
    #[serial_test::serial(records)]
    fn a_refusal_to_a_race_warmup_leaves_the_works_kernel_loaded() {
        let mut loader = refusing_races(true);
        load_for(&mut loader, LaunchPurpose::Work, SPILLING).unwrap();
        load_for(&mut loader, LaunchPurpose::RaceWarmup, SPILLING).unwrap_err();

        let loaded = load_for(&mut loader, LaunchPurpose::Work, SPILLING);

        assert_eq!(loaded.unwrap(), SPILLING);
    }

    /// A failure the next batch finds unreported is dropped, not kept: the
    /// kernel's launch compiles it again.
    #[test]
    #[serial_test::serial(records)]
    fn a_stale_failure_compiles_again() {
        let mut loader = loader(8);
        loader.target.compiler.failing = Some(1);
        let logger = ServerLogger::default();
        loader.enqueue(Box::new(Numbered(1)), ());
        loader.load(&Numbered(0), &id(0), &logger).unwrap();
        loader.enqueue(Box::new(Numbered(2)), ());
        loader.load(&Numbered(0), &id(0), &logger).unwrap();
        assert_eq!(loader.target.compiler.lowered(), 3);

        loader.target.compiler.failing = None;
        assert_eq!(loader.load(&Numbered(1), &id(1), &logger).unwrap(), 1);
        assert_eq!(loader.target.compiler.lowered(), 4, "compiled again");
    }

    /// A kernel queued again after it failed is tried again.
    #[test]
    #[serial_test::serial(records)]
    fn a_failure_queued_again_is_retried() {
        let mut loader = loader(8);
        loader.target.compiler.failing = Some(1);
        let logger = ServerLogger::default();
        loader.enqueue(Box::new(Numbered(1)), ());
        loader.load(&Numbered(0), &id(0), &logger).unwrap();
        assert_eq!(loader.get(&id(1)), None);

        loader.target.compiler.failing = None;
        loader.enqueue(Box::new(Numbered(1)), ());
        loader.compile_queued(&logger);
        assert_eq!(loader.get(&id(1)), Some(&1));
    }

    /// A kernel that panics on a compiling thread fails its own load, with
    /// its message, and only its own: every other kernel of the batch loads.
    #[test]
    #[serial_test::serial(records)]
    fn a_panic_fails_only_its_own_kernel() {
        let mut loader = loader(4);
        loader.target.compiler.panicking = Some(2);
        let logger = ServerLogger::default();
        for number in 0..4 {
            loader.enqueue(Box::new(Numbered(number)), ());
        }
        loader.load(&Numbered(4), &id(4), &logger).unwrap();
        for number in [0, 1, 3] {
            assert_eq!(loader.get(&id(number)), Some(&number));
        }
        let err = loader
            .load(&Numbered(2), &id(2), &logger)
            .expect_err("the kernel that panicked fails");
        assert!(
            alloc::format!("{err}").contains("kernel 2 panicked"),
            "the failure keeps the panic's message: {err}"
        );
    }

    /// A batch is recorded once, with the wall time its kernels' work, spread
    /// over its threads, actually took.
    #[test]
    #[cfg(persistence)]
    #[serial_test::serial(records)]
    fn a_batch_is_recorded_beside_its_kernels() {
        use crate::compiler::{CompilationBatchRecord, CompilationRecord};
        use crate::config::RuntimeConfig;
        use cubecl_environment::persistence::Database;
        use cubecl_environment::records::{self, RecordLevel, Records, RecordsConfig};

        let root = tempfile::tempdir().unwrap();
        let _ = crate::config::CubeClRuntimeConfig::get();
        cubecl_environment::environment::set_root(root.path());
        records::configure(RecordsConfig {
            level: RecordLevel::Basic,
            ..Default::default()
        });

        let mut loader = loader(4);
        // The batch's wall also holds the store and the records it writes,
        // which a loaded runner stretches by hundreds of milliseconds: the
        // lowerings are long enough that three of them outlast that.
        loader.target.compiler.lowering = core::time::Duration::from_millis(250);
        // A source the store takes: a session that changes nothing keeps
        // nothing it observed.
        loader.target.compiler.shared_source = true;
        let logger = ServerLogger::default();
        for number in 0..3 {
            loader.enqueue(Box::new(Numbered(number)), ());
        }
        loader.load(&Numbered(3), &id(3), &logger).unwrap();

        let database = Database::open_active().unwrap();
        let records = Records::new(&database);
        let batches = records.read::<CompilationBatchRecord>();
        let kernels = records.read::<CompilationRecord>();
        assert_eq!(batches.len(), 1);
        assert_eq!(kernels.len(), 4);
        records::configure(RecordsConfig {
            level: RecordLevel::Off,
            ..Default::default()
        });
        let batch = &batches[0].record;
        assert_eq!((batch.kernels, batch.threads), (4, 4));
        let work: core::time::Duration = kernels.iter().map(|kernel| kernel.record.work).sum();
        assert!(
            batch.wall < work,
            "four threads: {:?} of wall for {work:?} of work",
            batch.wall
        );
    }

    /// Kernels waiting on a source that fails to finalize fail with it: the
    /// source is finalized once, not once per kernel.
    #[test]
    #[serial_test::serial(records)]
    fn a_failed_source_is_finalized_once() {
        let mut loader = loader(8);
        loader.target.compiler.shared_source = true;
        loader.target.compiler.refusing = true;
        let logger = ServerLogger::default();
        for number in 0..3 {
            loader.enqueue(Box::new(Numbered(number)), ());
        }
        assert!(loader.load(&Numbered(3), &id(3), &logger).is_err());
        assert_eq!(loader.target.compiler.finalized.load(Ordering::Relaxed), 1);
        for number in 0..3 {
            assert_eq!(loader.get(&id(number)), None);
        }
    }

    /// A kernel with no source to reuse an artifact by finalizes on the
    /// thread that lowered it, without waiting for the batch.
    #[test]
    #[serial_test::serial(records)]
    fn a_kernel_without_a_source_finalizes_where_it_lowered() {
        let mut loader = loader(4);
        loader.target.compiler.lowering = SLOW_LOWERING;
        let logger = ServerLogger::default();
        for number in 0..3 {
            loader.enqueue(Box::new(Numbered(number)), ());
        }
        loader.load(&Numbered(3), &id(3), &logger).unwrap();
        let lowered = loader.target.compiler.lowered_on.lock().unwrap().clone();
        let finalized = loader.target.compiler.finalized_on.lock().unwrap().clone();
        assert_eq!(lowered.len(), 4);
        assert_eq!(lowered, finalized);
    }

    /// A kernel about to execute compiles the queue even when it is loaded
    /// itself: the queue promises to be compiled by then.
    #[test]
    #[serial_test::serial(records)]
    fn a_loaded_kernel_still_compiles_the_queue() {
        let mut loader = loader(8);
        let logger = ServerLogger::default();
        loader.load(&Numbered(0), &id(0), &logger).unwrap();
        loader.enqueue(Box::new(Numbered(1)), ());
        loader.load(&Numbered(0), &id(0), &logger).unwrap();
        assert_eq!(loader.get(&id(1)), Some(&1));
    }

    /// Kernels of one batch that lower to the same source finalize it once:
    /// the others take the artifact the first one stored.
    #[test]
    #[serial_test::serial(records)]
    fn one_source_finalizes_once() {
        let mut loader = loader(8);
        loader.target.compiler.shared_source = true;
        let logger = ServerLogger::default();
        for number in 0..4 {
            loader.enqueue(Box::new(Numbered(number)), ());
        }
        loader.load(&Numbered(4), &id(4), &logger).unwrap();
        assert_eq!(loader.target.compiler.finalized.load(Ordering::Relaxed), 1);
        for number in 0..5 {
            assert!(loader.get(&id(number)).is_some());
        }
    }

    /// A source the store already holds serves every kernel of a batch that
    /// lowers to it: none of them finalizes it again.
    #[test]
    #[serial_test::serial(records)]
    fn a_stored_source_serves_the_whole_batch() {
        let mut loader = loader(8);
        loader.target.compiler.shared_source = true;
        loader.target.by_source.insert("shared".into(), 99);
        let logger = ServerLogger::default();
        for number in 0..2 {
            loader.enqueue(Box::new(Numbered(number)), ());
        }
        loader.load(&Numbered(2), &id(2), &logger).unwrap();
        assert_eq!(loader.target.compiler.finalized.load(Ordering::Relaxed), 0);
        for number in 0..3 {
            assert_eq!(loader.get(&id(number)), Some(&99));
        }
    }

    /// Without a store there is no artifact to wait for: every kernel
    /// finalizes its own, on the compiling threads.
    #[test]
    #[serial_test::serial(records)]
    fn without_a_store_each_kernel_finalizes_its_own() {
        let mut loader = KernelLoader::new(Fake {
            storeless: true,
            ..Fake::default()
        });
        loader.parallelism = 8;
        loader.target.compiler.shared_source = true;
        let logger = ServerLogger::default();
        for number in 0..3 {
            loader.enqueue(Box::new(Numbered(number)), ());
        }
        loader.load(&Numbered(3), &id(3), &logger).unwrap();
        assert_eq!(loader.target.compiler.finalized.load(Ordering::Relaxed), 4);
    }

    /// A queue is lowered on several threads at once.
    #[test]
    #[serial_test::serial(records)]
    fn a_queue_compiles_on_several_threads() {
        let mut loader = loader(4);
        loader.target.compiler.lowering = SLOW_LOWERING;
        let logger = ServerLogger::default();
        for number in 0..8 {
            loader.enqueue(Box::new(Numbered(number)), ());
        }
        loader.load(&Numbered(8), &id(8), &logger).unwrap();
        let threads = loader.target.compiler.threads.lock().unwrap().len();
        assert!(threads > 1, "lowered on {threads} thread");
    }

    /// A race's load of a kernel leaves it unrecorded, and the work's load of
    /// it after records it: the race having loaded it first must not hide the
    /// work's launch from a prune.
    #[test]
    #[serial_test::serial(records)]
    fn a_race_load_then_a_work_load_records_the_kernel() {
        let (mut loader, mut recorded) = recording_loader(1);
        let logger = ServerLogger::default();
        let kernel = Numbered(0).id().stable_hash();

        IssuedLaunch::new(LaunchPurpose::Race)
            .run(|| loader.load(&Numbered(0), &id(0), &logger))
            .unwrap();
        assert!(recorded.get_mut(&kernel).is_none(), "raced only");

        IssuedLaunch::new(LaunchPurpose::Work)
            .run(|| loader.load(&Numbered(0), &id(0), &logger))
            .unwrap();
        assert!(recorded.get_mut(&kernel).is_some());
    }

    /// A kernel queued for the work is recorded, as a compile-only pass of
    /// the work queues it; one queued for a race is not.
    #[test]
    #[serial_test::serial(records)]
    fn a_kernel_queued_is_recorded_for_the_work_only() {
        let (mut loader, mut recorded) = recording_loader(1);

        IssuedLaunch::new(LaunchPurpose::Race).run(|| loader.enqueue(Box::new(Numbered(1)), ()));
        IssuedLaunch::new(LaunchPurpose::Work).run(|| loader.enqueue(Box::new(Numbered(2)), ()));

        assert!(
            recorded.get_mut(&Numbered(1).id().stable_hash()).is_none(),
            "queued for a race"
        );
        assert!(
            recorded.get_mut(&Numbered(2).id().stable_hash()).is_some(),
            "queued for the work"
        );
    }

    /// A kernel the work queued that fails in its batch is listed among the
    /// collector's work failures, though no launch of it ever runs; one a
    /// race queued is counted failed and listed nowhere.
    #[test]
    #[serial_test::serial(records)]
    fn a_queued_work_kernel_that_fails_is_listed_and_a_race_one_is_not() {
        use cubecl_runtime::execution::{ProcessMode, ProcessModeOverride, StatisticsCollector};

        let collector = StatisticsCollector::new();
        let compile = ProcessModeOverride::new(ProcessMode::CompileOnly, &collector);
        let mut loader = loader(2);
        loader.target.compiler.panicking = Some(1);
        let logger = ServerLogger::default();
        IssuedLaunch::new(LaunchPurpose::Race).run(|| loader.enqueue(Box::new(Numbered(1)), ()));
        loader.compile_queued(&logger);
        assert_eq!(collector.statistics().compilation.failed_count, 1);
        assert!(
            collector.work_failures().is_empty(),
            "a race's failure is its own"
        );

        IssuedLaunch::new(LaunchPurpose::Work).run(|| loader.enqueue(Box::new(Numbered(1)), ()));
        loader.compile_queued(&logger);
        let failures = collector.work_failures();
        assert_eq!(failures.len(), 1, "the work's failure is listed");
        assert_eq!(failures[0].kernel, Numbered(1).id());
        assert!(
            alloc::format!("{}", failures[0].error).contains("kernel 1 panicked"),
            "the failure keeps the panic's message: {}",
            failures[0].error
        );
        core::mem::drop(compile);
    }

    /// A kernel a race queued and the work queued after is the work's: its
    /// failure is listed.
    #[test]
    #[serial_test::serial(records)]
    fn a_kernel_queued_by_a_race_then_the_work_is_the_works() {
        use cubecl_runtime::execution::{ProcessMode, ProcessModeOverride, StatisticsCollector};

        let collector = StatisticsCollector::new();
        let compile = ProcessModeOverride::new(ProcessMode::CompileOnly, &collector);
        let mut loader = loader(2);
        loader.target.compiler.failing = Some(1);
        let logger = ServerLogger::default();
        IssuedLaunch::new(LaunchPurpose::Race).run(|| loader.enqueue(Box::new(Numbered(1)), ()));
        IssuedLaunch::new(LaunchPurpose::Work).run(|| loader.enqueue(Box::new(Numbered(1)), ()));
        loader.compile_queued(&logger);
        assert_eq!(collector.work_failures().len(), 1);
        core::mem::drop(compile);
    }

    /// A load the work asks for under a compile pass, its launch discarded,
    /// lists a failure; a race's does not.
    #[test]
    #[serial_test::serial(records)]
    fn a_work_load_that_fails_is_listed() {
        use cubecl_runtime::execution::{ProcessMode, ProcessModeOverride, StatisticsCollector};

        let collector = StatisticsCollector::new();
        let tune = ProcessModeOverride::new(ProcessMode::CompileAndAutotune, &collector);
        let mut loader = loader(1);
        loader.target.compiler.failing = Some(0);
        let logger = ServerLogger::default();
        let raced = IssuedLaunch::new(LaunchPurpose::Race)
            .run(|| loader.load(&Numbered(0), &id(0), &logger));
        assert!(raced.is_err());
        assert!(collector.work_failures().is_empty());
        let worked = IssuedLaunch::new(LaunchPurpose::Work)
            .run(|| loader.load(&Numbered(0), &id(0), &logger));
        assert!(worked.is_err());
        assert_eq!(collector.work_failures().len(), 1);
        core::mem::drop(tune);
    }

    /// A race's failure the work's launch then meets, reported from the
    /// batch rather than compiled again, is listed then; a provisional run's
    /// is not.
    #[test]
    #[serial_test::serial(records)]
    fn the_work_meeting_a_races_failure_lists_it() {
        use cubecl_runtime::execution::{ProcessMode, ProcessModeOverride, StatisticsCollector};

        let collector = StatisticsCollector::new();
        let tune = ProcessModeOverride::new(ProcessMode::CompileAndAutotune, &collector);
        let mut loader = loader(2);
        loader.target.compiler.failing = Some(1);
        let logger = ServerLogger::default();
        IssuedLaunch::new(LaunchPurpose::Race).run(|| loader.enqueue(Box::new(Numbered(1)), ()));
        loader.compile_queued(&logger);
        let provisional = IssuedLaunch::new(LaunchPurpose::Provisional)
            .run(|| loader.load(&Numbered(1), &id(1), &logger));
        assert!(provisional.is_err());
        assert!(collector.work_failures().is_empty(), "a provisional run's");

        IssuedLaunch::new(LaunchPurpose::Race).run(|| loader.enqueue(Box::new(Numbered(1)), ()));
        loader.compile_queued(&logger);
        let worked = IssuedLaunch::new(LaunchPurpose::Work)
            .run(|| loader.load(&Numbered(1), &id(1), &logger));
        assert!(worked.is_err());
        assert_eq!(
            collector.statistics().compilation.failed_count,
            2,
            "reported, not tried"
        );
        assert_eq!(collector.work_failures().len(), 1);
        IssuedLaunch::new(LaunchPurpose::Work).run(|| loader.enqueue(Box::new(Numbered(1)), ()));
        loader.compile_queued(&logger);
        assert_eq!(
            collector.work_failures().len(),
            1,
            "one kernel is listed once, however often the work meets it"
        );
        core::mem::drop(tune);
    }

    #[test]
    #[serial_test::serial(records)]
    fn evict_unrecorded_drops_tuning_only_kernels_and_keeps_work_kernels() {
        let mut loader = loader(1);
        let logger = ServerLogger::default();

        IssuedLaunch::new(LaunchPurpose::RaceWarmup).run(|| {
            loader.load(&Numbered(1), &id(1), &logger).unwrap();
            loader.load(&Numbered(2), &id(2), &logger).unwrap();
        });
        IssuedLaunch::new(LaunchPurpose::Work).run(|| {
            loader.load(&Numbered(1), &id(1), &logger).unwrap();
        });

        assert_eq!(loader.get(&id(1)), Some(&1));
        assert_eq!(loader.get(&id(2)), Some(&2));

        loader.evict_unrecorded();

        assert_eq!(
            loader.get(&id(1)),
            Some(&1),
            "work-launched kernels stay loaded"
        );
        assert_eq!(loader.get(&id(2)), None, "tuning-only kernels are evicted");
    }

    /// A loader over a fake target, recording the work's launches in memory
    /// of its own.
    fn loader(parallelism: usize) -> KernelLoader<Fake> {
        recording_loader(parallelism).0
    }

    /// A loader as [`loader`] makes one, with a store reading what it
    /// records of the work's launches.
    fn recording_loader(parallelism: usize) -> (KernelLoader<Fake>, Store<StableHash, ()>) {
        static LOADERS: AtomicUsize = AtomicUsize::new(0);

        let mut loader = KernelLoader::new(Fake::default());
        loader.parallelism = parallelism;
        // Whatever the process's configuration says: a test refuses spills
        // only where it says so.
        loader.spill_refusal = SpillRefusal {
            everywhere: false,
            in_races: false,
        };
        let number = LOADERS.fetch_add(1, Ordering::Relaxed);
        let namespace = Namespace::from(alloc::format!("work-launches-{number}"));
        let store = || {
            Store::new(
                StoreOptions::new()
                    .shared_memory(namespace.clone())
                    .cache(CacheOption::Lazy),
            )
        };
        loader.work = Some(WorkUses::from_store(store()));
        (loader, store())
    }

    pub fn id(number: u32) -> ArtifactId<()> {
        ArtifactId {
            kernel: Numbered(number).id(),
            variant: (),
        }
    }

    /// A kernel the fake compiler tells apart by its number, and never
    /// expands.
    #[derive(Debug)]
    pub struct Numbered(pub u32);

    impl KernelMetadata for Numbered {
        fn id(&self) -> KernelId {
            KernelId::new::<Self>().with_info(self.0)
        }

        fn address_type(&self) -> cubecl_ir::ElemType {
            cubecl_ir::ElemType::UInt(cubecl_ir::UIntKind::U32)
        }
    }

    impl CubeKernel for Numbered {
        fn define(&self) -> KernelDefinition {
            unreachable!("the fake compiler reads the number, not the definition")
        }
    }

    /// A target whose kernels are their numbers, keeping its artifacts by
    /// source only.
    #[derive(Debug, Default)]
    struct Fake {
        compiler: FakeCompiler,
        by_source: alloc::collections::BTreeMap<String, u32>,
        /// Whether it keeps nothing between runs, by source or otherwise.
        storeless: bool,
        /// The number of the kernel the device refuses to load.
        rejecting: Option<u32>,
    }

    /// The number of the kernel whose compiler reports [`SPILL`].
    const SPILLING: u32 = 40;
    /// The number of the kernel whose compiler reports nothing of its spills.
    const UNREPORTED: u32 = 41;
    /// What the compiler reports of [`SPILLING`].
    const SPILL: SpillReport = SpillReport {
        spill_store_bytes: 4,
        scratch_bytes: 64,
    };

    /// A lowering long enough for other threads to pick up the rest of the
    /// queue.
    const SLOW_LOWERING: core::time::Duration = core::time::Duration::from_millis(20);

    #[derive(Debug, Default)]
    struct FakeCompiler {
        lowered: AtomicUsize,
        /// The number of the kernel that fails to lower.
        failing: Option<u32>,
        /// The number of the kernel whose lowering panics.
        panicking: Option<u32>,
        /// How long each lowering takes: long enough, when set, for other
        /// threads to pick up the rest of the queue.
        lowering: core::time::Duration,
        /// The threads lowering ran on.
        threads: Mutex<BTreeSet<String>>,
        /// Whether every kernel lowers to the same source.
        shared_source: bool,
        finalized: AtomicUsize,
        /// Whether finalizing fails.
        refusing: bool,
        /// The thread each kernel lowered on, by number.
        lowered_on: Mutex<alloc::collections::BTreeMap<u32, String>>,
        /// The thread each kernel finalized on, by number.
        finalized_on: Mutex<alloc::collections::BTreeMap<u32, String>>,
    }

    impl FakeCompiler {
        fn lowered(&self) -> usize {
            self.lowered.load(Ordering::Relaxed)
        }
    }

    impl ArtifactCompiler for FakeCompiler {
        type Variant = ();
        type Lowered = (u32, Option<String>);
        type Artifact = u32;

        fn lower(
            &self,
            kernel: &dyn CubeKernel,
            id: &ArtifactId<()>,
            _recording: &mut CompilationRecording,
            _logger: &ServerLogger,
        ) -> Result<(u32, Option<String>), LaunchError> {
            self.lowered.fetch_add(1, Ordering::Relaxed);
            self.threads
                .lock()
                .unwrap()
                .insert(alloc::format!("{:?}", std::thread::current().id()));
            std::thread::sleep(self.lowering);

            let number = (0..64)
                .find(|number| Numbered(*number).id() == id.kernel)
                .expect("a numbered kernel");
            assert_eq!(kernel.id(), id.kernel);
            self.lowered_on
                .lock()
                .unwrap()
                .insert(number, alloc::format!("{:?}", std::thread::current().id()));
            if self.panicking == Some(number) {
                panic!("kernel {number} panicked");
            }
            match self.failing == Some(number) {
                true => Err(LaunchError::Unknown {
                    reason: "refused".into(),
                    backtrace: BackTrace::capture(),
                }),
                false => Ok((number, self.shared_source.then(|| "shared".into()))),
            }
        }

        fn source(lowered: &(u32, Option<String>)) -> Option<&str> {
            lowered.1.as_deref()
        }

        fn spill_report(artifact: &u32) -> Option<SpillReport> {
            match *artifact {
                SPILLING => Some(SPILL),
                UNREPORTED => None,
                _ => Some(SpillReport {
                    spill_store_bytes: 0,
                    scratch_bytes: 64,
                }),
            }
        }

        fn finalize(
            &self,
            _id: &ArtifactId<()>,
            lowered: (u32, Option<String>),
        ) -> Result<u32, LaunchError> {
            self.finalized.fetch_add(1, Ordering::Relaxed);
            self.finalized_on.lock().unwrap().insert(
                lowered.0,
                alloc::format!("{:?}", std::thread::current().id()),
            );
            match self.refusing {
                true => Err(LaunchError::Unknown {
                    reason: "refused".into(),
                    backtrace: BackTrace::capture(),
                }),
                false => Ok(lowered.0),
            }
        }
    }

    impl CompilationTarget for Fake {
        type Compiler = FakeCompiler;
        type Loaded = u32;

        fn info(&self) -> TargetInfo<'_, FakeCompiler> {
            TargetInfo {
                compiler: &self.compiler,
                persists: !self.storeless,
                compilation_scope: None,
            }
        }

        fn stored(&mut self, _id: &ArtifactId<()>) -> Option<u32> {
            None
        }

        fn load(
            &mut self,
            loaded: &ArtifactId<()>,
            artifact: &u32,
        ) -> Result<u32, CompilationError> {
            match self.rejecting.is_some_and(|number| *loaded == id(number)) {
                true => Err(CompilationError::Validation {
                    reason: "rejected".into(),
                    backtrace: BackTrace::capture(),
                }),
                false => Ok(*artifact),
            }
        }

        fn stored_for_source(&mut self, source: &str) -> Option<u32> {
            self.by_source.remove(source)
        }

        fn store(&mut self, _id: &ArtifactId<()>, artifact: u32, source: Option<&str>) -> bool {
            if let Some(source) = source {
                self.by_source.insert(source.into(), artifact);
            }
            source.is_some()
        }
    }
}

#[cfg(all(test, multi_threading))]
#[path = "loader_concurrency_tests.rs"]
mod concurrency_tests;
