//! Crate-private state machine and batch coordinator for cross-stream deferred JIT compilation.

use alloc::{boxed::Box, collections::VecDeque, format, vec::Vec};
use core::time::Duration;
use std::thread::ThreadId;
use std::time::Instant;

use cubecl_common::bytes::Bytes;
use cubecl_common::device::DeviceId;
use cubecl_common::device_handle::DeviceHandle;
use cubecl_environment::backtrace::BackTrace;
use cubecl_environment::collections::HashSet;
use cubecl_environment::future::channel::{self, Receiver, Sender};
use cubecl_environment::{future::DynFut, stream::StreamId};

use super::{DeferredRunner, DeferredServer, LoadedOf, RunnerWaker, SharedKernel};
use crate::compiler::{ArtifactId, LoaderQueueState, VariantOf};
use crate::execution::{IssuedLaunch, LaunchMode, LaunchPurpose, StatisticsRecorder};
use crate::id::KernelId;
use crate::kernel::CubeKernel;
use crate::memory_management::ManagedMemoryId;
use crate::server::{
    BufferBinding, CopyDescriptor, CubeCount, KernelArguments, LaunchError, ProfilingToken,
    ServerError, ServerUtilities,
};

/// Minimum unique queued kernels that resolve the backlog without a parked waiter.
const MIN_PENDING_COMPILE_COUNT: usize = 16;

/// Maximum waiting launches before resolving the backlog even when fewer unique kernels are
/// queued, bounding memory held by deferred buffer bindings.
const MAX_PENDING_LAUNCH_COUNT: usize = 128;

/// How long a waiter stays parked before the launches resolve without the streams still expected.
const PARK_DELAY: Duration = Duration::from_millis(5);

/// A launch waiting in the deferrer of a server running `S`.
type PendingLaunchOf<S> = PendingLaunch<VariantOf<<S as DeferredRunner>::Target>>;

/// The channel sender carrying a parked waiter's eventual response future.
type AnswerSender<T> = Sender<DynFut<Result<T, ServerError>>>;

/// The channel receiver awaiting a parked waiter's eventual response future.
type AnswerReceiver<T> = Receiver<DynFut<Result<T, ServerError>>>;

/// One launch, as it arrived, waiting for its kernel.
#[derive(Debug)]
struct PendingLaunch<V> {
    /// The kernel, also queued in the loader.
    pub kernel: SharedKernel,
    /// The artifact the launch runs.
    pub id: ArtifactId<V>,
    /// The cubes it runs over.
    pub count: CubeCount,
    /// Its buffers and scalars.
    pub bindings: KernelArguments,
    /// The stream it was issued on.
    pub stream: StreamId,
}

/// A read, sync, or async check waiting for launches to resolve, and where its answer goes.
#[derive(Debug)]
struct ParkedWaiter {
    /// How many launches arrived before this waiter parked.
    pub prior_launch_count: usize,
    /// The stream that asked.
    pub stream: StreamId,
    /// What it asked for.
    pub wait: ParkedWait,
}

/// What a parked waiter asked for, with the async channel its answer goes through.
#[derive(Debug)]
enum ParkedWait {
    /// A read of `descriptors`.
    Read {
        descriptors: Vec<CopyDescriptor>,
        answer: AnswerSender<Vec<Bytes>>,
    },
    /// A sync, with the claim check of `handles`.
    Sync {
        handles: Vec<BufferBinding>,
        answer: AnswerSender<()>,
    },
    /// An async check of `handles`, with no device barrier.
    Check {
        handles: Vec<BufferBinding>,
        answer: AnswerSender<()>,
    },
}

/// Keeps launches waiting for their kernels, and reads, syncs, and async checks parked behind
/// them, in arrival order, and coordinates parallel batch compilation across streams.
///
/// # Assumptions
///
/// Reached only on the runner thread of the server it serves, whose registered service
/// `device_id` names.
///
/// # Guarantees
///
/// - Waiting launches run in arrival order with unrecorded [`LaunchPurpose::Work`], and each
///   parked waiter is answered before every launch that arrived after it.
/// - A launch leaves the backlog only as it starts to run: a panic while a batch runs leaves
///   every later launch waiting, bound, for the next resolution, and answers every waiter not
///   yet answered a [`ServerError`].
/// - [`binds`](Self::binds) is true for every allocation bound by an unrun launch (local
///   buffers, tensor maps, and dynamic cube count buffers) or by a parked waiter, regardless of
///   slice offset.
/// - [`due`](Self::due) is true once [`PARK_DELAY`] has elapsed since the first waiter parked, or
///   once more than one stream parked in the last resolution with parked waiters and every one
///   of them, together with every stream that deferred a launch since the last resolution, has
///   a parked waiter.
/// - Its device's wakeups come from a [`RunnerWaker`] of its own. A park whose wakeup cannot be
///   armed resolves at once, and the next park starts a new waker.
#[derive(Debug)]
pub struct LaunchDeferrer<S: DeferredRunner> {
    /// Device id for parked-waiter timeout wakeups.
    device_id: DeviceId,
    /// Backend label included in the errors parked waiters answer.
    backend: &'static str,
    /// The profiling windows open on the owning server. Membership Usage: asked whether any is
    /// open, and a token removed once however many times its window closes.
    open_profiles: HashSet<ProfilingToken>,
    /// The waiting launches. Arrival Usage: each leaves from the front as it starts to run.
    launches: VecDeque<PendingLaunchOf<S>>,
    /// The parked waiters, each recording how many launches arrived before it. Arrival Usage:
    /// each leaves from the front as it is answered.
    waiters: VecDeque<ParkedWaiter>,
    /// The allocations the waiting launches and waiters bind. Membership Usage: asked whether a
    /// binding's allocation is among them.
    bound: HashSet<ManagedMemoryId>,
    /// When the first waiter parked, while one is parked.
    first_parked: Option<Instant>,
    /// The streams that parked in the last resolution with parked waiters, which this batch waits
    /// for. Membership Usage.
    expected: HashSet<StreamId>,
    /// The streams that deferred a launch since the last resolution, which this batch also waits
    /// for. Membership Usage.
    launched: HashSet<StreamId>,
    /// The streams with a parked waiter. Membership Usage.
    parked_streams: HashSet<StreamId>,
    /// The thread that wakes the runner at a park's deadline, from the first park that needed
    /// one.
    waker: Option<RunnerWaker>,
}

impl<S: DeferredRunner> LaunchDeferrer<S> {
    /// An empty deferrer bound to `device_id` and `backend`.
    pub fn new(device_id: DeviceId, backend: &'static str) -> Self {
        Self {
            device_id,
            backend,
            open_profiles: HashSet::new(),
            launches: VecDeque::new(),
            waiters: VecDeque::new(),
            bound: HashSet::new(),
            first_parked: None,
            expected: HashSet::new(),
            launched: HashSet::new(),
            parked_streams: HashSet::new(),
            waker: None,
        }
    }

    /// Records the window `start_profile` or `start_profile_at_launch` opened, when it did.
    #[inline]
    pub fn record_profile_open(&mut self, opened: &Result<ProfilingToken, ServerError>) {
        if let Ok(token) = opened {
            self.open_profiles.insert(*token);
        }
    }

    /// Records that `end_profile` or `abandon_profile` closed the window `token`.
    #[inline]
    pub fn record_profile_close(&mut self, token: ProfilingToken) {
        self.open_profiles.remove(&token);
    }

    /// Defers `kernel` when it may wait, or dispatches it immediately on `inner` (warm
    /// empty-backlog hit, non-execute mode, or non-deferrable launch), leaving its declared
    /// outputs carrying any load error.
    ///
    /// # Safety
    ///
    /// As [`Server::launch`](crate::server::Server::launch).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn defer_or_launch(
        &mut self,
        inner: &mut S,
        utilities: &ServerUtilities,
        kernel: Box<dyn CubeKernel>,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
        launch_mode: LaunchMode,
    ) {
        if launch_mode != LaunchMode::Execute {
            self.run_non_execute_cold(inner, kernel, bindings, stream_id, launch_mode);
            return;
        }
        let id = inner.artifact_id(kernel.as_ref(), &bindings);
        let Some(loaded) = self.take_warm_loaded(inner, kernel.as_ref(), &id) else {
            // SAFETY: forwarded from the caller.
            unsafe {
                self.defer_or_load_cold(inner, utilities, kernel, id, count, bindings, stream_id);
            }
            return;
        };
        // SAFETY: forwarded from the caller.
        unsafe {
            Self::dispatch_or_fail(inner, loaded, id.kernel, count, bindings, stream_id);
        }
    }

    /// Runs a read immediately when no launch waits, otherwise parks it behind pending launches.
    #[inline]
    pub fn read(
        &mut self,
        inner: &mut S,
        descriptors: Vec<CopyDescriptor>,
        stream_id: StreamId,
    ) -> DynFut<Result<Vec<Bytes>, ServerError>> {
        self.run_or_park(
            inner,
            descriptors,
            stream_id,
            S::read,
            |bound, descriptors, answer| {
                record_bound(bound, descriptors.iter().map(|desc| &desc.handle));
                ParkedWait::Read {
                    descriptors,
                    answer,
                }
            },
        )
    }

    /// Runs a sync immediately when no launch waits, otherwise parks it behind pending launches.
    #[inline]
    pub fn sync(
        &mut self,
        inner: &mut S,
        handles: Vec<BufferBinding>,
        stream_id: StreamId,
    ) -> DynFut<Result<(), ServerError>> {
        self.run_or_park(
            inner,
            handles,
            stream_id,
            S::sync,
            |bound, handles, answer| {
                record_bound(bound, handles.iter());
                ParkedWait::Sync { handles, answer }
            },
        )
    }

    /// Runs a check immediately when no launch waits, otherwise parks it behind pending launches.
    #[inline]
    pub fn check_async(
        &mut self,
        inner: &mut S,
        handles: Vec<BufferBinding>,
        stream_id: StreamId,
    ) -> Result<Option<DynFut<Result<(), ServerError>>>, ServerError> {
        if self.launches.is_empty() {
            return inner.check_async(handles, stream_id);
        }
        Ok(Some(self.park_for(inner, stream_id, |bound, answer| {
            record_bound(bound, handles.iter());
            ParkedWait::Check { handles, answer }
        })))
    }

    /// Compiles every waiting launch's kernel in one batch and runs all waiting launches and
    /// parked waiters in arrival order.
    #[inline]
    pub fn resolve_pending(&mut self, inner: &mut S) {
        if !self.launches.is_empty() {
            self.resolve(inner);
        }
    }

    /// Resolves pending launches when any write destination names an allocation bound by a waiting
    /// launch or parked waiter.
    #[inline]
    pub fn resolve_for_write(&mut self, inner: &mut S, descriptors: &[(CopyDescriptor, Bytes)]) {
        if !self.launches.is_empty() {
            self.resolve_for_write_cold(inner, descriptors);
        }
    }

    /// Resolves waiting launches when parked waiters are due at the current instant.
    pub fn resolve_when_parked_due(&mut self, inner: &mut S) {
        let _ = self.resolve_if_due(inner, Instant::now());
    }
}

impl<S: DeferredRunner> LaunchDeferrer<S> {
    /// Resolves waiting launches when parked waiters are due at `now`, returning whether they
    /// resolved.
    fn resolve_if_due(&mut self, inner: &mut S, now: Instant) -> bool {
        if !self.due(now) {
            return false;
        }
        self.resolve_pending(inner);
        true
    }

    /// Runs `eager` immediately when no launch waits, otherwise parks the call behind pending
    /// launches.
    #[inline]
    fn run_or_park<A, T: Send + 'static>(
        &mut self,
        inner: &mut S,
        arg: A,
        stream_id: StreamId,
        eager: fn(&mut S, A, StreamId) -> DynFut<Result<T, ServerError>>,
        build: fn(&mut HashSet<ManagedMemoryId>, A, AnswerSender<T>) -> ParkedWait,
    ) -> DynFut<Result<T, ServerError>> {
        if self.launches.is_empty() {
            return eager(inner, arg, stream_id);
        }
        self.park_for(inner, stream_id, |bound, answer| build(bound, arg, answer))
    }

    /// Returns the cached loaded kernel when no launch waits and `id` is already loaded.
    #[inline]
    fn take_warm_loaded(
        &self,
        inner: &mut S,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<VariantOf<S::Target>>,
    ) -> Option<Result<LoadedOf<S>, LaunchError>> {
        if !self.launches.is_empty() {
            return None;
        }
        inner.kernels().try_load_loaded(kernel, id)
    }

    /// Records the stream and bound allocations of a deferred launch.
    fn record_launch_bindings(&mut self, launch: &PendingLaunchOf<S>) {
        self.launched.insert(launch.stream);
        record_bound(
            &mut self.bound,
            launch
                .bindings
                .resources
                .iter()
                .filter_map(|resource| resource.local_binding())
                .chain(dynamic_count(&launch.count)),
        );
    }

    /// Enqueues `launch` into the waiting backlog and records its stream and bound allocations.
    ///
    /// # Safety
    ///
    /// `launch` upholds [`Server::launch`](crate::server::Server::launch)'s safety contract.
    unsafe fn defer(&mut self, launch: PendingLaunchOf<S>) {
        self.record_launch_bindings(&launch);
        self.launches.push_back(launch);
    }

    /// Records `wait` on `stream`, returning `Some(now + PARK_DELAY)` when it is the first waiter
    /// of a batch.
    fn park(&mut self, stream: StreamId, wait: ParkedWait, now: Instant) -> Option<Instant> {
        let first = self.first_parked.is_none().then(|| {
            self.first_parked = Some(now);
            now + PARK_DELAY
        });
        self.parked_streams.insert(stream);
        self.waiters.push_back(ParkedWaiter {
            prior_launch_count: self.launches.len(),
            stream,
            wait,
        });
        first
    }

    fn due(&self, now: Instant) -> bool {
        let Some(first) = self.first_parked else {
            return false;
        };
        now.saturating_duration_since(first) >= PARK_DELAY
            || (self.expected.len() > 1
                && self
                    .expected
                    .union(&self.launched)
                    .all(|stream| self.parked_streams.contains(stream)))
    }

    #[inline]
    fn binds(&self, binding: &BufferBinding) -> bool {
        self.bound.contains(&binding.memory.id())
    }

    /// Whether a launch with `bindings` may wait for its kernel: nothing observes the work while
    /// it waits, and it is the work's, under no override.
    fn may_defer(&self, utilities: &ServerUtilities, bindings: &KernelArguments) -> bool {
        allows_deferral(
            self.open_profiles.is_empty() && !utilities.captures.any_active(),
            LaunchPurpose::running(),
            StatisticsRecorder::is_current(),
            bindings.peers().next().is_some(),
        )
    }

    /// Opens a batch: when waiters parked, their streams become the ones the next batch waits for;
    /// otherwise the expected streams carry over. No waiter waits for the park delay any more.
    fn start_batch(&mut self) {
        self.first_parked = None;
        if self.parked_streams.is_empty() {
            return;
        }
        self.expected.clear();
        self.expected.extend(self.parked_streams.drain());
    }

    /// Closes a batch every launch of which ran: nothing it bound stays bound, and no stream
    /// deferred a launch since.
    fn finish_batch(&mut self) {
        self.bound.clear();
        self.launched.clear();
    }

    /// Resolves every waiting launch, then forwards the non-execute launch to the inner server.
    #[cold]
    fn run_non_execute_cold(
        &mut self,
        inner: &mut S,
        kernel: Box<dyn CubeKernel>,
        bindings: KernelArguments,
        stream_id: StreamId,
        launch_mode: LaunchMode,
    ) {
        self.resolve_pending(inner);
        let id = inner.artifact_id(kernel.as_ref(), &bindings);
        inner.run_non_execute(kernel, id, bindings, stream_id, launch_mode);
    }

    /// Resolves every waiting launch and loads `kernel` under `id` eagerly.
    fn resolve_and_load(
        &mut self,
        inner: &mut S,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<VariantOf<S::Target>>,
    ) -> Result<LoadedOf<S>, LaunchError> {
        self.resolve_pending(inner);
        inner.load_kernel(kernel, id)
    }

    /// Enqueues `kernel` in the loader for batch compilation and packages the pending launch.
    fn enqueue_kernel(
        inner: &mut S,
        kernel: Box<dyn CubeKernel>,
        id: ArtifactId<VariantOf<S::Target>>,
        count: CubeCount,
        bindings: KernelArguments,
        stream: StreamId,
    ) -> PendingLaunchOf<S> {
        let kernel = SharedKernel::from(kernel);
        inner
            .kernels()
            .enqueue_with_id(kernel.to_boxed(), id.clone());
        PendingLaunch {
            kernel,
            id,
            count,
            bindings,
            stream,
        }
    }

    /// Unique queued kernels required to trigger batch compilation before any waiter parks.
    fn compile_bound(&self, queue: LoaderQueueState) -> usize {
        queue
            .parallelism_count
            .max(MIN_PENDING_COMPILE_COUNT)
            .max(self.expected.len())
    }

    /// Safety cap on waiting launches, bounding memory held by deferred buffer bindings.
    fn launch_bound(&self, queue: LoaderQueueState) -> usize {
        MAX_PENDING_LAUNCH_COUNT.max(self.compile_bound(queue).saturating_mul(2))
    }

    /// Whether queued compilations or waiting launches reached their resolution bound.
    fn backlog_full(&self, queue: LoaderQueueState) -> bool {
        queue.queued_count >= self.compile_bound(queue)
            || self.launches.len() >= self.launch_bound(queue)
    }

    /// Resolves the backlog when queued compilations or waiting launches reached their bound, or
    /// when a parked waiter is due.
    fn resolve_if_needed(&mut self, inner: &mut S) {
        let queue = inner.kernels().queue_state();
        if self.backlog_full(queue) {
            self.resolve_pending(inner);
            return;
        }
        self.resolve_when_parked_due(inner);
    }

    /// Keeps the launch waiting for its kernel, or resolves every waiting launch and dispatches
    /// it now when it may not wait.
    ///
    /// # Safety
    ///
    /// As [`Server::launch`](crate::server::Server::launch).
    #[cold]
    #[allow(clippy::too_many_arguments)]
    unsafe fn defer_or_load_cold(
        &mut self,
        inner: &mut S,
        utilities: &ServerUtilities,
        kernel: Box<dyn CubeKernel>,
        id: ArtifactId<VariantOf<S::Target>>,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
    ) {
        if !self.may_defer(utilities, &bindings) {
            let loaded = self.resolve_and_load(inner, kernel.as_ref(), &id);
            // SAFETY: forwarded from the caller.
            unsafe {
                Self::dispatch_or_fail(inner, loaded, id.kernel, count, bindings, stream_id);
            }
            return;
        }
        let pending = Self::enqueue_kernel(inner, kernel, id, count, bindings, stream_id);
        // SAFETY: forwarded from the caller.
        unsafe { self.defer(pending) };
        self.resolve_if_needed(inner);
    }

    #[cold]
    fn resolve_for_write_cold(&mut self, inner: &mut S, descriptors: &[(CopyDescriptor, Bytes)]) {
        if descriptors.iter().any(|(desc, _)| self.binds(&desc.handle)) {
            self.resolve_pending(inner);
        }
    }

    /// Compiles and dispatches every waiting launch and parked waiter in arrival order.
    ///
    /// # Assumptions
    ///
    /// At least one launch is waiting in `self.launches`.
    #[cold]
    fn resolve(&mut self, inner: &mut S) {
        self.start_batch();
        // Answers the waiters in their turn, and fails those still parked should a compilation,
        // a launch or an answer panic: none waits for a batch that already ran.
        let mut waiters = WaiterAnswerer {
            waiters: &mut self.waiters,
            backend: self.backend,
        };
        inner.compile_queued();
        Self::dispatch_batch(inner, &mut self.launches, &mut waiters);
        drop(waiters);
        self.finish_batch();
    }

    /// Runs every waiting launch in arrival order, answering each waiter before the launches
    /// that arrived after it.
    fn dispatch_batch(
        inner: &mut S,
        launches: &mut VecDeque<PendingLaunchOf<S>>,
        waiters: &mut WaiterAnswerer<'_>,
    ) {
        // Only launches issued for the work under no override wait, so they run unrecorded as the
        // work's, whatever launch or override resolves them.
        let work = IssuedLaunch::unrecorded(LaunchPurpose::Work);
        // A launch leaves the backlog only as it starts to run, after the waiters before it were
        // answered, so a panic in one or in an answer leaves every later launch waiting, with
        // its bindings, for the next resolution.
        for ran in 0.. {
            waiters.answer_before(inner, ran);
            let Some(launch) = launches.pop_front() else {
                break;
            };
            let PendingLaunch {
                kernel,
                id,
                count,
                bindings,
                stream,
            } = launch;
            work.run(|| {
                let loaded = inner.load_kernel(kernel.as_kernel(), &id);
                // SAFETY: every launch in `launches` entered through `defer_or_launch` or
                // `defer`, whose caller upheld `Server::launch`'s contract, and its bindings kept
                // every buffer it names alive while it waited.
                unsafe {
                    Self::dispatch_or_fail(inner, loaded, id.kernel, count, bindings, stream);
                }
            });
        }
    }

    /// Extracts the loaded kernel or fails its declared outputs on `inner`.
    #[inline]
    fn unwrap_or_fail(
        inner: &mut S,
        loaded: Result<LoadedOf<S>, LaunchError>,
        bindings: &KernelArguments,
        stream_id: StreamId,
    ) -> Option<LoadedOf<S>> {
        match loaded {
            Ok(loaded) => Some(loaded),
            Err(error) => Self::fail_and_skip(inner, error, bindings, stream_id),
        }
    }

    /// Dispatches a loaded kernel on `inner`, or fails its declared outputs when loading failed.
    ///
    /// # Safety
    ///
    /// As [`Server::launch`](crate::server::Server::launch).
    #[inline]
    unsafe fn dispatch_or_fail(
        inner: &mut S,
        loaded: Result<LoadedOf<S>, LaunchError>,
        kernel_id: KernelId,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
    ) {
        let Some(loaded) = Self::unwrap_or_fail(inner, loaded, &bindings, stream_id) else {
            return;
        };
        // SAFETY: forwarded from the caller.
        unsafe { inner.dispatch_loaded(loaded, kernel_id, count, bindings, stream_id) };
    }

    #[cold]
    fn fail_and_skip(
        inner: &mut S,
        error: LaunchError,
        bindings: &KernelArguments,
        stream_id: StreamId,
    ) -> Option<LoadedOf<S>> {
        inner.fail_launch(error, bindings, stream_id);
        None
    }

    /// Parks a waiter behind the waiting launches, resolving immediately when the batch is due or
    /// no wakeup can be armed.
    ///
    /// # Assumptions
    ///
    /// At least one launch is waiting in `self.launches`.
    #[cold]
    fn park_for<T: Send + 'static>(
        &mut self,
        inner: &mut S,
        stream_id: StreamId,
        build: impl FnOnce(&mut HashSet<ManagedMemoryId>, AnswerSender<T>) -> ParkedWait,
    ) -> DynFut<Result<T, ServerError>> {
        let (answer, waiting) = channel::bounded(1);
        let wait = build(&mut self.bound, answer);
        let now = Instant::now();
        let deadline = self.park(stream_id, wait, now);
        if !self.resolve_if_due(inner, now)
            && deadline.is_some_and(|deadline| !self.schedule_wakeup(deadline))
        {
            // No wake reaches the runner at the deadline to answer the waiter, so the batch
            // resolves now.
            self.resolve(inner);
        }
        Box::pin(parked_answer::<S, T>(
            waiting,
            self.device_id,
            std::thread::current().id(),
            self.backend,
        ))
    }

    /// Arms a wake of the runner at `deadline`, starting the waker first when none runs.
    ///
    /// `false` when no wake was armed, because the waker did not start or its thread is gone:
    /// the next park starts a new one.
    fn schedule_wakeup(&mut self, deadline: Instant) -> bool {
        let waker = self.waker.take().or_else(|| self.start_waker());
        self.waker = waker.filter(|waker| waker.wake_at(deadline));
        self.waker.is_some()
    }

    /// A waker for this deferrer's device, or `None` when its thread could not be spawned.
    fn start_waker(&self) -> Option<RunnerWaker> {
        RunnerWaker::start(self.device_id, wake_runner::<S>)
            .inspect_err(|error| {
                log::warn!(
                    "the {} device's wakeup thread could not start ({error}); its parked calls \
                     resolve at once",
                    self.backend
                );
            })
            .ok()
    }
}

/// Answers a batch's parked waiters in their turn, and on drop fails every waiter it leaves
/// unanswered, which only a panic in the batch leaves.
struct WaiterAnswerer<'a> {
    /// The parked waiters, each recording how many launches arrived before it. Arrival Usage:
    /// each leaves from the front as it is answered, or failed on drop.
    waiters: &'a mut VecDeque<ParkedWaiter>,
    /// Backend label included in the error a failed waiter answers.
    backend: &'static str,
}

impl WaiterAnswerer<'_> {
    /// Answers every waiter that parked before launch `ran` of the batch arrived.
    pub fn answer_before<S: DeferredRunner>(&mut self, inner: &mut S, ran: usize) {
        while let Some(waiter) = self
            .waiters
            .pop_front_if(|waiter| waiter.prior_launch_count <= ran)
        {
            Self::settle(waiter, &mut *inner, S::read, S::sync, Self::check_now);
        }
    }
}

impl WaiterAnswerer<'_> {
    /// Settles `waiter` by producing its read, sync, or check answer only if the caller still
    /// awaits it.
    fn settle<C>(
        waiter: ParkedWaiter,
        ctx: C,
        read: impl FnOnce(C, Vec<CopyDescriptor>, StreamId) -> DynFut<Result<Vec<Bytes>, ServerError>>,
        sync: impl FnOnce(C, Vec<BufferBinding>, StreamId) -> DynFut<Result<(), ServerError>>,
        check: impl FnOnce(C, Vec<BufferBinding>, StreamId) -> DynFut<Result<(), ServerError>>,
    ) {
        let stream = waiter.stream;
        match waiter.wait {
            ParkedWait::Read {
                descriptors,
                answer,
            } => reply_if_open(answer, || read(ctx, descriptors, stream)),
            ParkedWait::Sync { handles, answer } => {
                reply_if_open(answer, || sync(ctx, handles, stream))
            }
            ParkedWait::Check { handles, answer } => {
                reply_if_open(answer, || check(ctx, handles, stream))
            }
        }
    }

    /// Runs `inner`'s async check and wraps an immediate outcome into a ready future.
    fn check_now<S: DeferredRunner>(
        inner: &mut S,
        handles: Vec<BufferBinding>,
        stream_id: StreamId,
    ) -> DynFut<Result<(), ServerError>> {
        match inner.check_async(handles, stream_id) {
            Ok(Some(pending)) => pending,
            Ok(None) => Box::pin(core::future::ready(Ok(()))),
            Err(err) => Box::pin(core::future::ready(Err(err))),
        }
    }
}

impl Drop for WaiterAnswerer<'_> {
    fn drop(&mut self) {
        for waiter in self.waiters.drain(..) {
            Self::settle(waiter, self.backend, fail_waiter, fail_waiter, fail_waiter);
        }
    }
}

/// Records the allocation id of every binding in `bindings` into `bound`.
fn record_bound<'a>(
    bound: &mut HashSet<ManagedMemoryId>,
    bindings: impl Iterator<Item = &'a BufferBinding>,
) {
    bound.extend(bindings.map(|binding| binding.memory.id()));
}

/// Sends a freshly built answer to `answer` only while its receiver is still awaiting it.
fn reply_if_open<T>(
    answer: AnswerSender<T>,
    produce: impl FnOnce() -> DynFut<Result<T, ServerError>>,
) {
    if answer.is_closed() {
        return;
    }
    drop(answer.try_send(produce()));
}

/// A ready future answering a batch-panic error for `backend`.
fn fail_waiter<T: Send + 'static, A>(
    backend: &'static str,
    _: A,
    _: StreamId,
) -> DynFut<Result<T, ServerError>> {
    let error = batch_panicked(backend);
    Box::pin(async { Err(error) })
}

/// Evaluates whether a launch may defer from its server, purpose, override, and peer state.
fn allows_deferral(
    server_can_defer: bool,
    purpose: LaunchPurpose,
    override_open: bool,
    has_peer: bool,
) -> bool {
    server_can_defer && purpose == LaunchPurpose::Work && !override_open && !has_peer
}

/// The dynamic cube count buffer binding, when `count` is dynamic.
fn dynamic_count(count: &CubeCount) -> Option<&BufferBinding> {
    match count {
        CubeCount::Dynamic(binding) => Some(binding),
        CubeCount::Static(..) => None,
    }
}

/// Submits one delayed resolution check to `device_id` on its existing runner, without spawning a
/// new runner if the device already shut down or was released.
fn wake_runner<S: DeferredRunner>(device_id: DeviceId) {
    let Some(handle) = DeviceHandle::<DeferredServer<S>>::try_get(device_id) else {
        return;
    };
    handle.submit(|server: &mut DeferredServer<S>| server.resolve_when_parked_due());
    handle.flush_queue();
}

/// Resolves `device_id`'s waiting launches inline, on its runner thread, for a parked call that
/// thread itself waits on: a runner that waits on a call runs no wakeup queued behind it.
///
/// Resumes the panic the resolution, or a task before it nobody waited on, raised.
fn resolve_on_runner<S: DeferredRunner>(device_id: DeviceId) {
    let Some(handle) = DeviceHandle::<DeferredServer<S>>::try_get(device_id) else {
        return;
    };
    if let Err(error) = handle.submit_blocking(|server| server.resolve_pending())
        && let Some(payload) = error.into_panic()
    {
        std::panic::resume_unwind(payload);
    }
}

/// The answer of a parked call: awaits the async channel without blocking the polling thread, and
/// answers a server-dropped error if the channel closes unanswered.
///
/// Polled on `runner`, the thread of the runner it parked on, with no answer yet, it resolves
/// the waiting launches there first: that thread runs nothing else while it waits, the wakeup at
/// the park delay included.
async fn parked_answer<S: DeferredRunner, T: Send + 'static>(
    waiting: AnswerReceiver<T>,
    device_id: DeviceId,
    runner: ThreadId,
    backend: &'static str,
) -> Result<T, ServerError> {
    let mut answered = core::pin::pin!(waiting.recv());
    let answer = core::future::poll_fn(|cx| {
        if waiting.is_empty() && std::thread::current().id() == runner {
            resolve_on_runner::<S>(device_id);
        }
        answered.as_mut().poll(cx)
    })
    .await;
    match answer {
        Ok(answer) => answer.await,
        Err(_) => Err(server_dropped(backend)),
    }
}

/// What a parked call answers once its server is gone without answering it.
fn server_dropped(backend: &'static str) -> ServerError {
    ServerError::Generic {
        reason: format!("the {backend} server was dropped while this call waited for its launches"),
        backtrace: BackTrace::capture(),
    }
}

/// What a parked call answers when a launch of its batch panicked before its turn.
fn batch_panicked(backend: &'static str) -> ServerError {
    ServerError::Generic {
        reason: format!(
            "a launch this call waited for panicked on the {backend} device thread before the \
             call's turn"
        ),
        backtrace: BackTrace::capture(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deferral::fake_runner::{Event, FakeServer, Noop, VARIANT, failing_kernel, kernel};
    use crate::kernel::KernelMetadata;
    use crate::server::{Handle, KernelResource, Server};
    use alloc::{string::ToString, sync::Arc, vec};
    use cubecl_common::device::ServiceId;
    use cubecl_environment::future::block_on;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    /// A device no test registers a service on, so a wake of it reaches nothing.
    fn device_id() -> DeviceId {
        DeviceId::new(u16::MAX, u16::MAX)
    }

    fn fake_env() -> (LaunchDeferrer<FakeServer>, FakeServer, Arc<ServerUtilities>) {
        let server = FakeServer::new(ServiceId::of::<DeferredServer<FakeServer>>(device_id()));
        let utilities = Server::utilities(&server);
        let deferrer = LaunchDeferrer::new(device_id(), "fake");
        (deferrer, server, utilities)
    }

    fn deferrer() -> LaunchDeferrer<FakeServer> {
        LaunchDeferrer::new(device_id(), "test")
    }

    fn handle() -> Handle {
        Handle::new(
            ServiceId::of::<()>(DeviceId::new(0, 0)),
            StreamId::current(),
            64,
        )
    }

    fn artifact_id(tag: u32) -> ArtifactId<u32> {
        ArtifactId {
            kernel: Noop(tag).id(),
            variant: VARIANT,
        }
    }

    fn bindings_of(buffers: &[&Handle]) -> KernelArguments {
        let mut bindings = KernelArguments::default();
        bindings.resources.extend(
            buffers
                .iter()
                .map(|handle| KernelResource::Buffer(handle.to_binding())),
        );
        bindings
    }

    fn launch(tag: u32, buffers: &[&Handle]) -> PendingLaunch<u32> {
        PendingLaunch {
            kernel: SharedKernel::from(kernel(tag)),
            id: artifact_id(tag),
            count: CubeCount::Static(tag, 1, 1),
            bindings: bindings_of(buffers),
            stream: StreamId::current(),
        }
    }

    fn empty_wait() -> ParkedWait {
        let (answer, _) = channel::bounded(1);
        ParkedWait::Sync {
            handles: Vec::new(),
            answer,
        }
    }

    /// A deferrer whose last resolution parked `streams`.
    fn expecting(streams: &[StreamId]) -> LaunchDeferrer<FakeServer> {
        let mut deferrer = deferrer();
        let now = Instant::now();
        for stream in streams {
            deferrer.park(*stream, empty_wait(), now);
        }
        deferrer.start_batch();
        deferrer.waiters.clear();
        deferrer.finish_batch();
        deferrer
    }

    fn stream(value: u64) -> StreamId {
        StreamId { value }
    }

    /// Runs `f` as an unrecorded work launch, matching how client calls arrive on the runner
    /// thread and isolating the test from process-wide overrides in sibling tests.
    fn as_work<R>(f: impl FnOnce() -> R) -> R {
        IssuedLaunch::unrecorded(LaunchPurpose::Work).run(f)
    }

    fn push_launch(deferrer: &mut LaunchDeferrer<FakeServer>, launch: PendingLaunch<u32>) {
        // SAFETY: the fake server dispatches nothing to a device.
        unsafe { deferrer.defer(launch) };
    }

    #[allow(clippy::too_many_arguments)]
    fn run_launch(
        deferrer: &mut LaunchDeferrer<FakeServer>,
        server: &mut FakeServer,
        utilities: &ServerUtilities,
        kernel: Box<dyn CubeKernel>,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
        launch_mode: LaunchMode,
    ) {
        // SAFETY: the fake server dispatches nothing to a device.
        unsafe {
            deferrer.defer_or_launch(
                server,
                utilities,
                kernel,
                count,
                bindings,
                stream_id,
                launch_mode,
            );
        }
    }

    fn issue_execute(
        deferrer: &mut LaunchDeferrer<FakeServer>,
        server: &mut FakeServer,
        utilities: &ServerUtilities,
        tag: u32,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
    ) {
        run_launch(
            deferrer,
            server,
            utilities,
            kernel(tag),
            count,
            bindings,
            stream_id,
            LaunchMode::Execute,
        );
    }

    /// Issues launch `tag` over `CubeCount::Static(tag, 1, 1)` with no bindings on `stream_id`.
    fn issue(
        deferrer: &mut LaunchDeferrer<FakeServer>,
        server: &mut FakeServer,
        utilities: &ServerUtilities,
        tag: u32,
        stream_id: StreamId,
    ) {
        issue_execute(
            deferrer,
            server,
            utilities,
            tag,
            CubeCount::Static(tag, 1, 1),
            KernelArguments::default(),
            stream_id,
        );
    }

    fn work_launch(tag: u32) -> Event {
        Event::Launch(tag, LaunchPurpose::Work, false)
    }

    #[test]
    fn a_resolved_batch_leaves_it_empty() {
        let (mut deferrer, mut server, _) = fake_env();
        let buffer = handle();
        push_launch(&mut deferrer, launch(1, &[&buffer]));

        deferrer.resolve_pending(&mut server);

        assert!(deferrer.launches.is_empty());
        assert!(!deferrer.binds(&buffer.to_binding()));
    }

    #[test]
    fn binds_another_view_of_the_same_allocation() {
        let buffer = handle();
        let mut deferrer = deferrer();
        push_launch(&mut deferrer, launch(0, &[&buffer]));

        let view = buffer.clone().offset_start(16).to_binding();

        assert!(deferrer.binds(&view));
    }

    #[test]
    fn due_once_every_expected_stream_parked() {
        let mut deferrer = expecting(&[stream(1), stream(2)]);
        let now = Instant::now();
        deferrer.park(stream(1), empty_wait(), now);
        deferrer.park(stream(2), empty_wait(), now);

        assert!(deferrer.due(now));
    }

    #[test]
    fn waits_for_an_expected_stream_missing() {
        let mut deferrer = expecting(&[stream(1), stream(2)]);
        let now = Instant::now();
        deferrer.park(stream(1), empty_wait(), now);

        assert!(!deferrer.due(now));
    }

    #[test]
    fn first_batch_with_no_expected_streams_waits_for_park_delay() {
        let mut deferrer = deferrer();
        let now = Instant::now();
        deferrer.park(stream(1), empty_wait(), now);
        deferrer.park(stream(2), empty_wait(), now);

        assert!(!deferrer.due(now));
        assert!(deferrer.due(now + PARK_DELAY));
    }

    #[test]
    fn single_expected_stream_waits_for_park_delay() {
        let mut deferrer = expecting(&[stream(1)]);
        let now = Instant::now();
        deferrer.park(stream(1), empty_wait(), now);

        assert!(!deferrer.due(now));
        assert!(deferrer.due(now + PARK_DELAY));
    }

    #[test]
    fn the_delay_drops_a_quiet_stream() {
        let mut deferrer = expecting(&[stream(1), stream(2), stream(3)]);
        let now = Instant::now();
        deferrer.park(stream(1), empty_wait(), now);
        deferrer.park(stream(2), empty_wait(), now);
        assert!(deferrer.due(now + PARK_DELAY));

        deferrer.start_batch();
        deferrer.waiters.clear();
        deferrer.finish_batch();
        deferrer.park(stream(1), empty_wait(), now);
        deferrer.park(stream(2), empty_wait(), now);

        assert!(deferrer.due(now));
    }

    #[test]
    fn forced_resolution_without_parked_waiters_preserves_expected_streams() {
        let (mut deferrer, mut server, _) = fake_env();
        let now = Instant::now();
        deferrer.expected.extend([stream(2), stream(3)]);
        let mut pending = launch(1, &[]);
        pending.stream = stream(1);
        push_launch(&mut deferrer, pending);

        deferrer.resolve_pending(&mut server);

        deferrer.park(stream(2), empty_wait(), now);
        deferrer.park(stream(3), empty_wait(), now);
        assert!(deferrer.due(now));
    }

    #[test]
    fn a_new_stream_joins_the_batch() {
        let mut deferrer = expecting(&[stream(1), stream(2)]);
        let now = Instant::now();
        let mut pending = launch(1, &[]);
        pending.stream = stream(3);
        push_launch(&mut deferrer, pending);
        deferrer.park(stream(1), empty_wait(), now);
        deferrer.park(stream(2), empty_wait(), now);
        assert!(!deferrer.due(now));

        deferrer.park(stream(3), empty_wait(), now);

        assert!(deferrer.due(now));
    }

    #[test]
    fn concurrent_streams_join_the_first_batch_within_park_delay() {
        let (mut deferrer, mut server, utilities) = fake_env();
        let (read_s1, read_s2) = as_work(|| {
            issue(&mut deferrer, &mut server, &utilities, 1, stream(1));
            let read_s1 = deferrer.read(&mut server, Vec::new(), stream(1));
            assert!(server.events.is_empty());
            assert_eq!(server.compile_queued_count, 0);

            issue(&mut deferrer, &mut server, &utilities, 2, stream(2));
            let read_s2 = deferrer.read(&mut server, Vec::new(), stream(2));
            assert!(server.events.is_empty());
            assert_eq!(server.compile_queued_count, 0);
            (read_s1, read_s2)
        });

        deferrer.first_parked = Some(Instant::now() - PARK_DELAY);
        deferrer.resolve_when_parked_due(&mut server);

        assert_eq!(server.compile_queued_count, 1);
        assert_eq!(
            server.events,
            [
                work_launch(1),
                Event::Read(stream(1)),
                work_launch(2),
                Event::Read(stream(2)),
            ]
        );
        block_on(read_s1).expect("first stream read should succeed");
        block_on(read_s2).expect("second stream read should succeed");
    }

    #[test]
    fn a_parked_read_binds_its_buffers() {
        let (mut deferrer, mut server, utilities) = fake_env();
        let first = handle();
        let second = handle();
        let _read = as_work(|| {
            issue(&mut deferrer, &mut server, &utilities, 1, stream(1));
            deferrer.expected.insert(stream(2));
            deferrer.read(
                &mut server,
                vec![
                    CopyDescriptor::new(first.to_binding(), [4].into(), [1].into(), 1),
                    CopyDescriptor::new(second.to_binding(), [4].into(), [1].into(), 1),
                ],
                stream(1),
            )
        });

        assert!(deferrer.binds(&first.to_binding()));
        assert!(deferrer.binds(&second.to_binding()));
    }

    #[test]
    fn a_parked_sync_binds_its_handles() {
        let (mut deferrer, mut server, utilities) = fake_env();
        let first = handle();
        let second = handle();
        let _sync = as_work(|| {
            issue(&mut deferrer, &mut server, &utilities, 1, stream(1));
            deferrer.expected.insert(stream(2));
            deferrer.sync(
                &mut server,
                vec![first.to_binding(), second.to_binding()],
                stream(1),
            )
        });

        assert!(deferrer.binds(&first.to_binding()));
        assert!(deferrer.binds(&second.to_binding()));
    }

    #[test]
    fn loaded_kernel_with_empty_backlog_runs_immediately_without_tracking_stream() {
        let (mut deferrer, mut server, utilities) = fake_env();
        as_work(|| {
            server
                .load_kernel(&Noop(1), &artifact_id(1))
                .expect("the fake kernel should load");
            issue(&mut deferrer, &mut server, &utilities, 1, stream(1));
        });

        assert_eq!(server.events, [work_launch(1)]);
        assert_eq!(server.compile_queued_count, 0);
        assert!(deferrer.launched.is_empty());
    }

    #[test]
    fn unloaded_kernel_defers_and_compiles_on_resolve() {
        let (mut deferrer, mut server, utilities) = fake_env();
        as_work(|| {
            server
                .load_kernel(&Noop(2), &artifact_id(2))
                .expect("the fake kernel should load");
            issue(&mut deferrer, &mut server, &utilities, 1, stream(1));
            issue(&mut deferrer, &mut server, &utilities, 2, stream(1));
        });
        assert!(server.events.is_empty());

        deferrer.resolve_pending(&mut server);

        assert_eq!(server.compile_queued_count, 1);
        assert_eq!(server.events, [work_launch(1), work_launch(2)]);
    }

    #[test]
    fn resolve_pending_on_empty_backlog_is_a_no_op() {
        let (mut deferrer, mut server, _) = fake_env();

        deferrer.resolve_pending(&mut server);

        assert_eq!(server.compile_queued_count, 0);
        assert!(server.events.is_empty());
    }

    #[test]
    fn launch_resolves_when_queued_compilations_reach_bound() {
        let (mut deferrer, mut server, utilities) = fake_env();
        let bound = deferrer.compile_bound(server.kernels().queue_state());
        as_work(|| {
            for tag in 1..bound as u32 {
                issue(&mut deferrer, &mut server, &utilities, tag, stream(1));
            }
            assert!(server.events.is_empty());

            issue(
                &mut deferrer,
                &mut server,
                &utilities,
                bound as u32,
                stream(1),
            );
        });

        assert_eq!(server.events.len(), bound);
        assert_eq!(server.compile_queued_count, 1);
        assert!(deferrer.launches.is_empty());
    }

    #[test]
    fn waiting_launches_resolve_at_launch_safety_cap() {
        let (mut deferrer, mut server, utilities) = fake_env();
        let launch_bound = deferrer.launch_bound(server.kernels().queue_state());
        as_work(|| {
            server
                .load_kernel(&Noop(2), &artifact_id(2))
                .expect("the warm kernel should load");
            issue(&mut deferrer, &mut server, &utilities, 1, stream(1));
            for _ in 1..launch_bound - 1 {
                issue(&mut deferrer, &mut server, &utilities, 2, stream(1));
            }
            assert!(server.events.is_empty());
            assert_eq!(server.kernels().queue_state().queued_count, 1);
            assert_eq!(server.compile_queued_count, 0);

            issue(&mut deferrer, &mut server, &utilities, 2, stream(1));
        });

        assert_eq!(server.events.len(), launch_bound);
        assert_eq!(server.compile_queued_count, 1);
        assert!(deferrer.launches.is_empty());
    }

    #[test]
    fn compile_bound_scales_with_loader_parallelism() {
        let (deferrer, mut server, _) = fake_env();
        server.kernels().set_parallelism_count(4);
        assert_eq!(
            deferrer.compile_bound(server.kernels().queue_state()),
            MIN_PENDING_COMPILE_COUNT
        );

        server.kernels().set_parallelism_count(32);
        assert_eq!(deferrer.compile_bound(server.kernels().queue_state()), 32);

        server.kernels().set_parallelism_count(96);
        assert_eq!(deferrer.compile_bound(server.kernels().queue_state()), 96);
    }

    #[test]
    fn launch_bound_scales_with_compile_bound() {
        let (deferrer, mut server, _) = fake_env();
        server.kernels().set_parallelism_count(32);
        assert_eq!(
            deferrer.launch_bound(server.kernels().queue_state()),
            MAX_PENDING_LAUNCH_COUNT
        );

        server.kernels().set_parallelism_count(96);
        assert_eq!(deferrer.launch_bound(server.kernels().queue_state()), 192);

        server.kernels().set_parallelism_count(usize::MAX);
        assert_eq!(
            deferrer.launch_bound(server.kernels().queue_state()),
            usize::MAX
        );
    }

    #[test]
    fn compile_bound_scales_with_expected_streams() {
        let (mut deferrer, mut server, _) = fake_env();
        server.kernels().set_parallelism_count(4);
        deferrer.expected.extend((1..=24).map(stream));

        assert_eq!(deferrer.compile_bound(server.kernels().queue_state()), 24);
    }

    #[test]
    fn open_profile_window_prevents_deferral_until_closed() {
        let (mut deferrer, mut server, utilities) = fake_env();
        let opened = server.start_profile(stream(1));
        deferrer.record_profile_open(&opened);
        let token = opened.unwrap();

        as_work(|| issue(&mut deferrer, &mut server, &utilities, 1, stream(1)));
        assert_eq!(server.events, [work_launch(1)]);

        deferrer.record_profile_close(token);
        as_work(|| issue(&mut deferrer, &mut server, &utilities, 2, stream(1)));
        assert_eq!(server.events.len(), 1);
    }

    #[test]
    fn closing_a_profile_twice_closes_it_once() {
        let (mut deferrer, mut server, utilities) = fake_env();
        let first = server.start_profile(stream(1));
        let second = server.start_profile(stream(1));
        deferrer.record_profile_open(&first);
        deferrer.record_profile_open(&second);
        let first = first.unwrap();

        deferrer.record_profile_close(first);
        deferrer.record_profile_close(first);
        as_work(|| issue(&mut deferrer, &mut server, &utilities, 1, stream(1)));

        assert_eq!(
            server.events,
            [work_launch(1)],
            "the second window is still open, so the launch should run on arrival"
        );
    }

    #[test]
    fn active_graph_capture_prevents_deferral() {
        let (mut deferrer, mut server, utilities) = fake_env();
        let mut capture = server.captures.stream();
        capture.prepare(stream(1)).expect("prepare should succeed");

        as_work(|| issue(&mut deferrer, &mut server, &utilities, 1, stream(2)));

        assert_eq!(server.events, [work_launch(1)]);
        drop(capture);
    }

    #[test]
    fn non_execute_launch_mode_resolves_pending_before_forwarding() {
        let (mut deferrer, mut server, utilities) = fake_env();
        as_work(|| {
            issue(&mut deferrer, &mut server, &utilities, 1, stream(1));
            run_launch(
                &mut deferrer,
                &mut server,
                &utilities,
                kernel(2),
                CubeCount::Static(2, 1, 1),
                KernelArguments::default(),
                stream(1),
                LaunchMode::Queue,
            );
        });

        assert_eq!(
            server.events,
            [work_launch(1), Event::NonExecute(LaunchMode::Queue)]
        );
    }

    #[test]
    fn race_launch_resolves_pending_with_unrecorded_work_purpose() {
        let (mut deferrer, mut server, utilities) = fake_env();
        as_work(|| issue(&mut deferrer, &mut server, &utilities, 1, stream(1)));

        IssuedLaunch::unrecorded(LaunchPurpose::Race).run(|| {
            issue(&mut deferrer, &mut server, &utilities, 2, stream(2));
        });

        assert_eq!(
            server.events,
            [work_launch(1), Event::Launch(2, LaunchPurpose::Race, false),]
        );
    }

    #[test]
    fn allows_deferral_rejects_provisional_purpose() {
        assert!(!allows_deferral(
            true,
            LaunchPurpose::Provisional,
            false,
            false
        ));
    }

    #[test]
    fn allows_deferral_rejects_open_override() {
        assert!(!allows_deferral(true, LaunchPurpose::Work, true, false));
    }

    #[test]
    fn allows_deferral_rejects_peer_bindings() {
        assert!(!allows_deferral(true, LaunchPurpose::Work, false, true));
    }

    #[test]
    fn resolve_for_write_ignores_unrelated_buffer() {
        let (mut deferrer, mut server, utilities) = fake_env();
        let bound = handle();
        let unrelated = handle();

        as_work(|| {
            issue_execute(
                &mut deferrer,
                &mut server,
                &utilities,
                1,
                CubeCount::Static(1, 1, 1),
                bindings_of(&[&bound]),
                stream(1),
            );
        });

        let desc = CopyDescriptor::new(unrelated.to_binding(), [4].into(), [1].into(), 1);
        deferrer.resolve_for_write(&mut server, &[(desc, Bytes::from_bytes_vec(vec![0; 4]))]);
        assert!(server.events.is_empty());
    }

    #[test]
    fn resolve_for_write_resolves_bound_buffer() {
        let (mut deferrer, mut server, utilities) = fake_env();
        let bound = handle();

        as_work(|| {
            issue_execute(
                &mut deferrer,
                &mut server,
                &utilities,
                1,
                CubeCount::Static(1, 1, 1),
                bindings_of(&[&bound]),
                stream(1),
            );
        });

        let desc = CopyDescriptor::new(bound.to_binding(), [4].into(), [1].into(), 1);
        deferrer.resolve_for_write(&mut server, &[(desc, Bytes::from_bytes_vec(vec![0; 4]))]);
        assert_eq!(server.events, [work_launch(1)]);
    }

    #[test]
    fn resolve_for_write_resolves_dynamic_count_buffer() {
        let (mut deferrer, mut server, utilities) = fake_env();
        let count_buffer = handle();
        as_work(|| {
            issue_execute(
                &mut deferrer,
                &mut server,
                &utilities,
                1,
                CubeCount::Dynamic(count_buffer.to_binding()),
                KernelArguments::default(),
                stream(1),
            );
        });

        let desc = CopyDescriptor::new(count_buffer.to_binding(), [4].into(), [1].into(), 1);
        deferrer.resolve_for_write(&mut server, &[(desc, Bytes::from_bytes_vec(vec![0; 4]))]);

        assert_eq!(server.events, [work_launch(u32::MAX)]);
    }

    #[test]
    fn read_runs_immediately_when_backlog_empty() {
        let (mut deferrer, mut server, _) = fake_env();
        let read_fut = deferrer.read(&mut server, Vec::new(), stream(1));

        block_on(read_fut).expect("read on empty backlog should run immediately");
        assert_eq!(server.events, [Event::Read(stream(1))]);
    }

    #[test]
    fn sync_runs_immediately_when_backlog_empty() {
        let (mut deferrer, mut server, _) = fake_env();
        let sync_fut = deferrer.sync(&mut server, Vec::new(), stream(1));

        block_on(sync_fut).expect("sync on empty backlog should run immediately");
        assert_eq!(server.events, [Event::Sync(stream(1))]);
    }

    #[test]
    fn dropped_parked_read_skips_device_read_on_resolve() {
        let (mut deferrer, mut server, utilities) = fake_env();
        as_work(|| {
            issue(&mut deferrer, &mut server, &utilities, 1, stream(1));
            deferrer.expected.insert(stream(2));
            let dropped_read = deferrer.read(&mut server, Vec::new(), stream(1));
            drop(dropped_read);
        });

        deferrer.resolve_pending(&mut server);

        assert_eq!(server.events, [work_launch(1)]);
    }

    #[test]
    fn parked_waiter_between_launches_answers_before_later_launch() {
        let (mut deferrer, mut server, utilities) = fake_env();
        let (read_s1, sync_s2) = as_work(|| {
            issue(&mut deferrer, &mut server, &utilities, 1, stream(1));
            // Make both streams expected so stream 1's read parks until stream 2 also parks.
            deferrer.expected.extend([stream(1), stream(2)]);
            let read_s1 = deferrer.read(&mut server, Vec::new(), stream(1));
            assert!(server.events.is_empty());

            issue(&mut deferrer, &mut server, &utilities, 2, stream(2));
            let sync_s2 = deferrer.sync(&mut server, Vec::new(), stream(2));
            (read_s1, sync_s2)
        });

        assert_eq!(
            server.events,
            [
                work_launch(1),
                Event::Read(stream(1)),
                work_launch(2),
                Event::Sync(stream(2)),
            ]
        );
        block_on(read_s1).expect("parked read should succeed");
        block_on(sync_s2).expect("parked sync should succeed");
    }

    #[test]
    fn resolve_when_parked_due_waits_until_delay_then_resolves() {
        let (mut deferrer, mut server, utilities) = fake_env();
        let read_s1 = as_work(|| {
            issue(&mut deferrer, &mut server, &utilities, 1, stream(1));
            deferrer.expected.insert(stream(2));
            deferrer.read(&mut server, Vec::new(), stream(1))
        });

        deferrer.resolve_when_parked_due(&mut server);
        assert!(server.events.is_empty());

        deferrer.first_parked = Some(Instant::now() - PARK_DELAY);
        deferrer.resolve_when_parked_due(&mut server);

        assert_eq!(server.events, [work_launch(1), Event::Read(stream(1))]);
        block_on(read_s1).expect("due parked read should succeed");
    }

    #[test]
    fn a_park_with_no_waker_resolves_at_once() {
        let (mut deferrer, mut server, utilities) = fake_env();
        deferrer.waker = Some(RunnerWaker::stopped());
        let read = as_work(|| {
            issue(&mut deferrer, &mut server, &utilities, 1, stream(1));
            deferrer.expected.insert(stream(2));
            deferrer.read(&mut server, Vec::new(), stream(1))
        });

        assert_eq!(server.events, [work_launch(1), Event::Read(stream(1))]);
        assert!(
            deferrer.waker.is_none(),
            "the next park should start a new waker"
        );
        block_on(read).expect("a read resolved at once should succeed");
    }

    #[test]
    fn a_panicking_launch_leaves_the_later_launches_waiting() {
        let (mut deferrer, mut server, utilities) = fake_env();
        let later = handle();
        as_work(|| {
            issue(&mut deferrer, &mut server, &utilities, 1, stream(1));
            issue(&mut deferrer, &mut server, &utilities, 2, stream(1));
            issue_execute(
                &mut deferrer,
                &mut server,
                &utilities,
                3,
                CubeCount::Static(3, 1, 1),
                bindings_of(&[&later]),
                stream(1),
            );
        });
        server.panicking = Some(2);

        let resolved = catch_unwind(AssertUnwindSafe(|| deferrer.resolve_pending(&mut server)));

        assert!(resolved.is_err(), "launch 2 should panic");
        assert_eq!(server.events, [work_launch(1)]);
        assert_eq!(deferrer.launches.len(), 1, "launch 3 should still wait");
        assert!(deferrer.binds(&later.to_binding()));

        server.panicking = None;
        deferrer.resolve_pending(&mut server);
        assert_eq!(server.events, [work_launch(1), work_launch(3)]);
    }

    #[test]
    fn a_panicking_launch_fails_the_waiters_after_it() {
        let (mut deferrer, mut server, utilities) = fake_env();
        let (before, after) = as_work(|| {
            issue(&mut deferrer, &mut server, &utilities, 1, stream(1));
            deferrer.expected.insert(stream(2));
            let before = deferrer.read(&mut server, Vec::new(), stream(1));
            issue(&mut deferrer, &mut server, &utilities, 2, stream(1));
            let after = deferrer.sync(&mut server, Vec::new(), stream(1));
            (before, after)
        });
        server.panicking = Some(2);

        let resolved = catch_unwind(AssertUnwindSafe(|| deferrer.resolve_pending(&mut server)));

        assert!(resolved.is_err(), "launch 2 should panic");
        block_on(before).expect("the read parked before the panic should be answered");
        block_on(after).expect_err("the sync parked after the panic should answer an error");
    }

    #[test]
    fn a_panicking_answer_leaves_the_next_launch_waiting() {
        let (mut deferrer, mut server, utilities) = fake_env();
        let read = as_work(|| {
            issue(&mut deferrer, &mut server, &utilities, 1, stream(1));
            deferrer.expected.insert(stream(2));
            let read = deferrer.read(&mut server, Vec::new(), stream(1));
            issue(&mut deferrer, &mut server, &utilities, 2, stream(1));
            read
        });
        server.panicking_read = true;

        let resolved = catch_unwind(AssertUnwindSafe(|| deferrer.resolve_pending(&mut server)));

        assert!(resolved.is_err(), "the read should panic");
        assert_eq!(server.events, [work_launch(1)]);
        assert_eq!(deferrer.launches.len(), 1, "launch 2 should still wait");
        drop(read);

        server.panicking_read = false;
        deferrer.resolve_pending(&mut server);
        assert_eq!(server.events, [work_launch(1), work_launch(2)]);
    }

    #[test]
    fn dropping_server_fails_parked_waiter_with_backend_name() {
        let (sender, receiver) = channel::bounded::<DynFut<Result<(), ServerError>>>(1);
        drop(sender);
        let err = block_on(parked_answer::<FakeServer, ()>(
            receiver,
            device_id(),
            std::thread::current().id(),
            "cuda",
        ))
        .expect_err("a dropped server should fail parked waiters");

        assert!(
            err.to_string().contains("cuda"),
            "error should name the backend: {err}"
        );
    }

    #[test]
    fn deferred_failing_kernel_fails_declared_outputs_and_continues_batch() {
        let (mut deferrer, mut server, utilities) = fake_env();
        let output = handle();
        as_work(|| {
            run_launch(
                &mut deferrer,
                &mut server,
                &utilities,
                failing_kernel(),
                CubeCount::Static(1, 1, 1),
                bindings_of(&[&output]),
                stream(1),
                LaunchMode::Execute,
            );
            issue(&mut deferrer, &mut server, &utilities, 2, stream(1));
        });
        assert!(server.events.is_empty());

        deferrer.resolve_pending(&mut server);

        assert_eq!(
            server.events,
            [
                Event::Failed(vec![output.to_binding().memory.id()]),
                work_launch(2),
            ]
        );
    }

    #[test]
    fn failed_profile_open_does_not_disable_deferral() {
        let (mut deferrer, mut server, utilities) = fake_env();
        let failed: Result<ProfilingToken, ServerError> = Err(ServerError::Generic {
            reason: "profile refused".into(),
            backtrace: BackTrace::capture(),
        });
        deferrer.record_profile_open(&failed);

        as_work(|| issue(&mut deferrer, &mut server, &utilities, 1, stream(1)));

        assert!(
            server.events.is_empty(),
            "a failed profile open should not prevent deferral"
        );
    }

    #[test]
    fn resolve_for_write_on_empty_backlog_is_a_no_op() {
        let (mut deferrer, mut server, _) = fake_env();
        let buffer = handle();
        let desc = CopyDescriptor::new(buffer.to_binding(), [4].into(), [1].into(), 1);

        deferrer.resolve_for_write(&mut server, &[(desc, Bytes::from_bytes_vec(vec![0; 4]))]);

        assert_eq!(server.compile_queued_count, 0);
        assert!(server.events.is_empty());
    }

    #[test]
    fn resolve_for_write_stays_a_no_op_after_panic_on_last_launch() {
        let (mut deferrer, mut server, utilities) = fake_env();
        let buffer = handle();
        as_work(|| {
            issue_execute(
                &mut deferrer,
                &mut server,
                &utilities,
                1,
                CubeCount::Static(1, 1, 1),
                bindings_of(&[&buffer]),
                stream(1),
            );
        });
        server.panicking = Some(1);
        let resolved = catch_unwind(AssertUnwindSafe(|| deferrer.resolve_pending(&mut server)));
        assert!(resolved.is_err(), "launch 1 should panic");
        assert!(deferrer.launches.is_empty());
        assert!(
            deferrer.binds(&buffer.to_binding()),
            "unwind should leave bound stale when finish_batch did not run"
        );

        let compiles_before = server.compile_queued_count;
        let desc = CopyDescriptor::new(buffer.to_binding(), [4].into(), [1].into(), 1);
        deferrer.resolve_for_write(&mut server, &[(desc, Bytes::from_bytes_vec(vec![0; 4]))]);

        assert_eq!(server.compile_queued_count, compiles_before);
        assert!(server.events.is_empty());
    }

    #[test]
    fn check_async_runs_immediately_when_backlog_empty() {
        let (mut deferrer, mut server, _) = fake_env();
        let buffer = handle();

        let pending = deferrer
            .check_async(&mut server, vec![buffer.to_binding()], stream(1))
            .expect("check on empty backlog should succeed");

        assert!(pending.is_none());
        assert_eq!(server.events, [Event::Check(stream(1))]);
    }

    #[test]
    fn a_parked_check_binds_its_handles() {
        let (mut deferrer, mut server, utilities) = fake_env();
        let first = handle();
        let second = handle();
        let _check = as_work(|| {
            issue(&mut deferrer, &mut server, &utilities, 1, stream(1));
            deferrer.expected.insert(stream(2));
            deferrer
                .check_async(
                    &mut server,
                    vec![first.to_binding(), second.to_binding()],
                    stream(1),
                )
                .expect("parking check should succeed")
        });

        assert!(deferrer.binds(&first.to_binding()));
        assert!(deferrer.binds(&second.to_binding()));
    }

    #[test]
    fn dropped_parked_check_skips_device_check_on_resolve() {
        let (mut deferrer, mut server, utilities) = fake_env();
        as_work(|| {
            issue(&mut deferrer, &mut server, &utilities, 1, stream(1));
            deferrer.expected.insert(stream(2));
            let dropped_check = deferrer
                .check_async(&mut server, Vec::new(), stream(1))
                .expect("parking check should succeed");
            drop(dropped_check);
        });

        deferrer.resolve_pending(&mut server);

        assert_eq!(server.events, [work_launch(1)]);
    }

    #[test]
    fn parked_check_surfaces_deferred_compilation_failure() {
        let (mut deferrer, mut server, utilities) = fake_env();
        let output = handle();
        let checked = as_work(|| {
            run_launch(
                &mut deferrer,
                &mut server,
                &utilities,
                failing_kernel(),
                CubeCount::Static(1, 1, 1),
                bindings_of(&[&output]),
                stream(1),
                LaunchMode::Execute,
            );
            deferrer.expected.insert(stream(2));
            deferrer
                .check_async(&mut server, vec![output.to_binding()], stream(1))
                .expect("parking check should not fail before resolution")
                .expect("check should park while stream 2 is expected")
        });
        assert!(server.events.is_empty());

        deferrer.resolve_pending(&mut server);

        assert_eq!(
            server.events,
            [
                Event::Failed(vec![output.to_binding().memory.id()]),
                Event::Check(stream(1)),
            ]
        );
        block_on(checked).expect_err("parked check should report the failed launch on its output");
    }

    #[test]
    fn parked_check_between_launches_batches_and_answers_in_order() {
        let (mut deferrer, mut server, utilities) = fake_env();
        let (check_s1, check_s2) = as_work(|| {
            issue(&mut deferrer, &mut server, &utilities, 1, stream(1));
            deferrer.expected.insert(stream(1));
            deferrer.expected.insert(stream(2));
            let check_s1 = deferrer
                .check_async(&mut server, Vec::new(), stream(1))
                .expect("parking check should succeed")
                .expect("stream 1 check should park");
            assert!(server.events.is_empty());

            issue(&mut deferrer, &mut server, &utilities, 2, stream(2));
            let check_s2 = deferrer
                .check_async(&mut server, Vec::new(), stream(2))
                .expect("check resolving batch should succeed")
                .expect("stream 2 check should return parked future");
            (check_s1, check_s2)
        });

        assert_eq!(server.compile_queued_count, 1);
        assert_eq!(
            server.events,
            [
                work_launch(1),
                Event::Check(stream(1)),
                work_launch(2),
                Event::Check(stream(2)),
            ]
        );
        block_on(check_s1).expect("stream 1 parked check should succeed");
        block_on(check_s2).expect("stream 2 parked check should succeed");
    }

    #[test]
    fn a_panicking_launch_fails_a_parked_check_after_it() {
        let (mut deferrer, mut server, utilities) = fake_env();
        let after = as_work(|| {
            issue(&mut deferrer, &mut server, &utilities, 1, stream(1));
            deferrer.expected.insert(stream(2));
            deferrer
                .check_async(&mut server, Vec::new(), stream(1))
                .expect("parking check should succeed")
                .expect("check should park")
        });
        server.panicking = Some(1);

        let resolved = catch_unwind(AssertUnwindSafe(|| deferrer.resolve_pending(&mut server)));

        assert!(resolved.is_err(), "launch 1 should panic");
        block_on(after).expect_err("the check parked after the panic should answer an error");
    }
}
