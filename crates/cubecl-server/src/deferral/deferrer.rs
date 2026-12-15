//! Crate-private state machine and batch coordinator for cross-stream deferred JIT compilation.

use alloc::{boxed::Box, format, vec::Vec};
use core::cmp::Reverse;
use core::time::Duration;
use std::collections::BinaryHeap;
use std::sync::OnceLock;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::Instant;

use cubecl_common::bytes::Bytes;
use cubecl_common::device::DeviceId;
use cubecl_common::device_handle::DeviceHandle;
use cubecl_common::profile::ProfileDuration;
use cubecl_environment::backtrace::BackTrace;
use cubecl_environment::collections::HashSet;
use cubecl_environment::future::channel::{self, Receiver, Sender};
use cubecl_environment::{future::DynFut, stream::StreamId};

use super::{
    Backlog, DeferredRunner, DeferredServer, MAX_PENDING_LAUNCH_COUNT, PARK_DELAY, ParkedWait,
    ParkedWaiter, PendingLaunch, SharedKernel,
};
use crate::compiler::ArtifactId;
use crate::execution::{IssuedLaunch, LaunchMode, LaunchPurpose, StatisticsRecorder};
use crate::kernel::CubeKernel;
use crate::memory_management::{ManagedMemoryHandle, ManagedMemoryId};
use crate::server::{
    BufferBinding, CopyDescriptor, CubeCount, KernelArguments, ProfileError, ProfilingToken,
    ServerError, ServerUtilities,
};

/// Keeps launches waiting for their kernels, and reads and syncs parked behind them, in arrival
/// order, and coordinates parallel batch compilation across streams.
///
/// # Assumptions
///
/// Accessed exclusively on the server's serialized runner thread; `device_id` names the owning
/// [`DeferredServer`]'s registered `DeviceService`.
///
/// # Guarantees
///
/// - Waiting launches run in arrival order with unrecorded [`LaunchPurpose::Work`], and each
///   parked waiter is answered before every launch that arrived after it.
/// - [`binds`](Self::binds) is true for every allocation bound by a waiting launch (local buffers,
///   tensor maps, and dynamic cube count buffers) or by a parked waiter, regardless of slice
///   offset.
/// - [`due`](Self::due) is true once every stream the last resolution parked and every stream that
///   deferred a launch since has a parked waiter, or once [`PARK_DELAY`] has elapsed since the
///   first waiter parked.
#[derive(Debug)]
pub struct LaunchDeferrer<V> {
    /// Device id for parked-waiter timeout wakeups.
    device_id: DeviceId,
    /// Backend label included in drop diagnostics.
    backend: &'static str,
    /// Number of currently open profiling windows on the owning server.
    open_profile_count: usize,
    /// The waiting launches. Arrival Usage: drained in the order they arrived.
    launches: Vec<PendingLaunch<V>>,
    /// The parked waiters, each with how many launches arrived before it. Arrival Usage: drained
    /// in the order they parked.
    waiters: Vec<(usize, ParkedWaiter)>,
    /// The allocations the waiting launches and waiters bind. Membership Usage: asked whether a
    /// binding's allocation is among them.
    bound: HashSet<ManagedMemoryId>,
    /// When the first waiter parked, while one is parked.
    first_parked: Option<Instant>,
    /// The streams that parked in the last resolution, which this batch waits for. Membership
    /// Usage.
    expected: HashSet<StreamId>,
    /// The streams that deferred a launch since the last resolution, which this batch also waits
    /// for. Membership Usage.
    launched: HashSet<StreamId>,
    /// The streams with a parked waiter. Membership Usage.
    parked_streams: HashSet<StreamId>,
    /// Scratch Usage: the launches one resolution runs, kept for its capacity.
    resolving: Vec<PendingLaunch<V>>,
    /// Scratch Usage: the waiters one resolution answers, kept for its capacity.
    answering: Vec<(usize, ParkedWaiter)>,
}

impl<V> LaunchDeferrer<V> {
    /// An empty deferrer bound to `device_id` and `backend`.
    pub fn new(device_id: DeviceId, backend: &'static str) -> Self {
        Self {
            device_id,
            backend,
            open_profile_count: 0,
            launches: Vec::new(),
            waiters: Vec::new(),
            bound: HashSet::new(),
            first_parked: None,
            expected: HashSet::new(),
            launched: HashSet::new(),
            parked_streams: HashSet::new(),
            resolving: Vec::new(),
            answering: Vec::new(),
        }
    }

    /// Records the outcome of `start_profile` or `start_profile_at_launch`.
    #[inline]
    pub fn record_profile_open(&mut self, result: &Result<ProfilingToken, ServerError>) {
        if result.is_ok() {
            self.open_profile_count += 1;
        }
    }

    /// Records the outcome of `end_profile`.
    #[inline]
    pub fn record_profile_close(&mut self, result: &Result<ProfileDuration, ProfileError>) {
        if !matches!(result, Err(ProfileError::NotRegistered { .. })) {
            self.open_profile_count = self.open_profile_count.saturating_sub(1);
        }
    }

    /// Records `abandon_profile`.
    #[inline]
    pub fn record_profile_abandon(&mut self) {
        self.open_profile_count = self.open_profile_count.saturating_sub(1);
    }

    /// Runs `kernel` on the warm empty-backlog fast path, or routes non-execute and cold launches.
    ///
    /// # Safety
    ///
    /// Caller upholds [`Server::launch`](crate::server::Server::launch)'s safety contract.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch<S: DeferredRunner<Variant = V>>(
        &mut self,
        inner: &mut S,
        utilities: &ServerUtilities,
        kernel: Box<dyn CubeKernel>,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
        launch_mode: LaunchMode,
    ) where
        V: Clone,
    {
        if DeviceHandle::<DeferredServer<S>>::is_blocking() {
            // SAFETY: forwarded from `Server::launch`.
            unsafe {
                inner.launch(kernel, count, bindings, stream_id, launch_mode);
            }
            return;
        }
        if launch_mode != LaunchMode::Execute {
            self.launch_non_execute(inner, kernel, count, bindings, stream_id, launch_mode);
            return;
        }
        if self.launches.is_empty() {
            let id = ArtifactId {
                kernel: kernel.id(),
                variant: inner.variant_for(&bindings),
            };
            if let Some(loaded) = inner.try_load_loaded(kernel.as_ref(), &id) {
                inner.run_loaded(loaded, id.kernel, count, bindings, stream_id);
                return;
            }
            self.defer_or_run_cold(inner, utilities, kernel, id, count, bindings, stream_id);
            return;
        }
        let id = ArtifactId {
            kernel: kernel.id(),
            variant: inner.variant_for(&bindings),
        };
        self.defer_or_run_cold(inner, utilities, kernel, id, count, bindings, stream_id);
    }

    /// Runs a read immediately when no launch waits, otherwise parks it behind pending launches.
    #[inline]
    pub fn read<S: DeferredRunner<Variant = V>>(
        &mut self,
        inner: &mut S,
        descriptors: Vec<CopyDescriptor>,
        stream_id: StreamId,
    ) -> DynFut<Result<Vec<Bytes>, ServerError>> {
        if DeviceHandle::<DeferredServer<S>>::is_blocking() || self.launches.is_empty() {
            return inner.read(descriptors, stream_id);
        }
        self.park_read(inner, descriptors, stream_id)
    }

    /// Runs a sync immediately when no launch waits, otherwise parks it behind pending launches.
    #[inline]
    pub fn sync<S: DeferredRunner<Variant = V>>(
        &mut self,
        inner: &mut S,
        handles: Vec<BufferBinding>,
        stream_id: StreamId,
    ) -> DynFut<Result<(), ServerError>> {
        if DeviceHandle::<DeferredServer<S>>::is_blocking() || self.launches.is_empty() {
            return inner.sync(handles, stream_id);
        }
        self.park_sync(inner, handles, stream_id)
    }

    /// Initializes `memory`, forwarding directly when no launch waits and enabling reclaimable OOM
    /// resolution while launches are pending.
    #[inline]
    pub fn initialize_memory<S: DeferredRunner<Variant = V>>(
        &mut self,
        inner: &mut S,
        memory: ManagedMemoryHandle,
        size: u64,
        stream_id: StreamId,
    ) -> Result<(), ServerError> {
        if self.launches.is_empty() {
            return inner.initialize_memory(memory, size, stream_id);
        }
        self.initialize_memory_with_pending(inner, memory, size, stream_id)
    }

    /// Compiles every waiting launch's kernel in one batch and runs all waiting launches and
    /// parked waiters in arrival order.
    #[inline]
    pub fn resolve_pending<S: DeferredRunner<Variant = V>>(&mut self, inner: &mut S) {
        if !self.launches.is_empty() {
            self.resolve(inner);
        }
    }

    /// Resolves pending launches when any write destination names an allocation bound by a waiting
    /// launch or parked waiter.
    #[inline]
    pub fn resolve_for_write<S: DeferredRunner<Variant = V>>(
        &mut self,
        inner: &mut S,
        descriptors: &[(CopyDescriptor, Bytes)],
    ) {
        if !self.launches.is_empty() {
            self.resolve_for_write_cold(inner, descriptors);
        }
    }

    /// Resolves waiting launches when parked waiters are due at the current instant.
    pub fn resolve_when_parked_due<S: DeferredRunner<Variant = V>>(&mut self, inner: &mut S) {
        if self.due(Instant::now()) {
            self.resolve(inner);
        }
    }
}

impl<V> LaunchDeferrer<V> {
    fn defer(&mut self, launch: PendingLaunch<V>) {
        self.launched.insert(launch.stream);
        self.bound.extend(
            launch
                .bindings
                .resources
                .iter()
                .filter_map(|resource| resource.local_binding())
                .chain(dynamic_count(&launch.count))
                .map(|binding| binding.memory.id()),
        );
        self.launches.push(launch);
    }

    /// Records `waiter`, returning `Some(now + PARK_DELAY)` when it is the first waiter of a batch.
    fn park(&mut self, waiter: ParkedWaiter, now: Instant) -> Option<Instant> {
        self.bound
            .extend(waiter.bindings().map(|binding| binding.memory.id()));
        let first = self.first_parked.is_none().then(|| {
            self.first_parked = Some(now);
            now + PARK_DELAY
        });
        self.parked_streams.insert(waiter.stream);
        self.waiters.push((self.launches.len(), waiter));
        first
    }

    fn due(&self, now: Instant) -> bool {
        if self.parked_streams.is_empty() {
            return false;
        }
        self.expected
            .union(&self.launched)
            .all(|stream| self.parked_streams.contains(stream))
            || self.parked_for(now) >= PARK_DELAY
    }

    fn parked_for(&self, now: Instant) -> Duration {
        self.first_parked
            .map_or(Duration::ZERO, |first| now.saturating_duration_since(first))
    }

    #[inline]
    fn backlog(&self) -> Backlog {
        match self.launches.len() {
            0 => Backlog::Empty,
            len if len < self.launch_bound() => Backlog::Waiting,
            _ => Backlog::Full,
        }
    }

    #[inline]
    fn binds(&self, binding: &BufferBinding) -> bool {
        !self.bound.is_empty() && self.bound.contains(&binding.memory.id())
    }

    fn launch_bound(&self) -> usize {
        MAX_PENDING_LAUNCH_COUNT.max(2 * self.expected.len())
    }

    fn can_defer(&self, utilities: &ServerUtilities) -> bool {
        self.open_profile_count == 0 && !utilities.captures.any_active()
    }

    fn drain_into(
        &mut self,
        resolving: &mut Vec<PendingLaunch<V>>,
        answering: &mut Vec<(usize, ParkedWaiter)>,
    ) {
        self.expected.clear();
        self.expected.extend(self.parked_streams.drain());
        resolving.append(&mut self.launches);
        answering.append(&mut self.waiters);
        self.bound.clear();
        self.launched.clear();
        self.first_parked = None;
    }

    #[cold]
    fn launch_non_execute<S: DeferredRunner<Variant = V>>(
        &mut self,
        inner: &mut S,
        kernel: Box<dyn CubeKernel>,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
        launch_mode: LaunchMode,
    ) where
        V: Clone,
    {
        self.resolve_pending(inner);
        // SAFETY: forwarded from `Server::launch`.
        unsafe {
            inner.launch(kernel, count, bindings, stream_id, launch_mode);
        }
    }

    #[cold]
    #[allow(clippy::too_many_arguments)]
    fn defer_or_run_cold<S: DeferredRunner<Variant = V>>(
        &mut self,
        inner: &mut S,
        utilities: &ServerUtilities,
        kernel: Box<dyn CubeKernel>,
        id: ArtifactId<V>,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
    ) where
        V: Clone,
    {
        if !can_defer_launch::<S>(self.can_defer(utilities), &bindings) {
            self.run_eagerly(inner, kernel.as_ref(), id, count, bindings, stream_id);
            return;
        }
        self.defer_launch(inner, kernel, id, count, bindings, stream_id);
    }

    fn run_eagerly<S: DeferredRunner<Variant = V>>(
        &mut self,
        inner: &mut S,
        kernel: &dyn CubeKernel,
        id: ArtifactId<V>,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
    ) {
        self.resolve_pending(inner);
        run_one_launch(inner, kernel, id, count, bindings, stream_id);
    }

    fn defer_launch<S: DeferredRunner<Variant = V>>(
        &mut self,
        inner: &mut S,
        kernel: Box<dyn CubeKernel>,
        id: ArtifactId<V>,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
    ) where
        V: Clone,
    {
        let kernel = SharedKernel::from(kernel);
        inner.enqueue_kernel(kernel.to_boxed(), id.clone());
        self.defer(PendingLaunch {
            kernel,
            id,
            count,
            bindings,
            stream: stream_id,
        });
        if self.backlog() == Backlog::Full {
            self.resolve(inner);
            return;
        }
        self.resolve_when_parked_due(inner);
    }

    #[cold]
    fn resolve_for_write_cold<S: DeferredRunner<Variant = V>>(
        &mut self,
        inner: &mut S,
        descriptors: &[(CopyDescriptor, Bytes)],
    ) {
        if descriptors.iter().any(|(desc, _)| self.binds(&desc.handle)) {
            self.resolve(inner);
        }
    }

    #[cold]
    fn initialize_memory_with_pending<S: DeferredRunner<Variant = V>>(
        &mut self,
        inner: &mut S,
        memory: ManagedMemoryHandle,
        size: u64,
        stream_id: StreamId,
    ) -> Result<(), ServerError> {
        inner.initialize_memory_with_reclaim(memory, size, stream_id, &mut |server| {
            self.resolve(server);
        })
    }

    #[cold]
    fn park_read<S: DeferredRunner<Variant = V>>(
        &mut self,
        inner: &mut S,
        descriptors: Vec<CopyDescriptor>,
        stream_id: StreamId,
    ) -> DynFut<Result<Vec<Bytes>, ServerError>> {
        self.park_for(inner, stream_id, |answer| ParkedWait::Read {
            descriptors,
            answer,
        })
    }

    #[cold]
    fn park_sync<S: DeferredRunner<Variant = V>>(
        &mut self,
        inner: &mut S,
        handles: Vec<BufferBinding>,
        stream_id: StreamId,
    ) -> DynFut<Result<(), ServerError>> {
        self.park_for(inner, stream_id, |answer| ParkedWait::Sync {
            handles,
            answer,
        })
    }

    #[cold]
    fn resolve<S: DeferredRunner<Variant = V>>(&mut self, inner: &mut S) {
        if self.launches.is_empty() {
            return;
        }
        // Drain before compilation so an unwind in `compile_queued` or `dispatch_batch` leaves no
        // stale backlog to re-panic on the next wakeup and disconnects waiting channels cleanly.
        let mut resolving = core::mem::take(&mut self.resolving);
        let mut answering = core::mem::take(&mut self.answering);
        self.drain_into(&mut resolving, &mut answering);
        inner.compile_queued();
        Self::dispatch_batch(inner, &mut resolving, &mut answering);
        self.resolving = resolving;
        self.answering = answering;
    }

    fn dispatch_batch<S: DeferredRunner<Variant = V>>(
        inner: &mut S,
        resolving: &mut Vec<PendingLaunch<V>>,
        answering: &mut Vec<(usize, ParkedWaiter)>,
    ) {
        // Only launches issued for the work under no override wait, so they run unrecorded as the
        // work's, whatever launch or override resolves them.
        let work = IssuedLaunch::unrecorded(LaunchPurpose::Work);
        let mut waiters = answering.drain(..).peekable();
        for (index, launch) in resolving.drain(..).enumerate() {
            while let Some((_, waiter)) = waiters.next_if(|(before, _)| *before <= index) {
                Self::answer(inner, waiter);
            }
            let PendingLaunch {
                kernel,
                id,
                count,
                bindings,
                stream,
            } = launch;
            work.run(|| run_one_launch(inner, kernel.as_kernel(), id, count, bindings, stream));
        }
        waiters.for_each(|(_, waiter)| Self::answer(inner, waiter));
    }

    fn park_for<S: DeferredRunner<Variant = V>, T: Send + 'static>(
        &mut self,
        inner: &mut S,
        stream_id: StreamId,
        build: impl FnOnce(Sender<DynFut<Result<T, ServerError>>>) -> ParkedWait,
    ) -> DynFut<Result<T, ServerError>> {
        let (answer, waiting) = channel::bounded(1);
        let (device_id, backend) = (self.device_id, self.backend);
        let deadline = self.park(
            ParkedWaiter {
                stream: stream_id,
                wait: build(answer),
            },
            Instant::now(),
        );
        self.resolve_when_parked_due(inner);
        if let Some(deadline) = deadline
            && !self.launches.is_empty()
        {
            schedule_wakeup::<S>(deadline, device_id);
        }
        Box::pin(parked_answer::<S, _>(waiting, device_id, backend))
    }

    fn answer<S: DeferredRunner<Variant = V>>(inner: &mut S, waiter: ParkedWaiter) {
        let stream = waiter.stream;
        match waiter.wait {
            ParkedWait::Read {
                descriptors,
                answer,
            } => Self::answer_read(inner, descriptors, stream, answer),
            ParkedWait::Sync { handles, answer } => {
                Self::answer_sync(inner, handles, stream, answer)
            }
        }
    }

    fn answer_read<S: DeferredRunner<Variant = V>>(
        inner: &mut S,
        descriptors: Vec<CopyDescriptor>,
        stream: StreamId,
        answer: Sender<DynFut<Result<Vec<Bytes>, ServerError>>>,
    ) {
        if !answer.is_closed() {
            drop(answer.try_send(inner.read(descriptors, stream)));
        }
    }

    fn answer_sync<S: DeferredRunner<Variant = V>>(
        inner: &mut S,
        handles: Vec<BufferBinding>,
        stream: StreamId,
        answer: Sender<DynFut<Result<(), ServerError>>>,
    ) {
        if !answer.is_closed() {
            drop(answer.try_send(inner.sync(handles, stream)));
        }
    }
}

/// Loads `kernel` under `id` and dispatches one eager execute launch.
fn run_one_launch<S: DeferredRunner>(
    inner: &mut S,
    kernel: &dyn CubeKernel,
    id: ArtifactId<S::Variant>,
    count: CubeCount,
    bindings: KernelArguments,
    stream_id: StreamId,
) {
    let loaded = inner.load_kernel(kernel, &id);
    inner.run_loaded(loaded, id.kernel, count, bindings, stream_id);
}

/// Whether a launch may wait for its kernel.
fn can_defer_launch<S: DeferredRunner>(server_can_defer: bool, bindings: &KernelArguments) -> bool {
    allows_deferral(
        DeviceHandle::<DeferredServer<S>>::is_blocking(),
        server_can_defer,
        LaunchPurpose::running(),
        StatisticsRecorder::is_current(),
        bindings.peers().next().is_some(),
    )
}

/// Evaluates whether a launch may defer from its runtime, stream, purpose, override, and peer state.
fn allows_deferral(
    blocking_handle: bool,
    server_can_defer: bool,
    purpose: LaunchPurpose,
    override_open: bool,
    has_peer: bool,
) -> bool {
    !blocking_handle
        && server_can_defer
        && purpose == LaunchPurpose::Work
        && !override_open
        && !has_peer
}

/// The dynamic cube count buffer binding, when `count` is dynamic.
fn dynamic_count(count: &CubeCount) -> Option<&BufferBinding> {
    match count {
        CubeCount::Dynamic(binding) => Some(binding),
        CubeCount::Static(..) => None,
    }
}

/// A scheduled wakeup for one device runner once [`PARK_DELAY`] elapses.
#[derive(Clone, Copy)]
struct ScheduledWakeup {
    deadline: Instant,
    device_id: DeviceId,
    wake: fn(DeviceId),
}

impl PartialEq for ScheduledWakeup {
    fn eq(&self, other: &Self) -> bool {
        self.deadline == other.deadline
    }
}

impl Eq for ScheduledWakeup {}

impl PartialOrd for ScheduledWakeup {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ScheduledWakeup {
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        self.deadline.cmp(&other.deadline)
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

/// Schedules `wake_runner::<S>(device_id)` at `deadline` on the shared wakeup timer thread.
fn schedule_wakeup<S: DeferredRunner>(deadline: Instant, device_id: DeviceId) {
    static TIMER: OnceLock<mpsc::Sender<ScheduledWakeup>> = OnceLock::new();
    let sender = TIMER.get_or_init(|| {
        let (tx, rx) = mpsc::channel();
        drop(
            std::thread::Builder::new()
                .name("cubecl-deferral-timer".into())
                .spawn(move || run_wakeup_timer(rx)),
        );
        tx
    });
    let _ = sender.send(ScheduledWakeup {
        deadline,
        device_id,
        wake: wake_runner::<S>,
    });
}

/// Sleeps until the next scheduled wakeup deadline and fires every due wakeup.
fn run_wakeup_timer(rx: mpsc::Receiver<ScheduledWakeup>) {
    let mut pending: BinaryHeap<Reverse<ScheduledWakeup>> = BinaryHeap::new();
    loop {
        let next = match pending.peek() {
            None => match rx.recv() {
                Ok(wakeup) => Some(wakeup),
                Err(_) => return,
            },
            Some(Reverse(earliest)) => {
                let wait = earliest.deadline.saturating_duration_since(Instant::now());
                match rx.recv_timeout(wait) {
                    Ok(wakeup) => Some(wakeup),
                    Err(RecvTimeoutError::Timeout) => None,
                    Err(RecvTimeoutError::Disconnected) => return,
                }
            }
        };
        if let Some(wakeup) = next {
            pending.push(Reverse(wakeup));
        }
        let now = Instant::now();
        while let Some(Reverse(earliest)) = pending.peek() {
            if earliest.deadline > now {
                break;
            }
            let Reverse(due) = pending.pop().expect("peeked entry should pop");
            (due.wake)(due.device_id);
        }
    }
}

/// The answer of a parked call: awaits the async channel without blocking the polling thread, and
/// surfaces a device-thread panic or server-dropped error if the channel closes unanswered.
async fn parked_answer<S: DeferredRunner, T: Send + 'static>(
    waiting: Receiver<DynFut<Result<T, ServerError>>>,
    device_id: DeviceId,
    backend: &'static str,
) -> Result<T, ServerError> {
    match waiting.recv().await {
        Ok(answer) => answer.await,
        Err(_) => Err(dropped_or_panicked::<S>(device_id, backend)),
    }
}

/// Resumes a device-thread panic held on an existing runner, or reports that the server dropped.
fn dropped_or_panicked<S: DeferredRunner>(
    device_id: DeviceId,
    backend: &'static str,
) -> ServerError {
    if let Some(handle) = DeviceHandle::<DeferredServer<S>>::try_get(device_id)
        && let Err(err) = handle.spawn(|_| ()).join()
        && let Some(payload) = err.into_panic()
    {
        std::panic::resume_unwind(payload);
    }
    server_dropped(backend)
}

/// What a parked call answers once its server is gone without answering it.
fn server_dropped(backend: &'static str) -> ServerError {
    ServerError::Generic {
        reason: format!("the {backend} server was dropped while this call waited for its launches"),
        backtrace: BackTrace::capture(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::allocator::ContiguousMemoryLayoutPolicy;
    use crate::id::KernelId;
    use crate::kernel::{KernelDefinition, KernelMetadata};
    use crate::logging::ServerLogger;
    use crate::memory_management::{MemoryAllocationMode, StreamMemoryReport};
    use crate::server::{
        DeviceCaptures, Handle, KernelResource, LaunchError, Server, ServerCommunication,
        ServerStorage,
    };
    use crate::storage::{BytesStorage, ManagedResource};
    use alloc::{string::ToString, sync::Arc, vec};
    use cubecl_common::device::{DeviceId, DeviceService, ServerUtilitiesHandle, ServiceId};
    use cubecl_common::profile::{Instant as ProfileInstant, TimingMethod};
    use cubecl_environment::future::block_on;
    use cubecl_ir::{
        DeviceIdentity, DeviceProperties, ElemType, HardwareProperties, MemoryDeviceProperties,
        TargetProperties, UIntKind, features::Features,
    };

    struct Noop(u32);

    impl KernelMetadata for Noop {
        fn id(&self) -> KernelId {
            KernelId::new::<Self>().with_info(self.0)
        }

        fn address_type(&self) -> ElemType {
            ElemType::UInt(UIntKind::U32)
        }
    }

    impl CubeKernel for Noop {
        fn define(&self) -> KernelDefinition {
            unreachable!("the test should never define the kernel")
        }
    }

    #[derive(Debug, PartialEq, Eq)]
    enum Event {
        Launch(u32, LaunchPurpose, bool),
        Read(StreamId),
        Sync(StreamId),
        Write(StreamId),
        NonExecute(LaunchMode),
        ReclaimInit,
    }

    #[derive(Debug)]
    struct FakeServer {
        utilities: Arc<ServerUtilities>,
        captures: DeviceCaptures,
        loaded: HashSet<ArtifactId<u32>>,
        queued: Vec<ArtifactId<u32>>,
        compile_queued_count: usize,
        next_profile_id: u64,
        events: Vec<Event>,
        oom_once: bool,
    }

    impl FakeServer {
        fn new(service: ServiceId) -> Self {
            let mem_props = MemoryDeviceProperties::new(1024, 4);
            let hardware_props = HardwareProperties {
                load_width: 128,
                vector_register_count: None,
                max_unit_register_count: None,
                plane_size_min: 1,
                plane_size_max: 1,
                max_bindings: 16,
                max_shared_memory_size: 0,
                max_cube_count: (1, 1, 1),
                max_units_per_cube: 1,
                max_cube_dim: (1, 1, 1),
                num_streaming_multiprocessors: None,
                num_tensor_cores: None,
                min_tensor_cores_dim: None,
                num_cpu_cores: None,
                num_cpu_physical_cores: None,
                last_level_cache_size: None,
                max_vector_size: 4,
                cube_mma_reserved_shared_memory: 0,
            };
            let device_props = DeviceProperties::new(
                Features::default(),
                mem_props,
                hardware_props,
                TimingMethod::System,
                DeviceIdentity::default(),
            );
            let (utilities, captures) = ServerUtilities::init(
                service,
                "fake",
                device_props,
                TargetProperties::default(),
                Arc::new(ServerLogger::default()),
                ContiguousMemoryLayoutPolicy::new(4),
            );
            Self {
                utilities: Arc::new(utilities),
                captures,
                loaded: HashSet::new(),
                queued: Vec::new(),
                compile_queued_count: 0,
                next_profile_id: 1,
                events: Vec::new(),
                oom_once: false,
            }
        }
    }

    impl DeviceService for FakeServer {
        fn init(device_id: DeviceId) -> Self {
            Self::new(ServiceId::of::<Self>(device_id))
        }

        fn utilities(&self) -> ServerUtilitiesHandle {
            self.utilities.clone() as ServerUtilitiesHandle
        }
    }

    impl ServerCommunication for FakeServer {}

    impl ServerStorage for FakeServer {
        type Storage = BytesStorage;

        fn get_resource(
            &mut self,
            _binding: BufferBinding,
            _stream_id: StreamId,
        ) -> Result<ManagedResource<crate::storage::BytesResource>, ServerError> {
            unreachable!("unit tests never read storage resources")
        }
    }

    impl Server for FakeServer {
        fn initialize_memory(
            &mut self,
            _memory: ManagedMemoryHandle,
            _size: u64,
            _stream_id: StreamId,
        ) -> Result<(), ServerError> {
            Ok(())
        }

        fn logger(&self) -> Arc<ServerLogger> {
            self.utilities.logger.clone()
        }

        fn utilities(&self) -> Arc<ServerUtilities> {
            self.utilities.clone()
        }

        fn read(
            &mut self,
            _descriptors: Vec<CopyDescriptor>,
            stream_id: StreamId,
        ) -> DynFut<Result<Vec<Bytes>, ServerError>> {
            self.events.push(Event::Read(stream_id));
            Box::pin(async { Ok(Vec::new()) })
        }

        fn write(&mut self, _descriptors: Vec<(CopyDescriptor, Bytes)>, stream_id: StreamId) {
            self.events.push(Event::Write(stream_id));
        }

        fn sync(
            &mut self,
            _handles: Vec<BufferBinding>,
            stream_id: StreamId,
        ) -> DynFut<Result<(), ServerError>> {
            self.events.push(Event::Sync(stream_id));
            Box::pin(async { Ok(()) })
        }

        fn check(
            &mut self,
            _handles: Vec<BufferBinding>,
            _stream_id: StreamId,
        ) -> Result<(), ServerError> {
            Ok(())
        }

        unsafe fn launch(
            &mut self,
            _kernel: Box<dyn CubeKernel>,
            _count: CubeCount,
            _bindings: KernelArguments,
            _stream_id: StreamId,
            launch_mode: LaunchMode,
        ) {
            self.events.push(Event::NonExecute(launch_mode));
        }

        fn flush(&mut self, _stream_id: StreamId) -> Result<(), ServerError> {
            Ok(())
        }

        fn compile_queued(&mut self) {
            self.compile_queued_count += 1;
            self.loaded.extend(self.queued.drain(..));
        }

        fn memory_report(&mut self, _stream_id: StreamId) -> Option<StreamMemoryReport> {
            None
        }

        fn memory_cleanup(&mut self, _stream_id: StreamId) -> Result<(), ServerError> {
            Ok(())
        }

        fn start_profile(&mut self, _stream_id: StreamId) -> Result<ProfilingToken, ServerError> {
            let id = self.next_profile_id;
            self.next_profile_id += 1;
            Ok(ProfilingToken { id })
        }

        fn end_profile(
            &mut self,
            _stream_id: StreamId,
            _token: ProfilingToken,
        ) -> Result<ProfileDuration, ProfileError> {
            let now = ProfileInstant::now();
            Ok(ProfileDuration::new_system_time(now, now))
        }

        fn allocation_mode(&mut self, _mode: MemoryAllocationMode, _stream_id: StreamId) {}
    }

    impl DeferredRunner for FakeServer {
        type Variant = u32;
        type Loaded = ();

        fn init_for_service(_device_id: DeviceId, service: ServiceId) -> Self {
            Self::new(service)
        }

        fn variant_for(&self, _bindings: &KernelArguments) -> u32 {
            64
        }

        fn try_load_loaded(
            &mut self,
            _kernel: &dyn CubeKernel,
            id: &ArtifactId<u32>,
        ) -> Option<Result<(), LaunchError>> {
            (self.queued.is_empty() && self.loaded.contains(id)).then_some(Ok(()))
        }

        fn load_kernel(
            &mut self,
            _kernel: &dyn CubeKernel,
            id: &ArtifactId<u32>,
        ) -> Result<(), LaunchError> {
            self.loaded.insert(id.clone());
            Ok(())
        }

        fn run_loaded(
            &mut self,
            _loaded: Result<(), LaunchError>,
            _kernel_id: KernelId,
            count: CubeCount,
            _bindings: KernelArguments,
            _stream_id: StreamId,
        ) {
            let tag = match count {
                CubeCount::Static(tag, _, _) => tag,
                CubeCount::Dynamic(_) => u32::MAX,
            };
            self.events.push(Event::Launch(
                tag,
                LaunchPurpose::running(),
                StatisticsRecorder::is_current(),
            ));
        }

        fn enqueue_kernel(&mut self, _kernel: Box<dyn CubeKernel>, id: ArtifactId<u32>) {
            if !self.loaded.contains(&id) {
                self.queued.push(id);
            }
        }

        fn initialize_memory_with_reclaim(
            &mut self,
            memory: ManagedMemoryHandle,
            size: u64,
            stream_id: StreamId,
            resolve: &mut dyn FnMut(&mut Self),
        ) -> Result<(), ServerError> {
            if self.oom_once {
                self.oom_once = false;
                resolve(self);
                self.events.push(Event::ReclaimInit);
            }
            self.initialize_memory(memory, size, stream_id)
        }
    }

    fn fake_env() -> (LaunchDeferrer<u32>, FakeServer, Arc<ServerUtilities>) {
        let device_id = DeviceId::new(u16::MAX, u16::MAX);
        let server = FakeServer::new(ServiceId::of::<DeferredServer<FakeServer>>(device_id));
        let utilities = server.utilities.clone();
        let deferrer = LaunchDeferrer::new(device_id, "fake");
        (deferrer, server, utilities)
    }

    fn handle() -> Handle {
        Handle::new(
            ServiceId::of::<()>(DeviceId::new(0, 0)),
            StreamId::current(),
            64,
        )
    }

    fn artifact_id(kernel_tag: u32) -> (Box<dyn CubeKernel>, ArtifactId<u32>) {
        let kernel: Box<dyn CubeKernel> = Box::new(Noop(kernel_tag));
        let id = ArtifactId {
            kernel: kernel.id(),
            variant: 64,
        };
        (kernel, id)
    }

    fn launch(tag: u32, buffers: &[&Handle]) -> PendingLaunch<u32> {
        let mut bindings = KernelArguments::default();
        bindings.resources.extend(
            buffers
                .iter()
                .map(|handle| KernelResource::Buffer(handle.to_binding())),
        );
        let kernel = SharedKernel::from(Box::new(Noop(tag)) as Box<dyn CubeKernel>);
        PendingLaunch {
            id: ArtifactId {
                kernel: kernel.id(),
                variant: 64,
            },
            kernel,
            count: CubeCount::Static(tag, 1, 1),
            bindings,
            stream: StreamId::current(),
        }
    }

    fn parked_read(handle: &Handle) -> ParkedWaiter {
        let (answer, _) = channel::bounded(1);
        ParkedWaiter {
            stream: StreamId::current(),
            wait: ParkedWait::Read {
                descriptors: vec![CopyDescriptor::new(
                    handle.to_binding(),
                    [4].into(),
                    [1].into(),
                    1,
                )],
                answer,
            },
        }
    }

    fn parked_sync(handle: &Handle) -> ParkedWaiter {
        let (answer, _) = channel::bounded(1);
        ParkedWaiter {
            stream: StreamId::current(),
            wait: ParkedWait::Sync {
                handles: vec![handle.to_binding()],
                answer,
            },
        }
    }

    fn parked_on(stream: StreamId) -> ParkedWaiter {
        let mut waiter = parked_read(&handle());
        waiter.stream = stream;
        waiter
    }

    fn expecting(streams: &[StreamId]) -> LaunchDeferrer<u32> {
        let mut deferrer = LaunchDeferrer::new(DeviceId::new(u16::MAX, u16::MAX), "test");
        let now = Instant::now();
        for stream in streams {
            deferrer.park(parked_on(*stream), now);
        }
        deferrer.drain_into(&mut Vec::new(), &mut Vec::new());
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

    fn issue_execute(
        deferrer: &mut LaunchDeferrer<u32>,
        server: &mut FakeServer,
        utilities: &ServerUtilities,
        tag: u32,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
    ) {
        let kernel: Box<dyn CubeKernel> = Box::new(Noop(tag));
        // SAFETY: FakeServer::launch never touches real device memory.
        unsafe {
            deferrer.launch(
                server,
                utilities,
                kernel,
                count,
                bindings,
                stream_id,
                LaunchMode::Execute,
            );
        }
    }

    #[test]
    fn drain_leaves_it_empty() {
        let buffer = handle();
        let mut deferrer = LaunchDeferrer::new(DeviceId::new(0, 0), "test");
        deferrer.defer(launch(0, &[&buffer]));

        deferrer.drain_into(&mut Vec::new(), &mut Vec::new());

        assert_eq!(deferrer.backlog(), Backlog::Empty);
        assert!(!deferrer.binds(&buffer.to_binding()));
    }

    #[test]
    fn binds_another_view_of_the_same_allocation() {
        let buffer = handle();
        let mut deferrer = LaunchDeferrer::new(DeviceId::new(0, 0), "test");
        deferrer.defer(launch(0, &[&buffer]));

        let view = buffer.clone().offset_start(16).to_binding();

        assert!(deferrer.binds(&view));
    }

    #[test]
    fn due_once_every_expected_stream_parked() {
        let mut deferrer = expecting(&[stream(1), stream(2)]);
        let now = Instant::now();
        deferrer.park(parked_on(stream(1)), now);
        deferrer.park(parked_on(stream(2)), now);

        assert!(deferrer.due(now));
    }

    #[test]
    fn waits_for_an_expected_stream_missing() {
        let mut deferrer = expecting(&[stream(1), stream(2)]);
        let now = Instant::now();
        deferrer.park(parked_on(stream(1)), now);

        assert!(!deferrer.due(now));
    }

    #[test]
    fn the_delay_drops_a_quiet_stream() {
        let mut deferrer = expecting(&[stream(1), stream(2)]);
        let now = Instant::now();
        deferrer.park(parked_on(stream(1)), now);
        assert!(deferrer.due(now + PARK_DELAY));

        deferrer.drain_into(&mut Vec::new(), &mut Vec::new());
        deferrer.park(parked_on(stream(1)), now);

        assert!(deferrer.due(now));
    }

    #[test]
    fn forced_resolution_without_parked_waiters_does_not_add_expected_streams() {
        let mut deferrer = LaunchDeferrer::new(DeviceId::new(0, 0), "test");
        let mut pending = launch(1, &[]);
        pending.stream = stream(1);
        deferrer.defer(pending);

        deferrer.drain_into(&mut Vec::new(), &mut Vec::new());

        let now = Instant::now();
        deferrer.park(parked_on(stream(2)), now);
        assert!(deferrer.due(now));
    }

    #[test]
    fn a_new_stream_joins_the_batch() {
        let mut deferrer = expecting(&[stream(1)]);
        let now = Instant::now();
        let mut pending = launch(1, &[]);
        pending.stream = stream(3);
        deferrer.defer(pending);
        deferrer.park(parked_on(stream(1)), now);
        assert!(!deferrer.due(now));

        deferrer.park(parked_on(stream(3)), now);

        assert!(deferrer.due(now));
    }

    #[test]
    fn a_parked_read_binds_its_buffer() {
        let buffer = handle();
        let mut deferrer = LaunchDeferrer::<u32>::new(DeviceId::new(0, 0), "test");
        deferrer.park(parked_read(&buffer), Instant::now());

        assert!(deferrer.binds(&buffer.to_binding()));
    }

    #[test]
    fn a_parked_sync_binds_its_handles() {
        let buffer = handle();
        let mut deferrer = LaunchDeferrer::<u32>::new(DeviceId::new(0, 0), "test");
        deferrer.park(parked_sync(&buffer), Instant::now());

        assert!(deferrer.binds(&buffer.to_binding()));
    }

    #[test]
    fn loaded_kernel_with_empty_backlog_runs_immediately_without_tracking_stream() {
        let (mut deferrer, mut server, utilities) = fake_env();
        let (_, id) = artifact_id(1);
        server.loaded.insert(id);

        as_work(|| {
            issue_execute(
                &mut deferrer,
                &mut server,
                &utilities,
                1,
                CubeCount::Static(1, 1, 1),
                KernelArguments::default(),
                stream(1),
            );
        });

        assert_eq!(
            server.events,
            [Event::Launch(1, LaunchPurpose::Work, false)]
        );
        assert_eq!(server.compile_queued_count, 0);
        assert!(deferrer.launched.is_empty());
    }

    #[test]
    fn unloaded_kernel_defers_and_compiles_on_resolve() {
        let (mut deferrer, mut server, utilities) = fake_env();
        let (_, id2) = artifact_id(2);
        server.loaded.insert(id2);

        as_work(|| {
            issue_execute(
                &mut deferrer,
                &mut server,
                &utilities,
                1,
                CubeCount::Static(1, 1, 1),
                KernelArguments::default(),
                stream(1),
            );
            issue_execute(
                &mut deferrer,
                &mut server,
                &utilities,
                2,
                CubeCount::Static(2, 1, 1),
                KernelArguments::default(),
                stream(1),
            );
        });
        assert!(server.events.is_empty());

        deferrer.resolve_pending(&mut server);

        assert_eq!(server.compile_queued_count, 1);
        assert_eq!(
            server.events,
            [
                Event::Launch(1, LaunchPurpose::Work, false),
                Event::Launch(2, LaunchPurpose::Work, false),
            ]
        );
    }

    #[test]
    fn resolve_pending_on_empty_backlog_is_a_no_op() {
        let (mut deferrer, mut server, _) = fake_env();

        deferrer.resolve_pending(&mut server);

        assert_eq!(server.compile_queued_count, 0);
        assert!(server.events.is_empty());
    }

    #[test]
    fn launch_resolves_when_backlog_reaches_bound() {
        let (mut deferrer, mut server, utilities) = fake_env();
        as_work(|| {
            for index in 1..MAX_PENDING_LAUNCH_COUNT {
                issue_execute(
                    &mut deferrer,
                    &mut server,
                    &utilities,
                    index as u32,
                    CubeCount::Static(index as u32, 1, 1),
                    KernelArguments::default(),
                    stream(1),
                );
            }
            assert!(server.events.is_empty());

            issue_execute(
                &mut deferrer,
                &mut server,
                &utilities,
                MAX_PENDING_LAUNCH_COUNT as u32,
                CubeCount::Static(MAX_PENDING_LAUNCH_COUNT as u32, 1, 1),
                KernelArguments::default(),
                stream(1),
            );
        });

        assert_eq!(server.events.len(), MAX_PENDING_LAUNCH_COUNT);
        assert!(deferrer.launches.is_empty());
    }

    #[test]
    fn open_profile_window_prevents_deferral_until_closed() {
        let (mut deferrer, mut server, utilities) = fake_env();
        let token = server.start_profile(stream(1)).unwrap();
        deferrer.record_profile_open(&Ok(token));

        as_work(|| {
            issue_execute(
                &mut deferrer,
                &mut server,
                &utilities,
                1,
                CubeCount::Static(1, 1, 1),
                KernelArguments::default(),
                stream(1),
            );
        });
        assert_eq!(
            server.events,
            [Event::Launch(1, LaunchPurpose::Work, false)]
        );

        let result = server.end_profile(stream(1), token);
        deferrer.record_profile_close(&result);
        as_work(|| {
            issue_execute(
                &mut deferrer,
                &mut server,
                &utilities,
                2,
                CubeCount::Static(2, 1, 1),
                KernelArguments::default(),
                stream(1),
            );
        });
        assert_eq!(server.events.len(), 1);
    }

    #[test]
    fn active_graph_capture_prevents_deferral() {
        let (mut deferrer, mut server, utilities) = fake_env();
        let mut capture = server.captures.stream();
        capture.prepare(stream(1)).expect("prepare should succeed");

        as_work(|| {
            issue_execute(
                &mut deferrer,
                &mut server,
                &utilities,
                1,
                CubeCount::Static(1, 1, 1),
                KernelArguments::default(),
                stream(2),
            );
        });

        assert_eq!(
            server.events,
            [Event::Launch(1, LaunchPurpose::Work, false)]
        );
        drop(capture);
    }

    #[test]
    fn non_execute_launch_mode_resolves_pending_before_forwarding() {
        let (mut deferrer, mut server, utilities) = fake_env();
        as_work(|| {
            issue_execute(
                &mut deferrer,
                &mut server,
                &utilities,
                1,
                CubeCount::Static(1, 1, 1),
                KernelArguments::default(),
                stream(1),
            );
            // SAFETY: FakeServer::launch never touches real device memory.
            unsafe {
                deferrer.launch(
                    &mut server,
                    &utilities,
                    Box::new(Noop(2)),
                    CubeCount::Static(2, 1, 1),
                    KernelArguments::default(),
                    stream(1),
                    LaunchMode::Queue,
                );
            }
        });

        assert_eq!(
            server.events,
            [
                Event::Launch(1, LaunchPurpose::Work, false),
                Event::NonExecute(LaunchMode::Queue),
            ]
        );
    }

    #[test]
    fn race_launch_resolves_pending_with_unrecorded_work_purpose() {
        let (mut deferrer, mut server, utilities) = fake_env();
        as_work(|| {
            issue_execute(
                &mut deferrer,
                &mut server,
                &utilities,
                1,
                CubeCount::Static(1, 1, 1),
                KernelArguments::default(),
                stream(1),
            );
        });

        IssuedLaunch::unrecorded(LaunchPurpose::Race).run(|| {
            issue_execute(
                &mut deferrer,
                &mut server,
                &utilities,
                2,
                CubeCount::Static(2, 1, 1),
                KernelArguments::default(),
                stream(2),
            );
        });

        assert_eq!(
            server.events,
            [
                Event::Launch(1, LaunchPurpose::Work, false),
                Event::Launch(2, LaunchPurpose::Race, false),
            ]
        );
    }

    #[test]
    fn allows_deferral_rejects_provisional_purpose() {
        assert!(!allows_deferral(
            false,
            true,
            LaunchPurpose::Provisional,
            false,
            false
        ));
    }

    #[test]
    fn allows_deferral_rejects_open_override() {
        assert!(!allows_deferral(
            false,
            true,
            LaunchPurpose::Work,
            true,
            false
        ));
    }

    #[test]
    fn allows_deferral_rejects_blocking_handle() {
        assert!(!allows_deferral(
            true,
            true,
            LaunchPurpose::Work,
            false,
            false
        ));
    }

    #[test]
    fn allows_deferral_rejects_peer_bindings() {
        assert!(!allows_deferral(
            false,
            true,
            LaunchPurpose::Work,
            false,
            true
        ));
    }

    #[test]
    fn resolve_for_write_ignores_unrelated_buffer() {
        let (mut deferrer, mut server, utilities) = fake_env();
        let bound = handle();
        let unrelated = handle();
        let mut bindings = KernelArguments::default();
        bindings
            .resources
            .push(KernelResource::Buffer(bound.to_binding()));

        as_work(|| {
            issue_execute(
                &mut deferrer,
                &mut server,
                &utilities,
                1,
                CubeCount::Static(1, 1, 1),
                bindings,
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
        let mut bindings = KernelArguments::default();
        bindings
            .resources
            .push(KernelResource::Buffer(bound.to_binding()));

        as_work(|| {
            issue_execute(
                &mut deferrer,
                &mut server,
                &utilities,
                1,
                CubeCount::Static(1, 1, 1),
                bindings,
                stream(1),
            );
        });

        let desc = CopyDescriptor::new(bound.to_binding(), [4].into(), [1].into(), 1);
        deferrer.resolve_for_write(&mut server, &[(desc, Bytes::from_bytes_vec(vec![0; 4]))]);
        assert_eq!(
            server.events,
            [Event::Launch(1, LaunchPurpose::Work, false)]
        );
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

        assert_eq!(
            server.events,
            [Event::Launch(u32::MAX, LaunchPurpose::Work, false)]
        );
    }

    #[test]
    fn initialize_memory_resolves_pending_on_reclaimable_oom() {
        let (mut deferrer, mut server, utilities) = fake_env();
        server.oom_once = true;
        as_work(|| {
            issue_execute(
                &mut deferrer,
                &mut server,
                &utilities,
                1,
                CubeCount::Static(1, 1, 1),
                KernelArguments::default(),
                stream(1),
            );
        });

        let mem = handle().memory;
        deferrer
            .initialize_memory(&mut server, mem, 64, stream(1))
            .expect("reclaim retry should succeed");

        assert_eq!(
            server.events,
            [
                Event::Launch(1, LaunchPurpose::Work, false),
                Event::ReclaimInit,
            ]
        );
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
            issue_execute(
                &mut deferrer,
                &mut server,
                &utilities,
                1,
                CubeCount::Static(1, 1, 1),
                KernelArguments::default(),
                stream(1),
            );
            deferrer.expected.insert(stream(2));
            let dropped_read = deferrer.read(&mut server, Vec::new(), stream(1));
            drop(dropped_read);
        });

        deferrer.resolve_pending(&mut server);

        assert_eq!(
            server.events,
            [Event::Launch(1, LaunchPurpose::Work, false)]
        );
    }

    #[test]
    fn parked_waiter_between_launches_answers_before_later_launch() {
        let (mut deferrer, mut server, utilities) = fake_env();
        let (read_s1, sync_s2) = as_work(|| {
            issue_execute(
                &mut deferrer,
                &mut server,
                &utilities,
                1,
                CubeCount::Static(1, 1, 1),
                KernelArguments::default(),
                stream(1),
            );
            // Make stream 2 expected so stream 1's read parks instead of resolving immediately.
            deferrer.expected.insert(stream(2));
            let read_s1 = deferrer.read(&mut server, Vec::new(), stream(1));
            assert!(server.events.is_empty());

            issue_execute(
                &mut deferrer,
                &mut server,
                &utilities,
                2,
                CubeCount::Static(2, 1, 1),
                KernelArguments::default(),
                stream(2),
            );
            let sync_s2 = deferrer.sync(&mut server, Vec::new(), stream(2));
            (read_s1, sync_s2)
        });

        assert_eq!(
            server.events,
            [
                Event::Launch(1, LaunchPurpose::Work, false),
                Event::Read(stream(1)),
                Event::Launch(2, LaunchPurpose::Work, false),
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
            issue_execute(
                &mut deferrer,
                &mut server,
                &utilities,
                1,
                CubeCount::Static(1, 1, 1),
                KernelArguments::default(),
                stream(1),
            );
            deferrer.expected.insert(stream(2));
            deferrer.read(&mut server, Vec::new(), stream(1))
        });

        deferrer.resolve_when_parked_due(&mut server);
        assert!(server.events.is_empty());

        deferrer.first_parked = Some(Instant::now() - PARK_DELAY);
        deferrer.resolve_when_parked_due(&mut server);

        assert_eq!(
            server.events,
            [
                Event::Launch(1, LaunchPurpose::Work, false),
                Event::Read(stream(1)),
            ]
        );
        block_on(read_s1).expect("due parked read should succeed");
    }

    #[test]
    fn dropping_server_fails_parked_waiter_with_backend_name() {
        let (sender, receiver) = channel::bounded::<DynFut<Result<(), ServerError>>>(1);
        drop(sender);
        let err = block_on(parked_answer::<FakeServer, ()>(
            receiver,
            DeviceId::new(u16::MAX, u16::MAX),
            "cuda",
        ))
        .expect_err("a dropped server should fail parked waiters");

        assert!(
            err.to_string().contains("cuda"),
            "error should name the backend: {err}"
        );
    }
}
