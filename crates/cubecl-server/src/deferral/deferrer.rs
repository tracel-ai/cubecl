//! Crate-private state machine and batch coordinator for cross-stream deferred JIT compilation.

use alloc::{boxed::Box, format, vec::Vec};
use core::time::Duration;
use std::collections::HashSet;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::Instant;

use cubecl_common::bytes::Bytes;
use cubecl_common::device::DeviceId;
use cubecl_common::device_handle::{CallError, DeviceHandle};
use cubecl_environment::backtrace::BackTrace;
use cubecl_environment::{future::DynFut, stream::StreamId};

use super::{
    Backlog, DeferredRunner, MAX_PENDING_LAUNCH_COUNT, PARK_DELAY, ParkedWait, ParkedWaiter,
    PendingLaunch, Resolution, SharedKernel,
};
use crate::compiler::ArtifactId;
use crate::execution::{IssuedLaunch, LaunchPurpose, StatisticsRecorder};
use crate::kernel::CubeKernel;
use crate::memory_management::ManagedMemoryId;
use crate::server::{BufferBinding, CopyDescriptor, CubeCount, KernelArguments, ServerError};

/// Keeps launches waiting for their kernels, and reads and syncs parked behind them, in arrival
/// order, and coordinates parallel batch compilation across streams.
///
/// # Assumptions
///
/// Accessed exclusively on the server's serialized runner thread; `device_id` names the server's
/// registered `DeviceService`.
///
/// # Guarantees
///
/// - Waiting launches run in arrival order with unrecorded [`LaunchPurpose::Work`], and each
///   parked waiter is answered before every launch that arrived after it.
/// - [`binds`](Self::binds) is true for every allocation bound by a waiting launch (local buffers,
///   tensor maps, and dynamic cube count buffers) or by a parked waiter, regardless of slice
///   offset.
/// - [`due`](Self::due) answers [`Resolution::Expected`] once every stream the last resolution
///   answered and every stream that launched since has a parked waiter, or [`Resolution::Delayed`]
///   after [`PARK_DELAY`].
#[derive(Debug)]
pub struct LaunchDeferrer<V> {
    /// Device id for parked-waiter timeout wakeups.
    device_id: DeviceId,
    /// Backend label included in drop diagnostics.
    backend: &'static str,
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
    /// The streams the last resolution answered, which this batch waits for. Membership Usage.
    expected: HashSet<StreamId>,
    /// The streams that launched since the last resolution, which this batch also waits for.
    /// Membership Usage.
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

    /// Whether any deferred launches are currently waiting.
    pub fn has_pending(&self) -> bool {
        self.backlog() != Backlog::Empty
    }

    /// Runs `kernel` now when non-deferrable or already loaded with an empty backlog, or queues
    /// and defers it for batch compilation.
    pub fn defer_or_run<S: DeferredRunner<Variant = V>>(
        server: &mut S,
        kernel: Box<dyn CubeKernel>,
        id: ArtifactId<V>,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
    ) where
        V: Clone,
    {
        if !can_defer_launch::<S>(server.can_defer(stream_id), &bindings) {
            return Self::run_eagerly(server, kernel.as_ref(), id, count, bindings, stream_id);
        }
        server
            .deferred_launches_mut()
            .deferrer_mut()
            .note_launch(stream_id);
        Self::run_or_defer(server, kernel, id, count, bindings, stream_id);
    }

    /// Runs a read immediately when parking is disallowed or no launch waits, otherwise parks it
    /// behind the waiting launches.
    pub fn read<S: DeferredRunner<Variant = V>>(
        server: &mut S,
        descriptors: Vec<CopyDescriptor>,
        stream_id: StreamId,
    ) -> DynFut<Result<Vec<Bytes>, ServerError>> {
        if can_park::<S>(server.deferred_launches().deferrer().backlog()) {
            Self::park_read(server, descriptors, stream_id)
        } else {
            server.run_read(descriptors, stream_id)
        }
    }

    /// Runs a sync immediately when parking is disallowed or no launch waits, otherwise parks it
    /// behind the waiting launches.
    pub fn sync<S: DeferredRunner<Variant = V>>(
        server: &mut S,
        handles: Vec<BufferBinding>,
        stream_id: StreamId,
    ) -> DynFut<Result<(), ServerError>> {
        if can_park::<S>(server.deferred_launches().deferrer().backlog()) {
            Self::park_sync(server, handles, stream_id)
        } else {
            server.run_sync(handles, stream_id)
        }
    }

    /// Compiles every waiting launch's kernel in one batch and runs all waiting launches and
    /// parked waiters in arrival order.
    pub fn resolve_pending<S: DeferredRunner<Variant = V>>(server: &mut S) {
        Self::resolve(server, Resolution::Forced);
    }

    /// Resolves pending launches when `binding` names an allocation bound by a waiting launch or
    /// parked waiter.
    pub fn resolve_for_write<S: DeferredRunner<Variant = V>>(
        server: &mut S,
        binding: &BufferBinding,
    ) {
        if server.deferred_launches().deferrer().binds(binding) {
            Self::resolve_pending(server);
        }
    }

    /// Resolves waiting launches when parked waiters are due at the current instant.
    pub fn resolve_when_parked_due<S: DeferredRunner<Variant = V>>(server: &mut S) {
        if let Some(resolution) = server.deferred_launches().deferrer().due(Instant::now()) {
            Self::resolve(server, resolution);
        }
    }
}

impl<V> LaunchDeferrer<V> {
    fn note_launch(&mut self, stream: StreamId) {
        self.launched.insert(stream);
    }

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

    fn park(&mut self, waiter: ParkedWaiter, now: Instant) {
        self.bound
            .extend(waiter.bindings().map(|binding| binding.memory.id()));
        self.first_parked.get_or_insert(now);
        self.parked_streams.insert(waiter.stream);
        self.waiters.push((self.launches.len(), waiter));
    }

    fn due(&self, now: Instant) -> Option<Resolution> {
        if self.parked_streams.is_empty() {
            return None;
        }
        if self
            .expected
            .union(&self.launched)
            .all(|stream| self.parked_streams.contains(stream))
        {
            return Some(Resolution::Expected);
        }
        (self.parked_for(now) >= PARK_DELAY).then_some(Resolution::Delayed)
    }

    fn parked_for(&self, now: Instant) -> Duration {
        self.first_parked
            .map_or(Duration::ZERO, |first| now.saturating_duration_since(first))
    }

    fn backlog(&self) -> Backlog {
        match self.launches.len() {
            0 => Backlog::Empty,
            len if len < self.launch_bound() => Backlog::Waiting,
            _ => Backlog::Full,
        }
    }

    fn binds(&self, binding: &BufferBinding) -> bool {
        self.bound.contains(&binding.memory.id())
    }

    fn launch_bound(&self) -> usize {
        MAX_PENDING_LAUNCH_COUNT.max(2 * self.expected.len())
    }

    fn ids(&self) -> impl Iterator<Item = &ArtifactId<V>> {
        self.launches.iter().map(|launch| &launch.id)
    }

    fn drain_into(
        &mut self,
        resolving: &mut Vec<PendingLaunch<V>>,
        answering: &mut Vec<(usize, ParkedWaiter)>,
        resolution: Resolution,
    ) {
        self.expected.clear();
        self.expected.extend(self.parked_streams.drain());
        self.expected.extend(
            self.launches
                .iter()
                .map(|launch| launch.stream)
                .filter(|_| resolution != Resolution::Delayed),
        );
        resolving.append(&mut self.launches);
        answering.append(&mut self.waiters);
        self.bound.clear();
        self.launched.clear();
        self.first_parked = None;
    }

    fn run_eagerly<S: DeferredRunner<Variant = V>>(
        server: &mut S,
        kernel: &dyn CubeKernel,
        id: ArtifactId<V>,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
    ) {
        Self::resolve_pending(server);
        server.run_launch(kernel, id, count, bindings, stream_id);
    }

    fn run_or_defer<S: DeferredRunner<Variant = V>>(
        server: &mut S,
        kernel: Box<dyn CubeKernel>,
        id: ArtifactId<V>,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
    ) where
        V: Clone,
    {
        if Self::runs_now(server, &id) {
            server.run_launch(kernel.as_ref(), id, count, bindings, stream_id)
        } else {
            Self::defer_launch(server, kernel, id, count, bindings, stream_id)
        }
    }

    fn runs_now<S: DeferredRunner<Variant = V>>(server: &S, id: &ArtifactId<V>) -> bool {
        server.deferred_launches().deferrer().backlog() == Backlog::Empty
            && server.is_kernel_loaded(id)
    }

    fn has_unloaded_kernel<S: DeferredRunner<Variant = V>>(server: &S) -> bool {
        server
            .deferred_launches()
            .deferrer()
            .ids()
            .any(|id| !server.is_kernel_loaded(id))
    }

    fn defer_launch<S: DeferredRunner<Variant = V>>(
        server: &mut S,
        kernel: Box<dyn CubeKernel>,
        id: ArtifactId<V>,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
    ) where
        V: Clone,
    {
        let kernel = SharedKernel::from(kernel);
        server.enqueue_kernel(kernel.to_boxed(), id.variant.clone());
        server
            .deferred_launches_mut()
            .deferrer_mut()
            .defer(PendingLaunch {
                kernel,
                id,
                count,
                bindings,
                stream: stream_id,
            });
        Self::resolve_when_full(server);
        Self::resolve_when_parked_due(server);
    }

    fn resolve_when_full<S: DeferredRunner<Variant = V>>(server: &mut S) {
        if server.deferred_launches().deferrer().backlog() == Backlog::Full {
            Self::resolve_pending(server);
        }
    }

    fn resolve<S: DeferredRunner<Variant = V>>(server: &mut S, resolution: Resolution) {
        if server.deferred_launches().deferrer().backlog() == Backlog::Empty {
            return;
        }
        let unloaded = Self::has_unloaded_kernel(server);
        // Drain before compilation so an unwind in `prepare_compile` or `compile_queued` leaves
        // no stale backlog to re-panic on the next wakeup and disconnects waiting channels cleanly.
        let deferrer = server.deferred_launches_mut().deferrer_mut();
        let mut resolving = core::mem::take(&mut deferrer.resolving);
        let mut answering = core::mem::take(&mut deferrer.answering);
        deferrer.drain_into(&mut resolving, &mut answering, resolution);
        Self::compile_batch(server, unloaded);
        Self::dispatch_batch(server, &mut resolving, &mut answering);
        let deferrer = server.deferred_launches_mut().deferrer_mut();
        deferrer.resolving = resolving;
        deferrer.answering = answering;
    }

    fn compile_batch<S: DeferredRunner<Variant = V>>(server: &mut S, unloaded: bool) {
        if unloaded {
            server.prepare_compile();
        }
        server.compile_queued();
    }

    fn dispatch_batch<S: DeferredRunner<Variant = V>>(
        server: &mut S,
        resolving: &mut Vec<PendingLaunch<V>>,
        answering: &mut Vec<(usize, ParkedWaiter)>,
    ) {
        // Only launches issued for the work under no override wait, so they run unrecorded as the
        // work's, whatever launch or override resolves them.
        let work = IssuedLaunch::unrecorded(LaunchPurpose::Work);
        let mut waiters = answering.drain(..).peekable();
        for (index, launch) in resolving.drain(..).enumerate() {
            while let Some((_, waiter)) = waiters.next_if(|(before, _)| *before <= index) {
                Self::answer(server, waiter);
            }
            let PendingLaunch {
                kernel,
                id,
                count,
                bindings,
                stream,
            } = launch;
            work.run(|| server.run_launch(kernel.as_kernel(), id, count, bindings, stream));
        }
        waiters.for_each(|(_, waiter)| Self::answer(server, waiter));
    }

    fn park_read<S: DeferredRunner<Variant = V>>(
        server: &mut S,
        descriptors: Vec<CopyDescriptor>,
        stream_id: StreamId,
    ) -> DynFut<Result<Vec<Bytes>, ServerError>> {
        let (answer, waiting) = mpsc::channel();
        let (device_id, backend) = {
            let deferrer = server.deferred_launches().deferrer();
            (deferrer.device_id, deferrer.backend)
        };
        Self::park_waiter(
            server,
            ParkedWaiter {
                stream: stream_id,
                wait: ParkedWait::Read {
                    descriptors,
                    answer,
                },
            },
        );
        Box::pin(parked_answer::<S, _>(waiting, device_id, backend))
    }

    fn park_sync<S: DeferredRunner<Variant = V>>(
        server: &mut S,
        handles: Vec<BufferBinding>,
        stream_id: StreamId,
    ) -> DynFut<Result<(), ServerError>> {
        let (answer, waiting) = mpsc::channel();
        let (device_id, backend) = {
            let deferrer = server.deferred_launches().deferrer();
            (deferrer.device_id, deferrer.backend)
        };
        Self::park_waiter(
            server,
            ParkedWaiter {
                stream: stream_id,
                wait: ParkedWait::Sync { handles, answer },
            },
        );
        Box::pin(parked_answer::<S, _>(waiting, device_id, backend))
    }

    fn park_waiter<S: DeferredRunner<Variant = V>>(server: &mut S, waiter: ParkedWaiter) {
        server
            .deferred_launches_mut()
            .deferrer_mut()
            .park(waiter, Instant::now());
        Self::resolve_when_parked_due(server);
    }

    fn answer<S: DeferredRunner<Variant = V>>(server: &mut S, waiter: ParkedWaiter) {
        let stream = waiter.stream;
        match waiter.wait {
            ParkedWait::Read {
                descriptors,
                answer,
            } => drop(answer.send(server.run_read(descriptors, stream))),
            ParkedWait::Sync { handles, answer } => {
                drop(answer.send(server.run_sync(handles, stream)))
            }
        }
    }
}

/// Whether a launch may wait for its kernel.
fn can_defer_launch<S: DeferredRunner>(server_can_defer: bool, bindings: &KernelArguments) -> bool {
    allows_deferral(
        DeviceHandle::<S>::is_blocking(),
        server_can_defer,
        LaunchPurpose::running(),
        StatisticsRecorder::current().is_some(),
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

/// Whether a read or sync may park behind waiting launches.
fn can_park<S: DeferredRunner>(backlog: Backlog) -> bool {
    !DeviceHandle::<S>::is_blocking() && backlog != Backlog::Empty
}

/// The dynamic cube count buffer binding, when `count` is dynamic.
fn dynamic_count(count: &CubeCount) -> Option<&BufferBinding> {
    match count {
        CubeCount::Dynamic(binding) => Some(binding),
        CubeCount::Static(..) => None,
    }
}

/// The answer of a parked call: whatever the server sends, asking the existing device runner to
/// resolve each time [`PARK_DELAY`] passes without one, so a waiter is never left parked.
async fn parked_answer<S: DeferredRunner, T: Send + 'static>(
    waiting: Receiver<DynFut<Result<T, ServerError>>>,
    device_id: DeviceId,
    backend: &'static str,
) -> Result<T, ServerError> {
    loop {
        match waiting.recv_timeout(PARK_DELAY) {
            Ok(answer) => return answer.await,
            Err(RecvTimeoutError::Timeout) => {
                if let Some(answer) = wake_parked_runner::<S, T>(&waiting, device_id, backend)? {
                    return answer.await;
                }
            }
            Err(RecvTimeoutError::Disconnected) => return Err(server_dropped(backend)),
        }
    }
}

/// Nudges an already-registered runner to resolve due parked waiters, returning any answer that
/// arrived before the runner closed or failing when the runner is gone.
fn wake_parked_runner<S: DeferredRunner, T: Send + 'static>(
    waiting: &Receiver<DynFut<Result<T, ServerError>>>,
    device_id: DeviceId,
    backend: &'static str,
) -> Result<Option<DynFut<Result<T, ServerError>>>, ServerError> {
    let Some(handle) = DeviceHandle::<S>::try_get(device_id) else {
        return match waiting.try_recv() {
            Ok(answer) => Ok(Some(answer)),
            Err(_) => Err(server_dropped(backend)),
        };
    };
    match handle
        .spawn(|server: &mut S| LaunchDeferrer::resolve_when_parked_due(server))
        .join()
    {
        Ok(()) => Ok(None),
        Err(err) => handle_wakeup_error(err, waiting, backend),
    }
}

/// Resumes a runner panic raised during timeout resolution, or maps a closed/disconnected runner
/// to either an already-sent answer or a drop error.
fn handle_wakeup_error<T: Send + 'static>(
    err: CallError,
    waiting: &Receiver<DynFut<Result<T, ServerError>>>,
    backend: &'static str,
) -> Result<Option<DynFut<Result<T, ServerError>>>, ServerError> {
    if let Some(payload) = err.into_panic() {
        std::panic::resume_unwind(payload);
    }
    match waiting.try_recv() {
        Ok(answer) => Ok(Some(answer)),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deferral::DeferredLaunches;
    use crate::id::KernelId;
    use crate::kernel::{KernelDefinition, KernelMetadata};
    use crate::server::{Handle, KernelResource};
    use alloc::{string::ToString, vec};
    use cubecl_common::device::{DeviceId, DeviceService, ServerUtilitiesHandle, ServiceId};
    use cubecl_environment::future::block_on;
    use cubecl_ir::{ElemType, UIntKind};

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
    }

    struct FakeRunner {
        deferred: DeferredLaunches<u32>,
        can_defer: bool,
        loaded: HashSet<ArtifactId<u32>>,
        queued: Vec<ArtifactId<u32>>,
        prepare_compile_count: usize,
        compile_queued_count: usize,
        events: Vec<Event>,
    }

    impl FakeRunner {
        fn new() -> Self {
            Self {
                deferred: DeferredLaunches::new(DeviceId::new(0, 0), "fake"),
                can_defer: true,
                loaded: HashSet::new(),
                queued: Vec::new(),
                prepare_compile_count: 0,
                compile_queued_count: 0,
                events: Vec::new(),
            }
        }
    }

    impl DeviceService for FakeRunner {
        fn init(_device_id: DeviceId) -> Self {
            Self::new()
        }

        fn utilities(&self) -> ServerUtilitiesHandle {
            unreachable!("unit tests never read utilities")
        }
    }

    impl DeferredRunner for FakeRunner {
        type Variant = u32;

        fn deferred_launches(&self) -> &DeferredLaunches<u32> {
            &self.deferred
        }

        fn deferred_launches_mut(&mut self) -> &mut DeferredLaunches<u32> {
            &mut self.deferred
        }

        fn can_defer(&self, _stream_id: StreamId) -> bool {
            self.can_defer
        }

        fn is_kernel_loaded(&self, id: &ArtifactId<u32>) -> bool {
            self.loaded.contains(id)
        }

        fn enqueue_kernel(&mut self, kernel: Box<dyn CubeKernel>, variant: u32) {
            let id = ArtifactId {
                kernel: kernel.id(),
                variant,
            };
            if !self.loaded.contains(&id) {
                self.queued.push(id);
            }
        }

        fn prepare_compile(&mut self) {
            self.prepare_compile_count += 1;
        }

        fn compile_queued(&mut self) {
            self.compile_queued_count += 1;
            self.loaded.extend(self.queued.drain(..));
        }

        fn run_launch(
            &mut self,
            _kernel: &dyn CubeKernel,
            id: ArtifactId<u32>,
            count: CubeCount,
            _bindings: KernelArguments,
            _stream_id: StreamId,
        ) {
            self.loaded.insert(id);
            let tag = match count {
                CubeCount::Static(tag, _, _) => tag,
                CubeCount::Dynamic(_) => u32::MAX,
            };
            self.events.push(Event::Launch(
                tag,
                LaunchPurpose::running(),
                StatisticsRecorder::current().is_some(),
            ));
        }

        fn run_read(
            &mut self,
            _descriptors: Vec<CopyDescriptor>,
            stream_id: StreamId,
        ) -> DynFut<Result<Vec<Bytes>, ServerError>> {
            self.events.push(Event::Read(stream_id));
            Box::pin(async { Ok(Vec::new()) })
        }

        fn run_sync(
            &mut self,
            _handles: Vec<BufferBinding>,
            stream_id: StreamId,
        ) -> DynFut<Result<(), ServerError>> {
            self.events.push(Event::Sync(stream_id));
            Box::pin(async { Ok(()) })
        }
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
        let (answer, _) = mpsc::channel();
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
        let (answer, _) = mpsc::channel();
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
        let mut deferrer = LaunchDeferrer::new(DeviceId::new(0, 0), "test");
        let now = Instant::now();
        for stream in streams {
            deferrer.park(parked_on(*stream), now);
        }
        deferrer.drain_into(&mut Vec::new(), &mut Vec::new(), Resolution::Expected);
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

    #[test]
    fn drain_leaves_it_empty() {
        let buffer = handle();
        let mut deferrer = LaunchDeferrer::new(DeviceId::new(0, 0), "test");
        deferrer.defer(launch(0, &[&buffer]));

        deferrer.drain_into(&mut Vec::new(), &mut Vec::new(), Resolution::Forced);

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

        assert_eq!(deferrer.due(now), Some(Resolution::Expected));
    }

    #[test]
    fn waits_for_an_expected_stream_missing() {
        let mut deferrer = expecting(&[stream(1), stream(2)]);
        let now = Instant::now();
        deferrer.park(parked_on(stream(1)), now);

        assert_eq!(deferrer.due(now), None);
    }

    #[test]
    fn the_delay_drops_a_quiet_stream() {
        let mut deferrer = expecting(&[stream(1), stream(2)]);
        let now = Instant::now();
        deferrer.park(parked_on(stream(1)), now);
        assert_eq!(deferrer.due(now + PARK_DELAY), Some(Resolution::Delayed));

        deferrer.drain_into(&mut Vec::new(), &mut Vec::new(), Resolution::Delayed);
        deferrer.park(parked_on(stream(1)), now);

        assert_eq!(deferrer.due(now), Some(Resolution::Expected));
    }

    #[test]
    fn a_new_stream_joins_the_batch() {
        let mut deferrer = expecting(&[stream(1)]);
        let now = Instant::now();
        deferrer.note_launch(stream(3));
        deferrer.park(parked_on(stream(1)), now);
        assert_eq!(deferrer.due(now), None);

        deferrer.park(parked_on(stream(3)), now);

        assert_eq!(deferrer.due(now), Some(Resolution::Expected));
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
    fn loaded_kernel_with_empty_backlog_runs_immediately() {
        let mut runner = FakeRunner::new();
        let (kernel, id) = artifact_id(1);
        runner.loaded.insert(id.clone());

        as_work(|| {
            LaunchDeferrer::defer_or_run(
                &mut runner,
                kernel,
                id,
                CubeCount::Static(1, 1, 1),
                KernelArguments::default(),
                stream(1),
            );
        });

        assert_eq!(
            runner.events,
            [Event::Launch(1, LaunchPurpose::Work, false)]
        );
        assert_eq!(runner.compile_queued_count, 0);
    }

    #[test]
    fn unloaded_kernel_defers_and_compiles_on_resolve() {
        let mut runner = FakeRunner::new();
        let (k1, id1) = artifact_id(1);
        let (k2, id2) = artifact_id(2);
        runner.loaded.insert(id2.clone());

        as_work(|| {
            LaunchDeferrer::defer_or_run(
                &mut runner,
                k1,
                id1,
                CubeCount::Static(1, 1, 1),
                KernelArguments::default(),
                stream(1),
            );
            LaunchDeferrer::defer_or_run(
                &mut runner,
                k2,
                id2,
                CubeCount::Static(2, 1, 1),
                KernelArguments::default(),
                stream(1),
            );
        });
        assert!(runner.events.is_empty());

        LaunchDeferrer::resolve_pending(&mut runner);

        assert_eq!(runner.prepare_compile_count, 1);
        assert_eq!(runner.compile_queued_count, 1);
        assert_eq!(
            runner.events,
            [
                Event::Launch(1, LaunchPurpose::Work, false),
                Event::Launch(2, LaunchPurpose::Work, false),
            ]
        );
    }

    #[test]
    fn resolve_pending_on_empty_backlog_is_a_no_op() {
        let mut runner = FakeRunner::new();

        LaunchDeferrer::resolve_pending(&mut runner);

        assert_eq!(runner.prepare_compile_count, 0);
        assert_eq!(runner.compile_queued_count, 0);
        assert!(runner.events.is_empty());
    }

    #[test]
    fn defer_or_run_resolves_when_backlog_reaches_bound() {
        let mut runner = FakeRunner::new();
        as_work(|| {
            for index in 1..MAX_PENDING_LAUNCH_COUNT {
                let (kernel, id) = artifact_id(index as u32);
                LaunchDeferrer::defer_or_run(
                    &mut runner,
                    kernel,
                    id,
                    CubeCount::Static(index as u32, 1, 1),
                    KernelArguments::default(),
                    stream(1),
                );
            }
            assert!(runner.events.is_empty());

            let (last, last_id) = artifact_id(MAX_PENDING_LAUNCH_COUNT as u32);
            LaunchDeferrer::defer_or_run(
                &mut runner,
                last,
                last_id,
                CubeCount::Static(MAX_PENDING_LAUNCH_COUNT as u32, 1, 1),
                KernelArguments::default(),
                stream(1),
            );
        });

        assert_eq!(runner.events.len(), MAX_PENDING_LAUNCH_COUNT);
        assert!(!DeferredLaunches::has_pending(&runner));
    }

    #[test]
    fn non_deferrable_stream_resolves_pending_and_runs_immediately() {
        let mut runner = FakeRunner::new();
        let (k1, id1) = artifact_id(1);
        as_work(|| {
            LaunchDeferrer::defer_or_run(
                &mut runner,
                k1,
                id1,
                CubeCount::Static(1, 1, 1),
                KernelArguments::default(),
                stream(1),
            );

            runner.can_defer = false;
            let (k2, id2) = artifact_id(2);
            LaunchDeferrer::defer_or_run(
                &mut runner,
                k2,
                id2,
                CubeCount::Static(2, 1, 1),
                KernelArguments::default(),
                stream(2),
            );
        });

        assert_eq!(
            runner.events,
            [
                Event::Launch(1, LaunchPurpose::Work, false),
                Event::Launch(2, LaunchPurpose::Work, false),
            ]
        );
    }

    #[test]
    fn non_deferrable_launch_on_empty_backlog_does_not_join_launched_streams() {
        let mut runner = FakeRunner::new();
        let (race_kernel, race_id) = artifact_id(1);
        IssuedLaunch::unrecorded(LaunchPurpose::Race).run(|| {
            LaunchDeferrer::defer_or_run(
                &mut runner,
                race_kernel,
                race_id,
                CubeCount::Static(1, 1, 1),
                KernelArguments::default(),
                stream(1),
            );
        });

        let (work_kernel, work_id) = artifact_id(2);
        let read_s2 = as_work(|| {
            LaunchDeferrer::defer_or_run(
                &mut runner,
                work_kernel,
                work_id,
                CubeCount::Static(2, 1, 1),
                KernelArguments::default(),
                stream(2),
            );
            LaunchDeferrer::read(&mut runner, Vec::new(), stream(2))
        });

        assert_eq!(
            runner.events,
            [
                Event::Launch(1, LaunchPurpose::Race, false),
                Event::Launch(2, LaunchPurpose::Work, false),
                Event::Read(stream(2)),
            ]
        );
        block_on(read_s2).expect("stream 2 should resolve without waiting on stream 1");
    }

    #[test]
    fn race_launch_resolves_pending_with_unrecorded_work_purpose() {
        let mut runner = FakeRunner::new();
        let (k1, id1) = artifact_id(1);
        as_work(|| {
            LaunchDeferrer::defer_or_run(
                &mut runner,
                k1,
                id1,
                CubeCount::Static(1, 1, 1),
                KernelArguments::default(),
                stream(1),
            );
        });

        let (k2, id2) = artifact_id(2);
        IssuedLaunch::unrecorded(LaunchPurpose::Race).run(|| {
            LaunchDeferrer::defer_or_run(
                &mut runner,
                k2,
                id2,
                CubeCount::Static(2, 1, 1),
                KernelArguments::default(),
                stream(2),
            );
        });

        assert_eq!(
            runner.events,
            [
                Event::Launch(1, LaunchPurpose::Work, false),
                Event::Launch(2, LaunchPurpose::Race, false),
            ]
        );
    }

    #[test]
    fn allows_deferral_accepts_plain_work_launch() {
        assert!(allows_deferral(
            false,
            true,
            LaunchPurpose::Work,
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
        let mut runner = FakeRunner::new();
        let bound = handle();
        let unrelated = handle();
        let mut bindings = KernelArguments::default();
        bindings
            .resources
            .push(KernelResource::Buffer(bound.to_binding()));

        let (k1, id1) = artifact_id(1);
        as_work(|| {
            LaunchDeferrer::defer_or_run(
                &mut runner,
                k1,
                id1,
                CubeCount::Static(1, 1, 1),
                bindings,
                stream(1),
            );
        });

        LaunchDeferrer::resolve_for_write(&mut runner, &unrelated.to_binding());
        assert!(runner.events.is_empty());
    }

    #[test]
    fn resolve_for_write_resolves_bound_buffer() {
        let mut runner = FakeRunner::new();
        let bound = handle();
        let mut bindings = KernelArguments::default();
        bindings
            .resources
            .push(KernelResource::Buffer(bound.to_binding()));

        let (k1, id1) = artifact_id(1);
        as_work(|| {
            LaunchDeferrer::defer_or_run(
                &mut runner,
                k1,
                id1,
                CubeCount::Static(1, 1, 1),
                bindings,
                stream(1),
            );
        });

        LaunchDeferrer::resolve_for_write(&mut runner, &bound.to_binding());
        assert_eq!(
            runner.events,
            [Event::Launch(1, LaunchPurpose::Work, false)]
        );
    }

    #[test]
    fn resolve_for_write_resolves_dynamic_count_buffer() {
        let mut runner = FakeRunner::new();
        let count_buffer = handle();
        let (k1, id1) = artifact_id(1);
        as_work(|| {
            LaunchDeferrer::defer_or_run(
                &mut runner,
                k1,
                id1,
                CubeCount::Dynamic(count_buffer.to_binding()),
                KernelArguments::default(),
                stream(1),
            );
        });

        LaunchDeferrer::resolve_for_write(&mut runner, &count_buffer.to_binding());

        assert_eq!(
            runner.events,
            [Event::Launch(u32::MAX, LaunchPurpose::Work, false)]
        );
    }

    #[test]
    fn read_runs_immediately_when_backlog_empty() {
        let mut runner = FakeRunner::new();
        let read_fut = LaunchDeferrer::read(&mut runner, Vec::new(), stream(1));

        block_on(read_fut).expect("read on empty backlog should run immediately");
        assert_eq!(runner.events, [Event::Read(stream(1))]);
    }

    #[test]
    fn sync_runs_immediately_when_backlog_empty() {
        let mut runner = FakeRunner::new();
        let sync_fut = LaunchDeferrer::sync(&mut runner, Vec::new(), stream(1));

        block_on(sync_fut).expect("sync on empty backlog should run immediately");
        assert_eq!(runner.events, [Event::Sync(stream(1))]);
    }

    #[test]
    fn parked_waiter_between_launches_answers_before_later_launch() {
        let mut runner = FakeRunner::new();
        let (k1, id1) = artifact_id(1);
        let (k2, id2) = artifact_id(2);
        let (read_s1, sync_s2) = as_work(|| {
            LaunchDeferrer::defer_or_run(
                &mut runner,
                k1,
                id1,
                CubeCount::Static(1, 1, 1),
                KernelArguments::default(),
                stream(1),
            );
            // Make stream 2 expected so stream 1's read parks instead of resolving immediately.
            runner
                .deferred_launches_mut()
                .deferrer_mut()
                .note_launch(stream(2));
            let read_s1 = LaunchDeferrer::read(&mut runner, Vec::new(), stream(1));
            assert!(runner.events.is_empty());

            LaunchDeferrer::defer_or_run(
                &mut runner,
                k2,
                id2,
                CubeCount::Static(2, 1, 1),
                KernelArguments::default(),
                stream(2),
            );
            let sync_s2 = LaunchDeferrer::sync(&mut runner, Vec::new(), stream(2));
            (read_s1, sync_s2)
        });

        assert_eq!(
            runner.events,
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
        let mut runner = FakeRunner::new();
        let (k1, id1) = artifact_id(1);
        let read_s1 = as_work(|| {
            LaunchDeferrer::defer_or_run(
                &mut runner,
                k1,
                id1,
                CubeCount::Static(1, 1, 1),
                KernelArguments::default(),
                stream(1),
            );
            runner
                .deferred_launches_mut()
                .deferrer_mut()
                .note_launch(stream(2));
            LaunchDeferrer::read(&mut runner, Vec::new(), stream(1))
        });

        LaunchDeferrer::resolve_when_parked_due(&mut runner);
        assert!(runner.events.is_empty());

        runner.deferred_launches_mut().deferrer_mut().first_parked =
            Some(Instant::now() - PARK_DELAY);
        LaunchDeferrer::resolve_when_parked_due(&mut runner);

        assert_eq!(
            runner.events,
            [
                Event::Launch(1, LaunchPurpose::Work, false),
                Event::Read(stream(1)),
            ]
        );
        block_on(read_s1).expect("due parked read should succeed");
    }

    #[test]
    fn dropping_server_fails_parked_waiter_with_backend_name() {
        let (sender, receiver) = mpsc::channel::<DynFut<Result<(), ServerError>>>();
        drop(sender);
        let err = block_on(parked_answer::<FakeRunner, ()>(
            receiver,
            DeviceId::new(0, 0),
            "cuda",
        ))
        .expect_err("a dropped server should fail parked waiters");

        assert!(
            err.to_string().contains("cuda"),
            "error should name the backend: {err}"
        );
    }

    #[test]
    fn unregistered_runner_fails_parked_waiter_without_initializing() {
        let (_sender, receiver) = mpsc::channel::<DynFut<Result<(), ServerError>>>();
        let err = block_on(parked_answer::<FakeRunner, ()>(
            receiver,
            DeviceId::new(u16::MAX, u16::MAX),
            "hip",
        ))
        .expect_err("an unregistered runner should fail after timeout");

        assert!(
            err.to_string().contains("hip"),
            "error should name the backend: {err}"
        );
    }
}
