//! Public compute server wrapper for cross-stream deferred batch JIT compilation.

use alloc::{boxed::Box, sync::Arc, vec::Vec};

use cubecl_common::bytes::Bytes;
use cubecl_common::device::{
    DeviceId, DeviceService, DeviceServiceStage, ServerUtilitiesHandle, ServiceId,
};
use cubecl_common::profile::ProfileDuration;
use cubecl_environment::{future::DynFut, stream::StreamId};

use super::DeferredRunner;
#[cfg(multi_threading)]
use super::LaunchDeferrer;
use crate::execution::LaunchMode;
use crate::id::GraphId;
use crate::kernel::CubeKernel;
use crate::logging::ServerLogger;
use crate::memory_management::{ManagedMemoryHandle, MemoryAllocationMode, StreamMemoryReport};
use crate::server::{
    BufferBinding, CommunicationTiming, ComputeWait, CopyDescriptor, CubeCount, Handle,
    KernelArguments, PeerAccess, ProfileError, ProfilingToken, Reduction, SendOutcome, SendReport,
    Server, ServerCommunication, ServerError, ServerStorage, ServerStreamInterop, ServerUtilities,
};
use crate::storage::{HostImport, ManagedResource, StorageAllocator};

/// Compute server wrapper that coordinates cross-stream deferred batch JIT compilation around an
/// eager [`DeferredRunner`].
///
/// Launches issued for work whose kernels are not loaded wait together across streams while reads,
/// syncs, and async checks park behind them. Once every expected stream parks when more than one
/// is expected, a waiter reaches the park delay, the backlog fills, or an observing call arrives,
/// all waiting kernels compile in one parallel batch and the launches and waiters execute in
/// arrival order.
///
/// On single-threaded builds, every call forwards directly to the inner server with no deferral.
///
/// # Assumptions
///
/// - `device_id` passed to [`new`](Self::new) names this server's registered `DeviceService`
///   instance.
/// - Under multi-threading, its device handle runs its calls on a runner thread of its own.
/// - Every parked read, sync, or async check is awaited outside any task its device's handle runs
///   on this server: resolving inside one would borrow the server that task already holds.
///
/// # Guarantees
///
/// - Every deferred launch has the observable effect of one compiled and dispatched on arrival:
///   the same outputs, the same failure claims, and the same ordering against reads, syncs, async
///   checks, and host writes to shared allocations (including dynamic cube count buffers).
/// - When no launch is waiting, a warm `LaunchMode::Execute` hit runs in one cache lookup with no
///   locks, no heap allocations, and no deferral bookkeeping; reads, syncs, async checks, and
///   writes pay only an empty-backlog check before forwarding to the inner server.
/// - Launches issued while any graph capture is active, while any profiling window is open, while
///   holding peer bindings, during a race or provisional run, or under an open statistics override
///   resolve pending launches and run eagerly.
/// - An allocation refused in a way making room may fix resolves the waiting launches, then makes
///   room and retries once.
/// - Every function of `Server`, `ServerCommunication`, `ServerStorage` and `DeviceService` is
///   forwarded to the inner server by a function of its own, none left to a default body.
/// - Pending launches and parked waiters drop before the inner server drops, releasing all held
///   buffer bindings prior to inner pool teardown.
/// - A parked read, sync, or async check awaits asynchronously without blocking executor threads,
///   skips device work if its future is dropped before resolution, and returns a [`ServerError`]
///   if the server drops while it remains parked.
/// - A parked read, sync, or async check polled on its device's own runner thread outside any task
///   holding this server, as inside `Client::exclusive`, resolves the waiting launches there
///   rather than wait for a wakeup that runner cannot run.
/// - A panic while a batch runs propagates, held for the next waiting call as an eager launch's
///   panic is: the launches after the one that panicked keep waiting, with their bindings, and run
///   in order at the next resolution, and the waiters parked after it answer a [`ServerError`].
#[derive(Debug)]
pub struct DeferredServer<S: DeferredRunner> {
    // Declared before `inner` so pending launches and parked waiters drop first, releasing every
    // held buffer binding before `inner`'s `Drop` cleans up memory pools.
    #[cfg(multi_threading)]
    deferrer: LaunchDeferrer<S>,
    utilities: Arc<ServerUtilities>,
    inner: S,
}

impl<S: DeferredRunner> DeferredServer<S> {
    /// Wraps `inner` with deferred batch JIT compilation for `device_id`.
    ///
    /// # Panics
    ///
    /// When `inner` serves another service than this server on `device_id`, against the
    /// Assumption that `device_id` names this server's registered service.
    pub fn new(device_id: DeviceId, inner: S) -> Self {
        let utilities = Server::utilities(&inner);
        assert_eq!(
            utilities.service,
            ServiceId::of::<Self>(device_id),
            "the inner server should serve the deferred server's service on {device_id}"
        );
        Self {
            #[cfg(multi_threading)]
            deferrer: LaunchDeferrer::new(device_id, utilities.name),
            utilities,
            inner,
        }
    }
}

impl<S: DeferredRunner> DeferredServer<S> {
    /// Compiles every waiting launch's kernel in one batch and runs the waiting launches and
    /// parked waiters in arrival order.
    #[inline]
    pub(crate) fn resolve_pending(&mut self) {
        #[cfg(multi_threading)]
        self.deferrer.resolve_pending(&mut self.inner);
    }

    #[cfg(multi_threading)]
    pub(crate) fn resolve_when_parked_due(&mut self) {
        self.deferrer.resolve_when_parked_due(&mut self.inner);
    }

    /// The eager server this one wraps.
    #[cfg(test)]
    pub(crate) fn inner(&self) -> &S {
        &self.inner
    }

    /// The eager server this one wraps, for a test to set up.
    #[cfg(test)]
    pub(crate) fn inner_mut(&mut self) -> &mut S {
        &mut self.inner
    }
}

#[deny(clippy::missing_trait_methods)]
impl<S: DeferredRunner> DeviceService for DeferredServer<S> {
    fn init(device_id: DeviceId) -> Self {
        Self::new(device_id, S::init(device_id))
    }

    fn utilities(&self) -> ServerUtilitiesHandle {
        self.utilities.clone() as ServerUtilitiesHandle
    }

    fn stage() -> DeviceServiceStage {
        S::stage()
    }
}

#[deny(clippy::missing_trait_methods)]
impl<S: DeferredRunner> Server for DeferredServer<S> {
    #[inline]
    fn initialize_memory(
        &mut self,
        memory: ManagedMemoryHandle,
        size: u64,
        stream_id: StreamId,
    ) -> Result<(), ServerError> {
        #[cfg(multi_threading)]
        let deferrer = &mut self.deferrer;
        self.inner
            .initialize_memory_with(memory, size, stream_id, |inner, retry| {
                #[cfg(multi_threading)]
                deferrer.resolve_pending(inner);
                inner.reclaim_and_initialize(retry)
            })
    }

    #[inline]
    fn import_host_memory(
        &mut self,
        host: HostImport,
        stream_id: StreamId,
    ) -> Result<Handle, ServerError> {
        self.inner.import_host_memory(host, stream_id)
    }

    #[inline]
    fn staging(&mut self, sizes: &[usize], stream_id: StreamId) -> Result<Vec<Bytes>, ServerError> {
        self.inner.staging(sizes, stream_id)
    }

    #[inline]
    fn logger(&self) -> Arc<ServerLogger> {
        self.inner.logger()
    }

    #[inline]
    fn utilities(&self) -> Arc<ServerUtilities> {
        self.utilities.clone()
    }

    #[inline]
    fn read(
        &mut self,
        descriptors: Vec<CopyDescriptor>,
        stream_id: StreamId,
    ) -> DynFut<Result<Vec<Bytes>, ServerError>> {
        #[cfg(multi_threading)]
        {
            self.deferrer.read(&mut self.inner, descriptors, stream_id)
        }
        #[cfg(not(multi_threading))]
        {
            self.inner.read(descriptors, stream_id)
        }
    }

    #[inline]
    fn write(&mut self, descriptors: Vec<(CopyDescriptor, Bytes)>, stream_id: StreamId) {
        #[cfg(multi_threading)]
        self.deferrer
            .resolve_for_write(&mut self.inner, &descriptors);
        self.inner.write(descriptors, stream_id);
    }

    #[inline]
    fn sync(
        &mut self,
        handles: Vec<BufferBinding>,
        stream_id: StreamId,
    ) -> DynFut<Result<(), ServerError>> {
        #[cfg(multi_threading)]
        {
            self.deferrer.sync(&mut self.inner, handles, stream_id)
        }
        #[cfg(not(multi_threading))]
        {
            self.inner.sync(handles, stream_id)
        }
    }

    #[inline]
    fn check(
        &mut self,
        handles: Vec<BufferBinding>,
        stream_id: StreamId,
    ) -> Result<(), ServerError> {
        self.resolve_pending();
        self.inner.check(handles, stream_id)
    }

    #[inline]
    fn check_async(
        &mut self,
        handles: Vec<BufferBinding>,
        stream_id: StreamId,
    ) -> Result<Option<DynFut<Result<(), ServerError>>>, ServerError> {
        #[cfg(multi_threading)]
        {
            self.deferrer
                .check_async(&mut self.inner, handles, stream_id)
        }
        #[cfg(not(multi_threading))]
        {
            self.inner.check_async(handles, stream_id)
        }
    }

    #[inline]
    unsafe fn launch(
        &mut self,
        kernel: Box<dyn CubeKernel>,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
        launch_mode: LaunchMode,
    ) {
        #[cfg(multi_threading)]
        // SAFETY: caller upholds `Server::launch`'s safety contract.
        unsafe {
            self.deferrer.defer_or_launch(
                &mut self.inner,
                &self.utilities,
                kernel,
                count,
                bindings,
                stream_id,
                launch_mode,
            );
        }
        #[cfg(not(multi_threading))]
        // SAFETY: caller upholds `Server::launch`'s safety contract.
        unsafe {
            self.inner
                .launch(kernel, count, bindings, stream_id, launch_mode);
        }
    }

    #[inline]
    fn flush(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        self.resolve_pending();
        self.inner.flush(stream_id)
    }

    #[inline]
    fn compile_queued(&mut self) {
        self.resolve_pending();
        self.inner.compile_queued();
    }

    #[inline]
    fn graph_prepare(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        self.resolve_pending();
        self.inner.graph_prepare(stream_id)
    }

    #[inline]
    fn graph_prepare_retry(&mut self, stream_id: StreamId) -> Result<bool, ServerError> {
        self.resolve_pending();
        self.inner.graph_prepare_retry(stream_id)
    }

    #[inline]
    fn graph_end_run(&mut self, stream_id: StreamId) -> Result<bool, ServerError> {
        self.resolve_pending();
        self.inner.graph_end_run(stream_id)
    }

    #[inline]
    fn graph_start_run(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        self.resolve_pending();
        self.inner.graph_start_run(stream_id)
    }

    #[inline]
    fn begin_capture(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        self.resolve_pending();
        self.inner.begin_capture(stream_id)
    }

    #[inline]
    fn end_capture(&mut self, stream_id: StreamId) -> Result<GraphId, ServerError> {
        self.resolve_pending();
        self.inner.end_capture(stream_id)
    }

    #[inline]
    fn replay(&mut self, graph: GraphId, stream_id: StreamId) -> Result<(), ServerError> {
        self.resolve_pending();
        self.inner.replay(graph, stream_id)
    }

    #[inline]
    fn graph_destroy(&mut self, graph: GraphId, stream_id: StreamId) {
        self.resolve_pending();
        self.inner.graph_destroy(graph, stream_id);
    }

    #[inline]
    fn memory_report(&mut self, stream_id: StreamId) -> Option<StreamMemoryReport> {
        self.resolve_pending();
        self.inner.memory_report(stream_id)
    }

    #[inline]
    fn stream_ids(&self) -> Vec<StreamId> {
        self.inner.stream_ids()
    }

    #[inline]
    fn memory_cleanup(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        self.resolve_pending();
        self.inner.memory_cleanup(stream_id)
    }

    #[inline]
    fn memory_available(&mut self, stream_id: StreamId) -> Option<u64> {
        self.inner.memory_available(stream_id)
    }

    #[inline]
    fn start_profile(&mut self, stream_id: StreamId) -> Result<ProfilingToken, ServerError> {
        self.resolve_pending();
        let result = self.inner.start_profile(stream_id);
        #[cfg(multi_threading)]
        self.deferrer.record_profile_open(&result);
        result
    }

    #[inline]
    fn start_profile_at_launch(
        &mut self,
        stream_id: StreamId,
    ) -> Result<ProfilingToken, ServerError> {
        self.resolve_pending();
        let result = self.inner.start_profile_at_launch(stream_id);
        #[cfg(multi_threading)]
        self.deferrer.record_profile_open(&result);
        result
    }

    #[inline]
    fn end_profile(
        &mut self,
        stream_id: StreamId,
        token: ProfilingToken,
    ) -> Result<ProfileDuration, ProfileError> {
        self.resolve_pending();
        #[cfg(multi_threading)]
        self.deferrer.record_profile_close(token);
        self.inner.end_profile(stream_id, token)
    }

    #[inline]
    fn abandon_profile(&mut self, stream_id: StreamId, token: ProfilingToken) {
        #[cfg(multi_threading)]
        self.deferrer.record_profile_close(token);
        self.inner.abandon_profile(stream_id, token);
    }

    #[inline]
    fn allocation_mode(&mut self, mode: MemoryAllocationMode, stream_id: StreamId) {
        self.resolve_pending();
        self.inner.allocation_mode(mode, stream_id);
    }
}

#[deny(clippy::missing_trait_methods)]
impl<S: DeferredRunner> ServerCommunication for DeferredServer<S> {
    #[inline]
    fn sync_collective(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        self.resolve_pending();
        self.inner.sync_collective(stream_id)
    }

    #[inline]
    fn time_next_communication(&mut self, timing: CommunicationTiming) {
        self.inner.time_next_communication(timing);
    }

    #[inline]
    fn comm_init(&mut self, device_ids: Vec<DeviceId>) -> Result<(), ServerError> {
        self.resolve_pending();
        self.inner.comm_init(device_ids)
    }

    #[inline]
    fn all_reduce(
        &mut self,
        src: BufferBinding,
        dst: BufferBinding,
        reduction: Reduction,
        stream_id: StreamId,
        device_ids: Vec<DeviceId>,
        wait: ComputeWait,
    ) -> Result<(), ServerError> {
        self.resolve_pending();
        self.inner
            .all_reduce(src, dst, reduction, stream_id, device_ids, wait)
    }

    #[inline]
    fn all_gather(
        &mut self,
        src: BufferBinding,
        dst: BufferBinding,
        stream_id: StreamId,
        device_ids: Vec<DeviceId>,
    ) -> Result<(), ServerError> {
        self.resolve_pending();
        self.inner.all_gather(src, dst, stream_id, device_ids)
    }

    #[inline]
    fn reduce_scatter(
        &mut self,
        src: BufferBinding,
        dst: BufferBinding,
        reduction: Reduction,
        stream_id: StreamId,
        device_ids: Vec<DeviceId>,
    ) -> Result<(), ServerError> {
        self.resolve_pending();
        self.inner
            .reduce_scatter(src, dst, reduction, stream_id, device_ids)
    }

    #[inline]
    fn broadcast(
        &mut self,
        src: Option<BufferBinding>,
        dst: BufferBinding,
        stream_id: StreamId,
        root: DeviceId,
        device_ids: Vec<DeviceId>,
    ) -> Result<(), ServerError> {
        self.resolve_pending();
        self.inner.broadcast(src, dst, stream_id, root, device_ids)
    }

    #[inline]
    fn all_to_all(
        &mut self,
        src: BufferBinding,
        dst: BufferBinding,
        stream_id: StreamId,
        device_ids: Vec<DeviceId>,
    ) -> Result<(), ServerError> {
        self.resolve_pending();
        self.inner.all_to_all(src, dst, stream_id, device_ids)
    }

    #[inline]
    fn send(
        &mut self,
        desc: CopyDescriptor,
        stream_id: StreamId,
        device_id_dst: DeviceId,
        report: SendReport,
    ) -> Result<(), ServerError> {
        self.resolve_pending();
        self.inner.send(desc, stream_id, device_id_dst, report)
    }

    #[inline]
    fn recv(
        &mut self,
        handle: Handle,
        stream_id: StreamId,
        device_id_src: DeviceId,
        outcome: SendOutcome,
    ) -> Result<(), ServerError> {
        self.resolve_pending();
        self.inner.recv(handle, stream_id, device_id_src, outcome)
    }

    #[inline]
    fn peer_access(&mut self, peer: DeviceId) -> PeerAccess {
        self.inner.peer_access(peer)
    }

    #[inline]
    fn peer_address(&mut self, binding: BufferBinding) -> Result<u64, ServerError> {
        self.resolve_pending();
        self.inner.peer_address(binding)
    }

    #[inline]
    fn peer_wrote(&mut self, written: Vec<BufferBinding>, error: Option<ServerError>) {
        self.resolve_pending();
        self.inner.peer_wrote(written, error);
    }
}

#[deny(clippy::missing_trait_methods)]
impl<S: DeferredRunner> ServerStorage for DeferredServer<S> {
    type Storage = S::Storage;

    #[inline]
    fn get_resource(
        &mut self,
        binding: BufferBinding,
        stream_id: StreamId,
    ) -> Result<ManagedResource<<Self::Storage as StorageAllocator>::Resource>, ServerError> {
        self.resolve_pending();
        self.inner.get_resource(binding, stream_id)
    }
}

#[deny(clippy::missing_trait_methods)]
impl<S: DeferredRunner + ServerStreamInterop> ServerStreamInterop for DeferredServer<S> {
    type RawStream = S::RawStream;
    type RawBuffer = S::RawBuffer;

    #[inline]
    unsafe fn enqueue_external<R>(
        &mut self,
        inputs: Vec<BufferBinding>,
        outputs: Vec<BufferBinding>,
        stream_id: StreamId,
        f: impl FnOnce(
            Self::RawStream,
            &[Self::RawBuffer],
            &[Self::RawBuffer],
            bool,
        ) -> Result<R, ServerError>,
    ) -> Result<R, ServerError> {
        self.resolve_pending();
        // SAFETY: caller upholds `ServerStreamInterop::enqueue_external`.
        unsafe { self.inner.enqueue_external(inputs, outputs, stream_id, f) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deferral::fake_runner::{AllocationRefusal, Event, FakeServer};
    use crate::server::KernelArguments;
    use cubecl_common::device::DeviceService;

    fn device_id() -> DeviceId {
        DeviceId::new(u16::MAX - 2, 0)
    }

    fn server() -> DeferredServer<FakeServer> {
        DeferredServer::init(device_id())
    }

    fn allocation() -> ManagedMemoryHandle {
        Handle::new(ServiceId::of::<()>(device_id()), StreamId { value: 1 }, 64).memory
    }

    #[test]
    #[should_panic(expected = "should serve")]
    fn a_new_server_refuses_an_inner_of_another_service() {
        let inner = FakeServer::new(ServiceId::of::<FakeServer>(device_id()));

        let _ = DeferredServer::new(device_id(), inner);
    }

    #[cfg(multi_threading)]
    #[test]
    fn a_reclaimable_allocation_resolves_the_backlog_before_reclaiming() {
        use crate::deferral::fake_runner::kernel;
        use crate::execution::{IssuedLaunch, LaunchPurpose};

        let mut server = server();
        IssuedLaunch::unrecorded(LaunchPurpose::Work).run(|| {
            // SAFETY: the fake server dispatches nothing to a device.
            unsafe {
                server.launch(
                    kernel(1),
                    CubeCount::Static(1, 1, 1),
                    KernelArguments::default(),
                    StreamId { value: 1 },
                    LaunchMode::Execute,
                );
            }
        });
        server.inner.refusal = Some(AllocationRefusal::Reclaimable);

        server
            .initialize_memory(allocation(), 64, StreamId { value: 1 })
            .expect("the retry after the reclaim should succeed");

        assert_eq!(
            server.inner().events,
            [Event::Launch(1, LaunchPurpose::Work, false), Event::Reclaim]
        );
    }

    #[test]
    fn a_reclaimable_allocation_with_nothing_waiting_reclaims_once() {
        let mut server = server();
        server.inner.refusal = Some(AllocationRefusal::Reclaimable);

        server
            .initialize_memory(allocation(), 64, StreamId { value: 1 })
            .expect("the retry after the reclaim should succeed");

        assert_eq!(server.inner().events, [Event::Reclaim]);
    }

    #[test]
    fn an_allocation_failed_for_good_reports_without_reclaiming() {
        let mut server = server();
        server.inner.refusal = Some(AllocationRefusal::Final);

        server
            .initialize_memory(allocation(), 64, StreamId { value: 1 })
            .expect_err("a refusal no room fixes should be reported");

        assert!(server.inner().events.is_empty());
    }

    #[cfg(multi_threading)]
    #[test]
    fn enqueue_external_resolves_pending_launches_first() {
        use crate::deferral::fake_runner::kernel;
        use crate::execution::{IssuedLaunch, LaunchPurpose};

        let mut server = server();
        let stream = StreamId { value: 1 };
        IssuedLaunch::unrecorded(LaunchPurpose::Work).run(|| {
            // SAFETY: the fake server dispatches nothing to a device.
            unsafe {
                server.launch(
                    kernel(1),
                    CubeCount::Static(1, 1, 1),
                    KernelArguments::default(),
                    stream,
                    LaunchMode::Execute,
                );
            }
        });

        // SAFETY: the fake server executes the closure synchronously with no device work.
        let value = unsafe {
            server.enqueue_external(Vec::new(), Vec::new(), stream, |s, ins, outs, capturing| {
                assert_eq!(s, stream);
                assert!(ins.is_empty() && outs.is_empty() && !capturing);
                Ok(42usize)
            })
        }
        .expect("enqueue_external should succeed on the fake server");

        assert_eq!(value, 42);
        assert_eq!(
            server.inner().events,
            [
                Event::Launch(1, LaunchPurpose::Work, false),
                Event::External(stream, 0, 0),
            ]
        );
    }

    #[test]
    fn client_enqueue_external_runs_on_matching_server_and_rejects_mismatch() {
        let id = DeviceId::new(u16::MAX - 3, 0);
        let client =
            cubecl_runtime::client::Client::try_init(id, DeferredServer::<FakeServer>::init(id))
                .expect("the test device should have no server registered yet");

        // SAFETY: the fake server executes the closure synchronously with no device work.
        let value = unsafe {
            client.enqueue_external::<DeferredServer<FakeServer>, _>(
                &[],
                &[],
                |_, ins, outs, capturing| {
                    assert!(ins.is_empty() && outs.is_empty() && !capturing);
                    Ok(7usize)
                },
            )
        }
        .expect("matching server type should run enqueue_external");
        assert_eq!(value, 7);

        let foreign = cubecl_runtime::server::Handle::new(
            cubecl_common::device::ServiceId::of::<DeferredServer<FakeServer>>(device_id()),
            StreamId { value: 1 },
            4,
        );
        // SAFETY: locality rejects the foreign handle before the callback runs.
        let rejected = unsafe {
            client.enqueue_external::<DeferredServer<FakeServer>, ()>(
                &[foreign],
                &[],
                |_, _, _, _| panic!("foreign input reached the callback"),
            )
        };
        assert!(matches!(rejected, Err(ServerError::ForeignHandle { .. })));

        // SAFETY: the service-id check rejects before invoking the closure.
        let err =
            unsafe { client.enqueue_external::<FakeServer, _>(&[], &[], |_, _, _, _| Ok(())) };
        assert!(
            matches!(err, Err(ServerError::ServiceMismatch { .. })),
            "mismatched server type should return ServiceMismatch: {err:?}"
        );
    }
}
