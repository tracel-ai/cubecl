//! Public compute server wrapper for cross-stream deferred batch JIT compilation.

use alloc::{boxed::Box, sync::Arc, vec::Vec};
#[cfg(not(multi_threading))]
use core::marker::PhantomData;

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
    Server, ServerCommunication, ServerError, ServerStorage, ServerUtilities,
};
use crate::storage::{HostImport, ManagedResource, StorageAllocator};

/// Compute server wrapper that coordinates cross-stream deferred batch JIT compilation around an
/// eager [`DeferredRunner`].
///
/// Launches issued for work whose kernels are not loaded wait together across streams while reads
/// and syncs park behind them. Once every expected stream parks, a waiter reaches the park delay,
/// the backlog fills, or an observing call arrives, all waiting kernels compile in one parallel
/// batch and the launches and waiters execute in arrival order.
///
/// On single-threaded or blocking-handle builds, every call forwards directly to the inner server
/// with no deferral.
///
/// # Assumptions
///
/// - `device_id` passed to [`new`](Self::new) names this server's registered `DeviceService`
///   instance.
/// - [`Server::abandon_profile`] is called at most once per token returned by
///   [`Server::start_profile`] or [`Server::start_profile_at_launch`].
///
/// # Guarantees
///
/// - Every deferred launch has the observable effect of one compiled and dispatched on arrival:
///   the same outputs, the same failure claims, and the same ordering against reads, syncs, and
///   host writes to shared allocations (including dynamic cube count buffers).
/// - When no launch is waiting, a warm `LaunchMode::Execute` hit runs in one cache lookup with no
///   locks, no heap allocations, and no deferral bookkeeping; reads, syncs, writes, and memory
///   initializations pay only an empty-backlog check before forwarding to the inner server.
/// - Launches issued while any graph capture is active, while any profiling window is open, while
///   holding peer bindings, during a race or provisional run, or under an open statistics override
///   resolve pending launches and run eagerly.
/// - Pending launches and parked waiters drop before the inner server drops, releasing all held
///   buffer bindings prior to inner pool teardown.
/// - A parked read or sync awaits asynchronously without blocking executor threads, skips device
///   work if its future is dropped before resolution, resumes any device-thread panic raised
///   during resolution, and returns a [`ServerError`] if the server drops while it remains parked.
#[derive(Debug)]
pub struct DeferredServer<S: DeferredRunner> {
    // Declared before `inner` so pending launches and parked waiters drop first, releasing every
    // held buffer binding before `inner`'s `Drop` cleans up memory pools.
    #[cfg(multi_threading)]
    deferrer: LaunchDeferrer<S::Variant>,
    #[cfg(not(multi_threading))]
    _variant: PhantomData<S::Variant>,
    utilities: Arc<ServerUtilities>,
    inner: S,
}

impl<S: DeferredRunner> DeferredServer<S> {
    /// Wraps `inner` with deferred batch JIT compilation for `device_id`.
    pub fn new(device_id: DeviceId, inner: S) -> Self {
        let utilities = Server::utilities(&inner);
        #[cfg(multi_threading)]
        let deferrer = LaunchDeferrer::new(device_id, utilities.name);
        #[cfg(not(multi_threading))]
        let _ = device_id;

        Self {
            #[cfg(multi_threading)]
            deferrer,
            #[cfg(not(multi_threading))]
            _variant: PhantomData,
            utilities,
            inner,
        }
    }
}

impl<S: DeferredRunner> DeferredServer<S> {
    #[inline]
    fn resolve_pending(&mut self) {
        #[cfg(multi_threading)]
        self.deferrer.resolve_pending(&mut self.inner);
    }

    #[cfg(multi_threading)]
    pub(crate) fn resolve_when_parked_due(&mut self) {
        self.deferrer.resolve_when_parked_due(&mut self.inner);
    }
}

impl<S: DeferredRunner> DeviceService for DeferredServer<S> {
    fn init(device_id: DeviceId) -> Self {
        Self::new(
            device_id,
            S::init_for_service(device_id, ServiceId::of::<Self>(device_id)),
        )
    }

    fn utilities(&self) -> ServerUtilitiesHandle {
        self.utilities.clone() as ServerUtilitiesHandle
    }

    fn stage() -> DeviceServiceStage {
        S::stage()
    }
}

impl<S: DeferredRunner> Server for DeferredServer<S> {
    #[inline]
    fn initialize_memory(
        &mut self,
        memory: ManagedMemoryHandle,
        size: u64,
        stream_id: StreamId,
    ) -> Result<(), ServerError> {
        #[cfg(multi_threading)]
        {
            self.deferrer
                .initialize_memory(&mut self.inner, memory, size, stream_id)
        }
        #[cfg(not(multi_threading))]
        {
            self.inner.initialize_memory(memory, size, stream_id)
        }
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
            self.deferrer
                .read::<S>(&mut self.inner, descriptors, stream_id)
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
            self.deferrer.sync::<S>(&mut self.inner, handles, stream_id)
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
            self.deferrer.launch::<S>(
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
        let result = self.inner.end_profile(stream_id, token);
        #[cfg(multi_threading)]
        self.deferrer.record_profile_close(&result);
        result
    }

    #[inline]
    fn abandon_profile(&mut self, stream_id: StreamId, token: ProfilingToken) {
        #[cfg(multi_threading)]
        self.deferrer.record_profile_abandon();
        self.inner.abandon_profile(stream_id, token);
    }

    #[inline]
    fn allocation_mode(&mut self, mode: MemoryAllocationMode, stream_id: StreamId) {
        self.resolve_pending();
        self.inner.allocation_mode(mode, stream_id);
    }
}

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
