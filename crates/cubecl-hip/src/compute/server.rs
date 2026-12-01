//! The HIP compute server: the device's streams, its compiled kernels, and
//! the graphs it has captured.
//!
//! Every entry point here is a [`Server`] method, and the ones that
//! write device memory run inside a [write scope](WriteScoped) — the taint
//! bookkeeping is not spelled out on the failure paths, because a path that
//! forgot it would be silent.

use super::storage::gpu::{GpuResource, GpuStorage};
use crate::compute::modules::HipCompiledKernel;
use crate::compute::{Captures, Window};
use crate::compute::{Command, context::HipContext, driver::Hip, stream::HipStreamBackend};
use cubecl_common::device::Device;
use cubecl_common::{bytes::Bytes, profile::ProfileDuration};
use cubecl_core::server::{DeviceCaptures, ServerStorage};
use cubecl_core::{
    MemoryConfiguration,
    device::DeviceId,
    ir::MemoryDeviceProperties,
    prelude::*,
    server::{
        BufferBinding, CommunicationTiming, ComputeWait, CopyDescriptor, Handle, KernelArguments,
        KernelResource, PeerAccess, PeerBinding, ProfileError, ProfilingToken, Reduction,
        SendOutcome, SendReport, ServerCommunication, ServerError, ServerUtilities,
    },
};
use cubecl_environment::future;
use cubecl_environment::future::DynFut;
use cubecl_environment::stream::StreamId;
use cubecl_hip_sys::hipStream_t;
use cubecl_server::command::{CollectiveServer, Collectives, PeerLaunch, Refused};
use cubecl_server::compiler::ArtifactId;
use cubecl_server::device::AmdDevice;
use cubecl_server::metadata_cache::Lookup;
use cubecl_server::{
    config::{CubeClRuntimeConfig, RuntimeConfig},
    execution::LaunchMode,
    id::GraphId,
    kernel::CubeKernel,
    logging::ServerLogger,
    memory_management::{ManagedMemoryHandle, MemoryAllocationMode, StreamMemoryReport},
    server::Server,
    storage::{HostRange, ManagedResource},
    stream::{
        ExecuteScope, FailureStore, MultiStream, ScopedOutcome, StreamCapture, WriteScoped,
        failed_writing,
    },
};
use std::collections::HashSet;
use std::sync::Arc;

use crate::compute::status::checked;

#[derive(Debug)]
pub struct HipServer {
    ctx: HipContext,
    device_id: DeviceId,
    /// The devices whose memory kernels here can address: peer access is
    /// enabled once per pair, the first time a kernel binds that device's
    /// memory.
    peers: HashSet<DeviceId>,
    streams: MultiStream<HipStreamBackend>,
    utilities: Arc<ServerUtilities>,
    collectives: Collectives<Hip, crate::compute::events::Hip>,
    /// The graphs this server has captured — see [`Captures`].
    graphs: Captures,
}

// SAFETY: `HipServer` is only accessed from one thread at a time via the `DeviceHandle`
// (which serializes access through either a mutex or a dedicated runner thread depending
// on the selected channel feature). The HIP context, streams, and RCCL communicators it
// manages are never shared across threads without synchronization.
unsafe impl Send for HipServer {}

impl Server for HipServer {
    fn logger(&self) -> Arc<ServerLogger> {
        self.streams.logger.clone()
    }

    fn utilities(&self) -> Arc<ServerUtilities> {
        self.utilities.clone()
    }

    fn staging(&mut self, sizes: &[usize], stream_id: StreamId) -> Result<Vec<Bytes>, ServerError> {
        let mut command = self.command_no_inputs(stream_id)?;

        Ok(sizes
            .iter()
            .map(|size| command.reserve_cpu(*size, None))
            .collect())
    }

    fn import_host_memory(
        &mut self,
        host: HostRange,
        stream_id: StreamId,
    ) -> Result<Handle, ServerError> {
        Ok(self
            .command_no_inputs(stream_id)?
            .import_host_memory(&host)?)
    }

    fn initialize_memory(
        &mut self,
        memory: ManagedMemoryHandle,
        size: u64,
        stream_id: StreamId,
    ) -> Result<(), ServerError> {
        // Taken before the handle moves into the pool, for a failure to land on: a binding,
        // which no `can_mut` counts, rather than a clone of the handle.
        let binding = memory.to_binding();
        let result = match self.command_no_inputs(stream_id) {
            Ok(mut command) => command
                .initialize_memory(memory, size)
                .map_err(ServerError::from),
            Err(error) => Err(error),
        };
        // No stream to allocate on, or no memory to allocate: the buffer carries the
        // error instead.
        if let Err(error) = &result {
            self.streams.fail_unallocated(&binding, error.clone());
        }
        result
    }

    fn read(
        &mut self,
        descriptors: Vec<CopyDescriptor>,
        stream_id: StreamId,
    ) -> DynFut<Result<Vec<Bytes>, ServerError>> {
        // The bytes are only as good as the work that wrote them.
        if let Err(err) = self
            .streams
            .ensure_written(descriptors.iter().map(|d| &d.handle))
        {
            return Box::pin(async move { Err(err) });
        }

        let mut command = match self.command(stream_id, descriptors.iter().map(|d| &d.handle)) {
            Ok(command) => command,
            Err(err) => return Box::pin(async move { Err(err) }),
        };
        Box::pin(command.read_async(descriptors))
    }

    fn write(&mut self, descriptors: Vec<(CopyDescriptor, Bytes)>, stream_id: StreamId) {
        // Each copy runs in its own scope over its destination: the copy
        // fills it on success, which is what releases an earlier failure's
        // hold on it — a buffer a launch left stale is recovered by writing
        // it from the host just as much as by relaunching into it — and
        // leaves it as it was on failure, which is what a later read of it
        // has to fail on.
        //
        // Every descriptor is attempted, however the one before it went. A
        // copy that stops early leaves the destinations it never reached
        // holding whatever was there before and carrying no failure to say
        // so, which is the one outcome this whole design exists to prevent —
        // and the failure of one copy says nothing about the next, which may
        // name a different buffer on a different stream.
        for (descriptor, data) in descriptors {
            let mut written = self.write_set();
            written.push(descriptor.handle.clone());
            ExecuteScope::over(self, stream_id, written).execute(|server| {
                let mut command = server.command(stream_id, [&descriptor.handle].into_iter())?;
                command.write_to_gpu(descriptor, data).map_err(Into::into)
            });
        }
    }

    unsafe fn launch(
        &mut self,
        kernel: Box<dyn CubeKernel>,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
        launch_mode: LaunchMode,
    ) {
        if launch_mode == LaunchMode::Queue {
            self.ctx.queue_kernel(kernel);
            return;
        }
        let id = ArtifactId {
            kernel: kernel.id(),
            variant: (),
        };
        let Some(loaded) = self.load_or_fail(kernel, &id, &bindings, stream_id, launch_mode) else {
            return;
        };
        // A discarded launch stops right here, after compilation and before anything
        // that touches a buffer: resolving resources, uploading metadata or
        // reading a dynamic cube count would materialize memory the run
        // exists to leave unmapped.
        // A planning run's launch builds what the launch path allocates — its
        // metadata buffer, the staging that uploads it — and stops before the
        // dispatch, so the recorded run allocates none of it.
        if launch_mode == LaunchMode::Resolve {
            // A failure here is the recorded run's to report: it repeats this
            // launch and needs what failed to build.
            let _ = self.launch_checked(
                id.kernel,
                &loaded,
                (1, 1, 1),
                bindings,
                stream_id,
                launch_mode,
            );
            return;
        }
        if launch_mode.discards_launch() {
            return;
        }
        let kernel_id = id.kernel;
        let io = loaded.io.as_deref();
        // What the launch does with memory of other devices, settled with
        // their owners however the launch ends.
        let peers = PeerLaunch::new(&bindings, io);

        // The count resolves before the scope opens, because entering the
        // scope replaces whatever claim the outputs carry — and a count that
        // resolves to zero enqueues nothing, so those claims must be left
        // exactly as they were, which no exit can restore once entry took
        // them.
        let count = match self.resolve_cube_count(count, stream_id) {
            Ok(count) => count,
            Err(err) => {
                // The launch cannot run, so its outputs take the failure
                // exactly as a failed launch's would: a tainted or unreadable
                // count buffer travels to everything downstream of it.
                let mut written = self.write_set();
                written.extend(bindings.buffers_written(io).cloned());
                peers.failed(&err);
                failed_writing(self, stream_id, written, err);
                return;
            }
        };
        // Zero threads: the driver rejects a zero grid dim, and a launch of
        // zero threads writes nothing — no scope opens, so a claim an earlier
        // failure holds on the outputs stays exactly where it was.
        if count.0 == 0 || count.1 == 0 || count.2 == 0 {
            return;
        }

        // The scope claims what the launch writes until the body proves the
        // work enqueued, so a failure — or a panic — anywhere in it leaves a
        // read of those buffers failing on the error rather than copying
        // bytes nothing wrote. An input that already carries a failure skips
        // the launch instead, and the scope settles that too.
        let mut written = self.write_set();
        written.extend(bindings.buffers_written(io).cloned());
        let Some(written) = peers.refuse_forbidden_writes(self, stream_id, &bindings, io, written)
        else {
            return;
        };
        // A peer input that carries a failure stops the launch as a failed
        // input of this device would: nothing runs on its stale bytes.
        if let Some(error) = peers.input_failure() {
            peers.failed(&error);
            failed_writing(self, stream_id, written, error);
            return;
        }
        let outcome = ExecuteScope::launching(
            self,
            kernel_id.clone(),
            stream_id,
            bindings.buffers_read(io),
            written,
        )
        .execute(|server| {
            server.launch_checked(kernel_id, &loaded, count, bindings, stream_id, launch_mode)
        });
        match outcome {
            ScopedOutcome::Executed(()) => peers.enqueued(),
            ScopedOutcome::Failed(error) | ScopedOutcome::Skipped(error) => peers.failed(&error),
        }
    }

    fn check(
        &mut self,
        handles: Vec<BufferBinding>,
        _stream_id: StreamId,
    ) -> Result<(), ServerError> {
        self.streams.ensure_written(handles.iter())
    }

    fn compile_queued(&mut self) {
        self.ctx.compile_queued(&self.streams.logger);
    }

    fn flush(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        // A flush reports nothing: a failure lives on the buffers the work
        // left unwritten, and a read of one of them is what surfaces it.
        let mut command = self.command_no_inputs(stream_id)?;
        command.flush_drops();
        command.flush_storage();

        Ok(())
    }

    fn graph_prepare(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        let mut command = self.command_no_inputs(stream_id)?;
        Window::on(&mut command).prepare(stream_id)
    }

    fn graph_prepare_retry(&mut self, stream_id: StreamId) -> Result<bool, ServerError> {
        let mut command = self.command_no_inputs(stream_id)?;
        Window::on(&mut command).prepare_retry(stream_id)
    }

    fn graph_end_run(&mut self, stream_id: StreamId) -> Result<bool, ServerError> {
        let mut command = self.command_no_inputs(stream_id)?;
        Window::on(&mut command).end_run(stream_id)
    }

    fn graph_start_run(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        let mut command = self.command_no_inputs(stream_id)?;
        Window::on(&mut command).start_run(stream_id)
    }

    fn begin_capture(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        let mut command = self.command_no_inputs(stream_id)?;
        Window::on(&mut command).begin()
    }

    fn end_capture(&mut self, stream_id: StreamId) -> Result<GraphId, ServerError> {
        let id = GraphId::new();
        let instantiated = {
            let mut command = self.command_no_inputs(stream_id)?;
            Window::on(&mut command).instantiate(stream_id, id)
        };
        match instantiated {
            Ok(graph) => {
                self.graphs.insert(id, graph);
                Ok(id)
            }
            // No graph is handed back, so the recorded launches never run:
            // every buffer they were given is left as it was. The caller gets
            // the error below; the taint is what makes a read of one of those
            // buffers fail on some other stream, which heard nothing.
            Err(Refused { error, written }) => {
                self.streams.taint(error.clone(), written.iter());
                Err(error)
            }
        }
    }

    fn replay(&mut self, graph: GraphId, stream_id: StreamId) -> Result<(), ServerError> {
        // A replay writes the buffers its recorded launches were given, so it
        // takes the same scope over that write set and settles it: a failed
        // enqueue leaves them carrying the failure, and the next replay that
        // lands releases the claim. Without the settle one transient failure
        // would leave the graph's buffers unreadable forever — the graph
        // retains their handles, so none of the shedding paths can ever fire
        // for them, and the graph itself is the only thing that writes them.
        let mut written = self.write_set();
        self.graphs.extend_written(graph, &mut written);
        ExecuteScope::over(self, stream_id, written)
            .execute(|server| {
                let mut streams = server.streams.resolve(stream_id, [].into_iter())?;
                server.graphs.replay(graph, streams.current())
            })
            .into_result()
    }

    fn graph_destroy(&mut self, graph: GraphId, stream_id: StreamId) {
        // No-op for an unknown id (e.g. a double release), and nothing to sync
        // for either.
        if !self.graphs.contains(graph) {
            return;
        }
        // What this graph's replays write, taken before the graph goes: if the
        // wait below fails, these are the buffers a replay may not have
        // finished writing, and the failure belongs to them.
        let mut written = Vec::new();
        self.graphs.extend_written(graph, &mut written);

        // Wait for in-flight replays before dropping the executable: `replay`
        // returns at enqueue time, so one may still be running against it. A
        // failed wait means no replay is still running, so destroying is safe.
        let synced = cubecl_environment::future::block_on(self.sync(Vec::new(), stream_id));
        let stream = self.streams.try_stream_mut(&stream_id);
        self.graphs.destroy(graph, stream);
        if let Err(err) = synced {
            // Claimed rather than reported at large: work on this stream that
            // shares no buffer with the graph has nothing to do with this and
            // must not be failed for it.
            //
            // The wait was over the whole stream and not only this graph's
            // replays, so anything else in flight on it is equally unfinished
            // and goes unclaimed. That is deliberate: whatever else was
            // enqueued reports through its own read, and widening this to the
            // stream is exactly the contamination the claim exists to avoid.
            failed_writing(self, stream_id, written, err);
        }
    }

    fn sync(
        &mut self,
        handles: Vec<BufferBinding>,
        stream_id: StreamId,
    ) -> DynFut<Result<(), ServerError>> {
        // The claim check a read would have made, without the read; claims
        // are set at enqueue time, so they are already in place. A fault the
        // barrier itself reveals comes back through the fence below.
        if let Err(err) = self.streams.ensure_written(handles.iter()) {
            return Box::pin(async move { Err(err) });
        }
        match self.command_no_inputs(stream_id) {
            Ok(mut command) => command.sync(),
            Err(err) => Box::pin(async move { Err(err) }),
        }
    }

    fn start_profile(&mut self, stream_id: StreamId) -> Result<ProfilingToken, ServerError> {
        // No drain: the window opens where the stream already is, and the
        // device stamps it there. See [`EventProfiler`].
        let sys = self.profiled_stream(stream_id, "start_profile")?;
        self.ctx.profiler.start(sys)
    }

    fn end_profile(
        &mut self,
        stream_id: StreamId,
        token: ProfilingToken,
    ) -> Result<ProfileDuration, ProfileError> {
        let sys = match self.profiled_stream(stream_id, "end_profile") {
            Ok(sys) => sys,
            Err(err) => {
                // The window cannot be closed on the device, so there is
                // nothing to read back — drop it and report, rather than leave
                // a token open that nothing will ever close.
                self.ctx.profiler.abandon(token);
                return Err(ProfileError::from(&err));
            }
        };
        self.ctx.profiler.stop(sys, token)
    }

    fn abandon_profile(&mut self, _stream_id: StreamId, token: ProfilingToken) {
        // Nothing to record on the device: dropping the window returns its
        // start event to the pool.
        self.ctx.profiler.abandon(token);
    }

    fn memory_report(&mut self, stream_id: StreamId) -> Option<StreamMemoryReport> {
        // A stream that cannot be created has no memory to report.
        self.streams.try_stream_mut(&stream_id)?;
        // The stream exists, so resolving it creates nothing and cannot fail.
        self.command_no_inputs(stream_id)
            .ok()
            .map(|mut command| command.memory_report())
    }

    fn stream_ids(&self) -> Vec<StreamId> {
        self.streams.stream_ids().collect()
    }

    fn memory_cleanup(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        self.command_no_inputs(stream_id)?.memory_cleanup()
    }

    fn allocation_mode(&mut self, mode: MemoryAllocationMode, stream_id: StreamId) {
        // A failed stream creation is reported by the next command on it.
        if let Ok(mut command) = self.command_no_inputs(stream_id) {
            command.allocation_mode(mode);
        }
    }
}

impl ServerCommunication for HipServer {
    fn comm_init(&mut self, device_ids: Vec<DeviceId>) -> Result<(), ServerError> {
        CollectiveServer::comm_init(self, device_ids)
    }

    fn all_reduce(
        &mut self,
        src: BufferBinding,
        dst: BufferBinding,
        reduction: Reduction,
        stream_id: StreamId,
        device_ids: Vec<DeviceId>,
        wait: ComputeWait,
    ) -> Result<(), ServerError> {
        CollectiveServer::all_reduce(self, src, dst, reduction, stream_id, device_ids, wait)
    }

    fn all_gather(
        &mut self,
        src: BufferBinding,
        dst: BufferBinding,
        stream_id: StreamId,
        device_ids: Vec<DeviceId>,
    ) -> Result<(), ServerError> {
        CollectiveServer::all_gather(self, src, dst, stream_id, device_ids)
    }

    fn reduce_scatter(
        &mut self,
        src: BufferBinding,
        dst: BufferBinding,
        reduction: Reduction,
        stream_id: StreamId,
        device_ids: Vec<DeviceId>,
    ) -> Result<(), ServerError> {
        CollectiveServer::reduce_scatter(self, src, dst, reduction, stream_id, device_ids)
    }

    fn broadcast(
        &mut self,
        src: Option<BufferBinding>,
        dst: BufferBinding,
        stream_id: StreamId,
        root: DeviceId,
        device_ids: Vec<DeviceId>,
    ) -> Result<(), ServerError> {
        CollectiveServer::broadcast(self, src, dst, stream_id, root, device_ids)
    }

    fn all_to_all(
        &mut self,
        src: BufferBinding,
        dst: BufferBinding,
        stream_id: StreamId,
        device_ids: Vec<DeviceId>,
    ) -> Result<(), ServerError> {
        CollectiveServer::all_to_all(self, src, dst, stream_id, device_ids)
    }

    fn sync_collective(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        CollectiveServer::sync_collective(self, stream_id)
    }

    fn time_next_communication(&mut self, timing: CommunicationTiming) {
        CollectiveServer::time_next_communication(self, timing)
    }

    fn send(
        &mut self,
        desc: CopyDescriptor,
        stream_id: StreamId,
        device_id_dst: DeviceId,
        report: SendReport,
    ) -> Result<(), ServerError> {
        CollectiveServer::send(self, desc, stream_id, device_id_dst, report)
    }

    fn recv(
        &mut self,
        handle: Handle,
        stream_id: StreamId,
        device_id_src: DeviceId,
        outcome: SendOutcome,
    ) -> Result<(), ServerError> {
        CollectiveServer::recv(self, handle, stream_id, device_id_src, outcome)
    }

    fn peer_access(&mut self, peer: DeviceId) -> PeerAccess {
        let own = AmdDevice::from_id(self.device_id).index as i32;
        let other = AmdDevice::from_id(peer).index as i32;
        let attribute = |attribute| {
            let mut value = 0;
            // SAFETY: `value` is a valid stack variable HIP writes through.
            let status = unsafe {
                cubecl_hip_sys::hipDeviceGetP2PAttribute(&mut value, attribute, own, other)
            };
            checked("hipDeviceGetP2PAttribute", status).is_ok() && value != 0
        };
        if !attribute(cubecl_hip_sys::hipDeviceP2PAttr_hipDevP2PAttrAccessSupported) {
            PeerAccess::None
        } else if attribute(cubecl_hip_sys::hipDeviceP2PAttr_hipDevP2PAttrNativeAtomicSupported) {
            PeerAccess::MemoryAndAtomics
        } else {
            PeerAccess::Memory
        }
    }

    fn peer_address(&mut self, binding: BufferBinding) -> Result<u64, ServerError> {
        // The same claim check a read makes: a peer reads these bytes with
        // nothing ordering it behind a failed write here.
        let stream = binding.stream;
        Ok(self.get_resource(binding, stream)?.resource().ptr as u64)
    }

    fn peer_wrote(&mut self, written: Vec<BufferBinding>, error: Option<ServerError>) {
        let Some(stream) = written.first().map(|binding| binding.stream) else {
            return;
        };
        match error {
            Some(error) => failed_writing(self, stream, written, error),
            None => self.streams.written(written.iter()),
        }
    }
}

impl HipServer {
    /// Let kernels on this device address the memory of `peer`, once.
    ///
    /// HIP maps every allocation of the peer, present and future, into this
    /// device's address space, so the address the peer resolved is the one a
    /// kernel here dereferences.
    fn enable_peer(&mut self, peer: DeviceId) -> Result<(), ServerError> {
        if self.peers.contains(&peer) {
            return Ok(());
        }
        let own = AmdDevice::from_id(self.device_id).index as i32;
        let index = AmdDevice::from_id(peer).index as i32;
        // SAFETY: access is granted to the current device, so this one is made
        // current first rather than trusting whatever the thread last set.
        let status = unsafe {
            checked("hipSetDevice", cubecl_hip_sys::hipSetDevice(own))?;
            cubecl_hip_sys::hipDeviceEnablePeerAccess(index, 0)
        };
        if status != cubecl_hip_sys::hipError_t_hipErrorPeerAccessAlreadyEnabled {
            checked("hipDeviceEnablePeerAccess", status)?;
        }
        self.peers.insert(peer);
        Ok(())
    }
}

impl CollectiveServer for HipServer {
    type Driver = Hip;
    type Events = crate::compute::events::Hip;

    fn device_id(&self) -> DeviceId {
        self.device_id
    }

    fn collectives(&mut self) -> &mut Collectives<Hip, crate::compute::events::Hip> {
        &mut self.collectives
    }

    fn profiler(&mut self) -> &mut crate::compute::events::EventProfiler {
        &mut self.ctx.profiler
    }

    fn streams(&mut self) -> &mut MultiStream<HipStreamBackend> {
        &mut self.streams
    }

    fn command<'a>(
        &mut self,
        stream_id: StreamId,
        handles: impl Iterator<Item = &'a BufferBinding>,
    ) -> Result<Command<'_>, ServerError> {
        HipServer::command(self, stream_id, handles)
    }

    fn comm_stream(&self) -> hipStream_t {
        self.ctx.comm_stream
    }

    fn transfer_stream(&self) -> hipStream_t {
        self.ctx.transfer_stream
    }

    fn connect_element(&self) -> &GpuResource {
        &self.ctx.connect_element
    }
}

impl WriteScoped for HipServer {
    type Streams = MultiStream<HipStreamBackend>;

    fn write_streams(&mut self) -> &mut Self::Streams {
        &mut self.streams
    }

    fn on_failure(&mut self, _stream: StreamId, error: &ServerError) {
        self.profile_failure(error);
    }

    fn capturing(&mut self, stream: StreamId) -> Option<&mut StreamCapture> {
        self.streams
            .try_stream_mut(&stream)
            .map(|stream| &mut stream.capturing)
    }
}

impl HipServer {
    /// Create a new hip server.
    pub(crate) fn new(
        ctx: HipContext,
        mem_props: MemoryDeviceProperties,
        mem_config: MemoryConfiguration,
        is_integrated: bool,
        utilities: ServerUtilities,
        captures: DeviceCaptures,
    ) -> Self {
        let config = CubeClRuntimeConfig::get();
        let max_stream_count = config.streaming.max_stream_count;

        let device_id = utilities.service.device;

        Self {
            ctx,
            device_id,
            peers: HashSet::new(),
            streams: MultiStream::new(
                utilities.logger.clone(),
                HipStreamBackend::new(
                    mem_props,
                    mem_config,
                    is_integrated,
                    utilities.logger.clone(),
                    captures,
                ),
                max_stream_count,
            ),
            utilities: Arc::new(utilities),
            collectives: Collectives::new(device_id),
            graphs: Captures::default(),
        }
    }

    fn command_no_inputs(&mut self, stream_id: StreamId) -> Result<Command<'_>, ServerError> {
        self.command(stream_id, [].into_iter())
    }

    fn command<'a>(
        &mut self,
        stream_id: StreamId,
        handles: impl Iterator<Item = &'a BufferBinding>,
    ) -> Result<Command<'_>, ServerError> {
        let streams = self.streams.resolve(stream_id, handles)?;
        Ok(Command::new(&mut self.ctx, streams, self.utilities.service))
    }

    /// Compile `kernel` if this is the first launch of it, and return it
    /// loaded — or `None` when that failed, in which case the outputs the
    /// launch was given now carry the compilation error.
    ///
    /// Compilation comes first — memoized, so a launch after the first pays a
    /// map lookup — because the write scope stages what the compiled kernel
    /// says it writes. A kernel that fails to compile has no IR and no
    /// compiled answer, so the caller's declared IO decides: only the
    /// declared outputs are left carrying the failure, never the buffers the
    /// kernel was only going to read — tainting those would refuse every
    /// later launch that shares them, an autotune sweep above all.
    ///
    /// A discarded launch claims none. It was never going to write, so a failure in it
    /// leaves nothing stale, and tainting its buffers would fail unrelated
    /// reads of memory the run deliberately left alone.
    fn load_or_fail(
        &mut self,
        kernel: Box<dyn CubeKernel>,
        id: &ArtifactId<()>,
        bindings: &KernelArguments,
        stream_id: StreamId,
        launch_mode: LaunchMode,
    ) -> Option<HipCompiledKernel> {
        let err = match self.ctx.load_kernel(&*kernel, id, &self.streams.logger) {
            Ok(loaded) => return Some(loaded),
            Err(err) => err,
        };
        if !launch_mode.discards_launch() {
            // No compiled answer exists for a kernel that never compiled, so
            // the caller's declared IO decides what the failure claims: only
            // the outputs, never the buffers the kernel was only going to
            // read — tainting those would refuse every later launch that
            // shares them, an autotune sweep above all.
            let mut written = self.write_set();
            written.extend(bindings.buffers_written(None).cloned());
            let err = ServerError::Launch(err);
            PeerLaunch::new(bindings, None).failed(&err);
            failed_writing(self, stream_id, written, err);
        } else {
            self.profile_failure(&ServerError::Launch(err));
        }
        None
    }

    /// The stream a profiling window records its events into.
    ///
    /// `entry_point` is the server call asking, and it opens the refusal the
    /// way every other graph-state error names the call it turned down. Both
    /// ends of a window come through here: a capture can begin inside an open
    /// window, so the refusal `end_profile` gets is the one `start_profile`
    /// did not.
    ///
    /// # Errors
    ///
    /// A stream recording a graph. Its events would be recorded into the graph
    /// as nodes rather than stamped as they are queued, so the window would
    /// measure nothing and reading it back would abort the capture. Refusing is
    /// what the client's profiled launch path expects here — it hands the
    /// launch back and runs it unmeasured.
    fn profiled_stream(
        &mut self,
        stream_id: StreamId,
        entry_point: &'static str,
    ) -> Result<cubecl_hip_sys::hipStream_t, ServerError> {
        let mut streams = self.streams.resolve(stream_id, [].into_iter())?;
        let stream = streams.current();

        if stream.capturing.is_recording() {
            return Err(ServerError::graph_state(format!(
                "{entry_point}: a capture window records launches only, so a profiling event \
                 has no recorded form"
            )));
        }

        Ok(stream.sys)
    }

    /// Mark every open profile invalid: a failure inside a profiling window
    /// invalidates the measurement, and this is what keeps a tuning candidate
    /// that failed from benchmarking at close to zero and winning the tune. A
    /// no-op with no profile open.
    fn profile_failure(&mut self, error: &ServerError) {
        self.ctx.profiler.failure(error);
    }

    /// The grid dimensions this launch runs with, host-read from the count
    /// buffer when the count is dynamic.
    ///
    /// Resolved before the launch's scope opens — see the call site — so the
    /// count buffer is checked here the way the scope checks every other
    /// read: grid dimensions taken from bytes a failure left unwritten
    /// dispatch an absurd grid or scatter into memory that carried no
    /// failure at all.
    ///
    /// # Errors
    ///
    /// The failure the count buffer carries, and the readback's own.
    fn resolve_cube_count(
        &mut self,
        count: CubeCount,
        stream_id: StreamId,
    ) -> Result<(u32, u32, u32), ServerError> {
        match count {
            CubeCount::Static(x, y, z) => Ok((x, y, z)),
            // TODO: HIP doesn't have an exact equivalent of dynamic dispatch. Instead, kernels are free to launch other kernels.
            // One option is to create a dummy kernel with 1 thread that launches the real kernel with the dynamic dispatch settings.
            // For now, just read the dispatch settings from the buffer.
            CubeCount::Dynamic(binding) => {
                self.streams.ensure_written([&binding].into_iter())?;
                let mut command = self.command(stream_id, [&binding].into_iter())?;
                let data = future::block_on(command.read_async(vec![CopyDescriptor::new(
                    binding,
                    [3].into(),
                    [1].into(),
                    4,
                )]))?;
                let data = bytemuck::cast_slice(&data[0]);
                assert!(
                    data.len() == 3,
                    "Dynamic cube count should contain 3 values"
                );
                Ok((data[0], data[1], data[2]))
            }
        }
    }

    fn launch_checked(
        &mut self,
        kernel_id: KernelId,
        kernel: &HipCompiledKernel,
        count: (u32, u32, u32),
        bindings: KernelArguments,
        stream_id: StreamId,
        launch_mode: LaunchMode,
    ) -> Result<(), ServerError> {
        // Arguments refused while they were registered never run: the scope
        // leaves the outputs carrying why.
        bindings.check_arguments()?;
        for peer in bindings.peers() {
            self.enable_peer(peer.binding().service.device)?;
        }
        // The kernel argument a peer buffer is passed through: HIP copies the
        // arguments when the launch is enqueued, so these only have to
        // outlive the call.
        let peer_addresses: Vec<u64> = bindings.peers().map(PeerBinding::address).collect();
        let mut peer_slots = peer_addresses.iter();
        let mut peers = Vec::with_capacity(peer_addresses.len());

        let mut command = self.command(stream_id, bindings.buffers())?;

        let KernelArguments {
            resources, info, ..
        } = bindings;

        let info_handle = info_buffer(&mut command, info.data)?;

        // Resolving is also where a discarded launch's deferred allocations get their
        // device backing, so this can fail on a device the measured plan does
        // not fit — reported, not panicked.
        let mut resources = resources
            .into_iter()
            .map(|res| match res {
                KernelResource::Buffer(b) => command.resource(b),
                KernelResource::TensorMap(_) => panic!("Can't use tensor maps on HIP"),
                KernelResource::Peer(peer) => {
                    let slot = peer_slots.next().expect("one slot per peer binding");
                    let resource = GpuResource::new(
                        *slot as cubecl_hip_sys::hipDeviceptr_t,
                        std::ptr::from_ref(slot) as *mut std::ffi::c_void,
                        peer.size(),
                    );
                    peers.push(peer);
                    Ok(resource)
                }
            })
            .collect::<Result<Vec<_>, _>>()?;

        resources.push(command.resource(info_handle.binding())?);
        if launch_mode == LaunchMode::Resolve {
            return Ok(());
        }

        command.kernel(&kernel_id, kernel, count, &mut resources)?;
        command.hold_peers(peers);
        if scan_enabled() {
            scan_launch(command.stream().sys, &kernel_id, &resources);
        }

        Ok(())
    }
}

/// DIAGNOSTIC: whether `CUBECL_SCAN` asks for every launch's arguments to be hashed.
fn scan_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("CUBECL_SCAN").is_some())
}

/// DIAGNOSTIC: wait for the launch, then print a hash of every argument's bytes, the
/// metadata buffer last, as `SCAN <launch> <kernel> <arg>:<bytes>:<hash>...` on stderr.
fn scan_launch(stream: cubecl_hip_sys::hipStream_t, kernel_id: &KernelId, resources: &[GpuResource]) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static LAUNCH: AtomicU64 = AtomicU64::new(0);
    let launch = LAUNCH.fetch_add(1, Ordering::Relaxed);
    // SAFETY: a diagnostic; the stream is live.
    unsafe { cubecl_hip_sys::hipStreamSynchronize(stream) };
    let mut line = format!("SCAN {launch} {} {:?}", kernel_id.type_name(), kernel_id.stable_hash());
    for (index, resource) in resources.iter().enumerate() {
        let mut bytes = vec![0u8; resource.size as usize];
        // SAFETY: a diagnostic; the resource is a live device allocation of `size` bytes.
        let status = unsafe {
            cubecl_hip_sys::hipMemcpyDtoH(
                bytes.as_mut_ptr() as *mut core::ffi::c_void,
                resource.ptr,
                bytes.len(),
            )
        };
        let mut hash: u64 = 0xcbf29ce484222325;
        for byte in &bytes {
            hash = (hash ^ *byte as u64).wrapping_mul(0x100000001b3);
        }
        let nan16 = bytes.chunks_exact(2).filter(|w| w == &[0xFF, 0xFF]).count();
        if let Some(dir) = std::env::var_os("CUBECL_SCAN_DUMP")
            && std::env::var("CUBECL_SCAN_DUMP_LAUNCHES")
                .map(|v| v.split(',').any(|l| l == launch.to_string()))
                .unwrap_or(false)
        {
            let path = std::path::Path::new(&dir).join(format!("{launch}_{index}.bin"));
            let _ = std::fs::write(path, &bytes);
        }
        line += &format!(" {index}:{}:{hash:016x}:{nan16}:{status}@{:?}", bytes.len(), resource.ptr);
    }
    std::eprintln!("{line}");
}

/// Build — or reuse from the cache — the device buffer holding a launch's info
/// words.
///
/// The info is read-only metadata with no tensor pointers in it, so sharing a
/// buffer across launches — of different kernels, even — is sound, and it is
/// what lets a stable-shape decode allocate and copy nothing inside a capture
/// window. The cache's [`lookup`] makes every decision; the capture lifecycle
/// drives its mode, so during a capture every buffer is kept and none evicted.
///
/// `words` is taken by value so a miss hands them to the cache as the key
/// without cloning, and the buffer's bytes always equal the key's, so a hit is
/// byte-identical to what the miss would have built.
///
/// [`lookup`]: cubecl_server::metadata_cache::MetadataInfoCache::lookup
fn info_buffer(command: &mut Command<'_>, words: Vec<u64>) -> Result<Handle, ServerError> {
    let stream = command.stream();
    let mode = stream.capturing.cache_mode();
    match stream.info_cache.lookup(mode, &words) {
        Lookup::Hit(handle) => Ok(handle),
        Lookup::Build { store } => {
            let handle = command.create_metadata(bytemuck::cast_slice(&words))?;
            if store {
                command.stream().info_cache.store(words, handle.clone());
            }
            Ok(handle)
        }
    }
}

impl ServerStorage for HipServer {
    type Storage = GpuStorage;

    fn get_resource(
        &mut self,
        binding: BufferBinding,
        stream_id: StreamId,
    ) -> Result<ManagedResource<GpuResource>, ServerError> {
        // The same claim check a read makes: a buffer a failed launch never
        // filled reports the failure rather than handing back a pointer to
        // whatever was there before.
        self.streams.ensure_written([&binding].into_iter())?;
        let mut command = self.command(stream_id, [&binding].into_iter())?;
        Ok(command.managed_resource(binding)?)
    }
}
