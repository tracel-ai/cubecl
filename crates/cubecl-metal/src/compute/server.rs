//! The Metal compute server: the device's streams, its compiled pipelines,
//! and the graphs it has captured.
//!
//! Every entry point here is a [`Server`] method, and the ones that write
//! device memory run inside a [write scope](ScopedWriter) — the taint
//! bookkeeping is not spelled out on the failure paths, because a path that
//! forgot it would be silent.

use crate::compute::driver::MetalBindings;
use crate::compute::{Captures, Command, Window};
use crate::{
    compute::context::MetalContext,
    compute::pipelines::{MetalCompiledKernel, MetalDeviceLoader},
    compute::stream::MetalEventStreamSyncer,
    memory::MetalStorage,
};
use cubecl_common::future::{self, DynFut};
use cubecl_common::stream::StreamId;
use cubecl_common::{
    bytes::Bytes,
    profile::{Duration, Instant, ProfileDuration, ProfileTicks},
};
use cubecl_core::server::{DeviceCaptures, ServerStorage};
use cubecl_core::{
    MemoryConfiguration,
    prelude::*,
    server::{
        BufferBinding, CopyDescriptor, Handle, IoError, KernelArguments, KernelResource,
        LaunchError, ProfileError, ProfilingToken, ServerCommunication, ServerError,
        ServerUtilities,
    },
};
use cubecl_server::command::{CommandIssuer, DeviceStream, PeerLaunch, Refused};
use cubecl_server::compiler::{ArtifactId, KernelLoader, SharedKernel};
use cubecl_server::deferral::{DeferredRunner, DeferredServer};
use cubecl_server::{
    execution::LaunchMode,
    id::{GraphId, KernelId},
    kernel::CubeKernel,
    logging::ServerLogger,
    memory_management::{
        AllocationFailure, AllocationRetry, ManagedMemoryHandle, MemoryAllocationMode,
        StreamMemoryReport,
    },
    server::Server,
    storage::{HostImport, ManagedResource, StorageAllocator},
    stream::{ExecuteScope, MultiStream, ScopedWriter, StreamCapture},
    timestamp_profiler::TimestampProfiler,
};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCommandBuffer, MTLDevice};
use std::sync::Arc;

/// Metal compute server with cross-stream deferred batch JIT compilation.
pub type MetalServer = DeferredServer<MetalComputeServer>;

/// Eager Metal compute server wrapped by [`DeferredServer`] as [`MetalServer`].
#[derive(Debug)]
pub struct MetalComputeServer {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    context: MetalContext,
    streams: MultiStream<MetalEventStreamSyncer>,
    pub(crate) utilities: Arc<ServerUtilities>,
    timestamps: TimestampProfiler,
    /// The graphs this server has captured — see [`Captures`].
    graphs: Captures,
}

impl MetalComputeServer {
    pub fn new(
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        mem_props: cubecl_ir::MemoryDeviceProperties,
        mem_config: MemoryConfiguration,
        utilities: Arc<ServerUtilities>,
        captures: DeviceCaptures,
    ) -> Self {
        let logger = utilities.logger.clone();

        let mut compilation_options = cubecl_cpp::shared::CompilationOptions::default();
        // Metal honors per-op fast math via the `fast::` namespace (MSL 3+).
        compilation_options.supports_features.fast_math = true;
        let context = MetalContext::new(
            device.clone(),
            (*utilities.properties).clone(),
            compilation_options,
            logger.clone(),
        );

        let backend = MetalEventStreamSyncer::new(
            device.clone(),
            mem_props,
            mem_config,
            logger.clone(),
            captures,
        );

        let config = {
            use cubecl_server::config::RuntimeConfig;
            cubecl_server::config::CubeClRuntimeConfig::get()
        };
        let max_stream_count = config.streaming.max_stream_count;

        Self {
            device,
            context,
            streams: MultiStream::new(logger, backend, max_stream_count),
            utilities,
            timestamps: TimestampProfiler::default(),
            graphs: Captures::default(),
        }
    }
}

// SAFETY: Only accessed from the server thread. GPU work is serialized through command queue ordering.
unsafe impl Send for MetalComputeServer {}

impl MetalComputeServer {
    fn command<'a>(
        &mut self,
        stream_id: StreamId,
        handles: impl Iterator<Item = &'a BufferBinding>,
    ) -> Result<Command<'_>, ServerError> {
        let streams = self.streams.resolve(stream_id, handles)?;
        Ok(Command::new(
            &mut self.context,
            streams,
            self.utilities.service,
        ))
    }

    /// Mark the innermost open profile invalid: a failure inside a profiling
    /// window invalidates the measurement. A no-op with no profile open.
    fn profile_failure(&mut self, error: &ServerError) {
        self.timestamps.failure(error);
    }

    /// The grid dimensions this launch runs with, host-read from the count
    /// buffer when the count is dynamic.
    ///
    /// Read on the host rather than dispatched indirectly, because a captured
    /// graph's commands carry their grid by value: one way to launch, inside
    /// a capture window and out of it.
    ///
    /// Resolved before the launch's scope opens — see the call site — so the
    /// count buffer is checked here the way the scope checks every other
    /// read: grid dimensions taken from bytes a failure left unwritten
    /// dispatch an absurd grid or scatter into memory that carried no
    /// failure at all.
    ///
    /// # Errors
    ///
    /// The failure the count buffer carries, and the readback's own — which
    /// includes the refusal inside a capture window, where the count a later
    /// replay needs is not known yet.
    fn resolve_cube_count(
        &mut self,
        count: CubeCount,
        stream_id: StreamId,
    ) -> Result<(u32, u32, u32), ServerError> {
        match count {
            CubeCount::Static(x, y, z) => Ok((x, y, z)),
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
        kernel: &MetalCompiledKernel,
        count: (u32, u32, u32),
        bindings: KernelArguments,
        stream_id: StreamId,
    ) -> Result<(), ServerError> {
        // Arguments refused while they were registered never run: the scope
        // leaves the outputs carrying why.
        bindings.check_arguments()?;
        let mut command = self.command(stream_id, bindings.buffers())?;

        let KernelArguments {
            resources, info, ..
        } = bindings;

        let buffers = resources
            .into_iter()
            .map(|resource| match resource {
                KernelResource::Buffer(binding) => command.resource(binding),
                KernelResource::TensorMap(_) => panic!("Tensor maps not supported on Metal"),
                KernelResource::Peer(_) => {
                    unreachable!("Metal shares no memory between devices, so no binding is a peer")
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut bindings = MetalBindings {
            buffers,
            info: info.data,
        };

        command
            .kernel(&kernel_id, kernel, count, &mut bindings)
            .map_err(ServerError::from)
    }
}

impl ServerCommunication for MetalComputeServer {
    fn peer_wrote(&mut self, written: Vec<BufferBinding>, error: Option<ServerError>) {
        let Some(stream) = written.first().map(|binding| binding.stream) else {
            return;
        };
        match error {
            Some(error) => self.fail_writing(stream, written, error),
            None => self.streams.written(written.iter()),
        }
    }
}

impl ScopedWriter for MetalComputeServer {
    type Streams = MultiStream<MetalEventStreamSyncer>;

    fn write_streams(&mut self) -> &mut Self::Streams {
        &mut self.streams
    }

    fn on_failure(&mut self, _stream: StreamId, error: &ServerError) {
        // Measured per device on this backend, so the scope's stream does not
        // narrow which measurement a failure invalidates.
        self.profile_failure(error);
    }

    fn capturing_mut(&mut self, stream: StreamId) -> Option<&mut StreamCapture> {
        self.streams
            .get_mut(&stream)
            .map(|stream| &mut stream.capturing)
    }
}

impl Server for MetalComputeServer {
    fn logger(&self) -> Arc<ServerLogger> {
        self.utilities.logger.clone()
    }

    fn utilities(&self) -> Arc<ServerUtilities> {
        self.utilities.clone()
    }

    fn staging(
        &mut self,
        _sizes: &[usize],
        _stream_id: StreamId,
    ) -> Result<Vec<Bytes>, ServerError> {
        // Unnecessary: shared storage gives direct CPU access to GPU buffers.
        Err(IoError::UnsupportedIoOperation {
            backtrace: cubecl_common::backtrace::BackTrace::capture(),
        }
        .into())
    }

    fn import_host_memory(
        &mut self,
        host: HostImport,
        stream_id: StreamId,
    ) -> Result<Handle, ServerError> {
        Ok(self.issue_command(stream_id)?.import_host_memory(&host)?)
    }

    fn initialize_memory(
        &mut self,
        memory: ManagedMemoryHandle,
        size: u64,
        stream_id: StreamId,
    ) -> Result<(), ServerError> {
        self.initialize_memory_eagerly(memory, size, stream_id)
    }

    fn read(
        &mut self,
        descriptors: Vec<CopyDescriptor>,
        stream_id: StreamId,
    ) -> DynFut<Result<Vec<Bytes>, ServerError>> {
        // Buffers another stream wrote are only as good as the work that wrote
        // them; see `MultiStream::ensure_written`.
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
        // fills it, which is what releases an earlier failure's hold on
        // it — a caller recovers by writing from the host as much as by
        // relaunching — and a failure leaves it as it was, which is what
        // a later read of it has to fail on.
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
        // SAFETY: forwarded from the caller.
        unsafe { self.launch_eager(kernel, count, bindings, stream_id, launch_mode) }
    }

    fn sync(
        &mut self,
        handles: Vec<BufferBinding>,
        stream_id: StreamId,
    ) -> DynFut<Result<(), ServerError>> {
        // The claim check a read would have made, without the read; claims
        // are set at enqueue time, so they are already in place.
        if let Err(err) = self.streams.ensure_written(handles.iter()) {
            return Box::pin(async move { Err(err) });
        }
        match self.issue_command(stream_id) {
            Ok(mut command) => command.sync(),
            Err(err) => Box::pin(async move { Err(err) }),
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
        self.context.compile_queued();
    }

    fn flush(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        // A flush reports nothing: a failure lives on the buffers the work
        // left unwritten, and a read of one of them is what surfaces it.
        let mut command = self.issue_command(stream_id)?;
        command.stream().queue().flush();
        Ok(())
    }

    fn graph_prepare(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        let mut command = self.issue_command(stream_id)?;
        Window::on(&mut command).prepare(stream_id)
    }

    fn graph_prepare_retry(&mut self, stream_id: StreamId) -> Result<bool, ServerError> {
        let mut command = self.issue_command(stream_id)?;
        Window::on(&mut command).prepare_retry(stream_id)
    }

    fn graph_end_run(&mut self, stream_id: StreamId) -> Result<bool, ServerError> {
        let mut command = self.issue_command(stream_id)?;
        Window::on(&mut command).end_run(stream_id)
    }

    fn graph_start_run(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        let mut command = self.issue_command(stream_id)?;
        Window::on(&mut command).start_run(stream_id)
    }

    fn begin_capture(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        let mut command = self.issue_command(stream_id)?;
        Window::on(&mut command).begin()
    }

    fn end_capture(&mut self, stream_id: StreamId) -> Result<GraphId, ServerError> {
        let id = GraphId::new();
        let instantiated = {
            let mut command = self.issue_command(stream_id)?;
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
        // lands releases the claim.
        let mut written = self.write_set();
        self.graphs.extend_written(graph, &mut written);
        ExecuteScope::over(self, stream_id, written)
            .execute(|server| {
                let mut streams = server.streams.resolve(stream_id, [].into_iter())?;
                server.graphs.replay(graph, streams.current_mut())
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
        let synced = future::block_on(self.sync(Vec::new(), stream_id));
        let stream = self.streams.get_mut(&stream_id);
        self.graphs.destroy(graph, stream);
        if let Err(err) = synced {
            self.fail_writing(stream_id, written, err);
        }
    }

    fn start_profile(&mut self, stream_id: StreamId) -> Result<ProfilingToken, ServerError> {
        self.streams
            .resolve(stream_id, [].into_iter())?
            .current()
            .reject_while_recording("start_profile")?;
        // Drain prior work so the window only contains command buffers committed from here on.
        if let Err(err) = future::block_on(self.sync(Vec::new(), stream_id)) {
            log::warn!("{err}");
        }
        let mut streams = self.streams.resolve(stream_id, [].into_iter())?;
        let token = self.timestamps.start();
        streams.current_mut().queue().profile_windows.open(&token);
        Ok(token)
    }

    fn end_profile(
        &mut self,
        stream_id: StreamId,
        token: ProfilingToken,
    ) -> Result<ProfileDuration, ProfileError> {
        // Flush the final batch and wait for GPU completion so timestamps are valid.
        if let Err(err) = future::block_on(self.sync(Vec::new(), stream_id)) {
            self.timestamps.failure(&err);
        }

        // The window closes whatever the token says below: left open, it
        // would retain every later flush's command buffer — and a failed
        // profile is exactly when the token errors, since a failure anywhere
        // in the window lands in it.
        let buffers = match self.streams.resolve(stream_id, [].into_iter()) {
            Ok(mut streams) => streams.current_mut().queue().profile_windows.close(&token),
            Err(err) => {
                self.timestamps.abandon(token);
                return Err(ProfileError::from(&err));
            }
        };

        // Clear the token (propagates any recorded profiling error). Its system-time result
        // is discarded in favor of GPU timestamps below.
        self.timestamps.stop(token)?;

        // `sync()` waits on the stream's shared event, which can be signaled slightly before
        // a command buffer reaches `Completed` status. `GPUStartTime`/`GPUEndTime` are only
        // valid once completed, so wait explicitly before reading them.
        for buffer in &buffers {
            buffer.waitUntilCompleted();
        }

        // GPU wall-time of the window: latest end minus earliest start across the
        // work-bearing command buffers. Empty window => zero, still device-timed.
        let mut start_s = f64::INFINITY;
        let mut end_s = f64::NEG_INFINITY;
        for buffer in &buffers {
            start_s = start_s.min(buffer.GPUStartTime());
            end_s = end_s.max(buffer.GPUEndTime());
        }

        let span = if buffers.is_empty() {
            Duration::ZERO
        } else if !start_s.is_finite() || !end_s.is_finite() {
            log::warn!(
                "Metal device profiling read non-finite GPU timestamps (start={start_s}, end={end_s}); reporting zero"
            );
            Duration::ZERO
        } else {
            Duration::from_secs_f64((end_s - start_s).max(0.0))
        };

        let base = Instant::now();
        let ticks = ProfileTicks::from_start_end(base, base + span);
        Ok(ProfileDuration::new_device_time(async move { ticks }))
    }

    fn abandon_profile(&mut self, stream_id: StreamId, token: ProfilingToken) {
        // Close the window and drop what it retained: left open it would hold
        // every later flush's command buffers. No sync, which is the whole
        // difference from `end_profile`: nothing is going to read these
        // timestamps.
        if let Some(stream) = self.streams.get_mut(&stream_id) {
            stream.queue().profile_windows.close(&token);
        }
        self.timestamps.abandon(token);
    }

    fn memory_report(&mut self, stream_id: StreamId) -> Option<StreamMemoryReport> {
        // A stream that was never created has no memory to report.
        self.streams.get_mut(&stream_id)?;
        // The stream exists, so resolving it creates nothing and cannot fail.
        self.issue_command(stream_id)
            .ok()
            .map(|mut command| command.memory_report())
    }

    fn stream_ids(&self) -> Vec<StreamId> {
        self.streams.stream_ids().collect()
    }

    fn memory_cleanup(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        {
            let mut command = self.issue_command(stream_id)?;
            command.memory_cleanup()?;
            command.stream().complete_import_releases()?;
        }
        self.kernels().evict_unrecorded();
        Ok(())
    }

    fn memory_available(&mut self, _stream_id: StreamId) -> Option<u64> {
        let budget = self.device.recommendedMaxWorkingSetSize();
        let allocated = self.device.currentAllocatedSize() as u64;
        let unified = self.device.hasUnifiedMemory();
        let host_available = unified.then(unified_host_available_bytes).flatten();
        available_device_bytes(budget, allocated, host_available)
    }

    fn allocation_mode(&mut self, mode: MemoryAllocationMode, stream_id: StreamId) {
        if let Ok(mut command) = self.issue_command(stream_id) {
            command.stream().device_memory_mut().mode(mode);
        }
    }
}

impl CommandIssuer for MetalComputeServer {
    type Driver = crate::compute::driver::Metal;

    fn issue_command(&mut self, stream_id: StreamId) -> Result<Command<'_>, ServerError> {
        self.command(stream_id, [].into_iter())
    }
}

impl DeferredRunner for MetalComputeServer {
    type Target = MetalDeviceLoader;

    fn kernels(&mut self) -> &mut KernelLoader<MetalDeviceLoader> {
        self.context.kernels_mut()
    }

    #[inline]
    fn variant_for(&self, _bindings: &KernelArguments) {}

    fn load_kernel(
        &mut self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<()>,
    ) -> Result<MetalCompiledKernel, LaunchError> {
        self.context.load(kernel, id)
    }

    fn load_owned_kernel(
        &mut self,
        kernel: SharedKernel,
        id: &ArtifactId<()>,
    ) -> Result<MetalCompiledKernel, LaunchError> {
        self.context.load_owned(kernel, id)
    }

    unsafe fn dispatch_loaded(
        &mut self,
        compiled: MetalCompiledKernel,
        kernel_id: KernelId,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
    ) {
        let io = compiled.io.clone();

        // The count resolves before the scope opens, because entering the
        // scope replaces whatever claim the outputs carry — and a count that
        // resolves to zero dispatches nothing, so those claims must be left
        // exactly as they were, which no exit can restore once entry took
        // them.
        let count = match self.resolve_cube_count(count, stream_id) {
            Ok(count) => count,
            Err(err) => {
                // The launch cannot run, so its outputs take the failure
                // exactly as a failed launch's would: a tainted or unreadable
                // count buffer travels to everything downstream of it.
                let written = self.written_buffers(&bindings, io.as_deref());
                self.fail_writing(stream_id, written, err);
                return;
            }
        };
        // Zero threadgroups writes nothing — no scope opens, so a claim an
        // earlier failure holds on the outputs stays exactly where it was.
        if count.0 == 0 || count.1 == 0 || count.2 == 0 {
            return;
        }

        // The scope claims what the launch writes until the body proves the
        // work enqueued, so a failure — or a panic — anywhere in it leaves a
        // read of those buffers failing on the error rather than copying
        // bytes nothing wrote. An input that already carries a failure skips
        // the launch instead, and the scope settles that too.
        let written = self.written_buffers(&bindings, io.as_deref());
        let Some(written) = PeerLaunch::default().refuse_forbidden_writes(
            self,
            stream_id,
            &bindings,
            io.as_deref(),
            written,
        ) else {
            return;
        };
        ExecuteScope::launching(
            self,
            kernel_id.clone(),
            stream_id,
            bindings.buffers_read(io.as_deref()),
            written,
        )
        .execute(|server| server.launch_checked(kernel_id, &compiled, count, bindings, stream_id));
    }

    fn fail_launch(&mut self, error: LaunchError, bindings: &KernelArguments, stream_id: StreamId) {
        self.fail_outputs(stream_id, bindings, ServerError::Launch(error));
    }

    fn on_compile_failure(&mut self, stream_id: StreamId, error: &ServerError) {
        self.on_failure(stream_id, error);
    }

    fn try_initialize_memory(
        &mut self,
        memory: ManagedMemoryHandle,
        size: u64,
        stream_id: StreamId,
    ) -> Result<(), AllocationFailure> {
        CommandIssuer::try_initialize_memory(self, memory, size, stream_id)
    }

    fn reclaim_and_initialize(&mut self, retry: AllocationRetry) -> Result<(), ServerError> {
        CommandIssuer::reclaim_and_initialize(self, retry)
    }
}

impl ServerStorage for MetalComputeServer {
    type Storage = MetalStorage;

    fn get_resource(
        &mut self,
        binding: BufferBinding,
        stream_id: StreamId,
    ) -> Result<ManagedResource<<MetalStorage as StorageAllocator>::Resource>, ServerError> {
        // The same claim check a read makes: a buffer a failed launch never
        // filled reports the failure rather than handing back a pointer to
        // whatever was there before.
        self.streams.ensure_written([&binding].into_iter())?;
        let mut command = self.command(stream_id, [&binding].into_iter())?;
        Ok(command.managed_resource(binding)?)
    }
}

/// Available Metal working-set bytes, bounded by `host_available` on unified-memory hosts and
/// returning `None` when the device reports a zero working-set budget.
fn available_device_bytes(budget: u64, allocated: u64, host_available: Option<u64>) -> Option<u64> {
    if budget == 0 {
        return None;
    }
    let metal_available = budget.saturating_sub(allocated);
    Some(match host_available {
        Some(host) => metal_available.min(host),
        None => metal_available,
    })
}

/// Free plus reclaimable RAM reported by Mach (`host_statistics64`) on unified-memory Apple hosts,
/// bounded by XNU's `kern.memorystatus_level` pressure ceiling when available. Metal's
/// `currentAllocatedSize` counts buffers, heaps and indirect command buffers for this process
/// alone, omitting compiled Metal pipeline wired memory, host RSS, and other processes sharing
/// the unified pool.
fn unified_host_available_bytes() -> Option<u64> {
    static HOST_PORT: std::sync::OnceLock<libc::mach_port_t> = std::sync::OnceLock::new();
    // SAFETY: `mach_host_self` returns a valid host port send right; cached once for the process
    // lifetime so no send right is leaked across calls.
    let host = *HOST_PORT.get_or_init(|| unsafe {
        #[allow(deprecated)]
        libc::mach_host_self()
    });
    // SAFETY: `vm_statistics64_data_t` is a C POD struct of integer counters valid when zeroed.
    let mut vm: libc::vm_statistics64_data_t = unsafe { core::mem::zeroed() };
    let mut count = libc::HOST_VM_INFO64_COUNT;
    // SAFETY: `host` is the cached Mach host port and `vm` holds `HOST_VM_INFO64_COUNT` integer
    // words matching `HOST_VM_INFO64`.
    let status = unsafe {
        libc::host_statistics64(
            host,
            libc::HOST_VM_INFO64,
            core::ptr::addr_of_mut!(vm).cast::<libc::integer_t>(),
            &mut count,
        )
    };
    if status != libc::KERN_SUCCESS {
        return None;
    }
    // SAFETY: `vm_page_size` is an immutable system-initialized Mach global.
    let page_size = unsafe { libc::vm_page_size as u64 };
    // Both `free_count` and `external_page_count` include `speculative_count`, so subtract it once
    // before summing clean free, reclaimable file-backed, purgeable, and cold compressor pages.
    let reclaimable_pages = u64::from(vm.free_count)
        .saturating_sub(u64::from(vm.speculative_count))
        .saturating_add(u64::from(vm.external_page_count))
        .saturating_add(u64::from(vm.purgeable_count))
        .saturating_add(u64::from(vm.compressor_page_count));
    let reclaimable_bytes = reclaimable_pages.saturating_mul(page_size);
    let pressure_cap = unified_host_pressure_cap_bytes();
    Some(match pressure_cap {
        Some(cap) => reclaimable_bytes.min(cap),
        None => reclaimable_bytes,
    })
}

/// System-wide available RAM ceiling derived from XNU's `kern.memorystatus_level` (0..=100) and
/// `hw.memsize`, ensuring cold compressed pages are never counted as available when swap/memory
/// pressure is actually high.
fn unified_host_pressure_cap_bytes() -> Option<u64> {
    let memsize = sysctl_scalar::<u64>(c"hw.memsize")?;
    let level = sysctl_scalar::<i32>(c"kern.memorystatus_level")?;
    let clamped = u64::try_from(level).ok()?.min(100);
    Some(memsize / 100 * clamped + (memsize % 100) * clamped / 100)
}

fn sysctl_scalar<T: Default>(name: &core::ffi::CStr) -> Option<T> {
    let mut value = T::default();
    let mut size = core::mem::size_of::<T>();
    // SAFETY: `name` is NUL-terminated and `value` points to `size` writable bytes.
    let status = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            core::ptr::addr_of_mut!(value).cast(),
            &mut size,
            core::ptr::null_mut(),
            0,
        )
    };
    (status == 0 && size == core::mem::size_of::<T>()).then_some(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_working_set_budget_reports_unknown_availability() {
        assert_eq!(available_device_bytes(0, 0, Some(1024)), None);
    }

    #[test]
    fn discrete_gpu_uses_metal_working_set_headroom() {
        assert_eq!(available_device_bytes(1000, 300, None), Some(700));
    }

    #[test]
    fn unified_host_availability_caps_metal_headroom() {
        assert_eq!(available_device_bytes(1000, 300, Some(500)), Some(500));
        assert_eq!(available_device_bytes(1000, 300, Some(900)), Some(700));
    }

    #[test]
    fn unified_host_statistics_report_nonzero_available_ram() {
        let available = unified_host_available_bytes().expect("host_statistics64 succeeds");
        assert!(available > 0);
    }
}
