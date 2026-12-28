use cubecl_core::server::{DeviceCaptures, ServerStorage};
use cubecl_server::kernel::BufferIOAttr;
use std::collections::HashMap;
use std::marker::PhantomData;

use super::graph::WgpuGraph;
use super::storage::{WgpuResource, WgpuStorage};
use crate::WgpuCompiler;
use crate::compute::artifact::WgpuArtifactCompiler;
use crate::compute::pipelines::{MetadataLayout, WgpuDeviceLoader};
use crate::compute::preparer::WgpuPipelinePreparer;
use crate::schedule::{BindingsResource, ScheduleTask, WgpuTaskEnqueuer};
use alloc::sync::Arc;
use cubecl_common::pool::LeasePool;
use cubecl_common::{
    bytes::Bytes,
    profile::{ProfileDuration, TimingMethod},
};
use cubecl_core::server::{BufferBinding, KernelResource};
use cubecl_core::zspace::Shape;
use cubecl_core::{
    MemoryConfiguration, WgpuCompilationOptions,
    prelude::*,
    server::{
        CopyDescriptor, Handle, IoError, KernelArguments, LaunchError, ProfileError,
        ProfilingToken, ServerCommunication, ServerError, ServerUtilities, UnregisterExternalError,
    },
    zspace::{Strides, strides},
};
use cubecl_environment::backtrace::BackTrace;
use cubecl_environment::future::DynFut;
use cubecl_environment::stream::StreamId;
use cubecl_ir::MemoryDeviceProperties;
use cubecl_server::command::PeerLaunch;
use cubecl_server::compiler::{ArtifactId, KernelLoader, SharedKernel};
use cubecl_server::deferral::{DeferredRunner, DeferredServer};
use cubecl_server::memory_management::{
    AllocationFailure, AllocationRetry, Cleanup, ManagedMemoryHandle, PageUpdate,
    SharedMemoryBindings, StreamMemoryReport,
    relocation::{DeviceRelocator, RelocationReason},
};
use cubecl_server::{
    config::{CubeClRuntimeConfig, RuntimeConfig},
    execution::LaunchMode,
    id::{GraphId, KernelId},
    kernel::CubeKernel,
    logging::ServerLogger,
    memory_management::MemoryAllocationMode,
    server::Server,
    storage::{HostImport, ManagedResource, StorageAllocator},
    stream::{ExecuteScope, Placement, ScopedWriter, StreamCapture},
    stream::{SchedulerMultiStream, SchedulerMultiStreamOptions, SchedulerStrategy},
};
use wgpu::ComputePipeline;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamsTransfer {
    Immediate,
    Uniform,
}

/// What a launch needs from a compiled kernel, loaded on the device.
#[derive(Debug, Clone)]
pub struct WgpuCompiledKernel {
    /// The pipeline the launch dispatches.
    pub pipeline: Arc<ComputePipeline>,
    /// How the launch passes the kernel's parameters.
    pub compiler_info: CompilerInfo,
    /// What the kernel does with each buffer binding, which the taint
    /// bookkeeping stages from. It rides here because on a cache hit nothing
    /// else of the compilation survives.
    pub io: Option<Arc<[BufferIOAttr]>>,
}

/// Compiler kind and info used when compiling a specific kernel. Used to determine parameter passing strategies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompilerInfo {
    Vulkan { params_transfer: ParamsTransfer },
    Metal,
    WGSL,
    None,
}

/// Wgpu compute server with cross-stream deferred batch JIT compilation.
pub type WgpuServer<C> = DeferredServer<WgpuComputeServer<C>>;

/// Eager Wgpu compute server wrapped by [`DeferredServer`] as [`WgpuServer`].
#[derive(Debug)]
pub struct WgpuComputeServer<C: WgpuCompiler> {
    // A buffer that can be used to store stream id without extra allocations.
    streams_pool: Vec<StreamId>,
    written_pool: Vec<BufferBinding>,
    /// The pipelines built so far, and how to build another.
    pipelines: KernelLoader<WgpuDeviceLoader<C>>,
    scheduler: SchedulerMultiStream<WgpuTaskEnqueuer>,
    pub(crate) utilities: Arc<ServerUtilities>,
    /// Reusable buffers for the cross-stream input bindings of each launch.
    shared_bindings_pool: LeasePool<SharedMemoryBindings>,
    /// Captured graphs owned by this server, keyed by the [`GraphId`] handed to
    /// the client. `end_capture` inserts, `replay` looks up, `graph_destroy`
    /// removes (dropping the [`WgpuGraph`] unpins the buffers it retained).
    graphs: HashMap<GraphId, WgpuGraph>,
    _compiler: PhantomData<C>,
}

impl<C: WgpuCompiler> ServerCommunication for WgpuComputeServer<C> {
    fn peer_wrote(&mut self, written: Vec<BufferBinding>, error: Option<ServerError>) {
        let Some(stream) = written.first().map(|binding| binding.stream) else {
            return;
        };
        match error {
            Some(error) => self.fail_writing(stream, written, error),
            None => drop(ExecuteScope::over(self, stream, written).execute(|_| Ok(()))),
        }
    }
}

impl<C: WgpuCompiler> ScopedWriter for WgpuComputeServer<C> {
    type Streams = SchedulerMultiStream<WgpuTaskEnqueuer>;

    fn write_streams(&mut self) -> &mut Self::Streams {
        &mut self.scheduler
    }

    fn on_failure(&mut self, stream: StreamId, error: &ServerError) {
        // Measured per stream on this backend, so the scope's stream is the
        // one whose measurement a failure invalidates.
        self.scheduler.get_or_insert(&stream).profile_failure(error);
    }

    fn capturing_mut(&mut self, stream: StreamId) -> Option<&mut StreamCapture> {
        Some(&mut self.scheduler.get_or_insert(&stream).capturing)
    }
}

impl<C: WgpuCompiler> WgpuComputeServer<C> {
    /// Create a new server.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        memory_properties: MemoryDeviceProperties,
        memory_config: MemoryConfiguration,
        compilation_options: WgpuCompilationOptions,
        device: wgpu::Device,
        queue: wgpu::Queue,
        tasks_max: usize,
        backend: wgpu::Backend,
        timing_method: TimingMethod,
        utilities: ServerUtilities,
        captures: DeviceCaptures,
    ) -> Self {
        let backend_scheduler = WgpuTaskEnqueuer::new(
            device.clone(),
            queue.clone(),
            memory_properties,
            memory_config,
            timing_method,
            backend,
            tasks_max,
            utilities.logger.clone(),
            compilation_options.supports_vulkan_compiler,
            captures,
        );

        let config = CubeClRuntimeConfig::get();
        let max_stream_count = config.streaming.max_stream_count;

        #[cfg(feature = "spirv")]
        let fingerprint = utilities.properties.identity.fingerprint.clone();
        let compiler = Arc::new(WgpuArtifactCompiler::new(
            (*utilities.properties).clone(),
            compilation_options,
            backend,
            #[cfg(feature = "spirv")]
            utilities.properties_hash,
        ));
        let preparer = Arc::new(WgpuPipelinePreparer::new(device));
        let target = WgpuDeviceLoader::target_descriptor(
            &compiler,
            #[cfg(feature = "spirv")]
            fingerprint,
            #[cfg(feature = "spirv")]
            utilities.properties_hash,
        );
        let pipelines = KernelLoader::open(
            compiler,
            preparer,
            WgpuDeviceLoader::new(),
            target,
            utilities.logger.clone(),
        );

        Self {
            streams_pool: Vec::new(),
            written_pool: Vec::new(),
            pipelines,
            scheduler: SchedulerMultiStream::new(
                utilities.logger.clone(),
                backend_scheduler,
                SchedulerMultiStreamOptions {
                    max_stream_count,
                    max_task_count: tasks_max,
                    strategy: SchedulerStrategy::Interleave,
                },
            ),
            utilities: Arc::new(utilities),
            shared_bindings_pool: LeasePool::with_capacity(tasks_max * max_stream_count as usize),
            graphs: HashMap::new(),
            _compiler: PhantomData,
        }
    }

    fn prepare_bindings(
        &mut self,
        stream_id: StreamId,
        bindings: KernelArguments,
        compiler_info: CompilerInfo,
    ) -> Result<BindingsResource, IoError> {
        // Store all the resources we'll be using. This could be eliminated if
        // there was a way to tie the lifetime of the resource to the memory handle.
        let mut resources = Vec::with_capacity(bindings.resources.len());

        for resource in bindings.resources.into_iter() {
            match resource {
                KernelResource::Buffer(b) => {
                    // A recording guards the pages it was given once it seals.
                    self.scheduler
                        .get_or_insert(&stream_id)
                        .capturing
                        .touch(b.stream, b.memory.descriptor().location());
                    let stream = self.scheduler.get_or_insert(&b.stream);
                    let resource = stream.resource(b)?;
                    resources.push(resource);
                }
                KernelResource::TensorMap(_) => panic!("Tensor map not supported in wgpu"),
                KernelResource::Peer(_) => {
                    unreachable!("wgpu shares no memory between devices, so no binding is a peer")
                }
            }
        }

        Ok(BindingsResource {
            resources,
            info: bindings.info,
            compiler_info,
        })
    }
}

impl<C: WgpuCompiler> WgpuComputeServer<C> {
    /// What a reservation for `memory` on `stream_id` refused with `error` answers: nothing when
    /// a recording refused the page update, a retry when the stream's pages may update and making
    /// room may fix it, else the failure `memory` now carries.
    fn refused(
        &mut self,
        memory: ManagedMemoryHandle,
        size: u64,
        stream_id: StreamId,
        update: PageUpdate,
        error: IoError,
    ) -> Result<(), AllocationFailure> {
        match error {
            err @ IoError::PageUpdateForbidden { .. } => self.doom_recording(stream_id, err),
            err if update == PageUpdate::Allow && err.may_succeed_after_reclaim() => {
                Err(AllocationFailure::Reclaimable(AllocationRetry {
                    memory,
                    size_bytes: size,
                    placement: Placement::Pools,
                    stream_id,
                    error: err,
                }))
            }
            // Nothing to allocate: the buffer carries the error instead.
            err => Err(AllocationFailure::Failed(
                self.fail_unallocated(&memory, err.into()),
            )),
        }
    }

    /// Dooms the recording of `stream_id` with `error`, the page update it refused. The
    /// recording now misses whatever the memory was for, and `end_capture` reports that: the
    /// handle stays unbound, and whatever uses it belongs to a recording that will not seal.
    fn doom_recording(
        &mut self,
        stream_id: StreamId,
        error: IoError,
    ) -> Result<(), AllocationFailure> {
        self.scheduler
            .get_or_insert(&stream_id)
            .capturing
            .fail(error.into());
        Ok(())
    }
}

impl<C: WgpuCompiler> Server for WgpuComputeServer<C> {
    fn logger(&self) -> Arc<ServerLogger> {
        self.scheduler.logger().clone()
    }

    fn utilities(&self) -> Arc<ServerUtilities> {
        self.utilities.clone()
    }

    fn staging(
        &mut self,
        _sizes: &[usize],
        _stream_id: StreamId,
    ) -> Result<Vec<Bytes>, ServerError> {
        // TODO: Check if using a staging buffer is useful here.
        Err(IoError::UnsupportedIoOperation {
            backtrace: BackTrace::capture(),
        }
        .into())
    }

    fn import_host_memory(
        &mut self,
        host: HostImport,
        stream_id: StreamId,
    ) -> Result<Handle, ServerError> {
        if self
            .scheduler
            .get_or_insert(&stream_id)
            .capturing
            .device()
            .any_recording()
        {
            return Err(IoError::HostMemoryRefused {
                reason: "a stream is recording a graph: import before recording".into(),
                backtrace: BackTrace::capture(),
            }
            .into());
        }
        let handle = Handle::new(self.utilities.service, stream_id, host.size_bytes());
        let (stream, failures) = self.scheduler.get_or_insert_and_failures(&stream_id);
        // A reservation is what releases freed imports otherwise, and a loop of imports makes none.
        stream.memory.cleanup(Cleanup::Periodic, failures);
        stream.release_finished()?;
        let storage = stream.memory.storage().import_host_memory(&host)?;
        let reserved = stream.memory.adopt_import(storage);
        stream
            .memory
            .bind(reserved, handle.memory.clone(), 0, failures);
        Ok(handle)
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
        // A read is a host sync: it cannot be recorded, and the recorded work
        // has not executed, so there is nothing meaningful to read anyway.
        if let Err(err) = self
            .scheduler
            .get_or_insert(&stream_id)
            .reject_while_recording("read")
        {
            return Box::pin(async move { Err(err) });
        }

        // Buffers another stream wrote are only as good as the work that wrote
        // them; see `SchedulerMultiStream::ensure_written`. The reader's own errors are
        // surfaced by `read_resources`' flush further down.
        if let Err(err) = self
            .scheduler
            .ensure_written(descriptors.iter().map(|d| &d.handle))
        {
            return Box::pin(async move { Err(err) });
        }

        let mut streams = vec![stream_id];
        let mut resources = Vec::with_capacity(descriptors.len());
        for desc in descriptors {
            if contiguous_strides(&desc.shape) != desc.strides {
                return Box::pin(async {
                    Err(IoError::UnsupportedStrides {
                        backtrace: BackTrace::capture(),
                    }
                    .into())
                });
            }
            for stream in self.scheduler.streams_to_align(&desc.handle) {
                if !streams.contains(&stream) {
                    streams.push(stream);
                }
            }
            let stream = self.scheduler.get_or_insert(&desc.handle.stream);
            let resource = match stream.resource(desc.handle) {
                Ok(val) => val,
                Err(err) => return Box::pin(async move { Err(err.into()) }),
            };
            resources.push((resource, desc.shape, desc.elem_size));
        }

        self.scheduler.execute_streams(&streams);

        let stream = self.scheduler.get_or_insert(&stream_id);
        stream.read_resources(resources, stream_id)
    }

    fn write(&mut self, descriptors: Vec<(CopyDescriptor, Bytes)>, stream_id: StreamId) {
        // Writes go on the queue, not the encoder — they cannot be recorded
        // into a software graph (v1; CUDA records them as memcpy nodes).
        //
        // Rejected lazily. When the caller is the stream recording the
        // capture, the refusal dooms its `end_capture` rather than handing
        // back a graph missing an operation. When it is a neighbour sharing
        // the pooled stream, the write was never going into anyone's graph and
        // the taint on its own destinations is the whole report — dooming a
        // capture on it would charge one stream's window to another.
        {
            let recording = self
                .scheduler
                .get_or_insert(&stream_id)
                .reject_while_recording("write");
            if let Err(err) = recording {
                // Nothing is copied, so every destination this call was given is
                // left as it was — taint them, or a read of one on another
                // logical stream finds no failure to fail on and copies stale
                // bytes.
                self.scheduler.taint(
                    err.clone(),
                    descriptors.iter().map(|(desc, _)| &desc.handle),
                );
                // The owner's own write dooms its capture: the recording is
                // missing that operation and must not seal. A neighbour's
                // refusal is not the capture's failure — the taint on its
                // destinations is the whole report.
                let stream = self.scheduler.get_or_insert(&stream_id);
                if stream.capturing.owner() == Some(stream_id) {
                    stream.capturing.fail(err);
                }
                return;
            }
        }
        for (desc, data) in descriptors {
            // Each copy runs in its own scope over its destination: the write
            // that lands fills it, which is what releases an earlier
            // failure's hold on it — a caller recovers by writing from the
            // host as much as by relaunching — and a failure leaves it as it
            // was, which is what a later read of it has to fail on. The scope
            // queues failures on the caller's stream, the one that flushes
            // them, even though the resource is resolved on the stream that
            // owns the handle.
            let mut written = self.write_set();
            written.push(desc.handle.clone());
            ExecuteScope::over(self, stream_id, written).execute(|server| {
                desc.handle
                    .ensure_device_writable()
                    .map_err(ServerError::Io)?;
                if contiguous_strides(&desc.shape) != desc.strides {
                    return Err(ServerError::Io(IoError::UnsupportedStrides {
                        backtrace: BackTrace::capture(),
                    }));
                }

                // The write is registered on the caller, so name the
                // streams with work queued on the handle as arguments: that
                // work has to land before this write overwrites the same
                // memory.
                server.streams_pool.clear();
                server
                    .streams_pool
                    .extend(server.scheduler.streams_to_align(&desc.handle));
                let handle = desc.handle.clone();
                let stream = server.scheduler.get_or_insert(&handle.stream);
                let resource = stream.resource(desc.handle).map_err(ServerError::Io)?;
                let task = ScheduleTask::Write {
                    data,
                    buffer: resource,
                    handle: handle.clone(),
                };

                server.scheduler.register(
                    stream_id,
                    task,
                    &server.streams_pool,
                    core::slice::from_ref(&handle),
                );
                Ok(())
            });
        }
    }

    fn check(
        &mut self,
        handles: Vec<BufferBinding>,
        _stream_id: StreamId,
    ) -> Result<(), ServerError> {
        self.scheduler.ensure_written(handles.iter())
    }

    unsafe fn launch(
        &mut self,
        kernel: Box<dyn CubeKernel>,
        count: CubeCount,
        args: KernelArguments,
        stream_id: StreamId,
        launch_mode: LaunchMode,
    ) {
        // Compilation comes first — memoized, so a launch after the first
        // pays a map lookup — because the write scope stages what the
        // compiled kernel says it writes. A kernel that fails to compile has
        // no IR and no compiled answer, so the caller's declared IO decides:
        // only the declared outputs are left carrying the failure, never the
        // buffers the kernel was only going to read — tainting those would
        // refuse every later launch that shares them, an autotune sweep
        // above all.
        //
        // A discarded launch stages none either way. It was never going to write, so a
        // failure in it leaves nothing stale, and tainting its buffers would
        // fail unrelated reads of memory the run deliberately left alone.
        // SAFETY: forwarded from the caller.
        unsafe { self.launch_eager(kernel, count, args, stream_id, launch_mode) }
    }

    fn compile_queued(&mut self) {
        self.pipelines.compile_queued();
    }

    fn flush(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        self.scheduler.execute_streams(&[stream_id]);

        let stream = self.scheduler.get_or_insert(&stream_id);

        stream.flush(stream_id)
    }

    /// Returns the total time of GPU work this sync completes.
    fn sync(
        &mut self,
        handles: Vec<BufferBinding>,
        stream_id: StreamId,
    ) -> DynFut<Result<(), ServerError>> {
        if let Err(err) = self
            .scheduler
            .get_or_insert(&stream_id)
            .reject_while_recording("sync")
        {
            return Box::pin(async move { Err(err) });
        }
        // The claim check a read would have made, without the read; claims
        // are set at enqueue time, so they are already in place.
        if let Err(err) = self.scheduler.ensure_written(handles.iter()) {
            return Box::pin(async move { Err(err) });
        }
        self.scheduler.execute_streams(&[stream_id]);
        let stream = self.scheduler.get_or_insert(&stream_id);

        stream.sync(stream_id)
    }

    fn start_profile(&mut self, stream_id: StreamId) -> Result<ProfilingToken, ServerError> {
        // Recorded launches do not execute, so a profile of the window would
        // measure nothing.
        self.scheduler
            .get_or_insert(&stream_id)
            .reject_while_recording("start_profile")?;
        self.scheduler.execute_streams(&[stream_id]);
        let stream = self.scheduler.get_or_insert(&stream_id);
        stream.start_profile(stream_id)
    }

    fn end_profile(
        &mut self,
        stream_id: StreamId,
        token: ProfilingToken,
    ) -> Result<ProfileDuration, ProfileError> {
        self.scheduler.execute_streams(&[stream_id]);
        let stream = self.scheduler.get_or_insert(&stream_id);

        stream.end_profile(token, stream_id)
    }

    fn abandon_profile(&mut self, stream_id: StreamId, token: ProfilingToken) {
        // No `execute_streams`: the default reaches this through `end_profile`,
        // which has to flush what it is about to measure. An abandon measures
        // nothing, so it leaves the stream's queued work where it found it.
        self.scheduler
            .get_or_insert(&stream_id)
            .abandon_profile(token);
    }

    fn memory_report(&mut self, stream_id: StreamId) -> Option<StreamMemoryReport> {
        self.scheduler.execute_streams(&[stream_id]);
        let stream = self.scheduler.get_or_insert(&stream_id);
        Some(StreamMemoryReport {
            stream: stream_id,
            pools: stream.memory.memory_report(),
            auxiliary: vec![stream.auxiliary.report(), stream.info_memory.report()],
        })
    }

    fn memory_available(&mut self, stream_id: StreamId) -> Option<u64> {
        self.scheduler
            .get_or_insert(&stream_id)
            .memory
            .storage()
            .memory_available()
    }

    fn stream_ids(&self) -> Vec<StreamId> {
        self.scheduler.stream_ids().collect()
    }

    fn memory_cleanup(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        self.scheduler.execute_streams(&[stream_id]);
        self.scheduler
            .relocating(stream_id)
            .refuse_while_recording()?;
        let stream = self.scheduler.get_or_insert(&stream_id);
        // An explicit cleanup gives back every info page no live graph pins a
        // slot of. Submitted first, so no queued launch reads a slot given back.
        stream.submit();
        stream.info_memory.clear_unpinned();
        self.scheduler.relocating(stream_id).reclaim()?;
        self.scheduler
            .get_or_insert(&stream_id)
            .complete_import_releases()?;
        self.pipelines.evict_unrecorded();
        Ok(())
    }

    fn allocation_mode(&mut self, mode: MemoryAllocationMode, stream_id: StreamId) {
        self.scheduler.execute_streams(&[stream_id]);
        let stream = self.scheduler.get_or_insert(&stream_id);
        stream.memory.mode(mode);
    }

    fn graph_prepare(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        // Drain queued tasks first so pre-capture work is not attributed to
        // the capture window.
        self.scheduler.execute_streams(&[stream_id]);
        let stream = self.scheduler.get_or_insert(&stream_id);

        // The non-`NoCapture` state isolates this stream in the scheduler
        // (see `requires_isolation`) until the capture ends.
        stream.capturing.prepare(stream_id)?;

        // The pages the recording touches are guarded for the graph's life,
        // and a guarded page is never relocated: empty every stream's outdated
        // pools now, since the recording may touch memory any stream owns.
        self.scheduler
            .relocating(stream_id)
            .relocate_device(RelocationReason::Capture);
        Ok(())
    }

    fn graph_end_run(&mut self, stream_id: StreamId) -> Result<bool, ServerError> {
        // Refused as on every backend with graph support. wgpu's graphs share
        // no room, so the plan never places anything and one run settles it:
        // no fence has to reclaim the run's frees first, and no second run
        // has anything to learn.
        self.scheduler
            .get_or_insert(&stream_id)
            .capturing
            .end_run(stream_id)
            .map(|_| true)
    }

    fn graph_start_run(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        self.scheduler
            .get_or_insert(&stream_id)
            .capturing
            .start_run(stream_id)
    }

    fn begin_capture(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        self.scheduler
            .get_or_insert(&stream_id)
            .capturing
            .ensure_planned_by(stream_id)?;
        // Materialize the planning run's work queued in the scheduler before the
        // recording window opens.
        self.scheduler.execute_streams(&[stream_id]);
        let stream = self.scheduler.get_or_insert(&stream_id);

        stream.capturing.begin(stream_id)?;

        // Submit the planning run's work and surface its failure now, so a planning run
        // failure is reported here — where the diagnostic points at the cause
        // — instead of dooming `end_capture` later.
        let stream = self.scheduler.get_or_insert(&stream_id);
        if let Err(err) = stream.flush(stream_id) {
            // The capture never opened: return to `NoCapture`, so a failed
            // `start_capture` leaves the stream fully usable and
            // re-capturable.
            stream.info_memory.capture_discard();
            stream.capturing.abort();
            return Err(err);
        }
        Ok(())
    }

    fn end_capture(&mut self, stream_id: StreamId) -> Result<GraphId, ServerError> {
        // Materialize the recorded launches still queued in the scheduler.
        self.scheduler.execute_streams(&[stream_id]);
        let stream = self.scheduler.get_or_insert(&stream_id);

        // The capture is over even on the failure path below, so an error here
        // doesn't leave the stream stuck in capture/persistent state — and it
        // is over for a caller that does not own the window too, since that is
        // a window nobody is coming back to close. Only its owner gets a graph
        // out of it, and the errors raised inside belong to that owner rather
        // than to whoever happens to be flushing.
        let outcome = match stream.capturing.end(stream_id) {
            Ok(outcome) => outcome,
            Err(err) => {
                // A capture prepared but never opened still holds the stream,
                // and a `graph_prepare` retry is refused while it does.
                // Closing is the only call the caller has left — a planning run that
                // failed never reaches `start_capture` — so a close from
                // `Prepare` unwinds it, as `begin_capture` does when the
                // planning flush fails, instead of leaving it held forever.
                if stream.capturing.is_active() {
                    stream.info_memory.capture_discard();
                    stream.capturing.abort();
                }
                return Err(err);
            }
        };
        let recording = stream.take_recording();
        // The memory the recorded launches write. A graph that seals answers
        // for it on a failed replay; one that does not is answered for here,
        // since those launches never ran and now never will.
        let written = stream.capturing.take_recorded();
        let touched: Vec<_> = stream.capturing.drain_touched().collect();

        // A failure raised during the window — a rejected write, a failed or
        // skipped launch — means the recording is missing an operation:
        // reject the capture rather than hand back a graph that silently
        // skips work. The window is doomed from the moment one lands, so what
        // is read here arose inside it and nowhere else.
        let doomed = stream.capturing.take_failure().map(|reason| {
            ServerError::graph_state(format!(
                "an operation inside the capture window failed, so the recording is missing \
                 an operation and cannot seal: {reason}"
            ))
        });
        let discarded = match outcome.is_abandoned() {
            true => Some(outcome.abandoned_error(stream_id, doomed)),
            false => doomed,
        };
        if let Some(err) = discarded {
            stream.info_memory.capture_discard();
            // The recording is thrown away, so the launches in it never run:
            // every buffer they were given is left as it was. The caller gets
            // the error below; the taint is what makes a read of one of those
            // buffers fail on some other stream, which heard nothing.
            self.scheduler.taint(err.clone(), written.iter());
            return Err(err);
        }

        let id = GraphId::new();
        // Seal the info-cache entries this capture pinned under the graph's
        // id, so `graph_destroy` can release them later.
        stream.info_memory.capture_commit(id);
        // Guard every page the recording touched, on whichever stream owns
        // it, so nothing on them moves or is reused for the graph's lifetime.
        let guards = touched
            .iter()
            .filter_map(|page| {
                self.scheduler
                    .get_or_insert(&page.stream)
                    .memory
                    .guard(page.location)
            })
            .collect();
        self.graphs.insert(
            id,
            WgpuGraph {
                tasks: recording.tasks,
                _guards: guards,
                _shared: recording.shared,
                written,
            },
        );
        Ok(id)
    }

    fn replay(&mut self, graph: GraphId, stream_id: StreamId) -> Result<(), ServerError> {
        // Order the replay after previously queued work on this stream.
        self.scheduler.execute_streams(&[stream_id]);

        // A use-after-free in the caller's own code, with the caller standing
        // right there, so it is returned. Nothing to taint either — the
        // graph is gone, and with it the record of which buffers its launches
        // would have written.
        let Some(wgpu_graph) = self.graphs.get(&graph) else {
            return Err(ServerError::graph_state(
                "replay was given an unknown or already-destroyed graph",
            ));
        };

        // A replay writes the buffers its recorded launches were given, so it
        // takes the same scope over that write set and settles it: a failed
        // enqueue leaves them carrying the failure, and the next replay that
        // lands releases the claim. Without the settle one transient failure
        // would leave the graph's buffers unreadable forever — the graph
        // retains their handles, so none of the shedding paths can ever fire
        // for them, and the graph itself is the only thing that writes them.
        let recorded = wgpu_graph.written.clone();
        let mut written = self.write_set();
        written.extend(recorded);
        ExecuteScope::over(self, stream_id, written)
            .execute(|server| {
                server
                    .scheduler
                    .get_or_insert(&stream_id)
                    .reject_while_recording("replay")?;
                let wgpu_graph = server
                    .graphs
                    .get(&graph)
                    .expect("checked above; nothing in the scope removes graphs");
                let stream = server.scheduler.get_or_insert(&stream_id);
                stream.replay_graph(wgpu_graph);
                Ok(())
            })
            .into_result()
    }

    fn graph_destroy(&mut self, graph: GraphId, stream_id: StreamId) {
        // No-op for an unknown id (e.g. a double release). The graph is held
        // until the end of this function, so its pins outlive the flush below.
        let Some(wgpu_graph) = self.graphs.remove(&graph) else {
            return;
        };
        let stream = self.scheduler.get_or_insert(&stream_id);
        // Submit any replay still sitting in the encoder before the pins drop:
        // a `queue.write_buffer` onto a reclaimed slice runs at the *next*
        // submit, ahead of everything already in the encoder, so it would reach
        // the GPU before the still-unsubmitted replay that reads it. The `Write`
        // path flushes on its own account, so this covers the writes that do
        // not — the uniform uploads in `info_uniform`. Once the
        // replay is submitted, queue ordering makes releasing the slices safe
        // with no host sync, unlike CUDA.
        stream.submit();
        // Release the info-cache entries this graph pinned; entries no other
        // live graph still pins are dropped, freeing their buffers.
        stream.info_memory.graph_release(graph);
        drop(wgpu_graph);
    }
}

pub(crate) fn contiguous_strides(shape: &Shape) -> Strides {
    let rank = shape.len();
    let mut strides = strides![1; rank];
    for i in (0..rank.saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

impl<C: WgpuCompiler> DeferredRunner for WgpuComputeServer<C> {
    type Target = WgpuDeviceLoader<C>;

    fn kernels(&mut self) -> &mut KernelLoader<WgpuDeviceLoader<C>> {
        &mut self.pipelines
    }

    #[inline]
    fn variant_for(&self, bindings: &KernelArguments) -> MetadataLayout {
        MetadataLayout::from(&bindings.info)
    }

    fn load_kernel(
        &mut self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<MetadataLayout>,
    ) -> Result<WgpuCompiledKernel, LaunchError> {
        self.pipelines.load(kernel, id)
    }

    fn load_owned_kernel(
        &mut self,
        kernel: SharedKernel,
        id: &ArtifactId<MetadataLayout>,
    ) -> Result<WgpuCompiledKernel, LaunchError> {
        self.pipelines.load_owned(kernel, id)
    }

    unsafe fn dispatch_loaded(
        &mut self,
        loaded: WgpuCompiledKernel,
        kernel_id: KernelId,
        count: CubeCount,
        args: KernelArguments,
        stream_id: StreamId,
    ) {
        let WgpuCompiledKernel {
            pipeline,
            compiler_info,
            io,
        } = loaded;

        // Skip, do not taint: a launch whose input cannot be trusted does not
        // run. Running it is not merely wasted device time — a buffer holding
        // garbage can be read as a dynamic cube count or as gather indices,
        // scattering into memory that carried no failure at all. The outputs
        // take the failure that stopped the launch, exactly as a failed
        // launch's would, so a read downstream fails on the root cause.
        //
        // Except while this stream records a graph: skipping would seal a
        // recording missing an operation, and the replay contract has the
        // caller write fresh inputs before each replay — clearing the very
        // claim that would explain the hole. A doomed capture is refused at
        // `end_capture` instead.
        //
        // The scope claims what the launch writes until the body proves the
        // work enqueued, so a failure — or a panic — anywhere in it leaves a
        // read of those buffers failing on the error rather than copying
        // bytes nothing wrote.
        let written = self.written_buffers(&args, io.as_deref());
        let Some(written) = PeerLaunch::default().refuse_forbidden_writes(
            self,
            stream_id,
            &args,
            io.as_deref(),
            written,
        ) else {
            return;
        };
        // A dynamic count travels outside `resources`, so `buffers_read`
        // never names it — yet the indirect dispatch reads it as its grid
        // dimensions, which is exactly the garbage-as-cube-count read the
        // skip exists to prevent.
        let count_read = match &count {
            CubeCount::Dynamic(binding) => Some(binding),
            CubeCount::Static(..) => None,
        };
        ExecuteScope::launching(
            self,
            kernel_id,
            stream_id,
            args.buffers_read(io.as_deref()).chain(count_read),
            written,
        )
        .execute(|server| {
            // Arguments refused while they were registered never run: the scope
            // leaves the outputs carrying why.
            args.check_arguments()?;
            server.streams_pool.clear();
            // Reuse a pooled buffer to avoid allocating on every launch; it returns to the pool
            // automatically when the guard drops.
            let mut shared_inputs = server.shared_bindings_pool.acquire();
            // Pin the memory of every input that lives on another stream (released in `WgpuStream::flush`).
            args.resources.iter().for_each(|resource| match resource {
                KernelResource::Buffer(b) => {
                    server
                        .streams_pool
                        .extend(server.scheduler.streams_to_align(b));
                    if b.stream != stream_id {
                        shared_inputs.push(b.memory.clone());
                    }
                }
                KernelResource::TensorMap(_) => {
                    panic!("Tensor maps not supported in WGPU")
                }
                KernelResource::Peer(_) => {
                    unreachable!("wgpu shares no memory between devices, so no binding is a peer")
                }
            });

            let mut written = core::mem::take(&mut server.written_pool);
            written.extend(
                args.buffers_written(io.as_deref())
                    .filter(|b| b.stream != stream_id)
                    .cloned(),
            );

            let resources = server
                .prepare_bindings(stream_id, args, compiler_info)
                .map_err(ServerError::Io)?;

            let task = ScheduleTask::Execute {
                pipeline,
                count,
                resources,
                shared_inputs,
            };

            server
                .scheduler
                .register(stream_id, task, &server.streams_pool, &written);
            written.clear();
            server.written_pool = written;
            Ok(())
        });
    }

    fn fail_launch(&mut self, error: LaunchError, args: &KernelArguments, stream_id: StreamId) {
        let error = ServerError::Launch(error);
        self.scheduler
            .get_or_insert(&stream_id)
            .profile_failure(&error);
        self.fail_outputs(stream_id, args, error);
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
        let mut relocating = self.scheduler.relocating(stream_id);
        relocating.relocate_when_wanted();
        let (stream, failures) = self.scheduler.get_or_insert_and_failures(&stream_id);
        let update = stream.capturing.page_update();
        let reserved = match stream.memory.reserve(size, update, failures) {
            Ok(reserved) => reserved,
            Err(error) => return self.refused(memory, size, stream_id, update, error),
        };
        // The handle moves into the pool rather than a clone of it: see
        // `Command::try_initialize_memory`.
        stream.memory.bind(reserved, memory, 0, failures);
        Ok(())
    }

    fn reclaim_and_initialize(&mut self, retry: AllocationRetry) -> Result<(), ServerError> {
        let AllocationRetry {
            memory,
            size_bytes,
            stream_id,
            error,
            ..
        } = retry;
        log::warn!("wgpu allocation of {size_bytes} B failed ({error}); reclaiming and retrying");
        // The reclaim flushes the queued tasks only when a page is outdated, so they run first:
        // the memory they were the last to use is freed only once they did.
        self.scheduler.flush_all();
        drop(self.scheduler.relocating(stream_id).reclaim());
        let (stream, failures) = self.scheduler.get_or_insert_and_failures(&stream_id);
        let reserved = stream
            .memory
            .reserve(size_bytes, PageUpdate::Allow, failures)
            .map_err(|error| failures.fail_handle_unallocated(&memory, error.into()))?;
        stream.memory.bind(reserved, memory, 0, failures);
        Ok(())
    }
}

impl<C: WgpuCompiler> ServerStorage for WgpuComputeServer<C> {
    type Storage = WgpuStorage;

    fn get_resource(
        &mut self,
        binding: BufferBinding,
        stream_id: StreamId,
    ) -> Result<ManagedResource<WgpuResource>, ServerError> {
        // The same claim check a read makes: a buffer a failed launch never
        // filled reports the failure rather than handing back a pointer to
        // whatever was there before.
        self.scheduler.ensure_written([&binding].into_iter())?;
        let mut streams = vec![stream_id];
        streams.extend(self.scheduler.streams_to_align(&binding));
        self.scheduler.execute_streams(&streams);
        let stream = self.scheduler.get_or_insert(&binding.stream);
        Ok(stream.memory.managed_resource(
            binding.memory,
            binding.offset_start,
            binding.offset_end,
        )?)
    }

    fn register_external(
        &mut self,
        resource: WgpuResource,
        stream_id: StreamId,
    ) -> Result<Handle, ServerError> {
        self.refuse_external_while_recording(
            stream_id,
            "a stream is recording a graph: register before recording",
        )?;
        let handle = Handle::new(self.utilities.service, stream_id, resource.size);
        let (stream, failures) = self.scheduler.get_or_insert_and_failures(&stream_id);
        let storage = stream.memory.storage().register_external(resource)?;
        let reserved = stream.memory.adopt_external(storage);
        stream
            .memory
            .bind(reserved, handle.memory.clone(), 0, failures);
        Ok(handle)
    }

    fn unregister_external(
        &mut self,
        handle: Handle,
        stream_id: StreamId,
    ) -> Result<WgpuResource, UnregisterExternalError> {
        if let Err(error) = self.refuse_external_while_recording(
            stream_id,
            "a stream is recording a graph: unregister after recording",
        ) {
            return Err(UnregisterExternalError::new(handle, error));
        }
        // Any stream's queued tasks may hold the buffer. Run and submit them all, so none still
        // holds it and its work reaches the queue before the owner gets the buffer back.
        self.scheduler.flush_all();
        let (stream, failures) = self.scheduler.get_or_insert_and_failures(&handle.stream);
        stream
            .memory
            .unregister_external(handle.memory, failures)
            .map_err(|(memory, error)| {
                UnregisterExternalError::new(Handle { memory, ..handle }, error.into())
            })
    }
}

impl<C: WgpuCompiler> WgpuComputeServer<C> {
    /// Refuse a registration from outside, or its release, for `reason` while a stream of the
    /// device records a graph, as a host memory import is.
    fn refuse_external_while_recording(
        &mut self,
        stream_id: StreamId,
        reason: &'static str,
    ) -> Result<(), ServerError> {
        if self
            .scheduler
            .get_or_insert(&stream_id)
            .capturing
            .device()
            .any_recording()
        {
            return Err(IoError::ExternalResourceRefused {
                reason: reason.into(),
                backtrace: BackTrace::capture(),
            }
            .into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod contiguous_strides_tests {
    use super::contiguous_strides;
    use cubecl_core::zspace::{shape, strides};

    /// A scalar has no dimensions, so it has no strides.
    #[test]
    fn rank_zero_has_no_strides() {
        assert_eq!(contiguous_strides(&shape![]), strides![]);
    }

    /// The last dimension is unit stride and each one before it spans the rest.
    #[test]
    fn strides_are_row_major() {
        assert_eq!(contiguous_strides(&shape![7]), strides![1]);
        assert_eq!(contiguous_strides(&shape![2, 3, 4]), strides![12, 4, 1]);
    }
}
