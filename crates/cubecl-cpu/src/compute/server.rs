use cubecl_llvm::PlironOptions;
use cubecl_server::compiler::{ArtifactId, KernelLoader};
use cubecl_server::memory_management::relocation::{DeviceRelocator, RelocationReason};

use crate::compute::{
    cpu_kernel::CpuCompiledKernel,
    deferral::{
        Backlog, LaunchDeferrer, PARK_DELAY, ParkedWait, ParkedWaiter, PendingLaunch, Resolution,
    },
    graph::{
        CUBE_COUNT_BYTES, GraphKeeper, PendingRecordedKernel, RecordedCount, decode_cube_count,
    },
    kernel_compiler::{BufferAlignment, CpuKernelCompiler},
    schedule::{BindingsResource, CpuTaskEnqueuer, ScheduleTask},
    shared_kernel::SharedKernel,
};
use cubecl_common::device::DeviceId;
use cubecl_common::device_handle::DeviceHandle;
use cubecl_common::{bytes::Bytes, profile::ProfileDuration};
use cubecl_core::server::{DeviceCaptures, ServerStorage};
use cubecl_core::{
    CubeCount, MemoryConfiguration,
    ir::MemoryDeviceProperties,
    server::{
        BufferBinding, CopyDescriptor, IoError, KernelArguments, KernelResource, LaunchError,
        ProfileError, ProfilingToken, Server, ServerCommunication, ServerError, ServerUtilities,
    },
    zspace::{Shape, Strides, strides},
};
use cubecl_environment::backtrace::BackTrace;
use cubecl_environment::future::DynFut;
use cubecl_environment::stream::StreamId;
use cubecl_server::{
    config::{CubeClRuntimeConfig, RuntimeConfig, compilation::F16Evaluation},
    execution::{IssuedLaunch, LaunchMode, LaunchPurpose, StatisticsRecorder},
    id::{GraphId, KernelId},
    kernel::CubeKernel,
    logging::ServerLogger,
    memory_management::{
        AllocationKind, ManagedMemoryBinding, ManagedMemoryHandle, MemoryAllocationMode, PageGuard,
        PageUpdate, SharedMemoryBindings,
    },
    storage::{BytesStorage, ManagedResource, StorageAllocator},
    stream::{ExecuteScope, Placement, ScopedWriter, StreamCapture, TouchedPage},
    stream::{SchedulerMultiStream, SchedulerMultiStreamOptions, SchedulerStrategy},
};
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::Instant;

/// The CPU device's server.
///
/// A launch issued for the work whose kernel is not loaded waits for it rather than compiling
/// on arrival, and every launch issued for the work after it waits behind it. A read or a sync
/// while launches wait parks behind them. Once enough waiters parked, or the first waited
/// [`PARK_DELAY`], or a call that observes work arrives, the kernels of every waiting launch, of
/// every stream, compile in one batch, then the launches run and the waiters are answered in
/// the order they arrived.
///
/// # Assumptions
///
/// Client launches reach it asynchronously, so launches of several streams wait together.
///
/// # Guarantees
///
/// - Every launch has the observable effect of one compiled and registered when it arrived: the
///   same outputs, the same failure on its outputs, the same order against every operation on a
///   buffer it shares.
/// - `flush`, `check`, `get_resource`, `start_profile`, `end_profile`, `memory_cleanup`, and a
///   `write` into memory a waiting launch or a parked waiter binds, see every earlier launch
///   registered. A parked `read` or `sync` answers as it would have on arrival, and sees no
///   launch or write issued after it.
/// - A parked `read` or `sync` is answered within about [`PARK_DELAY`] while the device serves,
///   and answers a `ServerError` once the server is dropped with it parked.
/// - The kernels of the launches that waited between two resolutions compile in one batch,
///   while no kernel of this server runs whenever the batch compiles a kernel not loaded before.
/// - A launch of a loaded kernel issued while no launch waits runs on arrival.
/// - While a stream prepares or records a graph capture, its launches bypass deferral, its
///   allocations follow the capture's placement plan so graphs on the stream share pinned pages,
///   and `graph_destroy` and drop wait for in-flight threadpool work before releasing graph pins.
#[derive(Debug)]
pub struct CpuServer {
    scheduler: SchedulerMultiStream<CpuTaskEnqueuer>,
    utilities: Arc<ServerUtilities>,
    /// The kernels compiled so far, and how to compile another.
    kernels: KernelLoader<CpuKernelCompiler>,
    /// The launches waiting for their kernels.
    deferrer: LaunchDeferrer,
    /// The artifacts whose load succeeded here. Membership Usage: asked whether a launch's
    /// kernel is loaded, which the loader does not answer. Only decides whether a launch waits
    /// and whether a batch pauses execution, never what a launch does.
    loaded: HashSet<ArtifactId<BufferAlignment>>,
    /// Scratch Usage: the launches one resolution runs, kept for its capacity.
    resolving: Vec<PendingLaunch>,
    /// Scratch Usage: the waiters one resolution answers, kept for its capacity.
    answering: Vec<(usize, ParkedWaiter)>,
    /// The device this server serves, which a parked waiter asks to resolve once it waited
    /// [`PARK_DELAY`].
    device_id: DeviceId,
    /// Captured software graphs owned by this server.
    graphs: GraphKeeper,
    /// Scratch Usage, Membership Usage: stream ids collected for alignment or pause without
    /// allocating, deduplicated by containment over the small active-stream count.
    streams_pool: Vec<StreamId>,
    /// Scratch Usage: cross-stream written buffers collected per launch without allocating.
    written_pool: Vec<BufferBinding>,
    /// Scratch Usage: cross-stream input bindings collected per recorded operation and handed to
    /// [`StreamCapture::retain_shared`].
    shared_pool: SharedMemoryBindings,
    /// Scratch Usage: kept planning-run bindings moved apart before capture begins.
    kept_pool: Vec<ManagedMemoryBinding>,
    /// Scratch Usage: planned output sizes reserved apart before capture begins.
    outputs_pool: Vec<u64>,
    /// Scratch Usage: handles held together while reserving room apart for planned outputs.
    reserved_pool: Vec<ManagedMemoryHandle>,
}

impl Drop for CpuServer {
    fn drop(&mut self) {
        // Wait for every stream's in-flight threadpool work before dropping graphs (guards and
        // scratch) and streams (`BytesStorage`).
        self.pause_execution();
        self.graphs.clear();
    }
}

impl ScopedWriter for CpuServer {
    type Streams = SchedulerMultiStream<CpuTaskEnqueuer>;

    fn write_streams(&mut self) -> &mut Self::Streams {
        &mut self.scheduler
    }

    fn on_failure(&mut self, stream: StreamId, error: &ServerError) {
        // Measured per stream on this backend, so the scope's stream is the
        // one whose measurement a failure invalidates.
        self.scheduler.get_or_insert(&stream).profile_failure(error);
    }

    fn capturing_mut(&mut self, stream: StreamId) -> Option<&mut StreamCapture> {
        Some(self.scheduler.get_or_insert(&stream).capturing())
    }
}

impl CpuServer {
    pub fn new(
        device_id: DeviceId,
        memory_properties: MemoryDeviceProperties,
        memory_config: MemoryConfiguration,
        f16_evaluation: F16Evaluation,
        utilities: Arc<ServerUtilities>,
        captures: DeviceCaptures,
        #[cfg(compilation_cache)] store: cubecl_server::compiler::ArtifactStore<
            crate::compute::cache::CpuCacheEntry,
        >,
    ) -> Self {
        let backend = CpuTaskEnqueuer::new(
            memory_properties,
            memory_config,
            utilities.logger.clone(),
            captures,
        );
        let config = CubeClRuntimeConfig::get();
        let max_stream_count = config.streaming.max_stream_count;

        let scheduler = SchedulerMultiStream::new(
            utilities.logger.clone(),
            backend,
            SchedulerMultiStreamOptions {
                max_stream_count,
                max_task_count: 8,
                strategy: SchedulerStrategy::Interleave,
            },
        );

        Self {
            scheduler,
            utilities,
            kernels: KernelLoader::new(CpuKernelCompiler::new(
                PlironOptions {
                    f16_evaluation,
                    ..Default::default()
                },
                #[cfg(compilation_cache)]
                store,
            )),
            deferrer: LaunchDeferrer::new(),
            loaded: HashSet::new(),
            resolving: Vec::new(),
            answering: Vec::new(),
            device_id,
            graphs: GraphKeeper::new(),
            streams_pool: Vec::new(),
            written_pool: Vec::new(),
            shared_pool: SharedMemoryBindings::default(),
            kept_pool: Vec::new(),
            outputs_pool: Vec::new(),
            reserved_pool: Vec::new(),
        }
    }
}

impl CpuServer {
    fn prepare_bindings(&mut self, bindings: KernelArguments) -> Result<BindingsResource, IoError> {
        let mut resources = Vec::with_capacity(bindings.resources.len());
        for binding in bindings.resources {
            let KernelResource::Buffer(binding) = binding else {
                continue;
            };
            let stream = self.scheduler.get_or_insert(&binding.stream);
            let memory = binding.memory.clone();
            let resource = stream.get_resource(binding)?;
            // No page guard: a relocation runs every queued and running
            // kernel to completion before anything moves, and a guard
            // would keep the pages from serving new reservations for as
            // long as the task is queued. A read-back outlives its task,
            // and its binding is what keeps the allocation in place: a
            // relocation leaves a page with a bound allocation as it is.
            resources.push(ManagedResource::new(memory, resource));
        }

        Ok(BindingsResource {
            resources,
            info: bindings.info,
        })
    }

    /// Runs a launch issued for the work now, or keeps it waiting for its kernel when its kernel
    /// is not loaded or another launch waits. A launch for a race, a provisional run, under an
    /// open override, or on a stream with an active capture runs now, behind every launch waiting:
    /// its purpose and the collector it counts to are the launching call's, which a later
    /// resolution would not have, and a recording window must not defer launches into the batch.
    fn launch_executed(
        &mut self,
        kernel: Box<dyn CubeKernel>,
        id: ArtifactId<BufferAlignment>,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
    ) {
        if self.scheduler.get_or_insert(&stream_id).is_capturing() {
            return self.run_eagerly(kernel.as_ref(), id, count, bindings, stream_id);
        }
        self.deferrer.note_launch(stream_id);
        if deferrable(
            LaunchPurpose::running(),
            StatisticsRecorder::current().is_some(),
        ) {
            self.run_or_defer(kernel, id, count, bindings, stream_id)
        } else {
            self.run_eagerly(kernel.as_ref(), id, count, bindings, stream_id)
        }
    }

    /// Resolves every waiting launch, then runs this one.
    fn run_eagerly(
        &mut self,
        kernel: &dyn CubeKernel,
        id: ArtifactId<BufferAlignment>,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
    ) {
        self.resolve_pending();
        self.run_launch(kernel, id, count, bindings, stream_id);
    }

    fn run_or_defer(
        &mut self,
        kernel: Box<dyn CubeKernel>,
        id: ArtifactId<BufferAlignment>,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
    ) {
        if self.runs_now(&id) {
            self.run_launch(kernel.as_ref(), id, count, bindings, stream_id)
        } else {
            self.defer_launch(kernel, id, count, bindings, stream_id)
        }
    }

    /// Whether a launch of `id` runs as it arrives: its kernel is loaded and no launch waits.
    fn runs_now(&self, id: &ArtifactId<BufferAlignment>) -> bool {
        self.deferrer.backlog() == Backlog::Empty && self.loaded.contains(id)
    }

    /// Queues the kernel in the loader and keeps the launch waiting behind every other.
    fn defer_launch(
        &mut self,
        kernel: Box<dyn CubeKernel>,
        id: ArtifactId<BufferAlignment>,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
    ) {
        let kernel = SharedKernel::from(kernel);
        self.kernels.enqueue(kernel.to_boxed(), id.variant);
        self.deferrer.defer(PendingLaunch {
            kernel,
            id,
            count,
            bindings,
            stream: stream_id,
        });
        self.resolve_when_full();
        self.resolve_when_parked_due();
    }

    /// Resolves once [`MAX_PENDING_LAUNCHES`](crate::compute::deferral::MAX_PENDING_LAUNCHES)
    /// launches wait, so a stream that never syncs still runs.
    fn resolve_when_full(&mut self) {
        if self.deferrer.backlog() == Backlog::Full {
            self.resolve_pending()
        }
    }

    /// Resolves before a host write into memory a waiting launch or a parked waiter binds, so the
    /// write lands where it would have had they run on arrival.
    fn resolve_for_write(&mut self, binding: &BufferBinding) {
        if self.deferrer.binds(binding) {
            self.resolve_pending()
        }
    }

    /// Compiles the kernels of every waiting launch, of every stream, in one batch, then runs
    /// the launches in the order they arrived, each as it would have run on arrival, answering
    /// each parked waiter before the launches that arrived after it.
    ///
    /// The launches leave the deferrer only once the batch is compiled, so a panic while it
    /// compiles leaves them waiting for the next resolution.
    fn resolve_pending(&mut self) {
        self.resolve(Resolution::Forced)
    }

    /// [`resolve_pending`](Self::resolve_pending), for `resolution`, which decides the streams
    /// the next batch expects.
    fn resolve(&mut self, resolution: Resolution) {
        if self.deferrer.backlog() == Backlog::Empty {
            return;
        }
        self.pause_when_compiling();
        self.kernels.compile_queued(self.scheduler.logger());
        let mut resolving = core::mem::take(&mut self.resolving);
        let mut answering = core::mem::take(&mut self.answering);
        self.deferrer
            .drain_into(&mut resolving, &mut answering, resolution);
        // Only launches issued for the work wait, so they run as the work's, whatever launch
        // or call resolves them: a race's launch resolving them must not count their failures.
        let work = IssuedLaunch::new(LaunchPurpose::Work);
        let mut waiters = answering.drain(..).peekable();
        for (index, launch) in resolving.drain(..).enumerate() {
            // A waiter answers before every launch that arrived after it parked.
            while let Some((_, waiter)) = waiters.next_if(|(before, _)| *before <= index) {
                self.answer(waiter);
            }
            let PendingLaunch {
                kernel,
                id,
                count,
                bindings,
                stream,
            } = launch;
            work.run(|| self.run_launch(kernel.as_kernel(), id, count, bindings, stream));
        }
        waiters.for_each(|(_, waiter)| self.answer(waiter));
        self.resolving = resolving;
        self.answering = answering;
    }

    /// Waits for the kernels running on the threadpool when the batch compiles a kernel not
    /// loaded before, so the compile threads have the cores. Tasks still queued in the scheduler
    /// stay queued.
    fn pause_when_compiling(&mut self) {
        if self.deferrer.ids().any(|id| !self.loaded.contains(id)) {
            self.pause_execution()
        }
    }

    fn pause_execution(&mut self) {
        self.streams_pool.clear();
        self.streams_pool.extend(self.scheduler.stream_ids());
        for stream_id in &self.streams_pool {
            self.scheduler.get_or_insert(stream_id).submit();
        }
    }

    /// Loads the kernel and runs the launch, or leaves its declared outputs carrying why the
    /// kernel failed.
    fn run_launch(
        &mut self,
        kernel: &dyn CubeKernel,
        id: ArtifactId<BufferAlignment>,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
    ) {
        match self.load_for_launch(kernel, &id) {
            Ok(loaded) => self.dispatch(&loaded, id.kernel, count, bindings, stream_id),
            Err(err) => self.fail_launch(err, &bindings, stream_id),
        }
    }

    fn load_for_launch(
        &mut self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<BufferAlignment>,
    ) -> Result<CpuCompiledKernel, LaunchError> {
        self.kernels
            .load(kernel, id, self.scheduler.logger())
            .inspect(|_| {
                self.loaded.insert(id.clone());
            })
    }

    /// A kernel that fails to compile has no compiled IO, so the caller's declared IO decides:
    /// only the declared outputs carry the failure, never the buffers the kernel was only going
    /// to read, which would refuse every later launch sharing them.
    fn fail_launch(&mut self, err: LaunchError, bindings: &KernelArguments, stream_id: StreamId) {
        let error = ServerError::Launch(err);
        self.scheduler
            .get_or_insert(&stream_id)
            .profile_failure(&error);
        let mut written = self.write_set();
        written.extend(bindings.buffers_written(None).cloned());
        self.fail_writing(stream_id, written, error);
    }

    /// Compiles the kernel of a discarded launch. It stages nothing: it was never going to
    /// write, so a failure leaves nothing stale. It touches no buffer either, since resolving a
    /// resource or a dynamic count would materialize memory a discarded launch leaves unmapped.
    fn compile_discarded(
        &mut self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<BufferAlignment>,
        stream_id: StreamId,
    ) {
        if let Err(err) = self.load_for_launch(kernel, id) {
            self.scheduler
                .get_or_insert(&stream_id)
                .profile_failure(&ServerError::Launch(err))
        }
    }

    /// Runs the launch in its write scope. The scope claims what the launch writes until the
    /// body proves the work enqueued, so a failure, or a panic, anywhere in it leaves a read of
    /// those buffers failing on the error rather than copying bytes nothing wrote. An input that
    /// already carries a failure skips the launch instead, and the scope settles that too.
    fn dispatch(
        &mut self,
        loaded: &CpuCompiledKernel,
        kernel: KernelId,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
    ) {
        let io = loaded.mlir.io.as_deref();
        let mut written = self.write_set();
        written.extend(bindings.buffers_written(io).cloned());
        // A dynamic count travels outside `resources`, so `buffers_read` never names it, yet
        // the dispatch reads it as its grid dimensions: the read the skip exists to prevent.
        let count_read = match &count {
            CubeCount::Dynamic(binding) => Some(binding),
            CubeCount::Static(..) => None,
        };
        ExecuteScope::launching(
            self,
            kernel,
            stream_id,
            bindings.buffers_read(io).chain(count_read),
            written,
        )
        .execute(|server| server.register_launch(loaded, count, bindings, stream_id));
    }

    /// Registers the launch's task with the scheduler, or records it directly when `stream_id`
    /// owns an open graph recording. A neighbour sharing the pooled stream while recording is
    /// refused.
    fn register_launch(
        &mut self,
        loaded: &CpuCompiledKernel,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
    ) -> Result<(), ServerError> {
        self.scheduler
            .get_or_insert(&stream_id)
            .reject_neighbour_while_recording("launch", stream_id)?;
        bindings.check_arguments()?;
        if self.scheduler.get_or_insert(&stream_id).is_recording() {
            return self.record_launch(loaded, count, bindings, stream_id);
        }
        let io = loaded.mlir.io.as_deref();
        let cube_count = self.cube_count(count)?;
        self.streams_pool.clear();
        bindings
            .resources
            .iter()
            .filter_map(|b| {
                let KernelResource::Buffer(b) = b else {
                    return None;
                };
                Some(b)
            })
            .for_each(|b| self.streams_pool.extend(self.scheduler.streams_to_align(b)));
        let mut written = core::mem::take(&mut self.written_pool);
        written.extend(
            bindings
                .buffers_written(io)
                .filter(|b| b.stream != stream_id)
                .cloned(),
        );
        let result = self
            .prepare_bindings(bindings)
            .map_err(ServerError::Io)
            .map(|bindings| {
                let task = ScheduleTask::execute(loaded, cube_count, bindings, stream_id);
                self.scheduler
                    .register(stream_id, task, &self.streams_pool, &written);
            });
        written.clear();
        self.written_pool = written;
        result
    }

    /// Records a launch into `stream_id`'s open graph recording without holding same-stream
    /// `ManagedMemoryBinding`s so temporary allocations dropped mid-capture can be reused.
    fn record_launch(
        &mut self,
        loaded: &CpuCompiledKernel,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
    ) -> Result<(), ServerError> {
        self.shared_pool.clear();
        self.flush_foreign_streams_for_launch(&bindings, &count, stream_id);
        let buffer_ptrs = self.resolve_recorded_buffers(bindings.resources, stream_id)?;
        let recorded_count = self.resolve_recorded_count(count, stream_id)?;
        let pliron_engine = loaded.pliron_engine();
        let stream = self.scheduler.get_or_insert(&stream_id);
        stream.capturing().retain_shared(&mut self.shared_pool);
        // SAFETY: `resolve_recorded_buffers` and `resolve_recorded_count` touched every buffer's
        // page and staged cross-stream bindings; relocation is refused while recording, so every
        // resolved pointer stays fixed until `end_capture` attaches its `PageGuard`s.
        unsafe {
            stream.record_execute(PendingRecordedKernel {
                pliron_engine,
                buffer_ptrs,
                metadata: bindings.info.data,
                cube_dim: loaded.mlir.cube_dim,
                count: recorded_count,
            });
        }
        Ok(())
    }

    /// Resolves every buffer binding of a recorded launch into a raw pointer, touching its page
    /// and staging cross-stream bindings into `self.shared_pool`.
    fn resolve_recorded_buffers(
        &mut self,
        resources: Vec<KernelResource>,
        stream_id: StreamId,
    ) -> Result<Vec<*mut core::ffi::c_void>, ServerError> {
        let mut ptrs = Vec::with_capacity(resources.len());
        for resource in resources {
            let KernelResource::Buffer(binding) = resource else {
                continue;
            };
            self.touch_and_stage_shared(&binding, stream_id);
            let owner_stream = self.scheduler.get_or_insert(&binding.stream);
            let resolved = owner_stream
                .get_resource(binding)
                .map_err(ServerError::Io)?;
            ptrs.push(resolved.get_write_ptr_and_length().0 as *mut core::ffi::c_void);
        }
        Ok(ptrs)
    }

    /// Resolves a launch's cube count for graph recording without reading dynamic count values
    /// prematurely.
    fn resolve_recorded_count(
        &mut self,
        count: CubeCount,
        stream_id: StreamId,
    ) -> Result<RecordedCount, ServerError> {
        match count {
            CubeCount::Static(x, y, z) => Ok(RecordedCount::Static([x, y, z])),
            CubeCount::Dynamic(binding) => self.resolve_recorded_dynamic_count(binding, stream_id),
        }
    }

    fn resolve_recorded_dynamic_count(
        &mut self,
        binding: BufferBinding,
        stream_id: StreamId,
    ) -> Result<RecordedCount, ServerError> {
        self.touch_and_stage_shared(&binding, stream_id);
        let owner_stream = self.scheduler.get_or_insert(&binding.stream);
        let resource = owner_stream
            .get_resource(binding)
            .map_err(ServerError::Io)?;
        if resource.read().len() < CUBE_COUNT_BYTES {
            return Err(ServerError::Io(IoError::Unknown {
                description: format!(
                    "dynamic cube count buffer holds {} bytes where it needs at least {CUBE_COUNT_BYTES}",
                    resource.read().len()
                ),
                backtrace: BackTrace::capture(),
            }));
        }
        Ok(RecordedCount::Dynamic(resource))
    }

    /// Records the page `binding` sits on for guarding at seal, and stages its memory binding into
    /// `self.shared_pool` when another stream owns it.
    fn touch_and_stage_shared(&mut self, binding: &BufferBinding, stream_id: StreamId) {
        self.scheduler
            .get_or_insert(&stream_id)
            .capturing()
            .touch(binding.stream, binding.memory.descriptor().location());
        if binding.stream != stream_id {
            self.shared_pool.push(binding.memory.clone());
        }
    }

    /// Flushes any non-recording foreign stream aligned with `bindings` or a dynamic `count`.
    fn flush_foreign_streams_for_launch(
        &mut self,
        bindings: &KernelArguments,
        count: &CubeCount,
        stream_id: StreamId,
    ) {
        self.streams_pool.clear();
        let count_binding = match count {
            CubeCount::Dynamic(binding) => Some(binding),
            CubeCount::Static(..) => None,
        };
        for binding in bindings
            .resources
            .iter()
            .filter_map(|resource| resource.local_binding())
            .chain(count_binding)
        {
            self.collect_foreign_streams(binding, stream_id);
        }
        self.flush_collected_foreign_streams();
    }

    /// Flushes any non-recording foreign stream aligned with `binding`.
    fn flush_foreign_streams_for_binding(&mut self, binding: &BufferBinding, stream_id: StreamId) {
        self.streams_pool.clear();
        self.collect_foreign_streams(binding, stream_id);
        self.flush_collected_foreign_streams();
    }

    fn collect_foreign_streams(&mut self, binding: &BufferBinding, stream_id: StreamId) {
        for aligned in self.scheduler.streams_to_align(binding) {
            if aligned != stream_id && !self.streams_pool.contains(&aligned) {
                self.streams_pool.push(aligned);
            }
        }
    }

    fn flush_collected_foreign_streams(&mut self) {
        if self.streams_pool.is_empty() {
            return;
        }
        let foreign = self.streams_pool.clone();
        self.streams_pool.clear();
        self.scheduler.execute_streams(&foreign);
    }

    fn cube_count(&mut self, count: CubeCount) -> Result<[u32; 3], ServerError> {
        match count {
            CubeCount::Static(x, y, z) => Ok([x, y, z]),
            CubeCount::Dynamic(binding) => self.read_cube_count(binding).map_err(ServerError::Io),
        }
    }

    /// Reads a dynamic count once the work that writes it ran: the streams it aligns with
    /// execute, then the owning stream's running kernels complete.
    fn read_cube_count(&mut self, binding: BufferBinding) -> Result<[u32; 3], IoError> {
        let streams: Vec<_> = self.scheduler.streams_to_align(&binding).collect();
        self.scheduler.execute_streams(&streams);
        let stream = self.scheduler.get_or_insert(&binding.stream);
        let resource = stream.memory_management.get_resource(
            binding.memory,
            binding.offset_start,
            binding.offset_end,
        )?;
        stream.submit();
        decode_cube_count(resource.read())
    }

    /// Reserves `size` bytes on `stream_id` under `kind`, relocating before reserving when allowed,
    /// dooming an owner's recording on `PageUpdateForbidden`, and reclaiming/retrying once on a
    /// reclaimable error.
    fn reserve_with_retry(
        &mut self,
        stream_id: StreamId,
        size: u64,
        kind: AllocationKind,
    ) -> Result<ManagedMemoryHandle, IoError> {
        let update = self
            .scheduler
            .get_or_insert(&stream_id)
            .capturing()
            .page_update();
        if update == PageUpdate::Allow {
            self.scheduler.relocating(stream_id).relocate_when_wanted();
        }
        let (stream, failures) = self.scheduler.get_or_insert_and_failures(&stream_id);
        match stream.reserve_as(size, update, kind, failures) {
            Ok(handle) => Ok(handle),
            Err(err @ IoError::PageUpdateForbidden { .. }) => {
                self.fail_capture_page_update(stream_id, err)
            }
            Err(err) if update != PageUpdate::Allow || !err.may_succeed_after_reclaim() => Err(err),
            Err(err) => self.reclaim_and_retry(stream_id, size, kind, err),
        }
    }

    fn fail_capture_page_update(
        &mut self,
        stream_id: StreamId,
        err: IoError,
    ) -> Result<ManagedMemoryHandle, IoError> {
        let stream = self.scheduler.get_or_insert(&stream_id);
        if stream.capturing().is_owned_by(stream_id) {
            stream.capturing().fail(err.clone().into());
        }
        Err(err)
    }

    fn reclaim_and_retry(
        &mut self,
        stream_id: StreamId,
        size: u64,
        kind: AllocationKind,
        err: IoError,
    ) -> Result<ManagedMemoryHandle, IoError> {
        log::warn!("CPU allocation of {size} B failed ({err}); reclaiming and retrying");
        self.make_room(stream_id, &err, kind);
        let (stream, failures) = self.scheduler.get_or_insert_and_failures(&stream_id);
        stream.reserve_as(size, PageUpdate::Allow, kind, failures)
    }

    fn make_room(&mut self, stream_id: StreamId, err: &IoError, kind: AllocationKind) {
        match (err, kind) {
            (
                IoError::PageSizesExhausted { .. },
                AllocationKind::Eager | AllocationKind::GraphIntermediate,
            ) => self
                .scheduler
                .relocating(stream_id)
                .relocate(RelocationReason::ArenaFull),
            (IoError::PageSizesExhausted { .. }, AllocationKind::GraphOutput) => {}
            _ => drop(self.scheduler.relocating(stream_id).reclaim()),
        }
    }

    /// Reserves room in the separate graph-output arena for every size in `sizes` at once, then
    /// releases those handles so the recording finds the room free without growing pages.
    fn reserve_room_apart(&mut self, stream_id: StreamId, sizes: &[u64]) -> Result<(), IoError> {
        let mut reserved = core::mem::take(&mut self.reserved_pool);
        let result = sizes.iter().try_for_each(|&size| {
            let handle = self.reserve_with_retry(stream_id, size, AllocationKind::GraphOutput)?;
            reserved.push(handle);
            Ok(())
        });
        reserved.clear();
        self.reserved_pool = reserved;
        result
    }

    /// Prepares the room apart for planned kept buffers and outputs before opening a capture,
    /// aborting the prepared capture if either step fails.
    fn prepare_capture_room(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        self.move_planned_kept_apart(stream_id)
            .and_then(|()| self.reserve_planned_outputs(stream_id))
            .inspect_err(|_| self.abort_capture(stream_id))
    }

    fn move_planned_kept_apart(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        self.kept_pool.clear();
        let capture = self.scheduler.get_or_insert(&stream_id).capturing();
        self.kept_pool.extend(capture.planned_kept());
        let result = self
            .scheduler
            .relocating(stream_id)
            .move_apart(&self.kept_pool);
        // Always drop the strong bindings so kept buffers are never pinned here on `Ok` or `Err`.
        self.kept_pool.clear();
        result?;
        // Moved, so forgotten: a refusal above leaves it for the next window.
        self.scheduler
            .get_or_insert(&stream_id)
            .capturing()
            .forget_planned_kept();
        Ok(())
    }

    fn reserve_planned_outputs(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        let mut outputs = core::mem::take(&mut self.outputs_pool);
        outputs.extend(
            self.scheduler
                .get_or_insert(&stream_id)
                .capturing()
                .planned_output_sizes(),
        );
        let result = self
            .reserve_room_apart(stream_id, &outputs)
            .map_err(ServerError::from);
        outputs.clear();
        self.outputs_pool = outputs;
        result
    }

    fn abort_capture(&mut self, stream_id: StreamId) {
        let stream = self.scheduler.get_or_insert(&stream_id);
        stream.discard_recording();
        stream.capturing().abort();
    }

    fn fail_initialize_memory(
        &mut self,
        _stream_id: StreamId,
        memory: &ManagedMemoryHandle,
        err: IoError,
    ) -> ServerError {
        let err = ServerError::from(err);
        self.scheduler
            .fail_unallocated(&memory.to_binding(), err.clone());
        err
    }

    fn fail_end_capture(&mut self, stream_id: StreamId, error: ServerError) -> ServerError {
        let stream = self.scheduler.get_or_insert(&stream_id);
        let written = stream.capturing().take_recorded();
        stream.discard_recording();
        if stream.capturing().is_active() {
            stream.capturing().abort();
        }
        self.scheduler.taint(error.clone(), written.iter());
        error
    }

    fn wait_previous_replay(&mut self, last_stream: Option<StreamId>, stream_id: StreamId) {
        if let Some(prev) = last_stream
            && prev != stream_id
        {
            self.scheduler.get_or_insert(&prev).submit();
        }
    }

    /// Guards every page named in `touched` on the stream that owns it.
    fn guard_touched_pages(&mut self, touched: &[TouchedPage]) -> Vec<PageGuard> {
        touched
            .iter()
            .filter_map(|page| {
                self.scheduler
                    .get_or_insert(&page.stream)
                    .memory_management
                    .guard(page.location)
            })
            .collect()
    }

    /// Records a host write into `stream_id`'s open graph recording.
    fn record_write(
        &mut self,
        desc: CopyDescriptor,
        data: Bytes,
        stream_id: StreamId,
    ) -> Result<(), ServerError> {
        validate_write(&desc, &data)?;
        // A zero-copy read from CPU storage aliases live device memory, which would alias `target`
        // (self-copy UB) or observe later writes instead of the bytes handed to `write`.
        let data = if data.may_alias_mutable_storage() {
            Bytes::from_bytes_vec(data.to_vec())
        } else {
            data
        };
        self.shared_pool.clear();
        self.flush_foreign_streams_for_binding(&desc.handle, stream_id);
        self.touch_and_stage_shared(&desc.handle, stream_id);
        let owner_stream = self.scheduler.get_or_insert(&desc.handle.stream);
        let resource = owner_stream
            .get_resource(desc.handle)
            .map_err(ServerError::Io)?;
        let stream = self.scheduler.get_or_insert(&stream_id);
        stream.capturing().retain_shared(&mut self.shared_pool);
        // SAFETY: `touch_and_stage_shared` recorded `target`'s page while relocation is refused,
        // and `data` was detached above if it could alias mutable storage.
        unsafe { stream.record_write(data, resource) };
        Ok(())
    }

    /// Registers an eager host write on `stream_id`.
    fn schedule_write(
        &mut self,
        desc: CopyDescriptor,
        data: Bytes,
        stream_id: StreamId,
    ) -> Result<(), ServerError> {
        validate_write(&desc, &data)?;
        // The write is registered on the caller, so name the streams with work queued on the
        // handle as arguments: that work has to land before this write overwrites the same memory.
        self.streams_pool.clear();
        self.streams_pool
            .extend(self.scheduler.streams_to_align(&desc.handle));
        let handle = desc.handle.clone();
        let stream = self.scheduler.get_or_insert(&desc.handle.stream);
        let memory = desc.handle.memory.clone();
        let resource = stream.get_resource(desc.handle).map_err(ServerError::Io)?;
        // No page guard, as for a launch's bindings.
        let buffer = ManagedResource::new(memory, resource);
        let task = ScheduleTask::Write { data, buffer };

        self.scheduler.register(
            stream_id,
            task,
            &self.streams_pool,
            core::slice::from_ref(&handle),
        );
        Ok(())
    }

    /// Today's read: the claim check, the streams the buffers align with run, the reader's
    /// stream flushes, and the bytes are read in place.
    fn read_now(
        &mut self,
        descriptors: Vec<CopyDescriptor>,
        stream_id: StreamId,
    ) -> DynFut<Result<Vec<Bytes>, ServerError>> {
        // Buffers another stream wrote are only as good as the work that wrote
        // them; see `SchedulerMultiStream::ensure_written`.
        if let Err(err) = self
            .scheduler
            .ensure_written(descriptors.iter().map(|d| &d.handle))
        {
            return Box::pin(async move { Err(err) });
        }

        let mut streams = vec![stream_id];
        let mut results = Vec::with_capacity(descriptors.len());
        let mut resources = Vec::with_capacity(descriptors.len());

        // Since we do a zero-copy read, we can collect bytes before synching the streams.
        for desc in descriptors {
            for stream in self.scheduler.streams_to_align(&desc.handle) {
                if !streams.contains(&stream) {
                    streams.push(stream);
                }
            }
            // The resource lives in the memory management of the stream that
            // owns the handle, which is not always the reader's.
            let stream = self.scheduler.get_or_insert(&desc.handle.stream);
            let result = stream.read_async(desc);
            results.push(result);
        }

        self.scheduler.execute_streams(&streams);

        // The reader's own errors, on the way out: a launch that failed here
        // never wrote the buffers either, so the bytes below are stale.
        if let Err(err) = self.scheduler.get_or_insert(&stream_id).flush(stream_id) {
            return Box::pin(async move { Err(err) });
        }

        Box::pin(async move {
            for result in results {
                match result.await {
                    Ok(val) => resources.push(val),
                    Err(err) => return Err(err.into()),
                }
            }

            Ok(resources)
        })
    }

    /// Today's sync: the stream's work runs and flushes, then the claim check of `handles`.
    fn sync_now(
        &mut self,
        handles: Vec<BufferBinding>,
        stream_id: StreamId,
    ) -> DynFut<Result<(), ServerError>> {
        self.scheduler.execute_streams(&[stream_id]);
        let stream = self.scheduler.get_or_insert(&stream_id);
        let mut result = stream.flush(stream_id);
        // The claim check a read would have made, without the read.
        if result.is_ok() {
            result = self.scheduler.ensure_written(handles.iter());
        }

        Box::pin(async move { result })
    }

    /// Parks a read behind the waiting launches: the device thread stays free for other streams,
    /// and the caller waits on the answer on its own thread.
    fn park_read(
        &mut self,
        descriptors: Vec<CopyDescriptor>,
        stream_id: StreamId,
    ) -> DynFut<Result<Vec<Bytes>, ServerError>> {
        let (answer, waiting) = mpsc::channel();
        self.park(ParkedWaiter {
            stream: stream_id,
            wait: ParkedWait::Read {
                descriptors,
                answer,
            },
        });
        Box::pin(parked_answer(waiting, self.device_id))
    }

    /// Parks a sync behind the waiting launches, as [`park_read`](Self::park_read) does.
    fn park_sync(
        &mut self,
        handles: Vec<BufferBinding>,
        stream_id: StreamId,
    ) -> DynFut<Result<(), ServerError>> {
        let (answer, waiting) = mpsc::channel();
        self.park(ParkedWaiter {
            stream: stream_id,
            wait: ParkedWait::Sync { handles, answer },
        });
        Box::pin(parked_answer(waiting, self.device_id))
    }

    fn park(&mut self, waiter: ParkedWaiter) {
        self.deferrer.park(waiter, Instant::now());
        self.resolve_when_parked_due();
    }

    /// Resolves once every stream the batch expects parked, or the first waiter waited
    /// [`PARK_DELAY`].
    fn resolve_when_parked_due(&mut self) {
        if let Some(resolution) = self.deferrer.due(Instant::now()) {
            self.resolve(resolution)
        }
    }

    /// Answers a parked waiter as its call would have answered had it not parked. A waiter that
    /// stopped waiting needs no answer.
    fn answer(&mut self, waiter: ParkedWaiter) {
        let stream = waiter.stream;
        match waiter.wait {
            ParkedWait::Read {
                descriptors,
                answer,
            } => answer.send(self.read_now(descriptors, stream)).ok(),
            ParkedWait::Sync { handles, answer } => {
                answer.send(self.sync_now(handles, stream)).ok()
            }
        };
    }

    pub(crate) fn utilities(&self) -> Arc<ServerUtilities> {
        self.utilities.clone()
    }
}

impl Server for CpuServer {
    fn logger(&self) -> Arc<ServerLogger> {
        self.scheduler.logger().clone()
    }

    fn staging(
        &mut self,
        _sizes: &[usize],
        _stream_id: StreamId,
    ) -> Result<Vec<Bytes>, ServerError> {
        Err(IoError::UnsupportedIoOperation {
            backtrace: BackTrace::capture(),
        }
        .into())
    }

    fn utilities(&self) -> Arc<ServerUtilities> {
        self.utilities.clone()
    }

    fn initialize_memory(
        &mut self,
        memory: ManagedMemoryHandle,
        size: u64,
        stream_id: StreamId,
    ) -> Result<(), ServerError> {
        let stream = self.scheduler.get_or_insert(&stream_id);
        let placement = stream.capturing().place(stream_id, size);
        let kind = match placement {
            Placement::Output => AllocationKind::GraphOutput,
            Placement::Pools => stream.capturing().allocation_kind(stream_id),
        };
        let reserved = match self.reserve_with_retry(stream_id, size, kind) {
            Ok(reserved) => reserved,
            Err(IoError::PageUpdateForbidden { .. })
                if self
                    .scheduler
                    .get_or_insert(&stream_id)
                    .capturing()
                    .is_owned_by(stream_id) =>
            {
                // The recording already failed on it, and `end_capture` reports that: the handle
                // stays unbound, and whatever uses it belongs to a recording that will not seal.
                return Ok(());
            }
            Err(err) => return Err(self.fail_initialize_memory(stream_id, &memory, err)),
        };
        let binding = memory.to_binding();
        let (stream, failures) = self.scheduler.get_or_insert_and_failures(&stream_id);
        stream.bind(reserved, memory, failures);
        stream
            .capturing()
            .allocated(stream_id, size, binding, placement);
        Ok(())
    }

    fn read(
        &mut self,
        descriptors: Vec<CopyDescriptor>,
        stream_id: StreamId,
    ) -> DynFut<Result<Vec<Bytes>, ServerError>> {
        if let Err(err) = self
            .scheduler
            .get_or_insert(&stream_id)
            .reject_while_recording("read")
        {
            return Box::pin(async move { Err(err) });
        }
        match self.deferrer.backlog() {
            Backlog::Empty => self.read_now(descriptors, stream_id),
            Backlog::Waiting | Backlog::Full => self.park_read(descriptors, stream_id),
        }
    }

    fn write(&mut self, descriptors: Vec<(CopyDescriptor, Bytes)>, stream_id: StreamId) {
        if let Err(err) = self
            .scheduler
            .get_or_insert(&stream_id)
            .reject_neighbour_while_recording("write", stream_id)
        {
            self.scheduler
                .taint(err, descriptors.iter().map(|(desc, _)| &desc.handle));
            return;
        }
        let recording = self.scheduler.get_or_insert(&stream_id).is_recording();
        // No health gate, as on every other backend: a failure is the
        // caller's to surface at its next flush, and refusing the write here
        // would leave the buffer unwritten for a caller whose flush has already
        // reported and cleared that error.
        for (desc, data) in descriptors {
            if !recording {
                self.resolve_for_write(&desc.handle);
            }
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
            ExecuteScope::over(self, stream_id, written).execute(|server| match recording {
                true => server.record_write(desc, data, stream_id),
                false => server.schedule_write(desc, data, stream_id),
            });
        }
    }

    fn memory_report(
        &mut self,
        stream_id: StreamId,
    ) -> Option<cubecl_server::memory_management::StreamMemoryReport> {
        Some(cubecl_server::memory_management::StreamMemoryReport {
            stream: stream_id,
            pools: self
                .scheduler
                .get_or_insert(&stream_id)
                .memory_management
                .memory_report(),
            auxiliary: Vec::new(),
        })
    }

    fn stream_ids(&self) -> Vec<StreamId> {
        self.scheduler.stream_ids().collect()
    }

    fn memory_cleanup(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        self.scheduler
            .relocating(stream_id)
            .refuse_while_recording()?;
        self.resolve_pending();
        self.scheduler.execute_streams(&[stream_id]);
        self.scheduler.relocating(stream_id).reclaim()
    }

    unsafe fn launch(
        &mut self,
        kernel: Box<dyn CubeKernel>,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
        launch_mode: LaunchMode,
    ) {
        // Storage bases and pool offsets are 64-byte aligned. A view can weaken that
        // guarantee, so a separate specialization is cached for its common alignment.
        let alignment = BufferAlignment::from_arguments(&bindings);
        let id = ArtifactId {
            kernel: kernel.id(),
            variant: alignment,
        };
        match launch_mode {
            LaunchMode::Queue => self.kernels.enqueue(kernel, alignment),
            LaunchMode::Execute => self.launch_executed(kernel, id, count, bindings, stream_id),
            LaunchMode::Compile | LaunchMode::Resolve => {
                self.compile_discarded(kernel.as_ref(), &id, stream_id)
            }
        }
    }

    fn check(
        &mut self,
        handles: Vec<BufferBinding>,
        _stream_id: StreamId,
    ) -> Result<(), ServerError> {
        self.resolve_pending();
        self.scheduler.ensure_written(handles.iter())
    }

    fn compile_queued(&mut self) {
        self.kernels.compile_queued(self.scheduler.logger());
    }

    fn flush(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        self.resolve_pending();
        self.scheduler.execute_streams(&[stream_id]);
        let stream = self.scheduler.get_or_insert(&stream_id);
        // Nothing beyond that is the flush's to report: a launch failure
        // lives on the buffers it left unwritten.
        stream.flush(stream_id)
    }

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
        match self.deferrer.backlog() {
            Backlog::Empty => self.sync_now(handles, stream_id),
            Backlog::Waiting | Backlog::Full => self.park_sync(handles, stream_id),
        }
    }

    fn start_profile(&mut self, stream_id: StreamId) -> Result<ProfilingToken, ServerError> {
        self.scheduler
            .get_or_insert(&stream_id)
            .reject_while_recording("start_profile")?;
        self.resolve_pending();
        self.scheduler.execute_streams(&[stream_id]);
        let stream = self.scheduler.get_or_insert(&stream_id);
        stream.start_profile(stream_id)
    }

    fn end_profile(
        &mut self,
        stream_id: StreamId,
        token: ProfilingToken,
    ) -> Result<ProfileDuration, ProfileError> {
        if let Err(err) = self
            .scheduler
            .get_or_insert(&stream_id)
            .reject_while_recording("end_profile")
        {
            self.scheduler
                .get_or_insert(&stream_id)
                .abandon_profile(token);
            return Err(ProfileError::Server(Box::new(err)));
        }
        self.resolve_pending();
        self.scheduler.execute_streams(&[stream_id]);
        let stream = self.scheduler.get_or_insert(&stream_id);
        stream.end_profile(token, stream_id)
    }

    fn abandon_profile(&mut self, stream_id: StreamId, token: ProfilingToken) {
        // No `execute_streams`: an abandon measures nothing, so it leaves the
        // stream's queued work where it found it.
        self.scheduler
            .get_or_insert(&stream_id)
            .abandon_profile(token);
    }

    fn allocation_mode(&mut self, mode: MemoryAllocationMode, stream_id: StreamId) {
        let stream = self.scheduler.get_or_insert(&stream_id);
        stream.allocation_mode(mode);
    }

    fn graph_prepare(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        self.resolve_pending();
        self.scheduler.execute_streams(&[stream_id]);
        let stream = self.scheduler.get_or_insert(&stream_id);
        stream.capturing().prepare(stream_id)?;
        stream.discard_recording();
        self.scheduler
            .relocating(stream_id)
            .relocate_device(RelocationReason::Capture);
        Ok(())
    }

    fn graph_prepare_retry(&mut self, stream_id: StreamId) -> Result<bool, ServerError> {
        self.resolve_pending();
        self.scheduler.execute_streams(&[stream_id]);
        let stream = self.scheduler.get_or_insert(&stream_id);
        if !stream.capturing().prepare_retry(stream_id)? {
            return Ok(false);
        }
        stream.discard_recording();
        self.scheduler
            .relocating(stream_id)
            .relocate_device(RelocationReason::Capture);
        Ok(true)
    }

    fn graph_end_run(&mut self, stream_id: StreamId) -> Result<bool, ServerError> {
        // Refused before resolving or syncing, as on every other backend.
        self.scheduler
            .get_or_insert(&stream_id)
            .capturing()
            .ensure_run_ends_by(stream_id)?;
        self.resolve_pending();
        self.scheduler.execute_streams(&[stream_id]);
        let stream = self.scheduler.get_or_insert(&stream_id);
        // Wait for any threadpool work so keepalive bindings drop before checking live outputs.
        stream.submit();
        stream.capturing().end_run(stream_id)
    }

    fn graph_start_run(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        self.resolve_pending();
        self.scheduler
            .get_or_insert(&stream_id)
            .capturing()
            .start_run(stream_id)
    }

    fn begin_capture(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        // Reject before any side effects when no capture is prepared by `stream_id` (including an
        // already-recording stream, an idle stream with a stale plan, or a pooled neighbour).
        self.scheduler
            .get_or_insert(&stream_id)
            .capturing()
            .ensure_planned_by(stream_id)?;
        if !self
            .scheduler
            .get_or_insert(&stream_id)
            .capturing()
            .has_plan()
        {
            return Err(ServerError::graph_state(
                "a capture records only after its work was planned: run it once or more \
                 after `graph_prepare`, each run ended by `graph_end_run`",
            ));
        }
        self.resolve_pending();
        self.scheduler.execute_streams(&[stream_id]);
        self.prepare_capture_room(stream_id)?;
        let stream = self.scheduler.get_or_insert(&stream_id);
        stream.capturing().begin(stream_id)?;
        stream.discard_recording();
        stream.submit();
        Ok(())
    }

    fn end_capture(&mut self, stream_id: StreamId) -> Result<GraphId, ServerError> {
        self.shared_pool.clear();
        self.scheduler.execute_streams(&[stream_id]);
        let outcome = match self
            .scheduler
            .get_or_insert(&stream_id)
            .capturing()
            .end(stream_id)
        {
            Ok(outcome) => outcome,
            Err(error) => return Err(self.fail_end_capture(stream_id, error)),
        };
        let stream = self.scheduler.get_or_insert(&stream_id);
        let doomed = stream.capturing().take_failure().map(|reason| {
            ServerError::graph_state(format!(
                "an operation inside the capture window failed or was skipped, so the \
                 recording is missing an operation and cannot seal: {reason}"
            ))
        });
        let touched: Vec<_> = stream.capturing().drain_touched().collect();
        let mut retained_shared = SharedMemoryBindings::default();
        stream
            .capturing()
            .move_retained_shared(&mut retained_shared);
        let retained_outputs: Vec<_> = stream.capturing().drain_retained_outputs().collect();
        let diverged = stream.capturing().finish_recording().map(|divergence| {
            ServerError::graph_state(format!(
                "the recorded run kept a buffer its planning run did not, so the graph cannot \
                 seal: {divergence}"
            ))
        });
        let written = stream.capturing().take_recorded();
        let discarded = match (outcome.is_abandoned(), diverged) {
            (true, _) => Some(outcome.abandoned_error(stream_id, doomed)),
            (false, Some(diverged)) => Some(doomed.unwrap_or(diverged)),
            (false, None) => doomed,
        };
        if let Some(error) = discarded {
            self.scheduler.get_or_insert(&stream_id).discard_recording();
            self.scheduler.taint(error.clone(), written.iter());
            return Err(error);
        }
        let guards = self.guard_touched_pages(&touched);
        let graph = self
            .scheduler
            .get_or_insert(&stream_id)
            .seal_recording(guards, retained_shared, retained_outputs, written.clone())
            .inspect_err(|error| self.scheduler.taint(error.clone(), written.iter()))?;
        let id = GraphId::new();
        self.graphs.keep(id, graph);
        Ok(id)
    }

    fn replay(&mut self, graph: GraphId, stream_id: StreamId) -> Result<(), ServerError> {
        let Some(status) = self.graphs.status(graph) else {
            return Err(ServerError::graph_state(
                "replay was given an unknown or already-destroyed graph",
            ));
        };
        if !self.scheduler.get_or_insert(&stream_id).is_recording() {
            // Resolve deferred launches and flush earlier queued work before `ExecuteScope::over`
            // puts a provisional taint on the graph's outputs, so an earlier launch or parked
            // waiter that reads those outputs runs untainted.
            self.resolve_pending();
            self.scheduler.execute_streams(&[stream_id]);
        }
        let mut written = self.write_set();
        self.graphs.extend_written(graph, &mut written);
        ExecuteScope::over(self, stream_id, written)
            .execute(|server| {
                server
                    .scheduler
                    .get_or_insert(&stream_id)
                    .reject_while_recording("replay")?;
                server.wait_previous_replay(status.last_stream, stream_id);
                server.graphs.mark_replayed(graph, stream_id);
                let cpu_graph = server
                    .graphs
                    .get_mut(graph)
                    .expect("the graph should remain kept while replaying");
                let stream = server.scheduler.get_or_insert(&stream_id);
                // SAFETY: caller upholds `Graph::replay` liveness for all captured handles,
                // `wait_previous_replay` drained any prior cross-stream replay, and `CpuGraph`
                // holds page guards for every touched address.
                unsafe { stream.replay_graph(cpu_graph) };
                Ok(())
            })
            .into_result()
    }

    fn graph_destroy(&mut self, graph: GraphId, stream_id: StreamId) {
        let Some((cpu_graph, last_stream)) = self.graphs.take(graph) else {
            return;
        };
        self.resolve_pending();
        self.scheduler.execute_streams(&[stream_id]);
        self.scheduler.get_or_insert(&stream_id).submit();
        self.wait_previous_replay(last_stream, stream_id);
        drop(cpu_graph);
    }
}

impl ServerCommunication for CpuServer {}

/// Validates that a host write has contiguous strides and fits within its binding.
fn validate_write(desc: &CopyDescriptor, data: &Bytes) -> Result<(), ServerError> {
    if contiguous_strides(&desc.shape) != desc.strides {
        return Err(ServerError::Io(IoError::UnsupportedStrides {
            backtrace: BackTrace::capture(),
        }));
    }
    // A write fills the start of its binding. One past its end would land
    // in whatever pool slice follows, memory no failure ever claimed: the
    // same refusal as CUDA and HIP.
    let size = desc.handle.size_in_used();
    if data.len() as u64 > size {
        return Err(ServerError::Io(IoError::Unknown {
            description: format!(
                "write of {} bytes exceeds the target buffer of {size} bytes",
                data.len(),
            ),
            backtrace: BackTrace::capture(),
        }));
    }
    Ok(())
}

/// Whether a launch may wait for its kernel: one issued for the work, under no override. A
/// race's or a provisional run's launch, or one under an open override, counts to the context it
/// was issued in, which only a launch running on arrival still has.
fn deferrable(purpose: LaunchPurpose, override_open: bool) -> bool {
    purpose == LaunchPurpose::Work && !override_open
}

/// The answer of a parked call: whatever the server sends, asking the device to resolve each
/// time [`PARK_DELAY`] passes without one, so a waiter is never left parked. The device resolves
/// only when its current batch is due, so a timer of a batch already answered cuts no later
/// batch short, and a device closed meanwhile is not asked.
///
/// Polled on the caller's thread, which it blocks while it waits, as `read_sync` does: an async
/// executor polling it would have a thread blocked for up to [`PARK_DELAY`] at a time.
async fn parked_answer<T: Send + 'static>(
    waiting: Receiver<DynFut<Result<T, ServerError>>>,
    device_id: DeviceId,
) -> Result<T, ServerError> {
    loop {
        match waiting.recv_timeout(PARK_DELAY) {
            Ok(answer) => return answer.await,
            Err(RecvTimeoutError::Timeout) => drop(
                DeviceHandle::<CpuServer>::new(device_id)
                    .spawn(|server: &mut CpuServer| server.resolve_when_parked_due()),
            ),
            Err(RecvTimeoutError::Disconnected) => return Err(server_dropped()),
        }
    }
}

/// What a parked call answers once its server is gone without answering it.
fn server_dropped() -> ServerError {
    ServerError::Generic {
        reason: "the CPU server was dropped while this call waited for its launches".into(),
        backtrace: BackTrace::capture(),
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

impl ServerStorage for CpuServer {
    type Storage = BytesStorage;

    fn get_resource(
        &mut self,
        binding: BufferBinding,
        stream_id: StreamId,
    ) -> Result<ManagedResource<<Self::Storage as StorageAllocator>::Resource>, ServerError> {
        self.resolve_pending();
        // The same claim check a read makes: a buffer a failed launch never
        // filled reports the failure rather than handing back a pointer to
        // whatever was there before.
        self.scheduler.ensure_written([&binding].into_iter())?;
        let mut streams = vec![stream_id];
        streams.extend(self.scheduler.streams_to_align(&binding));
        self.scheduler.execute_streams(&streams);

        let stream = self.scheduler.get_or_insert(&binding.stream);
        Ok(stream.memory_management.managed_resource(
            binding.memory,
            binding.offset_start,
            binding.offset_end,
        )?)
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

#[cfg(test)]
mod deferrable_tests {
    use super::*;

    #[test]
    fn a_parked_answer_from_a_dropped_server_is_an_error() {
        let (answer, waiting) = mpsc::channel::<DynFut<Result<(), ServerError>>>();
        drop(answer);

        let answered = cubecl_environment::future::block_on(parked_answer(
            waiting,
            DeviceId::new(u16::MAX, u16::MAX),
        ));

        assert!(answered.is_err());
    }

    #[test]
    fn deferrable_takes_a_plain_work_launch() {
        assert!(deferrable(LaunchPurpose::Work, false));
    }

    #[test]
    fn deferrable_refuses_a_race_or_provisional_launch() {
        assert!(!deferrable(LaunchPurpose::Race, false));
        assert!(!deferrable(LaunchPurpose::Provisional, false));
    }

    #[test]
    fn deferrable_refuses_under_an_open_override() {
        assert!(!deferrable(LaunchPurpose::Work, true));
    }
}
