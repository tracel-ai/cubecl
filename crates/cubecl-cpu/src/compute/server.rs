use cubecl_llvm::PlironOptions;
use cubecl_server::compiler::{ArtifactId, KernelLoader};
use cubecl_server::memory_management::relocation::DeviceRelocator;

use crate::compute::{
    cpu_kernel::CpuCompiledKernel,
    deferral::{
        Backlog, LaunchDeferrer, PARK_DELAY, ParkedWait, ParkedWaiter, PendingLaunch, Resolution,
    },
    kernel_compiler::{BufferAlignment, CpuKernelCompiler},
    schedule::{BindingsResource, ScheduleTask, ScheduledCpuBackend},
    shared_kernel::SharedKernel,
};
use cubecl_common::device::DeviceId;
use cubecl_common::device_handle::DeviceHandle;
use cubecl_common::{bytes::Bytes, profile::ProfileDuration};
use cubecl_core::server::ServerStorage;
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
    id::KernelId,
    kernel::CubeKernel,
    logging::ServerLogger,
    memory_management::{ManagedMemoryHandle, MemoryAllocationMode},
    storage::{BytesStorage, ManagedResource, StorageAllocator},
    stream::scheduler::{SchedulerMultiStream, SchedulerMultiStreamOptions, SchedulerStrategy},
    stream::{ExecuteScope, FailureStore, WriteScoped, failed_writing},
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
#[derive(Debug)]
pub struct CpuServer {
    scheduler: SchedulerMultiStream<ScheduledCpuBackend>,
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
    // A buffer that can be used to store stream id without extra allocations.
    streams_pool: Vec<StreamId>,
    written_pool: Vec<BufferBinding>,
}

impl WriteScoped for CpuServer {
    type Streams = SchedulerMultiStream<ScheduledCpuBackend>;

    fn write_streams(&mut self) -> &mut Self::Streams {
        &mut self.scheduler
    }

    fn on_failure(&mut self, stream: StreamId, error: &ServerError) {
        // Measured per stream on this backend, so the scope's stream is the
        // one whose measurement a failure invalidates.
        self.scheduler.stream(&stream).profile_failure(error);
    }
}

impl CpuServer {
    pub fn new(
        device_id: DeviceId,
        memory_properties: MemoryDeviceProperties,
        memory_config: MemoryConfiguration,
        f16_evaluation: F16Evaluation,
        utilities: Arc<ServerUtilities>,
        #[cfg(compilation_cache)] store: cubecl_server::compiler::ArtifactStore<
            crate::compute::cache::CpuCacheEntry,
        >,
    ) -> Self {
        let backend =
            ScheduledCpuBackend::new(memory_properties, memory_config, utilities.logger.clone());
        let config = CubeClRuntimeConfig::get();
        let max_stream_count = config.streaming.max_stream_count;

        let scheduler = SchedulerMultiStream::new(
            utilities.logger.clone(),
            backend,
            SchedulerMultiStreamOptions {
                max_stream_count,
                max_tasks: 8,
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
            streams_pool: Vec::new(),
            written_pool: Vec::new(),
        }
    }

    fn prepare_bindings(&mut self, bindings: KernelArguments) -> BindingsResource {
        // Store all the resources we'll be using. This could be eliminated if
        // there was a way to tie the lifetime of the resource to the memory handle.
        let resources = bindings
            .resources
            .into_iter()
            .filter_map(|binding| {
                let KernelResource::Buffer(binding) = binding else {
                    return None;
                };
                let stream = self.scheduler.stream(&binding.stream);
                let memory = binding.memory.clone();
                let resource = stream.get_resource(binding).unwrap();
                // No page guard: a relocation runs every queued and running
                // kernel to completion before anything moves, and a guard
                // would keep the pages from serving new reservations for as
                // long as the task is queued. A read-back outlives its task,
                // and its binding is what keeps the allocation in place: a
                // relocation leaves a page with a bound allocation as it is.
                Some(ManagedResource::new(memory, resource))
            })
            .collect::<Vec<_>>();

        BindingsResource {
            resources,
            info: bindings.info,
        }
    }

    /// Runs a launch issued for the work now, or keeps it waiting for its kernel when its kernel
    /// is not loaded or another launch waits. A launch for a race, a provisional run or under an
    /// open override runs now, behind every launch waiting: its purpose and the collector it
    /// counts to are the launching call's, which a later resolution would not have.
    fn launch_executed(
        &mut self,
        kernel: Box<dyn CubeKernel>,
        id: ArtifactId<BufferAlignment>,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
    ) {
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
        self.kernels.compile_queued(&self.scheduler.logger);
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
            self.scheduler.stream(stream_id).submit();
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
            .load(kernel, id, &self.scheduler.logger)
            .inspect(|_| {
                self.loaded.insert(id.clone());
            })
    }

    /// A kernel that fails to compile has no compiled IO, so the caller's declared IO decides:
    /// only the declared outputs carry the failure, never the buffers the kernel was only going
    /// to read, which would refuse every later launch sharing them.
    fn fail_launch(&mut self, err: LaunchError, bindings: &KernelArguments, stream_id: StreamId) {
        let error = ServerError::Launch(err);
        self.scheduler.stream(&stream_id).profile_failure(&error);
        let mut written = self.write_set();
        written.extend(bindings.buffers_written(None).cloned());
        failed_writing(self, stream_id, written, error);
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
                .stream(&stream_id)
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

    /// Registers the launch's task with the scheduler, aligned with every stream its buffers
    /// depend on. Arguments refused while they were registered never run: the scope leaves the
    /// outputs carrying why.
    fn register_launch(
        &mut self,
        loaded: &CpuCompiledKernel,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
    ) -> Result<(), ServerError> {
        bindings.check_arguments()?;
        let io = loaded.mlir.io.as_deref();
        let cube_count = self.cube_count(count);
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
        let bindings = self.prepare_bindings(bindings);
        let task = ScheduleTask::execute(loaded, cube_count, bindings, stream_id);
        self.scheduler
            .register(stream_id, task, &self.streams_pool, &written);
        written.clear();
        self.written_pool = written;
        Ok(())
    }

    fn cube_count(&mut self, count: CubeCount) -> [u32; 3] {
        match count {
            CubeCount::Static(x, y, z) => [x, y, z],
            CubeCount::Dynamic(binding) => self.read_cube_count(binding),
        }
    }

    /// Reads a dynamic count once the work that writes it ran: the streams it aligns with
    /// execute, then the owning stream's running kernels complete.
    fn read_cube_count(&mut self, binding: BufferBinding) -> [u32; 3] {
        let streams = self.scheduler.streams_to_align(&binding).collect();
        self.scheduler.execute_streams(streams);
        let stream = self.scheduler.stream(&binding.stream);
        let resource = stream
            .memory_management
            .get_resource(binding.memory, binding.offset_start, binding.offset_end)
            .expect("the cube count's binding should resolve to a resource");
        stream.submit();
        let bytes = resource.read();
        let dimension = |at: usize| {
            u32::from_ne_bytes(
                bytes[at..at + 4]
                    .try_into()
                    .expect("a cube count dimension should span 4 bytes"),
            )
        };
        [dimension(0), dimension(4), dimension(8)]
    }

    /// Today's read: the claim check, the streams the buffers align with run, the reader's
    /// stream flushes, and the bytes are read in place.
    fn read_now(
        &mut self,
        descriptors: Vec<CopyDescriptor>,
        stream_id: StreamId,
    ) -> DynFut<Result<Vec<Bytes>, ServerError>> {
        // Buffers another stream wrote are only as good as the work that wrote
        // them; see `StreamPool::ensure_written`.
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
            let stream = self.scheduler.stream(&desc.handle.stream);
            let result = stream.read_async(desc);
            results.push(result);
        }

        self.scheduler.execute_streams(streams);

        // The reader's own errors, on the way out: a launch that failed here
        // never wrote the buffers either, so the bytes below are stale.
        if let Err(err) = self.scheduler.stream(&stream_id).flush(stream_id) {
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
        self.scheduler.execute_streams(vec![stream_id]);
        let stream = self.scheduler.stream(&stream_id);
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
        self.scheduler.logger.clone()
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
        self.scheduler.relocating(stream_id).relocate_when_wanted();
        let (stream, failures) = self.scheduler.stream_and_failures(&stream_id);
        let reserved = match stream.empty(size, failures) {
            Ok(reserved) => reserved,
            Err(err) => {
                // Nothing to allocate: the buffer carries the error instead.
                let err = ServerError::from(err);
                failures.fail_unallocated(&memory.to_binding(), err.clone());
                return Err(err);
            }
        };
        stream.bind(reserved, memory, failures);
        Ok(())
    }

    fn read(
        &mut self,
        descriptors: Vec<CopyDescriptor>,
        stream_id: StreamId,
    ) -> DynFut<Result<Vec<Bytes>, ServerError>> {
        match self.deferrer.backlog() {
            Backlog::Empty => self.read_now(descriptors, stream_id),
            Backlog::Waiting | Backlog::Full => self.park_read(descriptors, stream_id),
        }
    }

    fn write(&mut self, descriptors: Vec<(CopyDescriptor, Bytes)>, stream_id: StreamId) {
        // No health gate, as on every other backend: a failure is the
        // caller's to surface at its next flush, and refusing the write here
        // would leave the buffer unwritten for a caller whose flush has already
        // reported and cleared that error.
        for (desc, data) in descriptors {
            self.resolve_for_write(&desc.handle);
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

                // The write is registered on the caller, so name the
                // streams with work queued on the handle as arguments: that
                // work has to land before this write overwrites the same
                // memory.
                server.streams_pool.clear();
                server
                    .streams_pool
                    .extend(server.scheduler.streams_to_align(&desc.handle));
                let handle = desc.handle.clone();
                let stream = server.scheduler.stream(&desc.handle.stream);
                let memory = desc.handle.memory.clone();
                let resource = stream.get_resource(desc.handle).map_err(ServerError::Io)?;
                // No page guard, as for a launch's bindings.
                let buffer = ManagedResource::new(memory, resource);
                let task = ScheduleTask::Write { data, buffer };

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

    fn memory_report(
        &mut self,
        stream_id: StreamId,
    ) -> Option<cubecl_server::memory_management::StreamMemoryReport> {
        Some(cubecl_server::memory_management::StreamMemoryReport {
            stream: stream_id,
            pools: self
                .scheduler
                .stream(&stream_id)
                .memory_management
                .memory_report(),
            auxiliary: Vec::new(),
        })
    }

    fn stream_ids(&self) -> Vec<StreamId> {
        self.scheduler.stream_ids().collect()
    }

    fn memory_cleanup(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        self.resolve_pending();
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
        self.kernels.compile_queued(&self.scheduler.logger);
    }

    fn flush(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        self.resolve_pending();
        self.scheduler.execute_streams(vec![stream_id]);
        let stream = self.scheduler.stream(&stream_id);
        // Nothing beyond that is the flush's to report: a launch failure
        // lives on the buffers it left unwritten.
        stream.flush(stream_id)
    }

    fn sync(
        &mut self,
        handles: Vec<BufferBinding>,
        stream_id: StreamId,
    ) -> DynFut<Result<(), ServerError>> {
        match self.deferrer.backlog() {
            Backlog::Empty => self.sync_now(handles, stream_id),
            Backlog::Waiting | Backlog::Full => self.park_sync(handles, stream_id),
        }
    }

    fn start_profile(&mut self, stream_id: StreamId) -> Result<ProfilingToken, ServerError> {
        self.resolve_pending();
        self.scheduler.execute_streams(vec![stream_id]);
        let stream = self.scheduler.stream(&stream_id);
        stream.start_profile(stream_id)
    }

    fn end_profile(
        &mut self,
        stream_id: StreamId,
        token: ProfilingToken,
    ) -> Result<ProfileDuration, ProfileError> {
        self.resolve_pending();
        self.scheduler.execute_streams(vec![stream_id]);
        let stream = self.scheduler.stream(&stream_id);
        stream.end_profile(token, stream_id)
    }

    fn abandon_profile(&mut self, stream_id: StreamId, token: ProfilingToken) {
        // No `execute_streams`: an abandon measures nothing, so it leaves the
        // stream's queued work where it found it.
        self.scheduler.stream(&stream_id).abandon_profile(token);
    }

    fn allocation_mode(&mut self, mode: MemoryAllocationMode, stream_id: StreamId) {
        let stream = self.scheduler.stream(&stream_id);
        stream.allocation_mode(mode);
    }
}

impl ServerCommunication for CpuServer {
    fn fail_writes(&mut self, written: Vec<BufferBinding>, error: ServerError) {
        if let Some(stream) = written.first().map(|binding| binding.stream) {
            failed_writing(self, stream, written, error);
        }
    }
}

/// Whether a launch may wait for its kernel: one issued for the work, under no override. A race's
/// or a provisional run's launch, or one under an open override, counts to the context it was
/// issued in, which only a launch running on arrival still has.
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
        self.scheduler.execute_streams(streams);

        let stream = self.scheduler.stream(&binding.stream);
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
