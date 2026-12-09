use crate::compute::{
    graph::{
        CpuGraph, GraphRecorder, PendingRecordedKernel, RecordedCount, ReplayKernel, ReplayTask,
    },
    memory_provider::CpuMemoryProvider,
    relocation_copier::CpuRelocationCopier,
    schedule::ScheduleTask,
    threadpool::{Threadpool, completion_counter::LaunchProgress},
};
use cubecl_common::{bytes::Bytes, profile::ProfileDuration};
use cubecl_core::{
    MemoryConfiguration,
    ir::MemoryDeviceProperties,
    server::{
        BufferBinding, CopyDescriptor, DeviceCaptures, IoError, ProfileError, ProfilingToken,
        ServerError,
    },
};
use cubecl_environment::stream::StreamId;
use cubecl_server::memory_management::relocation::{
    RelocationReason, StreamRelocationState, StreamRelocator, StreamsSubmitted,
};
use cubecl_server::memory_management::{
    AllocationKind, Cleanup, ManagedMemoryBinding, PageGuard, PageUpdate, SharedMemoryBindings,
};
use cubecl_server::{
    logging::ServerLogger,
    memory_management::{
        ErrorGraph, FailureId, ManagedMemoryHandle, MemoryAllocationMode, MemoryManagement,
        MemoryManagementOptions,
    },
    storage::{BytesResource, BytesStorage},
    stream::{StreamCapture, StreamMemory},
    timestamp_profiler::TimestampProfiler,
};
use std::sync::Arc;

pub struct CpuStream {
    pub(crate) memory_management: MemoryManagement<BytesStorage>,
    /// Dedicated pool for per-launch shared memory.
    ///
    /// Shared memory MUST NOT be reserved from `memory_management`: kernel input/output
    /// bindings keep their allocation alive through a `ManagedMemoryBinding`, which does
    /// *not* hold the pool reservation. `reserve` would then hand a still-bound tensor's
    /// slice to shared memory, aliasing an input and corrupting it in place.
    pub(crate) shared_memory_management: MemoryManagement<BytesStorage>,
    pub(crate) timestamps: TimestampProfiler,
    pub(crate) capturing: StreamCapture,
    recorder: GraphRecorder,
    threadpool: &'static spin::Mutex<Threadpool>,
    progress: LaunchProgress,
}

impl StreamMemory for CpuStream {
    fn failure(&self, binding: &BufferBinding) -> Option<FailureId> {
        self.memory_management
            .failure(&binding.memory, binding.range())
    }

    fn taint(&mut self, binding: &BufferBinding, failure: FailureId, failures: &mut ErrorGraph) {
        self.memory_management
            .taint(&binding.memory, binding.range(), failure, failures)
    }

    fn written(&mut self, binding: &BufferBinding, failures: &mut ErrorGraph) {
        self.memory_management
            .written(&binding.memory, binding.range(), failures)
    }
}

impl StreamRelocator for CpuStream {
    fn relocation_state(&self) -> StreamRelocationState {
        StreamRelocationState {
            need: self
                .memory_management
                .relocation_need()
                .while_recording(self.capturing.device().any_recording()),
            allocated_bytes: self.memory_management.bytes_allocated(),
        }
    }

    fn relocate(
        &mut self,
        reason: RelocationReason,
        submitted: &StreamsSubmitted,
        failures: &mut ErrorGraph,
    ) {
        let mut copier = CpuRelocationCopier::new(&mut self.progress, submitted);
        self.memory_management
            .relocate(&mut copier, reason, failures);
    }

    fn cleanup_memory(&mut self, failures: &mut ErrorGraph) {
        self.memory_management.cleanup(Cleanup::Explicit, failures);
    }

    fn move_apart(
        &mut self,
        kept: &[ManagedMemoryBinding],
        submitted: &StreamsSubmitted,
        failures: &mut ErrorGraph,
    ) -> Result<(), ServerError> {
        let mut copier = CpuRelocationCopier::new(&mut self.progress, submitted);
        self.memory_management
            .move_apart(kept, &mut copier, failures)
    }
}

impl core::fmt::Debug for CpuStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpuStream").finish()
    }
}

impl Drop for CpuStream {
    fn drop(&mut self) {
        // Every unit running on the process-wide threadpool reads pointers into
        // `memory_management`'s `BytesStorage`, so wait for them before dropping it.
        self.submit();
    }
}

impl CpuStream {
    pub fn new(
        memory_properties: MemoryDeviceProperties,
        memory_config: MemoryConfiguration,
        logger: Arc<ServerLogger>,
        captures: &DeviceCaptures,
    ) -> Self {
        // `memory_config` shapes the main pool only; the shared pool below is
        // left alone, as it has a deliberate configuration that must not be
        // overridden.
        let memory_management = MemoryManagement::from_configuration(
            BytesStorage::default(),
            &memory_properties,
            memory_config.clone(),
            logger.clone(),
            MemoryManagementOptions::new("Main CPU"),
        );
        let shared_memory_management = MemoryManagement::from_configuration(
            BytesStorage::default(),
            &memory_properties,
            memory_config,
            logger.clone(),
            MemoryManagementOptions::new("Shared CPU"),
        );
        let threadpool = Threadpool::get();
        Self {
            memory_management,
            shared_memory_management,
            timestamps: TimestampProfiler::default(),
            capturing: StreamCapture::new(captures),
            recorder: GraphRecorder::new(),
            threadpool,
            progress: LaunchProgress::default(),
        }
    }

    /// Whether a capture is prepared or recording on this pooled stream.
    pub fn is_capturing(&self) -> bool {
        self.capturing.is_active()
    }

    /// Capture state when `stream_id` owns the capture on this pooled stream, or `None` when
    /// another logical stream owns it (so a neighbour cannot record into or doom it).
    pub fn capturing_for(&mut self, stream_id: StreamId) -> Option<&mut StreamCapture> {
        self.capturing
            .is_owned_by(stream_id)
            .then_some(&mut self.capturing)
    }

    /// Refuses `operation` while this pooled stream is recording a graph.
    ///
    /// # Errors
    ///
    /// Returns [`ServerError::Generic`] naming `operation` when recording is active.
    pub fn reject_while_recording(&self, operation: &str) -> Result<(), ServerError> {
        if !self.capturing.is_recording() {
            return Ok(());
        }
        Err(ServerError::graph_state(format!(
            "{operation}: cannot run while this stream is recording a graph"
        )))
    }

    /// Refuses `operation` when this pooled stream is recording a graph owned by another logical
    /// stream than `caller`.
    ///
    /// # Errors
    ///
    /// Returns [`ServerError::Generic`] when another logical stream holds an open recording on
    /// this pooled stream.
    pub fn reject_neighbour_while_recording(
        &self,
        operation: &str,
        caller: StreamId,
    ) -> Result<(), ServerError> {
        if !self.capturing.is_recording() || self.capturing.is_owned_by(caller) {
            return Ok(());
        }
        Err(ServerError::graph_state(format!(
            "{operation}: another logical stream is recording a graph on this pooled stream"
        )))
    }

    /// Records a resolved kernel launch into the open graph recording.
    pub fn record_execute(&mut self, kernel: PendingRecordedKernel) {
        self.recorder.record_execute(kernel);
    }

    /// Records a host-to-device write into the open graph recording.
    pub fn record_write(&mut self, data: Bytes, target: BytesResource) {
        self.recorder.record_write(data, target);
    }

    /// Discards any recorded operations in place.
    pub fn discard_recording(&mut self) {
        self.recorder.discard();
    }

    /// Seals the recorded operations into a [`CpuGraph`].
    ///
    /// # Errors
    ///
    /// Returns an error if allocating shared-memory scratch for the graph fails.
    pub fn seal_recording(
        &mut self,
        guards: Vec<PageGuard>,
        retained_shared: SharedMemoryBindings,
        retained_outputs: Vec<ManagedMemoryBinding>,
        written: Vec<BufferBinding>,
    ) -> Result<CpuGraph, ServerError> {
        self.recorder
            .seal(guards, retained_shared, retained_outputs, written)
    }

    /// Replays every task of `graph` on this stream in recording order.
    pub fn replay_graph(&mut self, graph: &mut CpuGraph) {
        for task in &mut graph.tasks {
            match task {
                ReplayTask::Execute(kernel) => self.replay_kernel(kernel),
                ReplayTask::Write { data, target } => self.replay_write(data, target),
            }
        }
    }

    pub fn enqueue_task(&mut self, task: ScheduleTask, failures: &mut ErrorGraph) {
        // Launches pipeline: `ComputeTask::is_ready` orders tasks and the
        // launch's resources ride in `SharedData::keepalive`, so the client
        // only drains where that protocol does not cover:
        // * a host `Write`, which copies on this thread and would race a
        //   queued kernel reading the buffer;
        // * a shared-memory kernel, whose pool reservations are released at
        //   enqueue — sound only while one such launch has the pool to itself.
        match task {
            ScheduleTask::Write { data, mut buffer } => {
                self.submit();
                // The server refused data longer than the binding, so it fits.
                buffer.resource_mut().write()[..data.len()].copy_from_slice(&data);
            }
            ScheduleTask::Execute {
                pliron_engine,
                bindings,
                cube_dim,
                cube_count,
                ..
            } => {
                if !pliron_engine
                    .requirements()
                    .shared_memories
                    .blocks
                    .is_empty()
                {
                    self.submit();
                }
                // No unit cap: the threadpool grows to fit any cube_dim, one
                // worker per unit for barrier kernels.
                self.threadpool.lock().execute_data(
                    pliron_engine,
                    bindings,
                    cube_dim,
                    cube_count,
                    &mut self.shared_memory_management,
                    failures,
                    &mut self.progress,
                );
            }
        }
    }

    /// Wait for the queued work and surface nothing.
    ///
    /// For the pooled paths that flush the stream without any logical stream
    /// asking — a full task queue, the ordering barrier before a write, the
    /// scheduler aligning streams. Whatever is queued stays queued, for the
    /// flush of the stream that owns it.
    pub fn submit(&mut self) {
        self.progress.wait();
    }

    /// Wait for the queued work. A launch failure is not the flush's to
    /// report: it lives on the buffers the launch left unwritten, and
    /// surfaces on any read, sync or check of them.
    pub fn flush(&mut self, _owner: StreamId) -> Result<(), ServerError> {
        self.submit();
        Ok(())
    }

    /// Mark every open profile invalid: a failure inside a profiling window
    /// invalidates the measurement. A no-op with no profile open.
    pub fn profile_failure(&mut self, error: &ServerError) {
        self.timestamps.failure(error);
    }

    /// Reserves `size` bytes from the main memory pool under `update` and `kind`.
    pub fn reserve_as(
        &mut self,
        size: u64,
        update: PageUpdate,
        kind: AllocationKind,
        failures: &mut ErrorGraph,
    ) -> Result<ManagedMemoryHandle, IoError> {
        self.memory_management
            .reserve_as(size, update, kind, failures)
    }

    /// Maps handles to their corresponding buffers.
    pub fn bind(
        &mut self,
        reserved: ManagedMemoryHandle,
        new: ManagedMemoryHandle,
        failures: &mut ErrorGraph,
    ) {
        self.memory_management.bind(reserved, new, 0, failures);
    }

    pub fn read_async(
        &mut self,
        descriptor: CopyDescriptor,
    ) -> impl Future<Output = Result<Bytes, IoError>> + Send + use<> {
        fn inner(
            mem: &mut MemoryManagement<BytesStorage>,
            descriptor: CopyDescriptor,
        ) -> Result<Bytes, IoError> {
            let len = descriptor.handle.size_in_used() as usize;
            let provider = Box::new(CpuMemoryProvider::init(descriptor.handle, mem)?);
            // SAFETY: the binding has initialized memory for at least `len` bytes, within the
            // resource, and the provider never hands it over.
            Ok(unsafe { Bytes::from_provider(provider, len) })
        }

        let res = inner(&mut self.memory_management, descriptor);

        async move { res }
    }

    pub fn start_profile(&mut self, stream_id: StreamId) -> Result<ProfilingToken, ServerError> {
        self.flush(stream_id)?;

        Ok(self.timestamps.start())
    }

    pub fn end_profile(
        &mut self,
        token: ProfilingToken,
        stream_id: StreamId,
    ) -> Result<ProfileDuration, ProfileError> {
        if let Err(err) = self.flush(stream_id) {
            self.timestamps.error(ProfileError::Server(Box::new(err)));
        }

        self.timestamps.stop(token)
    }

    /// Drop `token`'s window without measuring it.
    ///
    /// Does not flush, which is the difference from
    /// [`end_profile`](Self::end_profile): the flush is there to put the work
    /// being measured behind the closing instant, and nothing is going to read
    /// this one.
    pub fn abandon_profile(&mut self, token: ProfilingToken) {
        self.timestamps.abandon(token);
    }

    pub fn allocation_mode(&mut self, mode: MemoryAllocationMode) {
        self.memory_management.mode(mode);
    }

    pub fn get_resource(&mut self, binding: BufferBinding) -> Result<BytesResource, IoError> {
        self.memory_management.get_resource(
            binding.memory,
            binding.offset_start,
            binding.offset_end,
        )
    }
}

impl CpuStream {
    fn replay_kernel(&mut self, kernel: &mut ReplayKernel) {
        if let RecordedCount::Dynamic(_) = &kernel.count {
            self.submit();
            let dims = kernel.count.read_dimensions();
            if dims[0] == 0 || dims[1] == 0 || dims[2] == 0 {
                return;
            }
            kernel.data.builtins[0] = dims[0];
            kernel.data.builtins[1] = dims[1];
            kernel.data.builtins[2] = dims[2];
        }
        self.threadpool.lock().dispatch(
            &kernel.pliron_engine,
            &kernel.data,
            kernel.cube_dim,
            &mut self.progress,
        );
    }

    fn replay_write(&mut self, data: &Bytes, target: &mut BytesResource) {
        self.submit();
        target.write()[..data.len()].copy_from_slice(data);
    }
}
