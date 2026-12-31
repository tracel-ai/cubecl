use crate::compute::{
    graph::{
        CpuGraph, GraphRecorder, PendingRecordedKernel, RecordedCount, ReplayKernel, ReplayTask,
        SharedScratch, SharedScratchLayout, cube_region_stride, decode_cube_count,
        fill_shared_memory_ptrs,
    },
    memory_provider::CpuMemoryProvider,
    relocation_copier::CpuRelocationCopier,
    schedule::ScheduleTask,
    threadpool::{Threadpool, completion_counter::LaunchProgress},
};
use cubecl_common::stream::StreamId;
use cubecl_common::{bytes::Bytes, profile::ProfileDuration};
use cubecl_core::{
    MemoryConfiguration,
    ir::MemoryDeviceProperties,
    server::{
        BufferBinding, CopyDescriptor, DeviceCaptures, IoError, ProfileError, ProfilingToken,
        ServerError,
    },
};
use cubecl_llvm::CubeState;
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
    stream::{StreamCapture, Tainter},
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
    capturing: StreamCapture,
    recorder: GraphRecorder,
    threadpool: &'static spin::Mutex<Threadpool>,
    progress: LaunchProgress,
}

impl Tainter for CpuStream {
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

    /// Whether this pooled stream is actively recording a graph.
    pub fn is_recording(&self) -> bool {
        self.capturing.is_recording()
    }

    /// Capture state of this pooled stream.
    pub fn capturing(&mut self) -> &mut StreamCapture {
        &mut self.capturing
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
    ///
    /// # Safety
    ///
    /// Every pointer in `kernel.buffer_ptrs` and any dynamic count resource must remain at a fixed
    /// address until [`seal_recording`](Self::seal_recording) guards its page.
    pub unsafe fn record_execute(&mut self, kernel: PendingRecordedKernel) {
        // SAFETY: forwarded to `GraphRecorder::record_execute` under the same address invariant.
        unsafe { self.recorder.record_execute(kernel) };
    }

    /// Records a host-to-device write into the open graph recording.
    ///
    /// # Safety
    ///
    /// `target` must remain at a fixed address until [`seal_recording`](Self::seal_recording)
    /// guards its page, and `data` must not alias mutable storage backing `target`.
    pub unsafe fn record_write(&mut self, data: Bytes, target: BytesResource) {
        // SAFETY: forwarded to `GraphRecorder::record_write` under the same invariants.
        unsafe { self.recorder.record_write(data, target) };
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
        let workers = self.threadpool.lock().worker_count();
        self.recorder
            .seal(guards, retained_shared, retained_outputs, written, workers)
    }

    /// Replays every task of `graph` on this stream in recording order.
    ///
    /// # Safety
    ///
    /// Every caller-owned input and output handle referenced by `graph` must remain live for the
    /// replay, and no prior replay of `graph` may still be in flight on another stream.
    pub unsafe fn replay_graph(&mut self, graph: &mut CpuGraph) {
        for task in &mut graph.tasks {
            match task {
                // SAFETY: caller guarantees handles remain live and no concurrent replay runs.
                ReplayTask::Execute(kernel) => unsafe { self.replay_kernel(kernel) },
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

    /// Mark the innermost open profile invalid: a failure inside a profiling
    /// window invalidates the measurement. A no-op with no profile open.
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
    /// # Safety
    ///
    /// Every buffer and shared-memory pointer inside `kernel.data` must remain valid for the
    /// lifetime of the dispatched work on the threadpool.
    unsafe fn replay_kernel(&mut self, kernel: &mut ReplayKernel) {
        if !self.refresh_dynamic_count(kernel) {
            return;
        }
        let mut threadpool = self.threadpool.lock();
        let plan = threadpool.plan(
            &kernel.pliron_engine,
            kernel.cube_dim,
            [
                kernel.data.builtins[0],
                kernel.data.builtins[1],
                kernel.data.builtins[2],
            ],
        );
        // A replay can need more chunks than the state was sealed or last
        // rebuilt for; chunk tables are boundary-independent, so a smaller
        // plan simply reuses the first chunks.
        if kernel.data.cube_state.chunks < plan.boxes.len() {
            rebuild_cube_state(kernel, plan.boxes.len());
        }
        // SAFETY: caller guarantees every pointer in `kernel.data` remains valid while the
        // threadpool executes this kernel.
        unsafe {
            threadpool.dispatch(
                &kernel.pliron_engine,
                &kernel.data,
                kernel.cube_dim,
                &plan,
                &mut self.progress,
            );
        }
    }

    /// Refreshes `kernel.data.builtins` from a dynamic count buffer, returning `false` when the
    /// grid is empty and the dispatch should be skipped.
    fn refresh_dynamic_count(&mut self, kernel: &mut ReplayKernel) -> bool {
        let RecordedCount::Dynamic(resource) = &kernel.count else {
            return true;
        };
        self.submit();
        let dims = decode_cube_count(resource.read())
            .expect("a recorded dynamic cube count should span at least 12 bytes");
        kernel.data.builtins[0] = dims[0];
        kernel.data.builtins[1] = dims[1];
        kernel.data.builtins[2] = dims[2];
        dims[0] != 0 && dims[1] != 0 && dims[2] != 0
    }

    fn replay_write(&mut self, data: &Bytes, target: &mut BytesResource) {
        self.submit();
        target.write()[..data.len()].copy_from_slice(data);
    }
}

/// Rebuilds a recorded kernel's per-chunk state for `chunks` chunks. A replay
/// can plan more chunks than the state was sealed or last rebuilt for, so the
/// chunk pointer tables and barrier counters are resized and the shared memory
/// re-allocated. Tasks of earlier replays keep their previous state alive
/// through their own `PlironData` clones.
fn rebuild_cube_state(kernel: &mut ReplayKernel, chunks: usize) {
    let shared_memories = &kernel.pliron_engine.requirements().shared_memories;
    let blocks = &shared_memories.blocks;
    let base = shared_memories.base;

    let mut keepalive: Vec<Box<dyn std::any::Any + Send>> = Vec::new();
    let mut region_base = core::ptr::null_mut::<u8>();
    let mut region_stride = 0usize;
    if !blocks.is_empty() {
        let layout = SharedScratchLayout::for_blocks(blocks);
        region_stride = cube_region_stride(blocks);
        region_base = if layout.size_bytes == 0 {
            core::ptr::without_provenance_mut(layout.align_bytes.max(BytesStorage::ALIGNMENT))
        } else {
            let scratch = SharedScratch::allocate(chunks * region_stride, layout.align_bytes)
                .expect("shared-memory scratch allocation should succeed");
            let base_ptr = scratch.as_ptr();
            keepalive.push(Box::new(Arc::new(scratch)) as Box<dyn std::any::Any + Send>);
            base_ptr
        };
    }

    let cube_state = CubeState::new(
        &kernel.data.shared.buffer_ptrs,
        chunks,
        blocks.len(),
        |chunk, table| {
            fill_shared_memory_ptrs(
                blocks,
                base,
                region_base.wrapping_add(chunk * region_stride),
                table,
            );
        },
        keepalive,
    );
    kernel.data.cube_state = Arc::new(cube_state);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_stream() -> CpuStream {
        CpuStream::new(
            MemoryDeviceProperties::new(1 << 20, BytesStorage::ALIGNMENT as u64),
            MemoryConfiguration::default(),
            Arc::new(ServerLogger::default()),
            &DeviceCaptures::default(),
        )
    }

    fn start_recording(stream: &mut CpuStream, owner: StreamId) {
        stream
            .capturing()
            .prepare(owner)
            .expect("prepare should succeed");
        stream
            .capturing()
            .end_run(owner)
            .expect("end_run should succeed");
        stream
            .capturing()
            .begin(owner)
            .expect("begin should succeed");
    }

    #[test]
    fn reject_while_recording_allows_idle_stream() {
        let stream = test_stream();
        assert!(stream.reject_while_recording("read").is_ok());
    }

    #[test]
    fn reject_while_recording_refuses_recording_stream() {
        let mut stream = test_stream();
        start_recording(&mut stream, StreamId { value: 1 });
        let err = stream
            .reject_while_recording("read")
            .expect_err("read should be refused while recording");
        assert!(err.to_string().contains("read"));
    }

    #[test]
    fn reject_neighbour_while_recording_allows_idle_stream() {
        let stream = test_stream();
        assert!(
            stream
                .reject_neighbour_while_recording("launch", StreamId { value: 2 })
                .is_ok()
        );
    }

    #[test]
    fn reject_neighbour_while_recording_allows_capture_owner() {
        let mut stream = test_stream();
        let owner = StreamId { value: 1 };
        start_recording(&mut stream, owner);
        assert!(
            stream
                .reject_neighbour_while_recording("launch", owner)
                .is_ok()
        );
    }

    #[test]
    fn reject_neighbour_while_recording_refuses_other_logical_stream() {
        let mut stream = test_stream();
        start_recording(&mut stream, StreamId { value: 1 });
        let err = stream
            .reject_neighbour_while_recording("launch", StreamId { value: 2 })
            .expect_err("a neighbour should be refused while another stream records");
        assert!(err.to_string().contains("launch"));
    }
}
