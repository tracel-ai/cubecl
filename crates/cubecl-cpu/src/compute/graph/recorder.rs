//! Recording CPU launches and writes into a replayable [`CpuGraph`].

use std::sync::Arc;

use cubecl_common::bytes::Bytes;
use cubecl_core::server::{BufferBinding, ServerError};
use cubecl_llvm::PlironData;
use cubecl_server::{
    memory_management::{ManagedMemoryBinding, PageGuard, SharedMemoryBindings},
    storage::BytesResource,
};

use super::{
    CpuGraph, PendingRecordedKernel, RecordedCount, ReplayKernel, ReplayTask, SharedScratchLayout,
    scratch::{SharedScratch, fill_shared_memory_ptrs},
    types::PendingRecordedTask,
};

/// Records launches and host writes during one stream's capture window and seals them into a
/// [`CpuGraph`].
///
/// # Assumptions
///
/// Every raw pointer and [`BytesResource`] recorded points into memory whose page address stays
/// frozen until [`seal`](Self::seal) attaches its [`PageGuard`]s.
///
/// # Guarantees
///
/// - Empty static dispatches and zero-length writes are omitted.
/// - [`seal`](Self::seal) empties the recorder in place whether it succeeds or fails, allocates at
///   most one [`SharedScratch`] sized to the largest recorded kernel's shared-memory span, and
///   preserves recording order.
/// - [`discard`](Self::discard) empties the recorder in place.
#[derive(Debug, Default)]
pub struct GraphRecorder {
    /// Operations captured in the current window. Arrival Usage: appended while recording and
    /// drained in place on seal or discard.
    tasks: Vec<PendingRecordedTask>,
}

impl GraphRecorder {
    /// Creates an empty recorder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a kernel launch, ignoring static dispatches with any zero dimension.
    pub fn record_execute(&mut self, kernel: PendingRecordedKernel) {
        if kernel.count.is_empty_static() {
            return;
        }
        self.tasks.push(PendingRecordedTask::Execute(kernel));
    }

    /// Records a host-to-device write, ignoring zero-length payloads.
    pub fn record_write(&mut self, data: Bytes, target: BytesResource) {
        if data.is_empty() {
            return;
        }
        self.tasks.push(PendingRecordedTask::Write { data, target });
    }

    /// Empties the recorded operations in place.
    pub fn discard(&mut self) {
        self.tasks.clear();
    }

    /// Seals all recorded operations into a [`CpuGraph`], attaching `guards`, `retained_shared`,
    /// `retained_outputs`, and `written`.
    ///
    /// # Errors
    ///
    /// Returns an error when allocating the graph's shared-memory scratch fails; the recorder is
    /// still left empty.
    pub fn seal(
        &mut self,
        guards: Vec<PageGuard>,
        retained_shared: SharedMemoryBindings,
        retained_outputs: Vec<ManagedMemoryBinding>,
        written: Vec<BufferBinding>,
    ) -> Result<CpuGraph, ServerError> {
        let scratch = match self.allocate_scratch() {
            Ok(scratch) => scratch,
            Err(err) => {
                self.tasks.clear();
                return Err(err);
            }
        };
        let tasks = self
            .tasks
            .drain(..)
            .map(|task| finalize_task(task, scratch.as_ref()))
            .collect();
        Ok(CpuGraph {
            tasks,
            guards,
            retained_shared,
            retained_outputs,
            written,
        })
    }
}

impl GraphRecorder {
    /// Allocates one [`SharedScratch`] covering the largest recorded kernel's shared-memory span,
    /// or `Ok(None)` when no recorded kernel uses shared memory.
    fn allocate_scratch(&self) -> Result<Option<Arc<SharedScratch>>, ServerError> {
        let layout = self.scratch_layout();
        Ok(SharedScratch::allocate(layout.size_bytes, layout.align_bytes)?.map(Arc::new))
    }

    /// Maximum shared-memory layout across all recorded kernels.
    fn scratch_layout(&self) -> SharedScratchLayout {
        self.tasks
            .iter()
            .filter_map(kernel_scratch_layout)
            .fold(SharedScratchLayout::default(), SharedScratchLayout::union)
    }
}

fn kernel_scratch_layout(task: &PendingRecordedTask) -> Option<SharedScratchLayout> {
    match task {
        PendingRecordedTask::Execute(kernel) => Some(SharedScratchLayout::for_blocks(
            &kernel.pliron_engine.requirements().shared_memories.blocks,
        )),
        PendingRecordedTask::Write { .. } => None,
    }
}

fn finalize_task(task: PendingRecordedTask, scratch: Option<&Arc<SharedScratch>>) -> ReplayTask {
    match task {
        PendingRecordedTask::Execute(kernel) => {
            ReplayTask::Execute(finalize_kernel(kernel, scratch))
        }
        PendingRecordedTask::Write { data, target } => ReplayTask::Write { data, target },
    }
}

fn finalize_kernel(
    mut kernel: PendingRecordedKernel,
    scratch: Option<&Arc<SharedScratch>>,
) -> ReplayKernel {
    let shared_memories = &kernel.pliron_engine.requirements().shared_memories;
    let keepalive = attach_shared_scratch(shared_memories, scratch, &mut kernel.buffer_ptrs);
    let initial_count = match kernel.count {
        RecordedCount::Static(dims) => dims,
        RecordedCount::Dynamic(_) => [0, 0, 0],
    };
    let data = PlironData::new(
        kernel.buffer_ptrs,
        kernel.metadata,
        initial_count,
        keepalive,
    );
    ReplayKernel {
        pliron_engine: kernel.pliron_engine,
        data,
        cube_dim: kernel.cube_dim,
        count: kernel.count,
    }
}

fn attach_shared_scratch(
    shared_memories: &cubecl_llvm::SharedMemories,
    scratch: Option<&Arc<SharedScratch>>,
    buffer_ptrs: &mut Vec<*mut core::ffi::c_void>,
) -> Vec<Box<dyn std::any::Any + Send>> {
    if shared_memories.blocks.is_empty() {
        return Vec::new();
    }
    let scratch = scratch.expect("a graph with shared-memory kernels should allocate scratch");
    fill_shared_memory_ptrs(
        &shared_memories.blocks,
        shared_memories.base,
        scratch.as_ptr(),
        buffer_ptrs,
    );
    vec![Box::new(Arc::clone(scratch)) as Box<dyn std::any::Any + Send>]
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl_server::storage::{BytesStorage, StorageAllocator};

    #[test]
    fn seal_empty_recording_produces_empty_graph() {
        let mut recorder = GraphRecorder::new();
        let graph = recorder
            .seal(
                Vec::new(),
                SharedMemoryBindings::default(),
                Vec::new(),
                Vec::new(),
            )
            .expect("sealing an empty recording should succeed");
        assert!(graph.tasks.is_empty());
    }

    #[test]
    fn record_write_skips_empty_payload() {
        let mut storage = BytesStorage::default();
        let handle = storage.allocate_bytes(16).unwrap();
        let mut recorder = GraphRecorder::new();

        recorder.record_write(Bytes::from_bytes_vec(Vec::new()), storage.get(&handle));
        let graph = recorder
            .seal(
                Vec::new(),
                SharedMemoryBindings::default(),
                Vec::new(),
                Vec::new(),
            )
            .expect("sealing should succeed");

        assert!(graph.tasks.is_empty());
        storage.deallocate(handle.id);
    }

    #[test]
    fn record_write_preserves_order_and_empties_recorder_on_seal() {
        let mut storage = BytesStorage::default();
        let handle = storage.allocate_bytes(16).unwrap();
        let mut recorder = GraphRecorder::new();

        recorder.record_write(Bytes::from_bytes_vec(vec![1, 2]), storage.get(&handle));
        recorder.record_write(Bytes::from_bytes_vec(vec![3, 4, 5]), storage.get(&handle));

        let graph = recorder
            .seal(
                Vec::new(),
                SharedMemoryBindings::default(),
                Vec::new(),
                Vec::new(),
            )
            .expect("sealing should succeed");
        assert_eq!(graph.tasks.len(), 2);

        let second = recorder
            .seal(
                Vec::new(),
                SharedMemoryBindings::default(),
                Vec::new(),
                Vec::new(),
            )
            .expect("sealing a drained recorder should succeed");
        assert!(second.tasks.is_empty());
        storage.deallocate(handle.id);
    }

    #[test]
    fn discard_empties_recorded_tasks() {
        let mut storage = BytesStorage::default();
        let handle = storage.allocate_bytes(16).unwrap();
        let mut recorder = GraphRecorder::new();

        recorder.record_write(Bytes::from_bytes_vec(vec![9]), storage.get(&handle));
        recorder.discard();
        let graph = recorder
            .seal(
                Vec::new(),
                SharedMemoryBindings::default(),
                Vec::new(),
                Vec::new(),
            )
            .expect("sealing after discard should succeed");
        assert!(graph.tasks.is_empty());
        storage.deallocate(handle.id);
    }
}
