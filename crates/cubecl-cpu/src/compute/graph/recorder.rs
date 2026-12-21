//! Recording CPU launches and writes into a replayable [`CpuGraph`].

use std::sync::Arc;

use cubecl_common::bytes::Bytes;
use cubecl_core::server::{BufferBinding, ServerError};
use cubecl_llvm::{PlironData, SharedMemories};
use cubecl_server::{
    memory_management::{ManagedMemoryBinding, PageGuard, SharedMemoryBindings},
    storage::{BytesResource, BytesStorage},
};

use super::{
    CpuGraph, PendingRecordedKernel, RecordedCount, ReplayKernel, ReplayTask, SharedScratchLayout,
    scratch::{SharedScratch, fill_shared_memory_ptrs},
    types::PendingRecordedTask,
};

/// Records launches and host writes during one stream's capture window and seals them into a
/// [`CpuGraph`].
///
/// # Guarantees
///
/// - Empty static dispatches and zero-length writes are omitted.
/// - [`seal`](Self::seal) empties the recorder in place whether it succeeds or fails, allocates at
///   most one [`SharedScratch`] sized to the largest recorded kernel's shared-memory span, and
///   preserves recording order.
/// - [`discard`](Self::discard) empties the recorder in place.
///
/// # Safety
///
/// Every raw pointer in a recorded [`PendingRecordedKernel`] and every [`BytesResource`] in a
/// recorded write must point into memory whose page address stays frozen until [`seal`](Self::seal)
/// attaches its [`PageGuard`]s.
#[derive(Debug, Default)]
pub struct GraphRecorder {
    /// Operations captured in the current window. Arrival Usage: appended while recording and
    /// drained in place on seal or discard.
    tasks: Vec<PendingRecordedTask>,
}

impl GraphRecorder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends `kernel`, omitting static dispatches with any zero dimension.
    ///
    /// # Safety
    ///
    /// Every pointer in `kernel.buffer_ptrs` and any dynamic count resource must remain at a fixed
    /// address until [`seal`](Self::seal) guards its page.
    pub unsafe fn record_execute(&mut self, kernel: PendingRecordedKernel) {
        if kernel.count.is_empty_static() {
            return;
        }
        self.tasks.push(PendingRecordedTask::Execute(kernel));
    }

    /// Appends a detached host-to-device write, omitting zero-length payloads.
    ///
    /// # Safety
    ///
    /// `target` must remain at a fixed address until [`seal`](Self::seal) guards its page, and
    /// `data` must not alias mutable storage backing `target`.
    pub unsafe fn record_write(&mut self, data: Bytes, target: BytesResource) {
        if data.is_empty() {
            return;
        }
        self.tasks.push(PendingRecordedTask::Write { data, target });
    }

    /// Drops every recorded operation without sealing.
    pub fn discard(&mut self) {
        self.tasks.clear();
    }

    /// Finalizes shared-memory scratch and builds a [`CpuGraph`] holding `guards`,
    /// `retained_shared`, `retained_outputs`, and `written`.
    ///
    /// # Errors
    ///
    /// Returns an error when allocating shared-memory scratch fails.
    pub fn seal(
        &mut self,
        guards: Vec<PageGuard>,
        retained_shared: SharedMemoryBindings,
        retained_outputs: Vec<ManagedMemoryBinding>,
        written: Vec<BufferBinding>,
    ) -> Result<CpuGraph, ServerError> {
        let scratch = self
            .allocate_scratch()
            .inspect_err(|_| self.tasks.clear())?;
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
    /// or `Ok(None)` when no recorded kernel requires non-zero shared memory.
    fn allocate_scratch(&self) -> Result<Option<Arc<SharedScratch>>, ServerError> {
        let layout = self.scratch_layout();
        if layout.size_bytes == 0 {
            return Ok(None);
        }
        Ok(Some(Arc::new(SharedScratch::allocate(
            layout.size_bytes,
            layout.align_bytes,
        )?)))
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
    shared_memories: &SharedMemories,
    scratch: Option<&Arc<SharedScratch>>,
    buffer_ptrs: &mut Vec<*mut core::ffi::c_void>,
) -> Vec<Box<dyn std::any::Any + Send>> {
    if shared_memories.blocks.is_empty() {
        return Vec::new();
    }
    let layout = SharedScratchLayout::for_blocks(&shared_memories.blocks);
    if layout.size_bytes == 0 {
        let align = layout.align_bytes.max(BytesStorage::ALIGNMENT);
        fill_shared_memory_ptrs(
            &shared_memories.blocks,
            shared_memories.base,
            core::ptr::without_provenance_mut(align),
            buffer_ptrs,
        );
        return Vec::new();
    }
    let scratch =
        scratch.expect("a graph with non-empty shared-memory blocks should allocate scratch");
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
    use cubecl_llvm::SharedMemoryBlock;
    use cubecl_server::storage::{BytesStorage, StorageAllocator};

    fn seal_empty_pins(recorder: &mut GraphRecorder) -> CpuGraph {
        recorder
            .seal(
                Vec::new(),
                SharedMemoryBindings::default(),
                Vec::new(),
                Vec::new(),
            )
            .expect("sealing should succeed")
    }

    #[test]
    fn seal_empty_recording_produces_empty_graph() {
        let mut recorder = GraphRecorder::new();
        let graph = seal_empty_pins(&mut recorder);
        assert!(graph.tasks.is_empty());
    }

    #[test]
    fn record_write_skips_empty_payload() {
        let mut storage = BytesStorage::default();
        let handle = storage.allocate_bytes(16).unwrap();
        let mut recorder = GraphRecorder::new();

        // SAFETY: `handle` stays live for the test and payload is detached.
        unsafe {
            recorder.record_write(Bytes::from_bytes_vec(Vec::new()), storage.get(&handle));
        }
        let graph = seal_empty_pins(&mut recorder);

        assert!(graph.tasks.is_empty());
        storage.deallocate(handle.id);
    }

    #[test]
    fn record_write_preserves_payload_order() {
        let mut storage = BytesStorage::default();
        let handle = storage.allocate_bytes(16).unwrap();
        let mut recorder = GraphRecorder::new();

        // SAFETY: `handle` stays live for the test and payloads are detached.
        unsafe {
            recorder.record_write(Bytes::from_bytes_vec(vec![1, 2]), storage.get(&handle));
            recorder.record_write(Bytes::from_bytes_vec(vec![3, 4, 5]), storage.get(&handle));
        }

        let graph = seal_empty_pins(&mut recorder);
        let payloads: Vec<&[u8]> = graph
            .tasks
            .iter()
            .map(|task| match task {
                ReplayTask::Write { data, .. } => &**data,
                ReplayTask::Execute(_) => unreachable!("only writes were recorded"),
            })
            .collect();
        assert_eq!(payloads, vec![&[1, 2][..], &[3, 4, 5][..]]);
        storage.deallocate(handle.id);
    }

    #[test]
    fn seal_empties_recorder() {
        let mut storage = BytesStorage::default();
        let handle = storage.allocate_bytes(16).unwrap();
        let mut recorder = GraphRecorder::new();

        // SAFETY: `handle` stays live for the test and payload is detached.
        unsafe {
            recorder.record_write(Bytes::from_bytes_vec(vec![7]), storage.get(&handle));
        }
        let _ = seal_empty_pins(&mut recorder);

        let second = seal_empty_pins(&mut recorder);
        assert!(second.tasks.is_empty());
        storage.deallocate(handle.id);
    }

    #[test]
    fn discard_empties_recorded_tasks() {
        let mut storage = BytesStorage::default();
        let handle = storage.allocate_bytes(16).unwrap();
        let mut recorder = GraphRecorder::new();

        // SAFETY: `handle` stays live for the test and payload is detached.
        unsafe {
            recorder.record_write(Bytes::from_bytes_vec(vec![9]), storage.get(&handle));
        }
        recorder.discard();
        let graph = seal_empty_pins(&mut recorder);
        assert!(graph.tasks.is_empty());
        storage.deallocate(handle.id);
    }

    #[test]
    fn attach_shared_scratch_handles_zero_sized_blocks_without_allocation() {
        let shared = SharedMemories {
            base: 1,
            blocks: vec![SharedMemoryBlock {
                size: 0,
                align: 128,
            }],
        };
        let mut ptrs = Vec::new();
        let keepalive = attach_shared_scratch(&shared, None, &mut ptrs);

        assert!(keepalive.is_empty());
        assert_eq!(ptrs.len(), 2);
        assert!(ptrs[0].is_null());
        assert!(!ptrs[1].is_null());
        assert_eq!(ptrs[1] as usize % 128, 0);
    }
}
