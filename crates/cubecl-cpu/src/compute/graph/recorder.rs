//! Recording CPU launches and writes into a replayable [`CpuGraph`].

use std::sync::Arc;

use cubecl_common::bytes::Bytes;
use cubecl_core::server::{BufferBinding, ServerError};
use cubecl_llvm::{CubeState, PlironData};
use cubecl_server::{
    memory_management::{ManagedMemoryBinding, PageGuard, SharedMemoryBindings},
    storage::{BytesResource, BytesStorage},
};

use super::{
    CpuGraph, PendingRecordedKernel, RecordedCount, ReplayKernel, ReplayTask, SharedScratchLayout,
    scratch::{SharedScratch, cube_region_stride, fill_shared_memory_ptrs},
    types::PendingRecordedTask,
};
use crate::compute::threadpool::chunk_count;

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
    /// `retained_shared`, `retained_outputs`, and `written`. `workers` is the pool's
    /// current worker count, used to size shared-memory state for the chunks a
    /// replay plans rather than for the whole cube count.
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
        workers: usize,
    ) -> Result<CpuGraph, ServerError> {
        let scratch = self
            .allocate_scratch(workers)
            .inspect_err(|_| self.tasks.clear())?;
        let tasks = self
            .tasks
            .drain(..)
            .map(|task| finalize_task(task, scratch.as_ref(), workers))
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
    fn allocate_scratch(&self, workers: usize) -> Result<Option<Arc<SharedScratch>>, ServerError> {
        let layout = self.scratch_layout(workers);
        if layout.size_bytes == 0 {
            return Ok(None);
        }
        Ok(Some(Arc::new(SharedScratch::allocate(
            layout.size_bytes,
            layout.align_bytes,
        )?)))
    }

    /// Maximum shared-memory layout across all recorded kernels.
    fn scratch_layout(&self, workers: usize) -> SharedScratchLayout {
        self.tasks
            .iter()
            .filter_map(|task| kernel_scratch_layout(task, workers))
            .fold(SharedScratchLayout::default(), SharedScratchLayout::union)
    }
}

fn kernel_scratch_layout(
    task: &PendingRecordedTask,
    workers: usize,
) -> Option<SharedScratchLayout> {
    match task {
        PendingRecordedTask::Execute(kernel) => {
            let blocks = &kernel.pliron_engine.requirements().shared_memories.blocks;
            // Dynamic counts rebuild their chunk state at replay, so only static
            // counts size the graph's shared scratch here. Sizing for the chunks
            // the current pool plans keeps capture small on large grids; a replay
            // that plans more chunks rebuilds the state (see
            // `CpuStream::replay_kernel`).
            let RecordedCount::Static(dims) = &kernel.count else {
                return None;
            };
            let cubes = dims
                .iter()
                .fold(1u64, |cubes, &dim| cubes.saturating_mul(dim as u64));
            let chunks = chunk_count(cubes, kernel.cube_dim.num_elems() as u64, workers as u64);
            let layout = SharedScratchLayout::for_blocks(blocks);
            Some(SharedScratchLayout {
                size_bytes: chunks * cube_region_stride(blocks),
                align_bytes: layout.align_bytes,
            })
        }
        PendingRecordedTask::Write { .. } => None,
    }
}

fn finalize_task(
    task: PendingRecordedTask,
    scratch: Option<&Arc<SharedScratch>>,
    workers: usize,
) -> ReplayTask {
    match task {
        PendingRecordedTask::Execute(kernel) => {
            ReplayTask::Execute(finalize_kernel(kernel, scratch, workers))
        }
        PendingRecordedTask::Write { data, target } => ReplayTask::Write { data, target },
    }
}

fn finalize_kernel(
    kernel: PendingRecordedKernel,
    scratch: Option<&Arc<SharedScratch>>,
    workers: usize,
) -> ReplayKernel {
    let shared_memories = &kernel.pliron_engine.requirements().shared_memories;
    let initial_count = match kernel.count {
        RecordedCount::Static(dims) => dims,
        RecordedCount::Dynamic(_) => [0, 0, 0],
    };
    let cubes = initial_count
        .iter()
        .fold(1u64, |cubes, &dim| cubes.saturating_mul(dim as u64));

    // Template table: buffer slots, then the shared-memory slots.
    let mut buffer_ptrs = kernel.buffer_ptrs;
    let table_end = shared_memories.base + shared_memories.blocks.len();
    if buffer_ptrs.len() < table_end {
        buffer_ptrs.resize(table_end, core::ptr::null_mut());
    }

    // Size the chunk state for the chunks the current pool plans, not the
    // whole cube count: a replay that plans more chunks rebuilds the state
    // (see `CpuStream::replay_kernel`), and dynamic counts, whose initial
    // count is zero, rebuild at every replay.
    let chunks = chunk_count(cubes, kernel.cube_dim.num_elems() as u64, workers as u64);
    let blocks = &shared_memories.blocks;
    let base = shared_memories.base;
    let mut keepalive: Vec<Box<dyn std::any::Any + Send>> = Vec::new();
    let mut region_base = core::ptr::null_mut::<u8>();
    let mut region_stride = 0usize;
    if chunks > 0 && !blocks.is_empty() {
        let layout = SharedScratchLayout::for_blocks(blocks);
        region_stride = cube_region_stride(blocks);
        region_base = if layout.size_bytes == 0 {
            core::ptr::without_provenance_mut(layout.align_bytes.max(BytesStorage::ALIGNMENT))
        } else {
            let scratch = scratch
                .expect("a graph with non-empty shared-memory blocks should allocate scratch");
            keepalive.push(Box::new(Arc::clone(scratch)) as Box<dyn std::any::Any + Send>);
            scratch.as_ptr()
        };
    }

    let cube_state = CubeState::new(
        &buffer_ptrs,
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

    let data = PlironData::new(
        buffer_ptrs,
        kernel.metadata,
        initial_count,
        Vec::new(),
        cube_state,
    );
    ReplayKernel {
        pliron_engine: kernel.pliron_engine,
        data,
        cube_dim: kernel.cube_dim,
        count: kernel.count,
    }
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
                1,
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
    fn zero_sized_blocks_need_no_scratch_allocation() {
        let blocks = [SharedMemoryBlock {
            size: 0,
            align: 128,
        }];
        let layout = SharedScratchLayout::for_blocks(&blocks);
        assert_eq!(layout.size_bytes, 0);
        // Zero-sized blocks share one aligned dummy base: no cube region bytes.
        assert_eq!(cube_region_stride(&blocks), 0);
        let dummy = core::ptr::without_provenance_mut::<u8>(
            layout.align_bytes.max(BytesStorage::ALIGNMENT),
        );

        let template = vec![core::ptr::null_mut(); 2];
        let state = CubeState::new(
            &template,
            3,
            blocks.len(),
            |cube, table| {
                fill_shared_memory_ptrs(
                    &blocks,
                    1,
                    dummy.wrapping_add(cube * cube_region_stride(&blocks)),
                    table,
                );
            },
            Vec::new(),
        );

        assert_eq!(state.chunks, 3);
        assert_eq!(state.table_stride, state.table_len);
        for cube in 0..3 {
            let table = &state.tables[cube * state.table_stride..][..state.table_len];
            assert!(table[0].is_null());
            assert!(!table[1].is_null());
            assert_eq!(table[1] as usize % 128, 0);
        }
    }
}
