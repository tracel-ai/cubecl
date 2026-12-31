use cubecl_core::CubeDim;
use cubecl_server::memory_management::PageUpdate;
use cubecl_server::{
    memory_management::{ErrorGraph, MemoryManagement},
    storage::BytesStorage,
};
use std::sync::{Arc, OnceLock};

use cubecl_llvm::{CubeState, PlironData, PlironEngine, SharedMemories};

use crate::compute::{
    schedule::BindingsResource,
    threadpool::{
        completion_counter::LaunchProgress,
        compute_task::ComputeTask,
        scheduler::{Scheduler, SchedulerVariant},
    },
};

pub mod completion_counter;
pub mod compute_task;
pub mod scheduler;

trait ThreadTask {
    fn is_ready(&self) -> bool;
}

static INSTANCE: OnceLock<spin::Mutex<Threadpool>> = OnceLock::new();

/// The kernel runner is responsible to manage shared memory as well as threads to execute kernels.
///
/// A single kernel runner is currently used for all kernels.
/// To register work, you have to use the execution queue.
pub struct Threadpool {
    scheduler: Scheduler,
}

/// How the cube grid of a launch is split across tasks: one task per (chunk,
/// unit) pair, each task looping its chunk's cube box in compiled code.
pub struct LaunchPlan {
    /// Cube boxes, one per chunk, as interleaved x/y/z begin/end pairs.
    pub boxes: Vec<[u32; 6]>,
}

impl LaunchPlan {
    /// The number of tasks this plan dispatches for `cube_dim`.
    pub fn tasks(&self, cube_dim: CubeDim) -> u64 {
        self.boxes.len() as u64 * cube_dim.num_elems() as u64
    }
}

/// Waves of tasks per worker the plan aims for when the cube's units alone
/// would leave workers idle: enough to balance load and ride out scheduling
/// jitter, few enough that per-task overhead stays minor next to the work each
/// task loops over. When the units already saturate the pool, one chunk per
/// launch matches the undistributed behavior exactly.
const TARGET_WAVES: u64 = 4;

/// Chunks a launch of `cubes` cubes with `units` units per cube plans for on
/// `workers` workers. Pure: growing the pool for barrier kernels does not
/// change the result, since with fewer workers than units the formula already
/// yields one chunk either way.
pub(crate) fn chunk_count(cubes: u64, units: u64, workers: u64) -> usize {
    if cubes == 0 {
        return 0;
    }
    let waves = if units >= workers { 1 } else { TARGET_WAVES };
    let wanted = (workers * waves).div_ceil(units.max(1)).max(1);
    wanted.min(cubes) as usize
}

impl Threadpool {
    /// Resolves the global execution queue instance.
    pub fn get() -> &'static spin::Mutex<Self> {
        INSTANCE.get_or_init(|| spin::Mutex::new(Self::init()))
    }

    /// The workers tasks can be dispatched to.
    pub fn worker_count(&self) -> usize {
        self.scheduler.worker_count()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_data(
        &mut self,
        pliron_engine: PlironEngine,
        bindings: BindingsResource,
        cube_dim: CubeDim,
        cube_count: [u32; 3],
        memory: &mut MemoryManagement<BytesStorage>,
        failures: &mut ErrorGraph,
        progress: &mut LaunchProgress,
    ) {
        let requirements = pliron_engine.requirements().clone();

        let BindingsResource { resources, info } = bindings;
        let mut buffer_ptrs: Vec<*mut std::ffi::c_void> = resources
            .iter()
            .map(|resource| {
                resource.resource().get_write_ptr_and_length().0 as *mut std::ffi::c_void
            })
            .collect();
        // Pin the resources for the launch's lifetime (see
        // `SharedData::keepalive`).
        let keepalive: Vec<Box<dyn std::any::Any + Send>> = resources
            .into_iter()
            .map(|resource| Box::new(resource) as Box<dyn std::any::Any + Send>)
            .collect();

        let plan = self.plan(&pliron_engine, cube_dim, cube_count);
        let shared_memories = &requirements.shared_memories;
        let table_end = shared_memories.base + shared_memories.blocks.len();
        if buffer_ptrs.len() < table_end {
            buffer_ptrs.resize(table_end, core::ptr::null_mut());
        }
        let block_ptrs =
            reserve_shared_memories(memory, failures, shared_memories, plan.boxes.len());
        let cube_state = CubeState::new(
            &buffer_ptrs,
            plan.boxes.len(),
            shared_memories.blocks.len(),
            |chunk, table| {
                for (slot, _) in shared_memories.blocks.iter().enumerate() {
                    table[shared_memories.base + slot] =
                        block_ptrs[chunk * shared_memories.blocks.len() + slot];
                }
            },
            Vec::new(),
        );
        let base_data = PlironData::new(buffer_ptrs, info.data, cube_count, keepalive, cube_state);

        // SAFETY: `keepalive` owns every `ManagedResource` referenced by `buffer_ptrs`, and
        // shared-memory launches drained the stream before reserving from `memory`.
        unsafe { self.dispatch(&pliron_engine, &base_data, cube_dim, &plan, progress) };
    }

    /// Splits the launch's cube grid into chunk boxes and grows the worker pool
    /// for barrier kernels, so the plan reflects the pool it will dispatch to.
    pub fn plan(
        &mut self,
        pliron_engine: &PlironEngine,
        cube_dim: CubeDim,
        cube_count: [u32; 3],
    ) -> LaunchPlan {
        // A cube barrier only completes if every unit of the cube is running, so such a kernel
        // needs as many workers as the cube has units.
        if pliron_engine.requirements().needs_parallelism {
            self.scheduler.ensure_workers(cube_dim.num_elems() as usize);
        }

        let cubes = cube_count
            .iter()
            .fold(1u64, |cubes, &dim| cubes.saturating_mul(dim as u64));
        let units = cube_dim.num_elems() as u64;
        let workers = self.scheduler.worker_count() as u64;
        let chunks = chunk_count(cubes, units, workers);
        LaunchPlan {
            boxes: plan_boxes(cube_count, chunks),
        }
    }
}

/// Splits the cube grid into `chunks` boxes by cutting the largest dimension
/// into balanced slabs, so every box is a plain nonempty x/y/z range the
/// kernel loops without division. With one chunk the single box is the whole
/// grid.
fn plan_boxes(cube_count: [u32; 3], chunks: usize) -> Vec<[u32; 6]> {
    if chunks == 0 {
        return Vec::new();
    }
    let axis = (0..3).max_by_key(|&axis| cube_count[axis]).unwrap();
    let axis_len = cube_count[axis] as u64;
    let chunks = (chunks as u64).min(axis_len.max(1));
    (0..chunks)
        .map(|chunk| {
            // Interleaved x/y/z begin/end pairs, as the kernel reads them.
            let mut cube_box = [0u32; 6];
            for axis in 0..3 {
                cube_box[2 * axis] = 0;
                cube_box[2 * axis + 1] = cube_count[axis];
            }
            // Widened so chunk * axis_len cannot overflow. With chunks <=
            // axis_len every box is nonempty and box sizes differ by at most
            // one cube.
            let begin = (chunk * axis_len / chunks) as u32;
            let end = ((chunk + 1) * axis_len / chunks) as u32;
            cube_box[2 * axis] = begin;
            cube_box[2 * axis + 1] = end;
            cube_box
        })
        .collect()
}

impl Threadpool {
    fn init() -> Self {
        let scheduler = Scheduler::new(SchedulerVariant::Dispatcher);

        Self { scheduler }
    }

    /// Dispatches a pre-built launch as one task per (chunk, unit) pair,
    /// ordered on `progress`. Tasks are issued chunk-major so that the units
    /// of one chunk occupy consecutive task indices.
    ///
    /// # Guarantees
    ///
    /// Orders all dispatched tasks after prior work on `progress`; the plan
    /// grew the pool beforehand when the kernel requires cube-wide parallelism.
    ///
    /// # Safety
    ///
    /// Every pointer in `base_data.shared.buffer_ptrs` and `base_data.cube_state` must remain
    /// valid and free of unsynchronized aliasing until `progress` completes all tasks issued by
    /// this call, and `base_data.cube_state` must be sized for at least `plan.boxes.len()`
    /// chunks.
    pub(crate) unsafe fn dispatch(
        &mut self,
        pliron_engine: &PlironEngine,
        base_data: &PlironData,
        cube_dim: CubeDim,
        plan: &LaunchPlan,
        progress: &mut LaunchProgress,
    ) {
        let next_counter_step = progress.issue(plan.tasks(cube_dim));
        let mut i = 0;
        for (chunk, cube_box) in plan.boxes.iter().enumerate() {
            for unit_pos_x in 0..cube_dim.x {
                for unit_pos_y in 0..cube_dim.y {
                    for unit_pos_z in 0..cube_dim.z {
                        let pliron_engine = pliron_engine.clone();
                        let mut pliron_data = base_data.clone();
                        pliron_data.chunk = chunk;
                        pliron_data.set_box(*cube_box);
                        pliron_data.set_unit_pos([unit_pos_x, unit_pos_y, unit_pos_z]);

                        let completion = Arc::clone(progress.counter());
                        let compute_task = ComputeTask {
                            pliron_engine,
                            pliron_data: Some(pliron_data),
                            next_counter_step,
                            completion,
                        };
                        self.scheduler.send(i, compute_task);
                        i += 1;
                    }
                }
            }
        }
        debug_assert_eq!(i as u64, plan.tasks(cube_dim));
    }
}

/// Reserves the shared memory of every chunk of a launch out of the stream's
/// dedicated pool, returning each (chunk, block) base pointer in chunk-major
/// order. Blocks requiring more than the pool's SIMD alignment are
/// over-reserved and their bases rounded up.
///
/// The reservations are released right away: shared-memory launches never
/// overlap — the stream drains before enqueuing one (see
/// `CpuStream::enqueue_task`).
fn reserve_shared_memories(
    memory: &mut MemoryManagement<BytesStorage>,
    failures: &mut ErrorGraph,
    shared_memories: &SharedMemories,
    chunks: usize,
) -> Vec<*mut std::ffi::c_void> {
    let blocks = &shared_memories.blocks;
    let mut ptrs = Vec::with_capacity(chunks * blocks.len());
    // The handles are held until every block is reserved: releasing one right
    // away would let the pool hand the same memory out to the next block.
    let mut handles = Vec::with_capacity(chunks * blocks.len());

    for _ in 0..chunks {
        for block in blocks {
            let padding = if block.align > BytesStorage::ALIGNMENT {
                block.align - 1
            } else {
                0
            };
            let handle = memory
                .reserve((block.size + padding) as u64, PageUpdate::Allow, failures)
                .expect("Failed to reserve the shared memory of the launch");
            let reserved = memory
                .get_resource(handle.to_binding(), None, None)
                .expect("Failed to resolve the shared memory of the launch");
            handles.push(handle);

            let (ptr, _) = reserved.get_write_ptr_and_length();
            let ptr = ptr.wrapping_add(ptr.align_offset(block.align));
            ptrs.push(ptr as *mut std::ffi::c_void);
        }
    }
    ptrs
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The cut axis of `cube_count` and each planned box's begin/end on it.
    fn cut_ranges(cube_count: [u32; 3], chunks: usize) -> (usize, Vec<(u32, u32)>) {
        let axis = (0..3).max_by_key(|&axis| cube_count[axis]).unwrap();
        let ranges = plan_boxes(cube_count, chunks)
            .iter()
            .map(|b| (b[2 * axis], b[2 * axis + 1]))
            .collect();
        (axis, ranges)
    }

    #[test]
    fn plan_boxes_tiles_the_grid_with_nonempty_balanced_boxes() {
        for cube_count in [
            [65, 1, 1],
            [7, 1, 1],
            [2, 2, 2],
            [5, 3, 1],
            [1, 1, 1],
            [128, 1, 1],
        ] {
            let axis_len = cube_count.iter().copied().max().unwrap() as u64;
            for chunks in 1..=(axis_len as usize + 2) {
                let clamped = chunks.min(axis_len.max(1) as usize);
                let (axis, ranges) = cut_ranges(cube_count, chunks);
                assert_eq!(
                    ranges.len(),
                    clamped,
                    "count={cube_count:?} chunks={chunks}"
                );
                // Every other axis spans the whole grid.
                for b in plan_boxes(cube_count, chunks) {
                    for other in 0..3 {
                        if other != axis {
                            assert_eq!((b[2 * other], b[2 * other + 1]), (0, cube_count[other]));
                        }
                    }
                }
                // Boxes tile [0, axis_len) contiguously, each nonempty.
                assert_eq!(ranges[0].0, 0);
                assert_eq!(ranges.last().unwrap().1, axis_len as u32);
                for pair in ranges.windows(2) {
                    assert_eq!(pair[0].1, pair[1].0, "gap at {pair:?}");
                }
                let mut sizes = Vec::new();
                for &(begin, end) in &ranges {
                    assert!(begin < end, "empty box {begin}..{end}");
                    sizes.push(end - begin);
                }
                // Balanced: box sizes differ by at most one cube.
                let min = *sizes.iter().min().unwrap();
                let max = *sizes.iter().max().unwrap();
                assert!(max - min <= 1, "unbalanced {sizes:?}");
            }
        }
    }

    #[test]
    fn plan_boxes_clamps_chunks_to_the_cut_axis() {
        let (_, ranges) = cut_ranges([2, 2, 2], 8);
        assert_eq!(ranges, vec![(0, 1), (1, 2)]);
    }

    #[test]
    fn chunk_count_scales_with_workers_until_units_saturate() {
        assert_eq!(chunk_count(0, 4, 128), 0);
        // Units alone saturate the pool: one chunk, however few the workers.
        assert_eq!(chunk_count(256, 4, 4), 1);
        assert_eq!(chunk_count(256, 4, 2), 1);
        // Idle workers get waves of chunks, capped by the cube count.
        assert_eq!(chunk_count(256, 4, 128), 128);
        assert_eq!(chunk_count(256, 1, 128), 256);
        assert_eq!(chunk_count(3, 1, 128), 3);
        // Growing the pool up to the unit count (barrier kernels) changes nothing.
        assert_eq!(chunk_count(256, 256, 128), chunk_count(256, 256, 256));
        assert_eq!(chunk_count(256, 256, 128), 1);
    }
}
