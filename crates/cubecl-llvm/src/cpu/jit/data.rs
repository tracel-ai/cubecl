use crate::cpu::synchronization::SYNC_CUBE_STATE_LEN;
use std::{
    ffi::c_void,
    sync::{Arc, atomic::AtomicU32},
};

/// Resources shared by every task of a launch.
#[derive(Default)]
pub struct SharedData {
    /// Template pointer table: buffer slots, then the shared-memory slots of
    /// the first chunk. Tasks read their own chunk's table out of
    /// [`CubeState`]; this template is what chunk tables are copied from.
    pub buffer_ptrs: Vec<*mut c_void>,
    pub metadata: Vec<u64>,
    /// Keeps buffer storage alive until the launch completes.
    pub keepalive: Vec<Box<dyn std::any::Any + Send>>,
}

/// SAFETY: Buffer and shared memory storage outlive the launch, and `keepalive`
/// contents are only dropped, never accessed concurrently.
unsafe impl Send for SharedData {}
unsafe impl Sync for SharedData {}

/// Per-chunk state of a launch: the pointer table and barrier counters each
/// chunk's tasks read, sized for the launch's chunk count.
///
/// A task indexes this state by its chunk, so chunks make progress
/// concurrently without sharing shared memory or barrier counters. Within a
/// chunk the units iterate the chunk's cubes in lockstep, so one shared-memory
/// region and one counter pair per chunk are sound.
#[derive(Default)]
pub struct CubeState {
    /// Flat pointer tables. When the kernel declares shared memory there is one
    /// table per chunk (`table_stride == table_len`); otherwise every chunk
    /// reads the single shared table (`table_stride == 0`).
    pub tables: Vec<*mut c_void>,
    pub table_len: usize,
    pub table_stride: usize,
    /// Barrier counters, [`SYNC_CUBE_STATE_LEN`] per chunk, indexed by chunk.
    /// Kernels without a cube barrier never read them.
    pub sync_cube_state: Vec<AtomicU32>,
    /// Chunks this state is sized for.
    pub chunks: usize,
    /// Keeps per-chunk shared memory storage alive until the launch completes.
    pub keepalive: Vec<Box<dyn std::any::Any + Send>>,
}

/// SAFETY: Table pointers refer to storage kept alive by `keepalive` (and the
/// launch's [`SharedData`]); barrier counters are atomic, and `keepalive`
/// contents are only dropped, never accessed concurrently.
unsafe impl Send for CubeState {}
unsafe impl Sync for CubeState {}

impl CubeState {
    /// Builds the per-chunk state of a launch from its template table.
    ///
    /// `shmem_slots` is the number of shared-memory slots at the end of each
    /// table; when it is non-zero and `chunks` is non-zero, `fill_shmem` is
    /// called once per chunk to overwrite those slots in that chunk's table
    /// copy.
    pub fn new(
        template: &[*mut c_void],
        chunks: usize,
        shmem_slots: usize,
        mut fill_shmem: impl FnMut(usize, &mut [*mut c_void]),
        keepalive: Vec<Box<dyn std::any::Any + Send>>,
    ) -> Self {
        let table_len = template.len();
        let per_chunk = shmem_slots > 0 && chunks > 0;
        let mut tables = Vec::with_capacity(if per_chunk {
            chunks * table_len
        } else {
            table_len
        });
        if per_chunk {
            for chunk in 0..chunks {
                let start = tables.len();
                tables.extend_from_slice(template);
                fill_shmem(chunk, &mut tables[start..]);
            }
        } else {
            tables.extend_from_slice(template);
        }
        Self {
            tables,
            table_len,
            table_stride: if per_chunk { table_len } else { 0 },
            sync_cube_state: (0..chunks.max(1) * SYNC_CUBE_STATE_LEN)
                .map(|_| AtomicU32::new(0))
                .collect(),
            chunks,
            keepalive,
        }
    }
}

/// Per-task kernel arguments. Builtin order: cube count x/y/z, unit position
/// x/y/z, then the chunk's cube box as x/y/z begin/end pairs.
#[derive(Clone, Default)]
pub struct PlironData {
    pub shared: Arc<SharedData>,
    pub cube_state: Arc<CubeState>,
    pub builtins: [u32; 12],
    /// The chunk this task runs, indexing [`CubeState`].
    pub chunk: usize,
}

impl PlironData {
    pub fn new(
        buffer_ptrs: Vec<*mut c_void>,
        metadata: Vec<u64>,
        cube_count: [u32; 3],
        keepalive: Vec<Box<dyn std::any::Any + Send>>,
        cube_state: CubeState,
    ) -> Self {
        Self {
            shared: Arc::new(SharedData {
                buffer_ptrs,
                metadata,
                keepalive,
            }),
            cube_state: Arc::new(cube_state),
            builtins: [
                cube_count[0],
                cube_count[1],
                cube_count[2],
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            ],
            chunk: 0,
        }
    }

    pub fn set_unit_pos(&mut self, unit_pos: [u32; 3]) {
        self.builtins[3] = unit_pos[0];
        self.builtins[4] = unit_pos[1];
        self.builtins[5] = unit_pos[2];
    }

    /// Sets the cube box this task loops: x begin/end, y begin/end, z begin/end.
    pub fn set_box(&mut self, cube_box: [u32; 6]) {
        self.builtins[6..12].copy_from_slice(&cube_box);
    }
}
