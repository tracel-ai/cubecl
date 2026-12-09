//! Data types for recorded and sealed CPU software graphs.

use core::ffi::c_void;
use cubecl_common::bytes::Bytes;
use cubecl_core::{
    CubeDim,
    server::{BufferBinding, IoError},
};
use cubecl_environment::backtrace::BackTrace;
use cubecl_llvm::{PlironData, PlironEngine, SharedMemoryBlock};
use cubecl_server::{
    memory_management::{ManagedMemoryBinding, PageGuard, SharedMemoryBindings},
    storage::{BytesResource, BytesStorage},
};

/// Minimum number of bytes required to store a dynamic `[u32; 3]` cube count.
pub const CUBE_COUNT_BYTES: usize = 3 * core::mem::size_of::<u32>();

/// Grid dimensions of a recorded kernel launch.
#[derive(Debug)]
pub enum RecordedCount {
    /// Fixed `[x, y, z]` cube count known at record time.
    Static([u32; 3]),
    /// Indirect cube count read from guarded host memory at replay time.
    Dynamic(BytesResource),
}

impl RecordedCount {
    /// Whether this is a static count with at least one zero dimension.
    pub fn is_empty_static(&self) -> bool {
        matches!(self, Self::Static([x, y, z]) if *x == 0 || *y == 0 || *z == 0)
    }

    /// Reads the static dimensions directly or decodes the dynamic dimensions from the resource.
    ///
    /// # Assumptions
    ///
    /// A [`RecordedCount::Dynamic`] resource spans at least [`CUBE_COUNT_BYTES`] readable bytes.
    pub fn read_dimensions(&self) -> [u32; 3] {
        match self {
            Self::Static(dims) => *dims,
            Self::Dynamic(resource) => decode_cube_count(resource.read())
                .expect("a recorded dynamic cube count should span at least 12 bytes"),
        }
    }
}

/// Decodes three native-endian `u32` cube-count dimensions from the start of `bytes`.
///
/// # Errors
///
/// Returns [`IoError::Unknown`] when `bytes` is shorter than [`CUBE_COUNT_BYTES`].
pub fn decode_cube_count(bytes: &[u8]) -> Result<[u32; 3], IoError> {
    let Some(header) = bytes.get(..CUBE_COUNT_BYTES) else {
        return Err(IoError::Unknown {
            description: format!(
                "dynamic cube count buffer holds {} bytes where it needs at least {CUBE_COUNT_BYTES}",
                bytes.len()
            ),
            backtrace: BackTrace::capture(),
        });
    };
    let read_dim = |offset: usize| {
        u32::from_ne_bytes(
            header[offset..offset + 4]
                .try_into()
                .expect("a cube count dimension should span 4 bytes"),
        )
    };
    Ok([read_dim(0), read_dim(4), read_dim(8)])
}

/// Packed byte size and alignment required by a kernel's shared-memory blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SharedScratchLayout {
    /// Total packed bytes needed for every block without overlap.
    pub size_bytes: usize,
    /// Alignment required for the scratch base pointer.
    pub align_bytes: usize,
}

impl SharedScratchLayout {
    /// Computes the packed layout for `blocks`, aligning the base to at least
    /// [`BytesStorage::ALIGNMENT`] whenever `blocks` is non-empty.
    pub fn for_blocks(blocks: &[SharedMemoryBlock]) -> Self {
        if blocks.is_empty() {
            return Self::default();
        }
        let mut size_bytes = 0usize;
        let mut align_bytes = BytesStorage::ALIGNMENT;
        for block in blocks {
            let align = block.align.max(1);
            align_bytes = align_bytes.max(align);
            size_bytes = size_bytes.next_multiple_of(align) + block.size;
        }
        Self {
            size_bytes,
            align_bytes,
        }
    }

    /// Returns a layout large and aligned enough for both `self` and `other`.
    pub fn union(self, other: Self) -> Self {
        Self {
            size_bytes: self.size_bytes.max(other.size_bytes),
            align_bytes: self.align_bytes.max(other.align_bytes),
        }
    }
}

/// One kernel launch recorded before shared-memory scratch pointers are finalized.
pub struct PendingRecordedKernel {
    /// Compiled JIT kernel to execute.
    pub pliron_engine: PlironEngine,
    /// Resolved raw pointers to each buffer binding (before shared-memory slots are filled).
    pub buffer_ptrs: Vec<*mut c_void>,
    /// Metadata words passed to the kernel.
    pub metadata: Vec<u64>,
    /// Unit dimensions per cube.
    pub cube_dim: CubeDim,
    /// Grid dimensions for the dispatch.
    pub count: RecordedCount,
}

// SAFETY: Every pointer in `buffer_ptrs` refers to memory whose address is frozen by `PageGuard`s
// or `SharedMemoryBindings` on the owning server actor thread.
unsafe impl Send for PendingRecordedKernel {}

impl core::fmt::Debug for PendingRecordedKernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PendingRecordedKernel")
            .field("buffers", &self.buffer_ptrs.len())
            .field("cube_dim", &self.cube_dim)
            .field("count", &self.count)
            .finish()
    }
}

/// One operation accumulated inside an open capture window before sealing.
#[derive(Debug)]
pub enum PendingRecordedTask {
    /// A recorded kernel launch.
    Execute(PendingRecordedKernel),
    /// A recorded host-to-device copy.
    Write {
        /// Bytes copied on every replay.
        data: Bytes,
        /// Guarded target resource written on every replay.
        target: BytesResource,
    },
}

/// One pre-resolved kernel dispatch ready for replay.
pub struct ReplayKernel {
    /// Compiled JIT kernel to execute.
    pub pliron_engine: PlironEngine,
    /// Pre-built kernel arguments with shared-memory pointers and `SharedScratch` keepalive wired.
    pub data: PlironData,
    /// Unit dimensions per cube.
    pub cube_dim: CubeDim,
    /// Grid dimensions for the dispatch.
    pub count: RecordedCount,
}

impl core::fmt::Debug for ReplayKernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ReplayKernel")
            .field("cube_dim", &self.cube_dim)
            .field("count", &self.count)
            .finish()
    }
}

/// One operation replayed by a sealed [`CpuGraph`].
#[derive(Debug)]
pub enum ReplayTask {
    /// A pre-resolved kernel dispatch.
    Execute(ReplayKernel),
    /// A host-to-device copy replayed in order.
    Write {
        /// Bytes copied into `target`.
        data: Bytes,
        /// Guarded destination buffer.
        target: BytesResource,
    },
}

/// A sealed CPU software graph and every resource pinned for its lifetime.
///
/// # Assumptions
///
/// Replayed only while caller-owned input and output handles remain live, and dropped only once
/// every in-flight replay on the threadpool has completed.
///
/// # Guarantees
///
/// Keeps every guarded page, cross-stream binding, and graph output allocation alive until drop,
/// and lists every buffer binding written by the recorded operations in `written`.
#[derive(Debug)]
pub struct CpuGraph {
    /// Operations to replay in recording order. Arrival Usage.
    pub tasks: Vec<ReplayTask>,
    /// Guards pinning every page the recorded operations reference. Arrival Usage.
    pub guards: Vec<PageGuard>,
    /// Cross-stream input bindings retained for the graph's lifetime.
    pub retained_shared: SharedMemoryBindings,
    /// Graph output allocations retained off the shared temporary room for the graph's lifetime.
    /// Arrival Usage.
    pub retained_outputs: Vec<ManagedMemoryBinding>,
    /// Buffers written by the recorded operations, deduplicated for replay write scopes.
    /// Arrival Usage.
    pub written: Vec<BufferBinding>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl_server::storage::{BytesStorage, StorageAllocator};

    #[test]
    fn recorded_count_identifies_empty_static_dimensions() {
        assert!(RecordedCount::Static([0, 1, 1]).is_empty_static());
        assert!(RecordedCount::Static([1, 0, 1]).is_empty_static());
        assert!(RecordedCount::Static([1, 1, 0]).is_empty_static());
        assert!(!RecordedCount::Static([2, 3, 4]).is_empty_static());
    }

    #[test]
    fn recorded_count_reads_static_dimensions() {
        assert_eq!(
            RecordedCount::Static([2, 3, 4]).read_dimensions(),
            [2, 3, 4]
        );
    }

    #[test]
    fn recorded_count_reads_dynamic_dimensions_from_bytes_resource() {
        let mut storage = BytesStorage::default();
        let handle = storage.allocate_bytes(CUBE_COUNT_BYTES as u64).unwrap();
        let mut resource = storage.get(&handle);
        let dims = [5u32, 7, 11];
        resource
            .write()
            .copy_from_slice(bytemuck::cast_slice(&dims));

        let count = RecordedCount::Dynamic(resource);
        assert!(!count.is_empty_static());
        assert_eq!(count.read_dimensions(), dims);

        storage.deallocate(handle.id);
    }

    #[test]
    fn decode_cube_count_rejects_short_slice() {
        assert!(decode_cube_count(&[0u8; 8]).is_err());
    }

    #[test]
    fn scratch_layout_empty_blocks_is_zero() {
        assert_eq!(
            SharedScratchLayout::for_blocks(&[]),
            SharedScratchLayout {
                size_bytes: 0,
                align_bytes: 0,
            }
        );
    }

    #[test]
    fn scratch_layout_packs_aligned_blocks_in_order() {
        let blocks = [
            SharedMemoryBlock { size: 12, align: 8 },
            SharedMemoryBlock {
                size: 40,
                align: 128,
            },
            SharedMemoryBlock {
                size: 16,
                align: 32,
            },
        ];
        assert_eq!(
            SharedScratchLayout::for_blocks(&blocks),
            SharedScratchLayout {
                size_bytes: 128 + 64 + 16,
                align_bytes: 128,
            }
        );
    }

    #[test]
    fn scratch_layout_union_takes_max_size_and_alignment() {
        let a = SharedScratchLayout {
            size_bytes: 100,
            align_bytes: 64,
        };
        let b = SharedScratchLayout {
            size_bytes: 40,
            align_bytes: 256,
        };
        assert_eq!(
            a.union(b),
            SharedScratchLayout {
                size_bytes: 100,
                align_bytes: 256,
            }
        );
    }
}
