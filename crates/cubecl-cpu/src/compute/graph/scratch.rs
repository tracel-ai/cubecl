//! Aligned host scratch storage shared across the kernels of one CPU graph.

use alloc::alloc::{Layout, alloc_zeroed, dealloc};
use core::ffi::c_void;
use cubecl_common::backtrace::BackTrace;
use cubecl_llvm::SharedMemoryBlock;
use cubecl_server::{server::ServerError, storage::BytesStorage};

use super::SharedScratchLayout;

/// Owned aligned, zero-initialized host buffer shared sequentially by every kernel of one
/// [`CpuGraph`](super::CpuGraph).
///
/// # Guarantees
///
/// - [`as_ptr`](Self::as_ptr) stays at a fixed address aligned to at least
///   `align_bytes.max(BytesStorage::ALIGNMENT)` until this value drops.
/// - Every byte in the allocation starts zero-initialized.
///
/// # Safety
///
/// Concurrent mutable accesses to overlapping byte ranges must be serialized by the caller's
/// stream execution order, and no raw pointer derived from [`as_ptr`](Self::as_ptr) may be
/// dereferenced after this value drops.
#[derive(Debug)]
pub struct SharedScratch {
    ptr: *mut u8,
    layout: Layout,
}

// SAFETY: `SharedScratch` owns its heap allocation exclusively; worker threads only access it
// under `LaunchProgress` serialization and `Arc<SharedScratch>` keeps it alive until all tasks
// complete.
unsafe impl Send for SharedScratch {}
unsafe impl Sync for SharedScratch {}

impl SharedScratch {
    /// Allocates a non-empty zero-initialized buffer of `size_bytes` aligned to at least
    /// `align_bytes` (and at least [`BytesStorage::ALIGNMENT`]).
    ///
    /// # Errors
    ///
    /// Returns [`ServerError::Generic`] when `size_bytes == 0`, when `align_bytes` is not a power
    /// of two or the layout overflows, or when the host allocator returns null.
    pub fn allocate(size_bytes: usize, align_bytes: usize) -> Result<Self, ServerError> {
        if size_bytes == 0 {
            return Err(ServerError::Generic {
                reason: "shared-memory scratch allocation requires a non-zero size".into(),
                backtrace: BackTrace::capture(),
            });
        }
        let align = align_bytes.max(BytesStorage::ALIGNMENT);
        let layout =
            Layout::from_size_align(size_bytes, align).map_err(|err| ServerError::Generic {
                reason: format!(
                    "shared-memory scratch layout ({size_bytes} B, align {align} B) failed: {err}"
                ),
                backtrace: BackTrace::capture(),
            })?;
        // SAFETY: `size_bytes > 0` and `layout` was validated by `Layout::from_size_align`.
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(ServerError::Generic {
                reason: format!(
                    "host allocator refused {size_bytes} B (align {align} B) for graph shared memory"
                ),
                backtrace: BackTrace::capture(),
            });
        }
        Ok(Self { ptr, layout })
    }

    /// Raw pointer to the first byte of the owned allocation, kept fixed until drop.
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr
    }
}

impl Drop for SharedScratch {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated by `alloc_zeroed(self.layout)` with `size > 0`.
        unsafe { dealloc(self.ptr, self.layout) };
    }
}

/// Byte stride between the shared-memory regions of two consecutive cubes:
/// the packed block layout rounded up so every cube's region base keeps the
/// layout's alignment.
pub fn cube_region_stride(blocks: &[SharedMemoryBlock]) -> usize {
    let layout = SharedScratchLayout::for_blocks(blocks);
    layout
        .size_bytes
        .next_multiple_of(layout.align_bytes.max(1))
}

/// Writes aligned shared-memory block pointers from `scratch_base` into `table`, starting at
/// `base_slot`. `table` must already span `base_slot + blocks.len()` slots.
///
/// # Assumptions
///
/// `scratch_base` is aligned to at least the maximum block alignment and spans at least
/// [`SharedScratchLayout::for_blocks`](super::SharedScratchLayout::for_blocks) bytes when any
/// block has a non-zero size.
pub fn fill_shared_memory_ptrs(
    blocks: &[SharedMemoryBlock],
    base_slot: usize,
    scratch_base: *mut u8,
    table: &mut [*mut c_void],
) {
    let mut offset = 0usize;
    for (slot, block) in blocks.iter().enumerate() {
        let align = block.align.max(1);
        offset = offset.next_multiple_of(align);
        table[base_slot + slot] = scratch_base.wrapping_add(offset) as *mut c_void;
        offset += block.size;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::graph::SharedScratchLayout;

    #[test]
    fn allocate_rejects_zero_size() {
        assert!(SharedScratch::allocate(0, 64).is_err());
    }

    #[test]
    fn allocate_aligns_pointer_and_zeroes_bytes() {
        const SIZE_BYTES: usize = 256;
        const ALIGN_BYTES: usize = 128;
        let scratch =
            SharedScratch::allocate(SIZE_BYTES, ALIGN_BYTES).expect("allocation should succeed");
        assert_eq!(scratch.as_ptr() as usize % ALIGN_BYTES, 0);
        // SAFETY: `scratch` owns `SIZE_BYTES` zero-initialized bytes.
        let bytes = unsafe { core::slice::from_raw_parts(scratch.as_ptr(), SIZE_BYTES) };
        assert!(bytes.iter().all(|&byte| byte == 0));
    }

    #[test]
    fn allocate_rejects_non_power_of_two_alignment() {
        assert!(SharedScratch::allocate(64, 96).is_err());
    }

    #[test]
    fn fill_shared_memory_ptrs_aligns_non_overlapping_blocks() {
        let blocks = [
            SharedMemoryBlock {
                size: 10,
                align: 16,
            },
            SharedMemoryBlock {
                size: 32,
                align: 128,
            },
        ];
        let layout = SharedScratchLayout::for_blocks(&blocks);
        let scratch = SharedScratch::allocate(layout.size_bytes, layout.align_bytes)
            .expect("scratch allocation should succeed");
        let base = scratch.as_ptr() as usize;

        let mut table = vec![core::ptr::null_mut(); 4];
        fill_shared_memory_ptrs(&blocks, 2, scratch.as_ptr(), &mut table);

        assert!(table[0].is_null());
        assert!(table[1].is_null());
        assert_eq!(table[2] as usize, base);
        assert_eq!(table[3] as usize, base + 128);
        assert!(base + 128 + 32 <= base + layout.size_bytes);
    }

    #[test]
    fn fill_shared_memory_ptrs_overwrites_existing_slots_without_truncating() {
        let blocks = [SharedMemoryBlock { size: 8, align: 16 }];
        let scratch = SharedScratch::allocate(64, 64).expect("scratch allocation should succeed");
        let sentinel = core::ptr::without_provenance_mut::<c_void>(0x100);
        let mut table = vec![sentinel; 3];

        fill_shared_memory_ptrs(&blocks, 1, scratch.as_ptr(), &mut table);

        assert_eq!(table.len(), 3);
        assert_eq!(table[0], sentinel);
        assert_eq!(table[1], scratch.as_ptr() as *mut c_void);
        assert_eq!(table[2], sentinel);
    }
}
