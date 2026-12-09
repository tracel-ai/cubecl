//! Aligned host scratch storage shared across the kernels of one CPU graph.

use alloc::alloc::{Layout, alloc_zeroed, dealloc};
use core::ffi::c_void;
use cubecl_environment::backtrace::BackTrace;
use cubecl_llvm::SharedMemoryBlock;
use cubecl_server::{server::ServerError, storage::BytesStorage};

/// Owned aligned, zero-initialized host buffer shared sequentially by every kernel of one
/// [`CpuGraph`](super::CpuGraph).
///
/// # Assumptions
///
/// Concurrent mutable accesses to overlapping byte ranges are serialized by the caller's stream
/// execution order.
///
/// # Guarantees
///
/// - [`as_ptr`](Self::as_ptr) stays at a fixed address aligned to at least the requested alignment
///   until this value drops.
/// - Every byte in the allocation starts zero-initialized.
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
    /// Allocates a zero-initialized buffer of `size_bytes` aligned to at least `align_bytes` (and
    /// at least [`BytesStorage::ALIGNMENT`]). Returns `Ok(None)` when `size_bytes == 0`.
    ///
    /// # Assumptions
    ///
    /// `align_bytes` is a power of two when `size_bytes > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`ServerError::Generic`] when the layout overflows or the host allocator returns
    /// null.
    pub fn allocate(size_bytes: usize, align_bytes: usize) -> Result<Option<Self>, ServerError> {
        if size_bytes == 0 {
            return Ok(None);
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
        Ok(Some(Self { ptr, layout }))
    }

    /// The base pointer of the scratch allocation.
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

/// Writes aligned shared-memory block pointers from `scratch_base` into `buffer_ptrs`, starting at
/// `base_slot`, padding `buffer_ptrs` with null pointers when needed.
///
/// # Assumptions
///
/// `scratch_base` is aligned to at least the maximum block alignment and points to a buffer at
/// least as large as [`SharedScratchLayout::for_blocks`](super::SharedScratchLayout::for_blocks)
/// reports for `blocks`.
pub fn fill_shared_memory_ptrs(
    blocks: &[SharedMemoryBlock],
    base_slot: usize,
    scratch_base: *mut u8,
    buffer_ptrs: &mut Vec<*mut c_void>,
) {
    let end = base_slot + blocks.len();
    if buffer_ptrs.len() < end {
        buffer_ptrs.resize(end, core::ptr::null_mut());
    }
    let mut offset = 0usize;
    for (slot, block) in blocks.iter().enumerate() {
        let align = block.align.max(1);
        offset = offset.next_multiple_of(align);
        buffer_ptrs[base_slot + slot] = scratch_base.wrapping_add(offset) as *mut c_void;
        offset += block.size;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::graph::SharedScratchLayout;

    #[test]
    fn allocate_zero_bytes_returns_none() {
        let scratch = SharedScratch::allocate(0, 64).expect("zero-size allocation should succeed");
        assert!(scratch.is_none());
    }

    #[test]
    fn allocate_aligns_pointer_and_zeroes_bytes() {
        const SIZE_BYTES: usize = 256;
        const ALIGN_BYTES: usize = 128;
        let scratch = SharedScratch::allocate(SIZE_BYTES, ALIGN_BYTES)
            .expect("aligned allocation should succeed")
            .expect("non-zero allocation should return Some");
        assert_eq!(scratch.as_ptr() as usize % ALIGN_BYTES, 0);
        // SAFETY: `scratch` owns `SIZE_BYTES` zero-initialized bytes.
        let bytes = unsafe { core::slice::from_raw_parts(scratch.as_ptr(), SIZE_BYTES) };
        assert!(bytes.iter().all(|&byte| byte == 0));
    }

    #[test]
    fn allocate_rejects_non_power_of_two_alignment() {
        let result = SharedScratch::allocate(64, 96);
        assert!(result.is_err());
    }

    #[test]
    fn fill_shared_memory_ptrs_pads_table_and_aligns_non_overlapping_blocks() {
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
            .expect("scratch allocation should succeed")
            .expect("non-empty blocks should allocate scratch");
        let base = scratch.as_ptr() as usize;

        let mut table = Vec::new();
        fill_shared_memory_ptrs(&blocks, 2, scratch.as_ptr(), &mut table);

        assert_eq!(table.len(), 4);
        assert!(table[0].is_null());
        assert!(table[1].is_null());
        assert_eq!(table[2] as usize, base);
        assert_eq!(table[3] as usize, base + 128);
        assert!(base + 128 + 32 <= base + layout.size_bytes);
    }
}
