use super::HOST_MEMORY_ALIGNMENT_BYTES;
use alloc::alloc::{Layout, alloc_zeroed, dealloc, handle_alloc_error};
use alloc::sync::Arc;
use core::ptr::NonNull;
use core::sync::atomic::AtomicU32;

const WORD_BYTES: usize = core::mem::size_of::<AtomicU32>();

/// Host memory of [`AtomicU32`] words a device imports
/// ([`Client::import_host_memory`](crate::client::Client::import_host_memory)) and its
/// kernels read in place, while the host stores to it.
///
/// The words are shared behind an [`Arc`]: the host stores through [`AtomicU32`], so a device
/// reading them concurrently sees whole words. The memory stays allocated while any clone lives,
/// and pinned while any import does. It is not built on `Bytes`, which hands out `&[u8]` while the host stores
/// through atomics.
///
/// # Assumptions
///
/// - The value a spinning kernel waits for is stored without first waiting on any call to that
///   device's client: a read, a sync, a cleanup, an allocation that frees memory and dropping the
///   device all wait for the kernel. Storing it from a drop guard covers a panic.
/// - Kernels read the words only with `Atomic::load_at(SyncScope::System)`: a plain read may be
///   hoisted or cached and never see a store.
///
/// # Guarantees
///
/// The memory is resident, zeroed on creation, starts at [`HOST_MEMORY_ALIGNMENT_BYTES`], and
/// spans a whole number of [`HOST_MEMORY_ALIGNMENT_BYTES`] pages.
///
/// Only per-word visibility is promised: a host `Relaxed` store with a device relaxed system-scope
/// load orders nothing across words, so a protocol that writes data and then raises a flag needs
/// a `Release` store on the host and, after the load that sees it, `sync_system` on the device.
///
/// # Examples
///
/// ```
/// use cubecl_runtime::storage::HostAtomicRange;
/// use core::sync::atomic::Ordering;
///
/// let range = HostAtomicRange::zeroed(1);
/// range.words()[0].store(1, Ordering::Relaxed);
/// assert_eq!(range.words()[0].load(Ordering::Relaxed), 1);
/// ```
#[derive(Clone, Debug)]
pub struct HostAtomicRange {
    allocation: Arc<Allocation>,
}

impl HostAtomicRange {
    /// At least `word_count` zeroed words, rounded up to whole [`HOST_MEMORY_ALIGNMENT_BYTES`] pages.
    ///
    /// # Assumptions
    ///
    /// `word_count`, in bytes and rounded up to whole pages, fits the largest allocation.
    ///
    /// # Panics
    ///
    /// When the size in bytes overflows `usize` or the largest allocation, which breaks the
    /// Assumption.
    pub fn zeroed(word_count: usize) -> Self {
        let bytes = word_count
            .checked_mul(WORD_BYTES)
            .map(|bytes| bytes.max(1))
            .and_then(|bytes| bytes.checked_next_multiple_of(HOST_MEMORY_ALIGNMENT_BYTES))
            .expect("the size in bytes rounded up to whole pages should fit a usize");
        let layout = Layout::from_size_align(bytes, HOST_MEMORY_ALIGNMENT_BYTES)
            .expect("the size should fit the largest allocation");
        // SAFETY: the layout has a non-zero size.
        let ptr = unsafe { alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(ptr.cast::<AtomicU32>()) else {
            handle_alloc_error(layout)
        };
        Self {
            allocation: Arc::new(Allocation { ptr, layout }),
        }
    }

    /// The words, which the host may store to while a device reads them.
    pub fn words(&self) -> &[AtomicU32] {
        // SAFETY: the allocation holds `len` zero-initialized words, valid for as long as it lives,
        // and an `AtomicU32` allows concurrent access through a shared reference.
        unsafe { core::slice::from_raw_parts(self.allocation.ptr.as_ptr(), self.len()) }
    }

    /// The number of words, at least a page's worth and so possibly more than `zeroed` was asked.
    pub fn len(&self) -> usize {
        self.allocation.layout.size() / WORD_BYTES
    }

    /// Always false: the range spans at least one page.
    pub fn is_empty(&self) -> bool {
        false
    }

    /// The first byte of the memory, which a runtime pins.
    pub fn as_ptr(&self) -> *const u8 {
        self.allocation.ptr.as_ptr().cast()
    }

    /// The size of the memory in bytes, which a runtime pins.
    pub fn size_bytes(&self) -> usize {
        self.allocation.layout.size()
    }
}

#[derive(Debug)]
struct Allocation {
    ptr: NonNull<AtomicU32>,
    layout: Layout,
}

// SAFETY: the allocation is plain memory of `AtomicU32`, which any thread may access.
unsafe impl Send for Allocation {}
// SAFETY: as above, every access to the words goes through an atomic.
unsafe impl Sync for Allocation {}

impl Drop for Allocation {
    fn drop(&mut self) {
        // SAFETY: allocated by `zeroed` with this layout, and freed once, by the last owner.
        unsafe { dealloc(self.ptr.as_ptr().cast(), self.layout) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::Ordering;

    #[test]
    fn a_range_rounds_up_to_whole_pages() {
        let page_words = HOST_MEMORY_ALIGNMENT_BYTES / WORD_BYTES;
        for (words, pages) in [(0, 1), (1, 1), (page_words, 1), (page_words + 1, 2)] {
            let range = HostAtomicRange::zeroed(words);
            assert_eq!(range.size_bytes(), pages * HOST_MEMORY_ALIGNMENT_BYTES);
            assert_eq!(range.len(), pages * page_words);
        }
    }

    #[test]
    fn a_range_starts_page_aligned() {
        let range = HostAtomicRange::zeroed(1);
        assert!((range.as_ptr() as usize).is_multiple_of(HOST_MEMORY_ALIGNMENT_BYTES));
    }

    #[test]
    #[should_panic(expected = "should fit a usize")]
    fn a_size_overflowing_usize_panics() {
        HostAtomicRange::zeroed(usize::MAX);
    }

    #[test]
    fn words_start_zeroed_and_clones_share_them() {
        let range = HostAtomicRange::zeroed(2);
        assert!(
            range
                .words()
                .iter()
                .all(|word| word.load(Ordering::Relaxed) == 0)
        );
        let clone = range.clone();
        range.words()[1].store(5, Ordering::Relaxed);
        assert_eq!(clone.words()[1].load(Ordering::Relaxed), 5);
    }
}
