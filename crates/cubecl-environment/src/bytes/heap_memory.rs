//! Memory the global allocator gives out, freed when it drops.

use alloc::alloc::Layout;
use core::{mem::MaybeUninit, ptr::NonNull};

/// Memory the global allocator gave out with one layout, freed with it when it drops.
///
/// An empty one holds no memory, only a pointer aligned to its layout, as an empty `Vec`
/// does. Its bytes are initialized or not as its holder wrote them: it claims nothing of
/// them.
pub struct HeapMemory {
    /// The bytes, or none at a dangling pointer aligned to `align` when the memory is empty.
    memory: NonNull<[MaybeUninit<u8>]>,
    /// The alignment the memory was allocated at, and is freed at.
    align: usize,
}

impl HeapMemory {
    /// `layout`'s bytes, none of them initialized. The process aborts, as
    /// [`handle_alloc_error`](alloc::alloc::handle_alloc_error) does, when the host can't
    /// allocate them.
    pub fn uninit(layout: Layout) -> Self {
        let ptr = allocated(layout, alloc::alloc::alloc)
            .unwrap_or_else(|| alloc::alloc::handle_alloc_error(layout));
        // SAFETY: the global allocator gave `ptr` out with `layout`, or it is dangling.
        unsafe { Self::from_raw(ptr, layout) }
    }

    /// `layout`'s bytes, zeroed, or `None` when the host can't allocate them.
    pub fn zeroed(layout: Layout) -> Option<Self> {
        let ptr = allocated(layout, alloc::alloc::alloc_zeroed)?;
        // SAFETY: the global allocator gave `ptr` out with `layout`, or it is dangling.
        Some(unsafe { Self::from_raw(ptr, layout) })
    }

    /// The memory at `ptr`, taken over.
    ///
    /// # Safety
    ///
    /// The global allocator gave `ptr` out with `layout`, or `layout` is empty and `ptr` is
    /// aligned to it; nothing else frees it.
    pub unsafe fn from_raw(ptr: NonNull<u8>, layout: Layout) -> Self {
        Self {
            memory: NonNull::slice_from_raw_parts(ptr.cast(), layout.size()),
            align: layout.align(),
        }
    }

    /// What the memory was allocated with, and is freed with.
    pub fn layout(&self) -> Layout {
        // SAFETY: the memory was allocated with this layout, so it is valid.
        unsafe { Layout::from_size_align_unchecked(self.memory.len(), self.align) }
    }

    /// The whole memory.
    pub fn memory(&self) -> &[MaybeUninit<u8>] {
        // SAFETY: the memory lives as long as `self`, and is written only through `&mut self`.
        unsafe { self.memory.as_ref() }
    }

    /// The whole memory, for writing.
    pub fn memory_mut(&mut self) -> &mut [MaybeUninit<u8>] {
        // SAFETY: the memory lives as long as `self`, and `&mut self` excludes every other
        // reader.
        unsafe { self.memory.as_mut() }
    }

    /// Grows the memory to `min.size()` bytes rounded up to its alignment, at `min`'s
    /// alignment or its own, whichever is larger, keeping its bytes.
    ///
    /// # Assumptions
    ///
    /// - `min.size()` is above the memory's size, which the reallocation relies on.
    ///
    /// # Guarantees
    ///
    /// - The first byte lies at the larger of the two alignments, and
    ///   [`layout`](Self::layout) answers the alignment the memory is freed at, which is
    ///   the smaller one when a reallocation happened to land aligned to the larger.
    ///
    /// # Panics
    ///
    /// When `min.size()` is not above the memory's size, which breaks the Assumption above.
    pub fn grow(&mut self, min: Layout) {
        assert!(
            min.size() > self.memory.len(),
            "grown memory should be larger than it was"
        );
        grow(self, min);
    }

    /// Hands the memory over to the caller, who frees it with the layout it had, leaving
    /// none at the same alignment.
    pub fn take(&mut self) -> NonNull<u8> {
        take(self)
    }
}

// SAFETY: the memory is owned alone, and lent for writing only through `&mut self`.
unsafe impl Send for HeapMemory {}
// SAFETY: as `Send`; `&self` only reads the memory.
unsafe impl Sync for HeapMemory {}

impl Drop for HeapMemory {
    fn drop(&mut self) {
        release(self);
    }
}

/// A pointer aligned to `layout`, standing for an allocation of none of its bytes, as an
/// empty `Vec`'s does.
fn dangling(layout: Layout) -> NonNull<u8> {
    NonNull::new(core::ptr::without_provenance_mut(layout.align()))
        .expect("an alignment should not be zero")
}

/// Memory for `layout` from `allocate`, `None` when it refuses, or a dangling pointer
/// when `layout` is empty.
fn allocated(layout: Layout, allocate: unsafe fn(Layout) -> *mut u8) -> Option<NonNull<u8>> {
    if layout.size() == 0 {
        return Some(dangling(layout));
    }
    // SAFETY: the layout is not empty.
    NonNull::new(unsafe { allocate(layout) })
}

/// [`HeapMemory::grow`].
fn grow(memory: &mut HeapMemory, min: Layout) {
    let (layout, ptr) = buffer_grow(memory.layout(), memory.memory.cast(), min);
    memory.memory = NonNull::slice_from_raw_parts(ptr.cast(), layout.size());
    memory.align = layout.align();
}

/// [`HeapMemory::take`].
fn take(memory: &mut HeapMemory) -> NonNull<u8> {
    let empty = NonNull::slice_from_raw_parts(dangling(memory.layout()).cast(), 0);
    core::mem::replace(&mut memory.memory, empty).cast()
}

/// Frees `memory`; an empty one holds nothing to free.
fn release(memory: &mut HeapMemory) {
    let layout = memory.layout();
    if layout.size() == 0 {
        return;
    }
    // SAFETY: the memory was allocated with `layout`, and is freed once, as it drops.
    unsafe { alloc::alloc::dealloc(memory.memory.as_ptr().cast(), layout) }
}

/// `buffer`, allocated with `old`, grown to `min.size()` bytes rounded up to its alignment,
/// at `min`'s alignment or `old`'s, whichever is larger: the layout it then has, and where
/// its bytes now are.
fn buffer_grow(old: Layout, buffer: NonNull<u8>, min: Layout) -> (Layout, NonNull<u8>) {
    let align = min.align().max(old.align());
    let grown = Layout::from_size_align(min.size().next_multiple_of(align), align)
        .expect("a grown allocation's layout should be valid");
    if old.size() == 0 {
        return (grown, HeapMemory::uninit(grown).take());
    }
    if align == old.align() {
        return realloc(old, buffer, grown.size())
            .unwrap_or_else(|| alloc::alloc::handle_alloc_error(grown));
    }
    realloc_aligned(old, buffer, grown)
}

/// `buffer`, allocated with `old`, reallocated to `size` bytes at `old`'s alignment, or
/// `None` when the allocator refused, leaving `buffer` as it was.
fn realloc(old: Layout, buffer: NonNull<u8>, size: usize) -> Option<(Layout, NonNull<u8>)> {
    let layout = Layout::from_size_align(size, old.align())
        .expect("a reallocation's layout should be valid");
    // SAFETY: `buffer` was allocated with `old`, which is not empty, and `size` is larger.
    let ptr = unsafe { alloc::alloc::realloc(buffer.as_ptr(), old, size) };
    NonNull::new(ptr).map(|ptr| (layout, ptr))
}

/// `buffer`, allocated with `old`, moved into `grown`, whose alignment is larger.
///
/// `realloc` can't change an allocation's alignment, but most allocators align what they
/// hand out more than they were asked to: the reallocation is tried first, and kept when it
/// happens to be aligned. Its layout keeps `old`'s alignment, which the memory is freed at.
/// The first time it isn't, the process stops trying and copies instead.
fn realloc_aligned(old: Layout, buffer: NonNull<u8>, grown: Layout) -> (Layout, NonNull<u8>) {
    let speculated = alignment_speculation::allowed()
        .then(|| realloc(old, buffer, grown.size()))
        .flatten();
    if let Some((layout, ptr)) = speculated
        && ptr.align_offset(grown.align()) == 0
    {
        return (layout, ptr);
    }
    let (old, buffer) = speculated
        .inspect(|_| alignment_speculation::refute())
        .unwrap_or((old, buffer));
    let moved = HeapMemory::uninit(grown).take();
    // SAFETY: two distinct allocations, of which `grown` is the larger.
    unsafe { core::ptr::copy_nonoverlapping(buffer.as_ptr(), moved.as_ptr(), old.size()) };
    // SAFETY: the global allocator gave `buffer` out with `old`, and nothing frees it after.
    drop(unsafe { HeapMemory::from_raw(buffer, old) });
    (grown, moved)
}

/// Whether a reallocation may still be expected to come back aligned more than asked: a
/// relaxed flag, since getting it wrong costs only a copy.
#[cfg(target_has_atomic = "8")]
mod alignment_speculation {
    use crate::sync::{AtomicBool, Ordering};

    static SPECULATE: AtomicBool = AtomicBool::new(true);

    pub fn allowed() -> bool {
        SPECULATE.load(Ordering::Relaxed)
    }

    pub fn refute() {
        SPECULATE.store(false, Ordering::Relaxed)
    }
}

/// A target without atomics never speculates, and always copies.
#[cfg(not(target_has_atomic = "8"))]
mod alignment_speculation {
    pub fn allowed() -> bool {
        false
    }

    pub fn refute() {}
}

// The type is no-std; its tests need std (test_log).
#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;

    fn layout(size: usize, align: usize) -> Layout {
        Layout::from_size_align(size, align).unwrap()
    }

    #[test_log::test]
    fn empty_memory_lies_at_an_aligned_dangling_pointer() {
        let memory = HeapMemory::uninit(layout(0, 8));
        assert_eq!(memory.memory().as_ptr().align_offset(8), 0);
    }

    #[test_log::test]
    fn empty_memory_grows_into_new_memory() {
        let mut memory = HeapMemory::uninit(layout(0, 8));
        memory.grow(layout(60, 8));
        assert_eq!(memory.layout(), layout(64, 8));
    }

    #[test_log::test]
    fn grown_memory_keeps_its_bytes() {
        let mut memory = HeapMemory::zeroed(layout(32, 8)).unwrap();
        memory.memory_mut()[..2].write_copy_of_slice(&[7, 9]);
        memory.grow(layout(64, 8));
        // SAFETY: the first two bytes were written, and kept by the growth.
        let kept = unsafe { super::super::initialized(&memory.memory()[..2]) };
        assert_eq!(kept, &[7, 9]);
    }

    #[test_log::test]
    fn memory_grown_to_a_larger_alignment_lies_at_it() {
        let mut memory = HeapMemory::uninit(layout(8, 1));
        memory.grow(layout(64, 16));
        assert_eq!(memory.memory().as_ptr().align_offset(16), 0);
    }

    #[test_log::test]
    fn taken_memory_leaves_none_at_its_alignment() {
        let mut memory = HeapMemory::uninit(layout(16, 8));
        let taken = memory.take();
        assert_eq!(memory.layout(), layout(0, 8));
        // SAFETY: the memory was allocated with this layout, and is freed once, here.
        drop(unsafe { HeapMemory::from_raw(taken, layout(16, 8)) });
    }

    #[test_log::test]
    fn zeroed_memory_is_zero() {
        let memory = HeapMemory::zeroed(layout(16, 8)).unwrap();
        // SAFETY: zeroed bytes are initialized.
        let bytes = unsafe { super::super::initialized(memory.memory()) };
        assert!(bytes.iter().all(|&byte| byte == 0));
    }
}
