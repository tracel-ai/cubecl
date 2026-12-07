//! Memory the global allocator gives out, which a `Vec` can take over.

use super::{
    AccessError, AccessPolicy, AllocationError, AllocationProperty, MemoryFacts, MemoryProvider,
};
use alloc::alloc::Layout;
use alloc::vec::Vec;
use core::{alloc::LayoutError, mem::MaybeUninit, ptr::NonNull};

/// The largest alignment of the bytes made from elements, and the alignment deserialized
/// bytes get: bytes are serialized without their alignment.
pub const MAX_ALIGN_BYTES: usize = core::mem::align_of::<u128>();

/// Memory the global allocator gave out, which a `Vec` of elements at its alignment can take
/// over.
///
/// An empty allocation holds no memory, only a pointer aligned to its layout, as an empty
/// `Vec` does.
pub struct NativeMemoryProvider {
    /// The first byte, or a dangling pointer aligned to `layout` when `layout` is empty.
    ptr: NonNull<u8>,
    /// What the memory was allocated with, and is freed with.
    layout: Layout,
}

impl NativeMemoryProvider {
    /// The memory of `elems`, taken over with the vector's spare capacity: its first
    /// `elems.len()` elements' bytes are initialized.
    pub fn from_elems<E: bytemuck::NoUninit + Send + Sync>(elems: Vec<E>) -> Self {
        let _: () = const {
            assert!(
                core::mem::align_of::<E>() <= MAX_ALIGN_BYTES,
                "an element's alignment should be at most MAX_ALIGN_BYTES"
            );
        };
        let mut elems = core::mem::ManuallyDrop::new(elems);
        // SAFETY: zero elements are initialized, and `E: NoUninit` is `Copy`, so nothing
        // needs dropping; the memory is taken over below, before anything can panic.
        unsafe { elems.set_len(0) };
        let layout = Layout::for_value(elems.spare_capacity_mut());
        let ptr = NonNull::new(elems.as_mut_ptr().cast())
            .expect("a vector's pointer should not be null");
        Self { ptr, layout }
    }

    /// A copy of `data` at the start of `data.len()` bytes rounded up to a multiple of
    /// `align`, its first byte aligned to `align`.
    ///
    /// # Assumptions
    ///
    /// - `align` is a power of two at most [`MAX_ALIGN_BYTES`].
    ///
    /// # Errors
    ///
    /// When the rounded size is too large for a layout.
    ///
    /// # Panics
    ///
    /// When `align` is above [`MAX_ALIGN_BYTES`], which breaks the Assumption above.
    pub fn with_data(data: &[u8], align: usize) -> Result<Self, LayoutError> {
        let mut provider = Self::with_capacity(data.len().next_multiple_of(align), align)?;
        // SAFETY: only the initialized bytes of `data` are written.
        let memory = unsafe { provider.memory_mut() };
        memory[..data.len()].write_copy_of_slice(data);
        Ok(provider)
    }

    /// `capacity` bytes, none of them initialized, the first aligned to `align`.
    ///
    /// # Assumptions
    ///
    /// - `align` is a power of two at most [`MAX_ALIGN_BYTES`], and `capacity` a multiple of
    ///   it.
    ///
    /// # Errors
    ///
    /// When `capacity` is too large for a layout at `align`.
    ///
    /// # Panics
    ///
    /// When `align` is above [`MAX_ALIGN_BYTES`] or `capacity` not a multiple of it, which
    /// breaks the Assumption above.
    pub fn with_capacity(capacity: usize, align: usize) -> Result<Self, LayoutError> {
        assert!(
            align <= MAX_ALIGN_BYTES,
            "a native allocation's alignment should be at most MAX_ALIGN_BYTES"
        );
        assert!(
            capacity.is_multiple_of(align),
            "a native allocation's capacity should be a multiple of its alignment"
        );
        let layout = Layout::from_size_align(capacity, align)?;
        Ok(Self {
            ptr: buffer_alloc(layout),
            layout,
        })
    }
}

impl NativeMemoryProvider {
    /// The whole allocation, for writing.
    ///
    /// # Safety
    ///
    /// The caller writes only initialized bytes where initialized bytes are read.
    unsafe fn memory_mut(&mut self) -> &mut [MaybeUninit<u8>] {
        // SAFETY: `ptr` holds `layout.size()` bytes for as long as `self` lives, and
        // `&mut self` excludes every other reader.
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr().cast(), self.layout.size()) }
    }
}

impl MemoryProvider for NativeMemoryProvider {
    fn facts(&self) -> MemoryFacts {
        MemoryFacts {
            align_bytes: self.layout.align(),
            capacity_bytes: self.layout.size(),
            property: AllocationProperty::Native,
            may_alias_mutable_storage: false,
            detach_align_bytes: Some(self.layout.align()),
        }
    }

    // Native memory is resident: the policy never forces a copy.
    fn provide(&self, _policy: AccessPolicy) -> Result<&[MaybeUninit<u8>], AccessError> {
        // SAFETY: `ptr` holds `layout.size()` bytes for as long as `self` lives.
        Ok(unsafe { core::slice::from_raw_parts(self.ptr.as_ptr().cast(), self.layout.size()) })
    }

    unsafe fn provide_mut(
        &mut self,
        _policy: AccessPolicy,
    ) -> Result<&mut [MaybeUninit<u8>], AccessError> {
        // SAFETY: the caller writes only initialized bytes.
        Ok(unsafe { self.memory_mut() })
    }

    fn grow(&mut self, size: usize, align: usize) -> Result<(), AllocationError> {
        assert!(
            align <= MAX_ALIGN_BYTES,
            "a native allocation's alignment should be at most MAX_ALIGN_BYTES"
        );
        assert!(
            size > self.layout.size(),
            "a grown allocation should be larger than it was"
        );
        let min = Layout::from_size_align(size, align).map_err(|_| AllocationError::OutOfMemory)?;
        (self.layout, self.ptr) = buffer_grow(self.layout, self.ptr, min);
        Ok(())
    }

    // The memory came from the global allocator with `layout`, which `facts` reports.
    fn try_detach(&mut self) -> Option<NonNull<u8>> {
        let empty = Layout::from_size_align(0, self.layout.align())
            .expect("an empty layout at an allocation's alignment should be valid");
        self.layout = empty;
        Some(core::mem::replace(&mut self.ptr, dangling(empty)))
    }
}

// SAFETY: the provider owns its allocation alone, and lends it for writing only through
// `&mut self`.
unsafe impl Send for NativeMemoryProvider {}
// SAFETY: as `Send`; `&self` only reads the allocation.
unsafe impl Sync for NativeMemoryProvider {}

impl Drop for NativeMemoryProvider {
    fn drop(&mut self) {
        buffer_dealloc(self.layout, self.ptr);
    }
}

/// A pointer aligned to `layout`, standing for an allocation of none of its bytes, as an
/// empty `Vec`'s does.
pub fn dangling(layout: Layout) -> NonNull<u8> {
    NonNull::new(core::ptr::without_provenance_mut(layout.align()))
        .expect("an alignment should not be zero")
}

/// Memory for `layout` from the global allocator, or a dangling pointer when it is empty.
fn buffer_alloc(layout: Layout) -> NonNull<u8> {
    if layout.size() == 0 {
        return dangling(layout);
    }
    // SAFETY: the layout is not empty.
    let ptr = unsafe { alloc::alloc::alloc(layout) };
    NonNull::new(ptr).unwrap_or_else(|| alloc::alloc::handle_alloc_error(layout))
}

/// Frees `buffer`, allocated with `layout`; an empty one holds nothing to free.
fn buffer_dealloc(layout: Layout, buffer: NonNull<u8>) {
    if layout.size() == 0 {
        return;
    }
    // SAFETY: `buffer` was allocated with `layout`, and is freed once, here.
    unsafe { alloc::alloc::dealloc(buffer.as_ptr(), layout) }
}

/// `buffer`, allocated with `old`, grown to `min.size()` bytes rounded up to its alignment,
/// at `min`'s alignment or `old`'s, whichever is larger: the layout it then has, and where
/// its bytes now are.
fn buffer_grow(old: Layout, buffer: NonNull<u8>, min: Layout) -> (Layout, NonNull<u8>) {
    let align = min.align().max(old.align());
    let grown = Layout::from_size_align(min.size().next_multiple_of(align), align)
        .expect("a grown allocation's layout should be valid");
    if old.size() == 0 {
        return (grown, buffer_alloc(grown));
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
/// happens to be aligned. Its layout keeps `old`'s alignment, which the provider reports.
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
    let moved = buffer_alloc(grown);
    // SAFETY: two distinct allocations, of which `grown` is the larger.
    unsafe { core::ptr::copy_nonoverlapping(buffer.as_ptr(), moved.as_ptr(), old.size()) };
    buffer_dealloc(old, buffer);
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

// The type is no-std; its tests need std (test_log, std collections).
#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use alloc::vec;

    #[test_log::test]
    fn with_capacity_holds_its_capacity_at_its_alignment() {
        let provider = NativeMemoryProvider::with_capacity(64, 8).unwrap();
        let facts = provider.facts();
        assert_eq!((facts.align_bytes, facts.capacity_bytes), (8, 64));
    }

    #[test_log::test]
    fn with_data_copies_the_data_into_a_rounded_capacity() {
        let data = b"test data";
        let provider = NativeMemoryProvider::with_data(data, 8).unwrap();

        let memory = provider.provide(AccessPolicy::default()).unwrap();
        assert_eq!(memory.len(), 16);
        // SAFETY: the first `data.len()` bytes were copied from `data`.
        assert_eq!(unsafe { super::super::initialized(&memory[..data.len()]) }, data);
    }

    #[test_log::test]
    fn from_elems_keeps_the_vector_layout() {
        let provider = NativeMemoryProvider::from_elems(vec![1u32, 2, 3, 4]);
        let facts = provider.facts();
        assert_eq!((facts.align_bytes, facts.capacity_bytes), (4, 16));
    }

    #[test_log::test]
    fn grow_keeps_the_bytes() {
        let mut provider = NativeMemoryProvider::with_data(&[7; 32], 8).unwrap();

        provider.grow(64, 8).unwrap();

        let memory = provider.provide(AccessPolicy::default()).unwrap();
        assert!(memory.len() >= 64);
        // SAFETY: the first 32 bytes were copied in, and kept by the growth.
        assert_eq!(unsafe { super::super::initialized(&memory[..32]) }, &[7; 32]);
    }

    #[test_log::test]
    fn an_empty_allocation_is_an_aligned_dangling_pointer() {
        let layout = Layout::from_size_align(0, 8).unwrap();
        let ptr = buffer_alloc(layout);
        assert_eq!(ptr.as_ptr().align_offset(8), 0);
        buffer_dealloc(layout, ptr);
    }

    #[test_log::test]
    fn an_empty_allocation_grows_into_a_new_one() {
        let old = Layout::from_size_align(0, 8).unwrap();
        let buffer = buffer_alloc(old);
        let min = Layout::from_size_align(64, 8).unwrap();

        let (grown, grown_buffer) = buffer_grow(old, buffer, min);

        assert_eq!((grown.size(), grown.align()), (64, 8));
        buffer_dealloc(grown, grown_buffer);
    }

    #[test_log::test]
    fn written_bytes_are_read_back() {
        let mut provider = NativeMemoryProvider::with_capacity(16, 8).unwrap();
        // SAFETY: only initialized bytes are written.
        let memory = unsafe { provider.provide_mut(AccessPolicy::default()) }.unwrap();
        memory[..2].write_copy_of_slice(&[42, 84]);

        let memory = provider.provide(AccessPolicy::default()).unwrap();
        // SAFETY: the first two bytes were written above.
        assert_eq!(unsafe { super::super::initialized(&memory[..2]) }, &[42, 84]);
    }
}
