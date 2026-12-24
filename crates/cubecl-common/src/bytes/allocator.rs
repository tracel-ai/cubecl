//! Memory that the application gives to [`Bytes`](super::Bytes).
//!
//! By default, [`Bytes`](super::Bytes) gets its memory from the global allocator. A
//! [`BufferAllocator`] lets the application put the data in a different memory, for example a
//! static arena or a fast SRAM region of a microcontroller.
//!
//! Each `Bytes` remembers the allocator that it came from. When `Bytes` must copy its data, for
//! example in `clone`, `split` or copy-on-write, the copy also comes from that allocator.

use super::{
    AccessError, AccessPolicy, AllocationError, AllocationProperty, MemoryFacts, MemoryProvider,
    memory::padded_layout,
};
use alloc::boxed::Box;
use core::{
    alloc::{GlobalAlloc, Layout},
    mem::MaybeUninit,
    ptr::NonNull,
};

/// A source of memory for [`Bytes`](super::Bytes).
///
/// The allocator must be `'static`. Then no `Bytes` can live longer than the memory that it
/// uses. An allocator that resets its memory must refuse to reset while allocations are live.
///
/// Use [`FromGlobalAlloc`] for a heap that implements [`GlobalAlloc`]. Most embedded heaps do.
///
/// # Safety
///
/// - [`allocate`](Self::allocate) must return memory that is valid for reads and writes of
///   `layout.size()` bytes, and that is aligned to `layout.align()`.
/// - The memory must stay valid until [`deallocate`](Self::deallocate) or
///   [`grow`](Self::grow) receives the pointer.
/// - Two live allocations must not overlap.
pub unsafe trait BufferAllocator: Send + Sync {
    /// Allocates memory for `layout`.
    ///
    /// [`Bytes`](super::Bytes) and [`ScratchBuffer`](super::ScratchBuffer) never ask for a
    /// layout of zero size. But this method is safe, so any other caller can. An implementation
    /// must stay sound for such a layout. For example, it can return an error, as
    /// [`FromGlobalAlloc`] does.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError::OutOfMemory`] when the allocator has no memory for `layout`.
    fn allocate(&self, layout: Layout) -> Result<NonNull<u8>, AllocationError>;

    /// Releases the memory at `ptr`.
    ///
    /// # Safety
    ///
    /// `ptr` must come from [`allocate`](Self::allocate) or [`grow`](Self::grow) of this
    /// allocator, and `layout` must be the layout of that call.
    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout);

    /// Moves the allocation at `ptr` from layout `old` to the larger layout `new`.
    ///
    /// The first `old.size()` bytes keep their values. The alignment of `new` can be different
    /// from the alignment of `old`. The default allocates `new`, copies the bytes and releases
    /// `old`.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError::OutOfMemory`] when the allocator has no memory for `new`.
    /// Then `ptr` stays valid with layout `old`.
    ///
    /// # Safety
    ///
    /// - `ptr` must come from this allocator, with layout `old`.
    /// - `new.size()` must be equal to or larger than `old.size()`.
    /// - On success, `ptr` is not valid anymore.
    unsafe fn grow(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<u8>, AllocationError> {
        // SAFETY: The caller gives the same guarantees that `grow_by_copy` requires.
        unsafe { grow_by_copy(self, ptr, old, new) }
    }
}

/// Allocates `new`, copies `old.size()` bytes from `ptr` and releases `ptr`.
///
/// # Safety
///
/// The same as [`BufferAllocator::grow`].
unsafe fn grow_by_copy<A: BufferAllocator + ?Sized>(
    allocator: &A,
    ptr: NonNull<u8>,
    old: Layout,
    new: Layout,
) -> Result<NonNull<u8>, AllocationError> {
    let new_ptr = allocator.allocate(new)?;
    // SAFETY: The two allocations are different and both have at least `old.size()` bytes.
    // `ptr` comes from `allocator` with layout `old`.
    unsafe {
        core::ptr::copy_nonoverlapping(ptr.as_ptr(), new_ptr.as_ptr(), old.size());
        allocator.deallocate(ptr, old);
    }
    Ok(new_ptr)
}

/// Uses a [`GlobalAlloc`] as a [`BufferAllocator`].
///
/// With this adapter, a heap can give memory to [`Bytes`](super::Bytes) without being the
/// `#[global_allocator]` of the program.
///
/// A layout of zero size is an [`AllocationError::OutOfMemory`], because [`GlobalAlloc::alloc`]
/// does not accept one.
///
/// ```ignore
/// static ARENA: FromGlobalAlloc<embedded_alloc::LlffHeap> =
///     FromGlobalAlloc(embedded_alloc::LlffHeap::empty());
///
/// let bytes = Bytes::zeroed_in(&ARENA, 1024, 4)?;
/// ```
#[derive(Debug, Default)]
pub struct FromGlobalAlloc<A>(pub A);

// SAFETY: `GlobalAlloc` gives the same guarantees as `BufferAllocator` for a layout of non-zero
// size, and a null pointer becomes an error.
unsafe impl<A: GlobalAlloc + Send + Sync> BufferAllocator for FromGlobalAlloc<A> {
    fn allocate(&self, layout: Layout) -> Result<NonNull<u8>, AllocationError> {
        if layout.size() == 0 {
            return Err(AllocationError::OutOfMemory);
        }
        // SAFETY: The size of `layout` is not zero.
        NonNull::new(unsafe { self.0.alloc(layout) }).ok_or(AllocationError::OutOfMemory)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        // SAFETY: The caller gives the pointer and the layout of an earlier allocation.
        unsafe { self.0.dealloc(ptr.as_ptr(), layout) }
    }

    unsafe fn grow(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<u8>, AllocationError> {
        // `GlobalAlloc::realloc` cannot change the alignment. Copy for a new alignment.
        if old.align() != new.align() {
            // SAFETY: The caller gives the guarantees of `BufferAllocator::grow`.
            return unsafe { grow_by_copy(self, ptr, old, new) };
        }
        // SAFETY: `ptr` comes from this allocator with layout `old`, and `new.size()` is not
        // zero because it is equal to or larger than `old.size()`, which is not zero:
        // `allocate` refuses a layout of zero size.
        let ptr = unsafe { self.0.realloc(ptr.as_ptr(), old, new.size()) };
        NonNull::new(ptr).ok_or(AllocationError::OutOfMemory)
    }
}

/// Uses an [`allocator_api2::alloc::Allocator`] as a [`BufferAllocator`].
#[cfg(feature = "allocator-api2")]
#[derive(Debug, Default)]
pub struct FromAllocatorApi2<A>(pub A);

// SAFETY: `Allocator` gives the same guarantees as `BufferAllocator`. `BufferAllocator` always
// deallocates with the layout of the allocation, and that layout fits the returned block.
#[cfg(feature = "allocator-api2")]
unsafe impl<A: allocator_api2::alloc::Allocator + Send + Sync> BufferAllocator
    for FromAllocatorApi2<A>
{
    fn allocate(&self, layout: Layout) -> Result<NonNull<u8>, AllocationError> {
        self.0
            .allocate(layout)
            .map(NonNull::cast)
            .map_err(|_| AllocationError::OutOfMemory)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        // SAFETY: The caller gives the pointer and the layout of an earlier allocation.
        unsafe { self.0.deallocate(ptr, layout) }
    }

    unsafe fn grow(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<u8>, AllocationError> {
        // SAFETY: The caller gives the guarantees that `Allocator::grow` requires.
        unsafe { self.0.grow(ptr, old, new) }
            .map(NonNull::cast)
            .map_err(|_| AllocationError::OutOfMemory)
    }
}

// SAFETY: A shared reference gives the guarantees of the allocator that it points to.
unsafe impl<A: BufferAllocator + ?Sized> BufferAllocator for &A {
    fn allocate(&self, layout: Layout) -> Result<NonNull<u8>, AllocationError> {
        (**self).allocate(layout)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        // SAFETY: The caller gives the guarantees of `BufferAllocator::deallocate`.
        unsafe { (**self).deallocate(ptr, layout) }
    }

    unsafe fn grow(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<u8>, AllocationError> {
        // SAFETY: The caller gives the guarantees of `BufferAllocator::grow`.
        unsafe { (**self).grow(ptr, old, new) }
    }
}

/// The global allocator as a [`BufferAllocator`], for [`ScratchBuffer::new`](super::ScratchBuffer::new).
///
/// Like `Vec`, it aborts through [`handle_alloc_error`](alloc::alloc::handle_alloc_error) when
/// the global allocator has no memory. It returns an error only for a layout of zero size.
pub struct Global;

/// The global allocator as a `'static` value, for APIs that take `&'static dyn BufferAllocator`.
pub static GLOBAL: Global = Global;

// SAFETY: The global allocator gives the guarantees of `BufferAllocator`.
unsafe impl BufferAllocator for Global {
    fn allocate(&self, layout: Layout) -> Result<NonNull<u8>, AllocationError> {
        if layout.size() == 0 {
            return Err(AllocationError::OutOfMemory);
        }
        // SAFETY: The size of `layout` is not zero.
        let ptr = unsafe { alloc::alloc::alloc(layout) };
        Ok(NonNull::new(ptr).unwrap_or_else(|| alloc::alloc::handle_alloc_error(layout)))
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        // SAFETY: The caller gives the pointer and the layout of an earlier allocation.
        unsafe { alloc::alloc::dealloc(ptr.as_ptr(), layout) }
    }
}

/// A pointer for an allocation of zero bytes at `align`, as an empty `Vec` has.
pub fn dangling(align: usize) -> NonNull<u8> {
    NonNull::new(core::ptr::without_provenance_mut(align)).expect("an alignment should not be zero")
}

/// Memory a [`BufferAllocator`] of the application gave out, freed to it when it drops.
///
/// It never becomes a `Vec`, which frees its memory with the global allocator, so it takes any
/// alignment its allocator gives. Its copies, through [`alloc_like`](MemoryProvider::alloc_like),
/// come from the same allocator.
pub struct AllocatorMemoryProvider {
    allocator: &'static dyn BufferAllocator,
    /// The memory, or a dangling pointer aligned to `layout` when `layout` is empty.
    ptr: NonNull<u8>,
    /// What the memory was allocated with, and is freed with.
    layout: Layout,
}

// SAFETY: The provider owns its memory alone, and `BufferAllocator` is `Send + Sync`.
unsafe impl Send for AllocatorMemoryProvider {}
// SAFETY: As `Send`; `&self` only reads the memory.
unsafe impl Sync for AllocatorMemoryProvider {}

impl AllocatorMemoryProvider {
    /// `capacity` bytes from `allocator` rounded up to a multiple of `align`, none of them
    /// initialized, the first aligned to `align`. A capacity of zero allocates nothing.
    ///
    /// # Errors
    ///
    /// [`AllocationError::OutOfMemory`] when `allocator` has no memory for them, `align` is not
    /// a power of two, or the rounded size is too large for a layout.
    pub fn with_capacity(
        allocator: &'static dyn BufferAllocator,
        capacity: usize,
        align: usize,
    ) -> Result<Self, AllocationError> {
        let layout = padded_layout(capacity, align)?;
        let ptr = match layout.size() {
            0 => dangling(align),
            _ => allocator.allocate(layout)?,
        };
        Ok(Self {
            allocator,
            ptr,
            layout,
        })
    }

    /// `capacity` bytes from the same allocator, as [`with_capacity`](Self::with_capacity).
    ///
    /// # Errors
    ///
    /// As [`with_capacity`](Self::with_capacity).
    pub fn alloc_sibling(&self, capacity: usize, align: usize) -> Result<Self, AllocationError> {
        Self::with_capacity(self.allocator, capacity, align)
    }
}

impl MemoryProvider for AllocatorMemoryProvider {
    fn facts(&self) -> MemoryFacts {
        MemoryFacts {
            align_bytes: self.layout.align(),
            capacity_bytes: self.layout.size(),
            property: AllocationProperty::Other,
            may_alias_mutable_storage: false,
            detach_align_bytes: None,
        }
    }

    // The memory is resident: the policy never forces a copy.
    fn provide(&self, _policy: AccessPolicy) -> Result<&[MaybeUninit<u8>], AccessError> {
        // SAFETY: `ptr` is valid for `layout.size()` bytes while `self` lives.
        Ok(unsafe { core::slice::from_raw_parts(self.ptr.as_ptr().cast(), self.layout.size()) })
    }

    unsafe fn provide_mut(
        &mut self,
        _policy: AccessPolicy,
    ) -> Result<&mut [MaybeUninit<u8>], AccessError> {
        // SAFETY: `ptr` is valid for `layout.size()` bytes, and `&mut self` is exclusive.
        Ok(
            unsafe {
                core::slice::from_raw_parts_mut(self.ptr.as_ptr().cast(), self.layout.size())
            },
        )
    }

    fn grow(&mut self, size: usize, align: usize) -> Result<(), AllocationError> {
        // Don't let the data become less aligned.
        let align = align.max(self.layout.align());
        let grown = padded_layout(size, align)?;
        self.ptr = match self.layout.size() {
            0 => self.allocator.allocate(grown)?,
            // SAFETY: `ptr` comes from `allocator` with `layout`, and `grown` is larger.
            _ => unsafe { self.allocator.grow(self.ptr, self.layout, grown)? },
        };
        self.layout = grown;
        Ok(())
    }

    // Copies stay in the same allocator.
    fn alloc_like(
        &self,
        capacity: usize,
        align: usize,
    ) -> Option<Result<Box<dyn MemoryProvider>, AllocationError>> {
        Some(
            self.alloc_sibling(capacity, align)
                .map(|provider| Box::new(provider) as Box<dyn MemoryProvider>),
        )
    }
}

impl Drop for AllocatorMemoryProvider {
    fn drop(&mut self) {
        if self.layout.size() != 0 {
            // SAFETY: `ptr` comes from `allocator` with `layout`, and is freed once, here.
            unsafe { self.allocator.deallocate(self.ptr, self.layout) }
        }
    }
}

// The tests need std (the system allocator and test_log).
#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use crate::bytes::{Bytes, ScratchBuffer, SplitPolicy, native::MAX_ALIGN_BYTES as MAX_ALIGN};
    use alloc::{boxed::Box, format, vec};
    use core::sync::atomic::{AtomicUsize, Ordering};
    #[cfg(feature = "dyn-stack")]
    use {
        crate::bytes::DynStackAllocator,
        dyn_stack::{MemStack, StackReq, mem::MemBuffer},
    };

    /// Counts the calls that reach it, and refuses allocations above `limit` live bytes.
    struct Counting {
        inner: FromGlobalAlloc<std::alloc::System>,
        allocs: AtomicUsize,
        grows: AtomicUsize,
        frees: AtomicUsize,
        live: AtomicUsize,
        limit: usize,
    }

    impl Counting {
        /// A new allocator for one test. Each test has its own, so tests can run in parallel.
        fn leak(limit: usize) -> &'static Self {
            Box::leak(Box::new(Self {
                inner: FromGlobalAlloc(std::alloc::System),
                allocs: AtomicUsize::new(0),
                grows: AtomicUsize::new(0),
                frees: AtomicUsize::new(0),
                live: AtomicUsize::new(0),
                limit,
            }))
        }

        fn counts(&self) -> (usize, usize, usize) {
            (
                self.allocs.load(Ordering::Relaxed),
                self.grows.load(Ordering::Relaxed),
                self.frees.load(Ordering::Relaxed),
            )
        }

        fn live(&self) -> usize {
            self.live.load(Ordering::Relaxed)
        }

        fn reserve(&self, size: usize) -> Result<(), AllocationError> {
            if self.live() + size > self.limit {
                return Err(AllocationError::OutOfMemory);
            }
            self.live.fetch_add(size, Ordering::Relaxed);
            Ok(())
        }
    }

    unsafe impl BufferAllocator for Counting {
        fn allocate(&self, layout: Layout) -> Result<NonNull<u8>, AllocationError> {
            self.reserve(layout.size())?;
            self.allocs.fetch_add(1, Ordering::Relaxed);
            self.inner.allocate(layout)
        }

        unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
            self.frees.fetch_add(1, Ordering::Relaxed);
            self.live.fetch_sub(layout.size(), Ordering::Relaxed);
            unsafe { self.inner.deallocate(ptr, layout) }
        }

        unsafe fn grow(
            &self,
            ptr: NonNull<u8>,
            old: Layout,
            new: Layout,
        ) -> Result<NonNull<u8>, AllocationError> {
            self.reserve(new.size() - old.size())?;
            self.grows.fetch_add(1, Ordering::Relaxed);
            unsafe { self.inner.grow(ptr, old, new) }
        }
    }

    #[test_log::test]
    fn zeroed_in_allocates_once_and_frees_on_drop() {
        let arena = Counting::leak(usize::MAX);
        let bytes = Bytes::zeroed_in(arena, 10, 4).unwrap();
        assert_eq!(&bytes[..], &[0; 10]);
        assert_eq!(bytes.capacity(), 12);
        assert_eq!(arena.counts(), (1, 0, 0));

        drop(bytes);
        assert_eq!(arena.counts(), (1, 0, 1));
        assert_eq!(arena.live(), 0);
    }

    #[test_log::test]
    fn zero_capacity_does_not_allocate() {
        let arena = Counting::leak(usize::MAX);
        let mut bytes = Bytes::with_capacity_in(arena, 0, 8).unwrap();
        assert_eq!(arena.counts(), (0, 0, 0));

        bytes.extend_from_byte_slice(&[1, 2, 3]);
        assert_eq!(&bytes[..], &[1, 2, 3]);
        assert_eq!(arena.counts(), (1, 0, 0));
        drop(bytes);
        assert_eq!(arena.live(), 0);
    }

    #[test_log::test]
    fn try_into_vec_never_returns_allocator_memory() {
        let arena = Counting::leak(usize::MAX);
        // Alignment 1 and a capacity of whole `u8`s: every other check of `try_into_vec` passes.
        let bytes = Bytes::from_slice_in(arena, &[1, 2, 3, 4], 1).unwrap();
        let bytes = bytes.try_into_vec::<u8>().unwrap_err();
        assert_eq!(&bytes[..], &[1, 2, 3, 4]);
        drop(bytes);
        assert_eq!(arena.counts(), (1, 0, 1));
    }

    #[test_log::test]
    fn clone_stays_in_the_allocator() {
        let arena = Counting::leak(usize::MAX);
        let bytes = Bytes::from_slice_in(arena, &[1, 2, 3, 4], 4).unwrap();
        let copy = bytes.clone();
        assert_eq!(copy, bytes);
        assert_eq!(copy.property(), AllocationProperty::Other);
        assert_eq!(arena.counts(), (2, 0, 0));
        drop((bytes, copy));
        assert_eq!(arena.live(), 0);
    }

    #[test_log::test]
    fn extend_grows_in_the_allocator() {
        let arena = Counting::leak(usize::MAX);
        let mut bytes = Bytes::from_slice_in(arena, &[1, 2, 3, 4], 4).unwrap();
        bytes.extend_from_byte_slice(&[5, 6, 7, 8, 9]);
        assert_eq!(&bytes[..], &[1, 2, 3, 4, 5, 6, 7, 8, 9]);
        // `extend_from_byte_slice` asks for `MAX_ALIGN`, so the data becomes more aligned.
        assert_eq!(bytes.align(), MAX_ALIGN);
        assert_eq!(arena.counts(), (1, 1, 0));
        drop(bytes);
        assert_eq!(arena.live(), 0);
    }

    #[test_log::test]
    fn owned_split_stays_in_the_allocator() {
        let arena = Counting::leak(usize::MAX);
        let bytes = Bytes::from_slice_in(arena, &[1, 2, 3, 4], 2).unwrap();
        let (left, right) = bytes.split(2, SplitPolicy::Owned).unwrap();
        assert_eq!((&left[..], &right[..]), (&[1, 2][..], &[3, 4][..]));
        assert_eq!(left.align(), 2);
        // One for the original, which is released, and one for each half.
        assert_eq!(arena.counts(), (3, 0, 1));
        drop((left, right));
        assert_eq!(arena.live(), 0);
    }

    #[test_log::test]
    fn shared_split_copies_on_write_into_the_allocator() {
        let arena = Counting::leak(usize::MAX);
        let bytes = Bytes::from_slice_in(arena, &[1, 2, 3, 4], 2).unwrap();
        let (mut left, right) = bytes.split(2, SplitPolicy::Shared).unwrap();
        assert_eq!(arena.counts(), (1, 0, 0));

        left[0] = 9;
        assert_eq!((&left[..], &right[..]), (&[9, 2][..], &[3, 4][..]));
        assert_eq!(arena.counts(), (2, 0, 0));
        drop((left, right));
        assert_eq!(arena.live(), 0);
    }

    /// Read-only data, as weights in flash.
    #[cfg(feature = "shared-bytes")]
    static WEIGHTS: [u8; 4] = [1, 2, 3, 4];

    #[cfg(feature = "shared-bytes")]
    #[test_log::test]
    fn shared_bytes_copy_on_write_into_the_allocator() {
        let arena = Counting::leak(usize::MAX);
        let bytes = Bytes::from_shared_in(
            bytes::Bytes::from_static(&WEIGHTS),
            AllocationProperty::Other,
            arena,
        );

        // Reads, clones and splits don't copy.
        let (left, right) = bytes.clone().split(2, SplitPolicy::Shared).unwrap();
        assert_eq!((&left[..], &right[..]), (&[1, 2][..], &[3, 4][..]));
        // `try_into_vec` fails without a copy.
        let mut bytes = bytes.try_into_vec::<u8>().unwrap_err();
        assert_eq!(arena.counts(), (0, 0, 0));

        // The first write copies into the allocator, and so do writes to the halves.
        bytes[0] = 9;
        let mut right = right;
        right[0] = 7;
        assert_eq!(&bytes[..], &[9, 2, 3, 4]);
        assert_eq!(&right[..], &[7, 4]);
        assert_eq!(WEIGHTS, [1, 2, 3, 4]);
        assert_eq!(arena.counts(), (2, 0, 0));
        drop((bytes, left, right));
        assert_eq!(arena.live(), 0);
    }

    #[test_log::test]
    fn exhausted_allocator_returns_an_error() {
        let arena = Counting::leak(16);
        let bytes = Bytes::zeroed_in(arena, 16, 4).unwrap();
        assert_eq!(
            Bytes::zeroed_in(arena, 1, 1).unwrap_err(),
            AllocationError::OutOfMemory
        );
        drop(bytes);
        Bytes::zeroed_in(arena, 16, 4).unwrap();
    }

    #[test_log::test]
    #[should_panic(expected = "failed to clone 16 bytes")]
    fn clone_panics_when_the_allocator_is_exhausted() {
        let arena = Counting::leak(16);
        let bytes = Bytes::zeroed_in(arena, 16, 4).unwrap();
        let _ = bytes.clone();
    }

    /// Above the global allocator's limit, as a DMA buffer on a 32-byte cache line needs: the
    /// alignment holds for the memory, its clone and its growth, all in the arena.
    #[test_log::test]
    fn alignment_above_the_global_limit_is_honored() {
        let arena = Counting::leak(usize::MAX);
        let align = 2 * MAX_ALIGN;
        let mut bytes = Bytes::zeroed_in(arena, 48, align).unwrap();
        assert_eq!(bytes.align(), align);
        assert_eq!(bytes.as_ptr().align_offset(align), 0);
        assert_eq!(bytes.capacity(), 64);

        let clone = bytes.clone();
        assert_eq!(clone.as_ptr().align_offset(align), 0);
        bytes.extend_from_byte_slice(&[1; 64]);
        assert_eq!(bytes.as_ptr().align_offset(align), 0);
        assert_eq!(bytes.align(), align);
        assert_eq!(&bytes[48..], &[1; 64]);
        // Allocated, cloned and grown in the arena, none from the global allocator.
        assert_eq!(arena.counts().0 + arena.counts().1, 3);
    }

    /// Writing to shared bytes copies them, and the copy keeps their alignment.
    #[test_log::test]
    fn copy_on_write_keeps_the_alignment() {
        let arena = Counting::leak(usize::MAX);
        // A page: a copy at `MAX_ALIGN` is this aligned only by rare chance.
        let align = 4096;
        let shared = Bytes::zeroed_in(arena, 64, align).unwrap().into_shared();
        let mut view = shared.view(0, 64).unwrap();
        view[0] = 9;
        assert_eq!(view.as_ptr().align_offset(align), 0);
        assert_eq!(shared[0], 0);
    }

    /// A capacity that no layout holds, or an alignment that is not a power of two, is an error
    /// from every constructor: no overflow, no division by zero and no smaller buffer.
    #[test_log::test]
    fn an_invalid_layout_is_an_error() {
        let arena = Counting::leak(usize::MAX);
        let native = Bytes::from_elems(vec![1u8]);
        let in_arena = Bytes::zeroed_in(arena, 8, 8).unwrap();
        let shared = Bytes::zeroed_in(arena, 8, 8).unwrap().into_shared();
        let error = Some(AllocationError::OutOfMemory);
        for (capacity, align) in [
            (usize::MAX, 8),
            (usize::MAX, 64),
            (isize::MAX.unsigned_abs(), 8),
            (1, 0),
            (1, 3),
        ] {
            let case = format!("capacity {capacity}, align {align}");
            let made = Bytes::with_capacity_in(arena, capacity, align);
            assert_eq!(made.err(), error, "with_capacity_in, {case}");
            let made = Bytes::zeroed_in(arena, capacity, align);
            assert_eq!(made.err(), error, "zeroed_in, {case}");
            for (memory, like) in [
                ("native", &native),
                ("allocator", &in_arena),
                ("shared", &shared),
            ] {
                let made = like.with_capacity_like(capacity, align);
                assert_eq!(made.err(), error, "with_capacity_like {memory}, {case}");
            }
            // `with_capacity` answers an alignment above its limit before it looks at the size.
            let expected = if align > MAX_ALIGN {
                Some(AllocationError::UnsupportedOperation)
            } else {
                error.clone()
            };
            let made = Bytes::with_capacity(capacity, align);
            assert_eq!(made.err(), expected, "with_capacity, {case}");
        }
        // Only the two buffers made above.
        assert_eq!(arena.counts(), (2, 0, 0));
    }

    /// Counts the calls to `alloc`, and passes none of zero size on to the system allocator.
    struct CountingHeap(AtomicUsize);

    // SAFETY: Forwards to `System`, or returns null.
    unsafe impl GlobalAlloc for CountingHeap {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            self.0.fetch_add(1, Ordering::Relaxed);
            if layout.size() == 0 {
                return core::ptr::null_mut();
            }
            // SAFETY: The size of `layout` is not zero.
            unsafe { std::alloc::System.alloc(layout) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            // SAFETY: The caller's guarantees.
            unsafe { std::alloc::System.dealloc(ptr, layout) }
        }
    }

    /// `GlobalAlloc::alloc` is undefined behavior for a zero size, so the call must not reach the
    /// heap: an error alone could be the heap's null pointer.
    #[test_log::test]
    fn global_alloc_adapter_refuses_a_zero_sized_layout() {
        let arena = FromGlobalAlloc(CountingHeap(AtomicUsize::new(0)));
        assert_eq!(
            arena.allocate(Layout::new::<()>()),
            Err(AllocationError::OutOfMemory)
        );
        assert_eq!(arena.0.0.load(Ordering::Relaxed), 0);
    }

    #[test_log::test]
    fn global_alloc_adapter_grows_to_a_new_alignment() {
        let arena = FromGlobalAlloc(std::alloc::System);
        let old = Layout::from_size_align(4, 1).unwrap();
        let new = Layout::from_size_align(32, 16).unwrap();
        unsafe {
            let ptr = arena.allocate(old).unwrap();
            ptr.as_ptr()
                .copy_from_nonoverlapping([1, 2, 3, 4].as_ptr(), 4);
            let ptr = arena.grow(ptr, old, new).unwrap();
            assert_eq!(ptr.as_ptr().align_offset(16), 0);
            assert_eq!(core::slice::from_raw_parts(ptr.as_ptr(), 4), &[1, 2, 3, 4]);
            arena.deallocate(ptr, new);
        }
    }

    #[test_log::test]
    fn from_fn_in_writes_each_element_into_the_allocator() {
        let arena = Counting::leak(usize::MAX);
        let bytes = Bytes::from_fn_in(arena, 5, |i| u32::try_from(i * 10).unwrap()).unwrap();
        assert_eq!(bytes.align(), align_of::<u32>());
        assert_eq!(bytes.len(), 20);
        assert_eq!(
            bytemuck::cast_slice::<u8, u32>(&bytes),
            &[0, 10, 20, 30, 40]
        );
        assert_eq!(arena.counts(), (1, 0, 0));
        let bytes = bytes.try_into_vec::<u32>().unwrap_err();
        drop(bytes);
        assert_eq!(arena.live(), 0);
    }

    #[test_log::test]
    fn from_fn_without_an_allocator_becomes_a_vec_without_a_copy() {
        let bytes = Bytes::from_fn(4, |i| f32::from(u8::try_from(i).unwrap()));
        let ptr = bytes.as_ptr();
        let vec = bytes.try_into_vec::<f32>().unwrap();
        assert_eq!(vec, [0.0, 1.0, 2.0, 3.0]);
        assert_eq!(vec.as_ptr().cast::<u8>(), ptr);
    }

    #[test_log::test]
    fn output_like_an_input_stays_in_the_allocator() {
        let arena = Counting::leak(usize::MAX);
        let input = Bytes::from_slice_in(arena, &[1, 2, 3, 4], 1).unwrap();
        let output = input
            .from_fn_like(3, |i| u16::try_from(i).unwrap())
            .unwrap();
        assert_eq!(bytemuck::cast_slice::<u8, u16>(&output), &[0, 1, 2]);
        assert_eq!(output.align(), align_of::<u16>());
        assert_eq!(output.property(), AllocationProperty::Other);
        assert_eq!(arena.counts(), (2, 0, 0));
        drop((input, output));
        assert_eq!(arena.live(), 0);
    }

    #[test_log::test]
    fn output_like_an_exhausted_allocator_is_an_error() {
        let arena = Counting::leak(4);
        let input = Bytes::from_slice_in(arena, &[1, 2, 3, 4], 1).unwrap();
        assert_eq!(
            input.with_capacity_like(1, 1).unwrap_err(),
            AllocationError::OutOfMemory
        );
    }

    #[test_log::test]
    fn output_like_global_memory_becomes_a_vec_without_a_copy() {
        let input = Bytes::from_elems(vec![1u8, 2, 3]);
        let output = input
            .from_fn_like(2, |i| f32::from(u8::try_from(i).unwrap()))
            .unwrap();
        let ptr = output.as_ptr();
        let vec = output.try_into_vec::<f32>().unwrap();
        assert_eq!(vec, [0.0, 1.0]);
        assert_eq!(vec.as_ptr().cast::<u8>(), ptr);
    }

    #[test_log::test]
    fn spare_capacity_and_set_len_write_an_output_in_place() {
        let arena = Counting::leak(usize::MAX);
        let mut bytes = Bytes::with_capacity_in(arena, 6, 2).unwrap();
        let spare = bytes.spare_capacity_mut();
        assert_eq!(spare.len(), 6);
        // Write in any order, as a scatter or a gather does.
        for i in (0..6).rev() {
            spare[i].write(u8::try_from(i).unwrap());
        }
        // SAFETY: The first 6 bytes are initialized.
        unsafe { bytes.set_len(6) };
        assert_eq!(&bytes[..], &[0, 1, 2, 3, 4, 5]);
        assert!(bytes.spare_capacity_mut().is_empty());
        assert_eq!(arena.counts(), (1, 0, 0));
    }

    #[test_log::test]
    fn spare_capacity_of_global_memory_becomes_a_vec() {
        let mut bytes = Bytes::with_capacity(8, 4).unwrap();
        for (i, byte) in bytes.spare_capacity_mut().iter_mut().enumerate() {
            byte.write(u8::try_from(i).unwrap());
        }
        // SAFETY: The 8 bytes of capacity are initialized.
        unsafe { bytes.set_len(8) };
        // The alignment of the memory is the alignment of `u32`.
        let vec = bytes.try_into_vec::<u32>().unwrap();
        assert_eq!(
            vec,
            [
                u32::from_ne_bytes([0, 1, 2, 3]),
                u32::from_ne_bytes([4, 5, 6, 7])
            ]
        );
    }

    #[test_log::test]
    fn scratch_buffer_has_any_alignment_and_frees_on_drop() {
        let arena = Counting::leak(usize::MAX);
        let layout = Layout::from_size_align(256, 64).unwrap();
        let mut scratch = ScratchBuffer::new_in(arena, layout).unwrap();
        let memory = scratch.as_uninit_mut();
        assert_eq!(memory.len(), 256);
        assert_eq!(memory.as_ptr().align_offset(64), 0);
        assert_eq!(scratch.layout(), layout);
        assert_eq!(arena.counts(), (1, 0, 0));
        drop(scratch);
        assert_eq!(arena.counts(), (1, 0, 1));

        let empty = ScratchBuffer::new_in(arena, Layout::from_size_align(0, 64).unwrap());
        assert!(empty.unwrap().as_uninit_mut().is_empty());
        assert_eq!(arena.counts(), (1, 0, 1));

        let mut global = ScratchBuffer::new(layout);
        assert_eq!(global.as_uninit_mut().as_ptr().align_offset(64), 0);
    }

    #[test_log::test]
    fn scratch_buffer_reports_an_exhausted_allocator() {
        let arena = Counting::leak(16);
        let layout = Layout::from_size_align(32, 8).unwrap();
        assert_eq!(
            ScratchBuffer::new_in(arena, layout).unwrap_err(),
            AllocationError::OutOfMemory
        );
    }

    #[cfg(feature = "dyn-stack")]
    #[test_log::test]
    fn dyn_stack_buffers_come_from_the_allocator() {
        let arena = Counting::leak(usize::MAX);
        // The packing buffers of a matrix multiplication, aligned for SIMD.
        let req = StackReq::new_aligned::<f32>(100, 64).and(StackReq::new_aligned::<f32>(50, 64));
        let mut buffer = MemBuffer::new_in(req, DynStackAllocator(arena as &dyn BufferAllocator));
        assert_eq!(arena.counts(), (1, 0, 0));

        let stack = MemStack::new(&mut buffer);
        let (lhs, stack) = stack.make_aligned_uninit::<f32>(100, 64);
        let (rhs, _) = stack.make_aligned_uninit::<f32>(50, 64);
        assert_eq!((lhs.len(), rhs.len()), (100, 50));
        assert_eq!(lhs.as_ptr().align_offset(64), 0);
        drop(buffer);
        assert_eq!(arena.counts(), (1, 0, 1));
        assert_eq!(arena.live(), 0);
    }

    #[cfg(feature = "dyn-stack")]
    #[test_log::test]
    fn a_scratch_buffer_can_back_a_dyn_stack() {
        let arena = Counting::leak(usize::MAX);
        let req = StackReq::new_aligned::<f32>(64, 64);
        let mut scratch = ScratchBuffer::new_in(arena, req.layout().unwrap()).unwrap();
        // Use the same buffer for each call: only one allocation.
        for _ in 0..3 {
            let stack = MemStack::new(scratch.as_uninit_mut());
            let (packed, _) =
                stack.make_aligned_with::<f32>(64, 64, |i| f32::from(u8::try_from(i).unwrap()));
            assert_eq!(packed[63], 63.0);
        }
        assert_eq!(arena.counts(), (1, 0, 0));
    }
}
