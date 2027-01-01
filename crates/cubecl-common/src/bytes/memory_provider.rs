use super::{AccessError, AccessPolicy, AllocationError, MemoryFacts, SplitError, initialized};
use alloc::boxed::Box;
use core::{any::Any, mem::MaybeUninit, ptr::NonNull};

/// Where the memory of a [`Bytes`](super::Bytes) lies and how it is reached: a heap
/// allocation, a file read on first use, a view of shared bytes, a device's staging buffer.
///
/// A [`Bytes`](super::Bytes) holds one provider and reaches its memory only through it,
/// so a backend hands host memory out as bytes by implementing this. The trait is `Any` so
/// that the crate can tell the providers it reads in place, a file's, from the others.
///
/// # Guarantees
///
/// - [`facts`](Self::facts) materializes no lazy memory and invalidates no memory provided
///   before.
/// - [`provide`](Self::provide) and [`provide_mut`](Self::provide_mut) serve the whole
///   allocation, [`MemoryFacts::capacity_bytes`] long, and copy only where the policy
///   allows.
pub trait MemoryProvider: Any + Send + Sync {
    /// What the memory is as it stands, which materializing lazy memory, copying shared
    /// memory on write, [`grow`](Self::grow) and [`try_detach`](Self::try_detach) may
    /// change; [`MemoryFacts::capacity_bytes`] shrinks only through `try_detach`.
    fn facts(&self) -> MemoryFacts;

    /// The whole allocation, reached as `policy` allows.
    ///
    /// # Errors
    ///
    /// - [`AccessError::WouldCopy`] when reaching the memory would copy it, materializing
    ///   lazy memory for instance, and `policy` forbids copies.
    /// - [`AccessError::Read`] when materializing the memory fails.
    fn provide(&self, policy: AccessPolicy) -> Result<&[MaybeUninit<u8>], AccessError>;

    /// The whole allocation, reached for writing as `policy` allows.
    ///
    /// # Errors
    ///
    /// - [`AccessError::WouldCopy`] when writing would copy the memory, copying shared
    ///   memory on write for instance, and `policy` forbids copies.
    /// - [`AccessError::Read`] when materializing the memory fails.
    ///
    /// # Safety
    ///
    /// The caller writes only initialized bytes into the memory.
    unsafe fn provide_mut(
        &mut self,
        policy: AccessPolicy,
    ) -> Result<&mut [MaybeUninit<u8>], AccessError>;

    /// The memory before `offset` and from it, as two providers that copy nothing.
    ///
    /// # Assumptions
    ///
    /// - `offset` is at most [`MemoryFacts::capacity_bytes`].
    ///
    /// # Guarantees
    ///
    /// - On error, the provider and its memory are as they were.
    ///
    /// # Errors
    ///
    /// [`SplitError::Unsupported`] when the memory can't be split without a copy, which a
    /// provider answers by default.
    #[allow(clippy::type_complexity)]
    fn split_at(
        &mut self,
        _offset: usize,
    ) -> Result<(Box<dyn MemoryProvider>, Box<dyn MemoryProvider>), SplitError> {
        Err(SplitError::Unsupported)
    }

    /// A provider of the bytes `[start, end)` that copies nothing and outlives `&self`, or
    /// `None` when the memory has no such window, which a provider answers by default.
    ///
    /// # Assumptions
    ///
    /// - `start <= end <= capacity_bytes`.
    fn view(&self, _start: usize, _end: usize) -> Option<Box<dyn MemoryProvider>> {
        None
    }

    /// Another provider of the same memory, copied only when one of them is written, or
    /// `None` when the memory can't be shared so, which a provider answers by default.
    fn duplicate(&self) -> Option<Box<dyn MemoryProvider>> {
        None
    }

    /// Copies the first `buf.len()` bytes of the memory into `buf`, materializing lazy
    /// memory if it has to.
    ///
    /// # Assumptions
    ///
    /// - Lazy memory materializes: the file holds the window, the device answers.
    ///
    /// # Panics
    ///
    /// An implementation may panic when lazy memory fails to materialize, which breaks the
    /// Assumption above.
    ///
    /// # Safety
    ///
    /// `buf.len()` is at most the number of initialized bytes.
    unsafe fn copy_into(&self, buf: &mut [u8]) {
        let memory = self
            .provide(AccessPolicy::default())
            .expect("a provider's memory should be readable on the host");
        // SAFETY: the caller asks for initialized bytes only.
        buf.copy_from_slice(unsafe { initialized(&memory[..buf.len()]) });
    }

    /// Grows the allocation to `size` bytes at least, its first byte aligned to `align` at
    /// least, keeping its bytes.
    ///
    /// # Assumptions
    ///
    /// - `size` is above [`MemoryFacts::capacity_bytes`].
    /// - `align` is a power of two.
    ///
    /// # Errors
    ///
    /// - [`AllocationError::UnsupportedOperation`] when the memory can't grow, which a
    ///   provider answers by default.
    /// - [`AllocationError::OutOfMemory`] when the host can't allocate the grown memory.
    ///
    /// # Panics
    ///
    /// An implementation may panic when an Assumption above is broken.
    fn grow(&mut self, _size: usize, _align: usize) -> Result<(), AllocationError> {
        Err(AllocationError::UnsupportedOperation)
    }

    /// `capacity` bytes, none of them initialized, in the same memory as this one, or `None`
    /// when the memory has no allocator of its own, which a provider answers by default: the
    /// new memory then comes from the global allocator.
    ///
    /// [`Bytes`](super::Bytes) asks for it when it copies its bytes, to clone, split, grow or
    /// copy on write them, and for [`with_capacity_like`](super::Bytes::with_capacity_like),
    /// so that the copy stays in the memory of the original: the same arena, for instance.
    ///
    /// # Assumptions
    ///
    /// - `capacity` is a multiple of `align`, a power of two.
    ///
    /// # Guarantees
    ///
    /// - The memory answered is resident and private: [`provide`](Self::provide) and
    ///   [`provide_mut`](Self::provide_mut) serve it without a copy, whatever the policy.
    /// - It is `capacity` bytes long at least, none of them initialized as far as the caller
    ///   knows, and its first byte is aligned to `align`.
    /// - It meets the Safety section of [`Bytes::from_provider`](super::Bytes::from_provider)
    ///   for every length up to its capacity.
    ///
    /// # Errors
    ///
    /// `Some(Err(AllocationError::OutOfMemory))` when the memory has no room for `capacity`
    /// bytes at `align`.
    #[allow(clippy::type_complexity)]
    fn alloc_like(
        &self,
        _capacity: usize,
        _align: usize,
    ) -> Option<Result<Box<dyn MemoryProvider>, AllocationError>> {
        None
    }

    /// Hands the allocation over to the caller, who frees it, or `None` when the memory is
    /// not the global allocator's to hand over, which a provider answers by default.
    ///
    /// # Guarantees
    ///
    /// - The memory answered is the global allocator's, given out with a layout of
    ///   [`MemoryFacts::capacity_bytes`] at [`MemoryFacts::detach_align_bytes`] as
    ///   [`facts`](Self::facts) answered them just before, and `None` is answered whenever
    ///   that alignment is `None`. The caller of
    ///   [`Bytes::from_provider`](super::Bytes::from_provider) vouches for it, since a
    ///   `Vec` frees what it takes over with that layout.
    fn try_detach(&mut self) -> Option<NonNull<u8>> {
        None
    }
}
