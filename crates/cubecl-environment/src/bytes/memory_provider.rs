use super::{AccessError, AccessPolicy, AllocationProperty, SplitError};
use alloc::boxed::Box;
use core::{any::Any, mem::MaybeUninit, ptr::NonNull};

/// Where the memory of a [`Bytes`](super::Bytes) lies and how it is reached: a heap
/// allocation, a file read on first use, a view of shared bytes, a device's staging buffer.
///
/// A [`Bytes`](super::Bytes) holds one provider and reaches its memory only through it,
/// so a backend hands host memory out as bytes by implementing this.
///
/// # Guarantees
///
/// - [`facts`](Self::facts) materializes no lazy memory and invalidates no memory provided
///   before.
/// - [`provide`](Self::provide) and [`provide_mut`](Self::provide_mut) serve the whole
///   allocation, [`MemoryFacts::capacity_bytes`] long, and copy only where the policy
///   allows.
/// - A provider serves every thread that holds the bytes, which is why it is `Send + Sync`.
pub trait MemoryProvider: Any + Send + Sync {
    /// What the memory is.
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
    /// # Errors
    ///
    /// - [`AllocationError::UnsupportedOperation`] when the memory can't grow, which a
    ///   provider answers by default.
    /// - [`AllocationError::OutOfMemory`] when the host can't allocate the grown memory.
    fn grow(&mut self, _size: usize, _align: usize) -> Result<(), AllocationError> {
        Err(AllocationError::UnsupportedOperation)
    }

    /// Hands the allocation over to the caller, who frees it: memory the global allocator
    /// gave out with a layout of [`MemoryFacts::capacity_bytes`] at
    /// [`MemoryFacts::detach_align_bytes`]. `None` when the memory is not the global
    /// allocator's to hand over, which a provider answers by default.
    ///
    /// An implementation answering memory of another layout makes the caller free it with
    /// the wrong one, which is undefined behavior.
    fn try_detach(&mut self) -> Option<NonNull<u8>> {
        None
    }
}

/// What the memory of a [`MemoryProvider`] is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryFacts {
    /// The alignment the first byte has.
    pub align_bytes: usize,
    /// How many bytes the allocation holds, initialized or not.
    pub capacity_bytes: usize,
    /// The kind of memory.
    pub property: AllocationProperty,
    /// Whether the bytes may share storage with another owner that can write to it,
    /// whatever guard restricts when that owner writes. Sharing storage nobody writes does
    /// not count, and neither does storage the bytes were copied out of.
    pub may_alias_mutable_storage: bool,
    /// The alignment of the layout [`MemoryProvider::try_detach`] hands the memory over
    /// with, or `None` when it never hands it over.
    pub detach_align_bytes: Option<usize>,
}

/// Errors that may occur when growing the memory of a [`MemoryProvider`].
#[derive(Debug, Clone, PartialEq)]
pub enum AllocationError {
    /// The memory can't grow.
    UnsupportedOperation,
    /// The host could not allocate the memory.
    OutOfMemory,
}

/// `memory` as the bytes it holds.
///
/// # Safety
///
/// Every byte of `memory` is initialized.
pub unsafe fn initialized(memory: &[MaybeUninit<u8>]) -> &[u8] {
    // SAFETY: `MaybeUninit<u8>` and `u8` share a layout, and the caller vouches for the bytes.
    unsafe { core::slice::from_raw_parts(memory.as_ptr().cast(), memory.len()) }
}

/// `memory` as the bytes it holds, for writing.
///
/// # Safety
///
/// Every byte of `memory` is initialized, and the caller writes only initialized bytes.
pub unsafe fn initialized_mut(memory: &mut [MaybeUninit<u8>]) -> &mut [u8] {
    // SAFETY: `MaybeUninit<u8>` and `u8` share a layout, and the caller vouches for the bytes.
    unsafe { core::slice::from_raw_parts_mut(memory.as_mut_ptr().cast(), memory.len()) }
}

/// `bytes` as memory, which is read only through a shared slice.
pub fn as_uninit(bytes: &[u8]) -> &[MaybeUninit<u8>] {
    // SAFETY: `MaybeUninit<u8>` and `u8` share a layout, and a shared slice writes nothing.
    unsafe { core::slice::from_raw_parts(bytes.as_ptr().cast(), bytes.len()) }
}
