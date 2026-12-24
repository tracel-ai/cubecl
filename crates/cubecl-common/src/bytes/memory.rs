//! The provider a [`Bytes`](super::Bytes) holds, inline when it is one of this crate's
//! allocations.

use super::{
    AccessPolicy, AllocationError, MemoryProvider,
    aligned::AlignedMemoryProvider,
    allocator::AllocatorMemoryProvider,
    native::{MAX_ALIGN_BYTES, NativeMemoryProvider},
};
use alloc::{alloc::Layout, boxed::Box};
use core::ops::{Deref, DerefMut};

/// The provider of a [`Bytes`](super::Bytes).
///
/// Memory from the global allocator or from a [`BufferAllocator`](super::BufferAllocator)
/// keeps its provider inline, so such bytes cost one allocation, of their memory, and none from
/// the global allocator for the provider: a user of a `BufferAllocator` may have no global heap
/// to spare. Every other provider is boxed.
pub enum Memory {
    Native(NativeMemoryProvider),
    Allocator(AllocatorMemoryProvider),
    Other(Box<dyn MemoryProvider>),
}

/// The layout of `capacity` bytes rounded up to a multiple of `align`, at `align`.
///
/// # Errors
///
/// [`AllocationError::OutOfMemory`] when `align` is not a power of two, or the rounded size is
/// too large for a layout.
pub fn padded_layout(capacity: usize, align: usize) -> Result<Layout, AllocationError> {
    // A valid layout's size still fits once rounded, so the padding can't overflow.
    Layout::from_size_align(capacity, align)
        .map(|layout| layout.pad_to_align())
        .map_err(|_| AllocationError::OutOfMemory)
}

impl Memory {
    /// `capacity` bytes, none of them initialized, in the same memory as this: from the same
    /// allocator, or the global allocator when this memory has none of its own to allocate
    /// from. Native and allocator memory round `capacity` up to a multiple of `align`.
    ///
    /// # Errors
    ///
    /// [`AllocationError::OutOfMemory`] when the memory has no room for them, or `align` is not
    /// a power of two.
    pub fn allocate_like(&self, capacity: usize, align: usize) -> Result<Self, AllocationError> {
        match self {
            Self::Native(_) => Self::global(capacity, align),
            Self::Allocator(provider) => {
                provider.alloc_sibling(capacity, align).map(Self::Allocator)
            }
            Self::Other(provider) => {
                let rounded = padded_layout(capacity, align)?.size();
                match provider.alloc_like(rounded, align) {
                    Some(provider) => provider.map(Self::Other),
                    None => Self::global(capacity, align),
                }
            }
        }
    }

    /// `capacity` bytes from the global allocator, the first aligned to `align`. Up to
    /// [`MAX_ALIGN_BYTES`], none of them are initialized and `capacity` is rounded up to a
    /// multiple of `align`, which a `Vec` can take over; above, they are zeroed, at an alignment
    /// of their own.
    ///
    /// # Errors
    ///
    /// [`AllocationError::OutOfMemory`] when `align` is not a power of two, or the size is too
    /// large for a layout. The process aborts, as with `Vec`, when the host has no memory.
    pub fn global(capacity: usize, align: usize) -> Result<Self, AllocationError> {
        if align > MAX_ALIGN_BYTES {
            let layout = Layout::from_size_align(capacity, align)
                .map_err(|_| AllocationError::OutOfMemory)?;
            let provider = AlignedMemoryProvider::zeroed(layout)
                .unwrap_or_else(|| alloc::alloc::handle_alloc_error(layout));
            return Ok(Self::Other(Box::new(provider)));
        }
        NativeMemoryProvider::with_capacity(padded_layout(capacity, align)?.size(), align)
            .map(Self::Native)
            .map_err(|_| AllocationError::OutOfMemory)
    }

    /// A copy of `data` at the start of new memory like this, as
    /// [`allocate_like`](Self::allocate_like).
    ///
    /// # Errors
    ///
    /// As [`allocate_like`](Self::allocate_like).
    pub fn copy_like(&self, data: &[u8], align: usize) -> Result<Self, AllocationError> {
        let mut memory = self.allocate_like(data.len(), align)?;
        memory.write_start(data);
        Ok(memory)
    }

    /// A copy of `data` at the start of new memory from the global allocator, as
    /// [`global`](Self::global).
    ///
    /// # Errors
    ///
    /// As [`global`](Self::global).
    pub fn copy_global(data: &[u8], align: usize) -> Result<Self, AllocationError> {
        let copy = if align > MAX_ALIGN_BYTES {
            AlignedMemoryProvider::with_data(data, align)
                .map(|provider| Self::Other(Box::new(provider)))
        } else {
            NativeMemoryProvider::with_data(data, align).map(Self::Native)
        };
        copy.map_err(|_| AllocationError::OutOfMemory)
    }

    /// The provider, boxed.
    pub fn into_boxed(self) -> Box<dyn MemoryProvider> {
        match self {
            Self::Native(provider) => Box::new(provider),
            Self::Allocator(provider) => Box::new(provider),
            Self::Other(provider) => provider,
        }
    }

    /// Writes `data` at the start of new, resident memory.
    fn write_start(&mut self, data: &[u8]) {
        // SAFETY: only the initialized bytes of `data` are written.
        let memory = unsafe { self.provide_mut(AccessPolicy::allow_copy()) }
            .expect("new memory should be resident");
        memory[..data.len()].write_copy_of_slice(data);
    }
}

impl From<Box<dyn MemoryProvider>> for Memory {
    fn from(provider: Box<dyn MemoryProvider>) -> Self {
        Self::Other(provider)
    }
}

impl Deref for Memory {
    type Target = dyn MemoryProvider;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Native(provider) => provider,
            Self::Allocator(provider) => provider,
            Self::Other(provider) => &**provider,
        }
    }
}

impl DerefMut for Memory {
    fn deref_mut(&mut self) -> &mut Self::Target {
        match self {
            Self::Native(provider) => provider,
            Self::Allocator(provider) => provider,
            Self::Other(provider) => &mut **provider,
        }
    }
}
