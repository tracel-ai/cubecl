//! What a memory provider answers of its memory, and why growing it fails.

use super::AllocationProperty;

/// What a [`MemoryProvider`](super::MemoryProvider) answers of its memory without reading it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryFacts {
    /// A power of two the first byte served is aligned to at least: lazy memory answers one
    /// its materialized memory will have, or 1.
    pub align_bytes: usize,
    /// How many bytes the allocation holds, initialized or not.
    pub capacity_bytes: usize,
    /// The kind of memory.
    pub property: AllocationProperty,
    /// Whether the bytes may share storage with another owner that can write to it,
    /// whatever guard restricts when that owner writes. Sharing storage nobody writes does
    /// not count, and neither does storage the bytes were copied out of.
    pub may_alias_mutable_storage: bool,
    /// The alignment of the layout [`try_detach`](super::MemoryProvider::try_detach) hands the memory over
    /// with, or `None` when it never hands it over.
    pub detach_align_bytes: Option<usize>,
}

/// Why memory for a [`MemoryProvider`](super::MemoryProvider) was not allocated, or did
/// not grow.
#[derive(Debug, Clone, PartialEq)]
pub enum AllocationError {
    /// The memory can't grow.
    UnsupportedOperation,
    /// The host, or the allocator asked, could not allocate the memory.
    OutOfMemory,
}

impl core::fmt::Display for AllocationError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::UnsupportedOperation => f.write_str("the memory does not support this operation"),
            Self::OutOfMemory => f.write_str("the allocator has no memory for this allocation"),
        }
    }
}

impl core::error::Error for AllocationError {}
