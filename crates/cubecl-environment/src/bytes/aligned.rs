//! Zeroed memory at any alignment.

use super::{
    AccessError, AccessPolicy, AllocationError, AllocationProperty, MemoryFacts, MemoryProvider,
    heap_memory::HeapMemory,
};
use alloc::alloc::{Layout, LayoutError};
use core::mem::MaybeUninit;

/// Zeroed memory allocated at an alignment of its own, which may exceed what a `Vec` can be
/// handed.
pub struct AlignedMemoryProvider {
    /// Zeroed when allocated, so every byte is initialized whatever is written.
    memory: HeapMemory,
}

impl AlignedMemoryProvider {
    /// `layout`'s bytes, zeroed, or `None` when the host cannot allocate them.
    pub fn zeroed(layout: Layout) -> Option<Self> {
        Some(Self {
            memory: HeapMemory::zeroed(layout)?,
        })
    }

    /// A copy of `data`, its first byte aligned to `align`.
    ///
    /// # Errors
    ///
    /// When `data.len()` at `align` is not a valid layout.
    pub fn with_data(data: &[u8], align: usize) -> Result<Self, LayoutError> {
        let layout = Layout::from_size_align(data.len(), align)?;
        let mut provider =
            Self::zeroed(layout).unwrap_or_else(|| alloc::alloc::handle_alloc_error(layout));
        provider.memory.memory_mut().write_copy_of_slice(data);
        Ok(provider)
    }
}

impl MemoryProvider for AlignedMemoryProvider {
    fn facts(&self) -> MemoryFacts {
        let layout = self.memory.layout();
        MemoryFacts {
            align_bytes: layout.align(),
            capacity_bytes: layout.size(),
            property: AllocationProperty::Native,
            may_alias_mutable_storage: false,
            detach_align_bytes: None,
        }
    }

    // Aligned memory is resident: the policy never forces a copy.
    fn provide(&self, _policy: AccessPolicy) -> Result<&[MaybeUninit<u8>], AccessError> {
        Ok(self.memory.memory())
    }

    unsafe fn provide_mut(
        &mut self,
        _policy: AccessPolicy,
    ) -> Result<&mut [MaybeUninit<u8>], AccessError> {
        Ok(self.memory.memory_mut())
    }

    fn grow(&mut self, size: usize, align: usize) -> Result<(), AllocationError> {
        let layout = self.memory.layout();
        let grown = Layout::from_size_align(size, align.max(layout.align()))
            .map_err(|_| AllocationError::OutOfMemory)?;
        let mut grown = Self::zeroed(grown).ok_or(AllocationError::OutOfMemory)?;
        grown.memory.memory_mut()[..layout.size()].copy_from_slice(self.memory.memory());
        *self = grown;
        Ok(())
    }
}

// The type is no-std; its tests need std (test_log).
#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;

    fn bytes_of(provider: &AlignedMemoryProvider) -> &[u8] {
        let memory = provider.provide(AccessPolicy::default()).unwrap();
        // SAFETY: aligned memory is zeroed, so initialized.
        unsafe { super::super::initialized(memory) }
    }

    #[test_log::test]
    fn empty_zeroed_memory_lies_at_its_alignment() {
        let provider = AlignedMemoryProvider::zeroed(Layout::from_size_align(0, 4096).unwrap())
            .unwrap();
        let memory = provider.provide(AccessPolicy::default()).unwrap();
        assert_eq!(memory.as_ptr().align_offset(4096), 0);
    }

    #[test_log::test]
    fn grown_memory_keeps_its_bytes_and_zeroes_the_rest() {
        let mut provider = AlignedMemoryProvider::with_data(&[7, 9], 4096).unwrap();
        provider.grow(4, 4096).unwrap();
        assert_eq!(bytes_of(&provider), &[7, 9, 0, 0]);
    }

    #[test_log::test]
    fn grown_memory_keeps_its_alignment() {
        let mut provider = AlignedMemoryProvider::with_data(&[7, 9], 4096).unwrap();
        provider.grow(4, 1).unwrap();
        assert_eq!(provider.facts().align_bytes, 4096);
    }
}
