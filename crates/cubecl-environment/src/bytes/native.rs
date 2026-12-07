//! Memory the global allocator gives out, which a `Vec` can take over.

use super::{
    AccessError, AccessPolicy, AllocationError, AllocationProperty, MemoryFacts, MemoryProvider,
    heap_memory::HeapMemory,
};
use alloc::alloc::Layout;
use alloc::vec::Vec;
use core::{alloc::LayoutError, mem::MaybeUninit, ptr::NonNull};

/// The largest alignment of the bytes made from elements, and the alignment deserialized
/// bytes get: bytes are serialized without their alignment.
pub const MAX_ALIGN_BYTES: usize = core::mem::align_of::<u128>();

/// Memory the global allocator gave out, which a `Vec` of elements at its alignment can take
/// over.
pub struct NativeMemoryProvider {
    memory: HeapMemory,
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
        let ptr =
            NonNull::new(elems.as_mut_ptr().cast()).expect("a vector's pointer should not be null");
        // SAFETY: a `Vec`'s memory is the global allocator's, at the layout of its capacity,
        // or dangling and aligned when it holds none; the vector is forgotten.
        let memory = unsafe { HeapMemory::from_raw(ptr, layout) };
        Self { memory }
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
        provider.memory.memory_mut()[..data.len()].write_copy_of_slice(data);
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
            memory: HeapMemory::uninit(layout),
        })
    }
}

impl MemoryProvider for NativeMemoryProvider {
    fn facts(&self) -> MemoryFacts {
        let layout = self.memory.layout();
        MemoryFacts {
            align_bytes: layout.align(),
            capacity_bytes: layout.size(),
            property: AllocationProperty::Native,
            may_alias_mutable_storage: false,
            detach_align_bytes: Some(layout.align()),
        }
    }

    // Native memory is resident: the policy never forces a copy.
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
        assert!(
            align <= MAX_ALIGN_BYTES,
            "a native allocation's alignment should be at most MAX_ALIGN_BYTES"
        );
        assert!(
            size > self.memory.layout().size(),
            "a grown allocation should be larger than it was"
        );
        let min = Layout::from_size_align(size, align).map_err(|_| AllocationError::OutOfMemory)?;
        self.memory.grow(min);
        Ok(())
    }

    // The memory came from the global allocator with the layout `facts` reports.
    fn try_detach(&mut self) -> Option<NonNull<u8>> {
        Some(self.memory.take())
    }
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
        assert_eq!(
            unsafe { super::super::initialized(&memory[..data.len()]) },
            data
        );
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
        assert_eq!(
            unsafe { super::super::initialized(&memory[..32]) },
            &[7; 32]
        );
    }

    #[test_log::test]
    fn written_bytes_are_read_back() {
        let mut provider = NativeMemoryProvider::with_capacity(16, 8).unwrap();
        // SAFETY: only initialized bytes are written.
        let memory = unsafe { provider.provide_mut(AccessPolicy::default()) }.unwrap();
        memory[..2].write_copy_of_slice(&[42, 84]);

        let memory = provider.provide(AccessPolicy::default()).unwrap();
        // SAFETY: the first two bytes were written above.
        assert_eq!(
            unsafe { super::super::initialized(&memory[..2]) },
            &[42, 84]
        );
    }
}
