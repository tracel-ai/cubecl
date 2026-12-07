use super::{
    AccessError, AccessPolicy, AllocationError, AllocationProperty, MemoryFacts, MemoryProvider,
    native::dangling,
};
use alloc::alloc::{Layout, LayoutError, alloc_zeroed, dealloc};
use core::mem::MaybeUninit;
use core::ptr::NonNull;

/// Zeroed memory allocated at an alignment of its own, which may exceed what a `Vec` can be
/// handed, freed when it drops.
pub struct AlignedMemoryProvider {
    /// The first byte, or a dangling pointer aligned to `layout` when `layout` is empty.
    ptr: NonNull<u8>,
    /// What the memory was allocated with, and is freed with.
    layout: Layout,
}

impl AlignedMemoryProvider {
    /// `layout`'s bytes, zeroed, or `None` when the host cannot allocate them.
    pub fn zeroed(layout: Layout) -> Option<Self> {
        let ptr = match layout.size() {
            // Never allocated, so never freed: an empty allocation only needs an aligned address.
            0 => dangling(layout),
            // SAFETY: the layout's size is not zero.
            _ => NonNull::new(unsafe { alloc_zeroed(layout) })?,
        };
        Some(Self { ptr, layout })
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
        provider.memory_mut().write_copy_of_slice(data);
        Ok(provider)
    }
}

impl AlignedMemoryProvider {
    /// The whole allocation, for writing: its bytes are zeroed, so initialized, and stay so
    /// whatever is written.
    fn memory_mut(&mut self) -> &mut [MaybeUninit<u8>] {
        // SAFETY: `ptr` holds `layout.size()` bytes for as long as `self` lives, and
        // `&mut self` excludes every other reader.
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr().cast(), self.layout.size()) }
    }
}

impl MemoryProvider for AlignedMemoryProvider {
    fn facts(&self) -> MemoryFacts {
        MemoryFacts {
            align_bytes: self.layout.align(),
            capacity_bytes: self.layout.size(),
            property: AllocationProperty::Native,
            may_alias_mutable_storage: false,
            detach_align_bytes: None,
        }
    }

    // Aligned memory is resident: the policy never forces a copy.
    fn provide(&self, _policy: AccessPolicy) -> Result<&[MaybeUninit<u8>], AccessError> {
        // SAFETY: `ptr` holds `layout.size()` bytes for as long as `self` lives.
        Ok(unsafe { core::slice::from_raw_parts(self.ptr.as_ptr().cast(), self.layout.size()) })
    }

    unsafe fn provide_mut(
        &mut self,
        _policy: AccessPolicy,
    ) -> Result<&mut [MaybeUninit<u8>], AccessError> {
        Ok(self.memory_mut())
    }

    fn grow(&mut self, size: usize, align: usize) -> Result<(), AllocationError> {
        let align = align.max(self.layout.align());
        let layout =
            Layout::from_size_align(size, align).map_err(|_| AllocationError::OutOfMemory)?;
        let mut grown = Self::zeroed(layout).ok_or(AllocationError::OutOfMemory)?;
        let kept = self.layout.size();
        grown.memory_mut()[..kept].copy_from_slice(&self.memory_mut()[..kept]);
        *self = grown;
        Ok(())
    }
}

// SAFETY: the provider owns its allocation alone, and lends it for writing only through
// `&mut self`.
unsafe impl Send for AlignedMemoryProvider {}
// SAFETY: as `Send`; `&self` only reads the allocation.
unsafe impl Sync for AlignedMemoryProvider {}

impl Drop for AlignedMemoryProvider {
    fn drop(&mut self) {
        if self.layout.size() == 0 {
            return;
        }
        // SAFETY: `ptr` was allocated with `layout` and is freed once, here.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}
