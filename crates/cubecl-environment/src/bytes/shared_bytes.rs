//! A provider of [`bytes::Bytes`], which reach their memory without copying it: data
//! embedded with `include_bytes!` through [`bytes::Bytes::from_static`], a memory-mapped
//! file kept alive by the buffer's reference count.

use super::{
    AccessError, AccessPolicy, AllocationProperty, MemoryFacts, MemoryProvider, SplitError,
    as_uninit, copier::Copier, native::MAX_ALIGN_BYTES,
};
use alloc::boxed::Box;
use core::mem::MaybeUninit;
use core::ptr::NonNull;

/// The memory of a [`bytes::Bytes`], read where it lies and copied into a private buffer by
/// the first write.
pub struct SharedBytesMemoryProvider {
    /// The buffer read, until a write copies it.
    bytes: bytes::Bytes,
    /// What the buffer's memory is, as its maker says.
    property: AllocationProperty,
    copier: Copier,
}

impl SharedBytesMemoryProvider {
    /// The memory of `bytes`, which is `property`.
    pub fn new(bytes: bytes::Bytes, property: AllocationProperty) -> Self {
        Self {
            bytes,
            property,
            copier: Copier::new(),
        }
    }
}

impl MemoryProvider for SharedBytesMemoryProvider {
    fn facts(&self) -> MemoryFacts {
        match self.copier.copied() {
            // The private copy is what the bytes are now, and what a detach hands over.
            Some(copy) => MemoryFacts {
                property: self.property,
                ..copy.facts()
            },
            None => MemoryFacts {
                align_bytes: address_align(self.bytes.as_ptr()),
                capacity_bytes: self.bytes.len(),
                property: self.property,
                may_alias_mutable_storage: false,
                // A detach copies the bytes into an allocation at `MAX_ALIGN_BYTES`, which
                // they fill exactly only when they are a multiple of it.
                detach_align_bytes: self
                    .bytes
                    .len()
                    .is_multiple_of(MAX_ALIGN_BYTES)
                    .then_some(MAX_ALIGN_BYTES),
            },
        }
    }

    fn provide(&self, policy: AccessPolicy) -> Result<&[MaybeUninit<u8>], AccessError> {
        match self.copier.copied() {
            Some(copy) => copy.provide(policy),
            None => Ok(as_uninit(&self.bytes)),
        }
    }

    unsafe fn provide_mut(
        &mut self,
        policy: AccessPolicy,
    ) -> Result<&mut [MaybeUninit<u8>], AccessError> {
        let copy = self.copier.copy_for_write(policy, || Ok(&self.bytes))?;
        // SAFETY: the caller writes only initialized bytes.
        unsafe { copy.provide_mut(policy) }
    }

    fn split_at(
        &mut self,
        offset: usize,
    ) -> Result<(Box<dyn MemoryProvider>, Box<dyn MemoryProvider>), SplitError> {
        // Once copied, the bytes are no longer the buffer's.
        if self.copier.copied().is_some() {
            return Err(SplitError::Unsupported);
        }
        let left = Self::new(self.bytes.slice(..offset), self.property);
        let right = Self::new(self.bytes.slice(offset..), self.property);
        Ok((Box::new(left), Box::new(right)))
    }

    fn view(&self, start: usize, end: usize) -> Option<Box<dyn MemoryProvider>> {
        // Once copied, the bytes are no longer the buffer's.
        if self.copier.copied().is_some() {
            return None;
        }
        Some(Box::new(Self::new(
            self.bytes.slice(start..end),
            self.property,
        )))
    }

    fn duplicate(&self) -> Option<Box<dyn MemoryProvider>> {
        // Once copied, the bytes can't be shared without a copy.
        if self.copier.copied().is_some() {
            return None;
        }
        Some(Box::new(Self::new(self.bytes.clone(), self.property)))
    }

    unsafe fn copy_into(&self, buf: &mut [u8]) {
        let Some(copy) = self.copier.copied() else {
            return buf.copy_from_slice(&self.bytes[..buf.len()]);
        };
        // SAFETY: the caller's `buf` is no longer than the bytes, all of them initialized.
        unsafe { copy.copy_into(buf) }
    }

    // The copy is the global allocator's, at `MAX_ALIGN_BYTES`, as `facts` reports, and
    // nothing is handed over when `facts` reports no layout to hand it over with.
    fn try_detach(&mut self) -> Option<NonNull<u8>> {
        self.facts().detach_align_bytes?;
        self.copier
            .copy_for_write(AccessPolicy::allow_copy(), || Ok(&self.bytes))
            .ok()?
            .try_detach()
    }
}

/// The alignment of the byte at `address`, up to [`MAX_ALIGN_BYTES`].
fn address_align(address: *const u8) -> usize {
    1 << (address as usize)
        .trailing_zeros()
        .min(MAX_ALIGN_BYTES.trailing_zeros())
}

// The type is no-std; its tests need std (test_log, std collections).
#[cfg(all(test, feature = "std"))]
mod tests {
    use super::super::{Bytes, SplitPolicy, ViewError};
    use super::*;

    fn shared(data: &'static [u8], property: AllocationProperty) -> Bytes {
        Bytes::from_shared(bytes::Bytes::from_static(data), property)
    }

    #[test_log::test]
    fn the_bytes_read_their_buffer() {
        assert_eq!(
            &shared(&[1, 2, 3, 4, 5], AllocationProperty::Other)[..],
            &[1, 2, 3, 4, 5]
        );
    }

    #[test_log::test]
    fn the_property_is_the_one_given() {
        assert_eq!(
            shared(&[1, 2, 3], AllocationProperty::File).property(),
            AllocationProperty::File
        );
    }

    #[test_log::test]
    fn a_split_holds_each_half() {
        let (left, right) = shared(&[1, 2, 3, 4, 5, 6], AllocationProperty::Other)
            .split(3, SplitPolicy::Shared)
            .unwrap();
        assert_eq!((&left[..], &right[..]), (&[1, 2, 3][..], &[4, 5, 6][..]));
    }

    #[test_log::test]
    fn a_split_keeps_the_property() {
        let (left, right) = shared(&[1, 2, 3, 4, 5, 6], AllocationProperty::File)
            .split(3, SplitPolicy::Shared)
            .unwrap();
        assert_eq!(
            (left.property(), right.property()),
            (AllocationProperty::File, AllocationProperty::File)
        );
    }

    #[test_log::test]
    fn a_clone_keeps_the_property() {
        let bytes = shared(&[1, 2, 3], AllocationProperty::File);
        assert_eq!(bytes.clone().property(), AllocationProperty::File);
    }

    /// The window starts one byte into a buffer at an even address.
    #[test_log::test]
    fn the_alignment_is_the_first_bytes_before_a_write() {
        let buffer = bytes::Bytes::from(alloc::vec![0u8; 32]);
        let bytes = Bytes::from_shared(buffer.slice(1..9), AllocationProperty::Other);
        assert_eq!(bytes.align(), 1);
    }

    #[test_log::test]
    fn a_partial_copy_copies_the_first_bytes() {
        let provider = SharedBytesMemoryProvider::new(
            bytes::Bytes::from_static(&[1, 2, 3, 4, 5]),
            AllocationProperty::Other,
        );
        let mut buf = [0u8; 3];
        // SAFETY: the buffer is shorter than the bytes, all of them initialized.
        unsafe { provider.copy_into(&mut buf) };
        assert_eq!(buf, [1, 2, 3]);
    }

    #[test_log::test]
    fn growing_is_refused() {
        let mut provider = SharedBytesMemoryProvider::new(
            bytes::Bytes::from_static(&[1, 2, 3]),
            AllocationProperty::Other,
        );
        assert_eq!(
            provider.grow(100, 1),
            Err(super::super::AllocationError::UnsupportedOperation)
        );
    }

    #[test_log::test]
    fn a_detach_hands_over_a_copy_at_max_align() {
        let mut provider = SharedBytesMemoryProvider::new(
            bytes::Bytes::from_static(&[7; 16]),
            AllocationProperty::Other,
        );
        let ptr = provider.try_detach().expect("a copy should be handed over");
        let layout = core::alloc::Layout::from_size_align(16, MAX_ALIGN_BYTES)
            .expect("the copy's layout should be valid");
        // SAFETY: the copy was allocated with `layout` and handed over.
        unsafe { alloc::alloc::dealloc(ptr.as_ptr(), layout) };
    }

    /// Four bytes fill no allocation at `MAX_ALIGN_BYTES` exactly, so nothing is handed
    /// over, as the facts say.
    #[test_log::test]
    fn bytes_of_no_multiple_of_max_align_are_not_handed_over() {
        let mut provider = SharedBytesMemoryProvider::new(
            bytes::Bytes::from_static(&[1, 2, 3, 4]),
            AllocationProperty::Other,
        );
        assert_eq!(
            (provider.facts().detach_align_bytes, provider.try_detach()),
            (None, None)
        );
    }

    /// Four bytes fill no allocation at `MAX_ALIGN_BYTES` exactly.
    #[test_log::test]
    fn bytes_of_no_multiple_of_max_align_never_turn_into_a_vec() {
        let bytes = shared(&[1, 2, 3, 4], AllocationProperty::Other);
        assert!(bytes.try_into_vec::<u8>().is_err());
    }

    #[test_log::test]
    fn writing_copies_the_buffer() {
        let mut bytes = shared(&[1, 2, 3, 4, 5], AllocationProperty::Other);
        bytes[0] = 99;
        assert_eq!(&bytes[..], &[99, 2, 3, 4, 5]);
    }

    #[test_log::test]
    fn a_clone_after_a_write_copies_the_written_bytes() {
        let mut bytes = shared(&[1, 2, 3], AllocationProperty::Other);
        bytes[0] = 99;
        assert_eq!(&bytes.clone()[..], &[99, 2, 3]);
    }

    /// Written, the bytes are no longer the buffer's, which a view would read.
    #[test_log::test]
    fn a_view_after_a_write_is_refused() {
        let mut bytes = shared(&[1, 2, 3], AllocationProperty::Other);
        bytes[0] = 99;
        assert!(matches!(bytes.view(0, 2), Err(ViewError::Unsupported)));
    }

    /// Written, the bytes are no longer the buffer's, so the halves share the written ones.
    #[test_log::test]
    fn a_split_after_a_write_keeps_the_write() {
        let mut bytes = shared(&[1, 2, 3, 4], AllocationProperty::Other);
        bytes[0] = 99;
        let (left, _) = bytes.split(2, SplitPolicy::Shared).unwrap();
        assert_eq!(&left[..], &[99, 2]);
    }
}
