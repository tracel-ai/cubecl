//! A provider of bytes shared with other [`Bytes`] through an [`Arc`].
//!
//! It owns no allocation: it views a window of bytes held behind an [`Arc`], which makes
//! cloning and splitting it cheap, and never detaches into a `Vec`, so
//! [`Bytes::try_into_vec`](super::Bytes::try_into_vec) always fails on shared bytes.

use super::{
    AccessError, AccessPolicy, Bytes, MemoryFacts, MemoryProvider, Reader, SplitError, as_uninit,
    copier::Copier,
};
use crate::sync::Arc;
use alloc::boxed::Box;
use core::mem::MaybeUninit;

/// A window of bytes shared behind an [`Arc`].
#[derive(Clone)]
pub struct SharedWindow {
    /// The bytes shared.
    pub inner: Arc<Bytes>,
    /// Where the window starts in them.
    pub offset_bytes: usize,
    /// How long the window is.
    pub len_bytes: usize,
}

impl SharedWindow {
    /// The whole of `bytes`, shared.
    pub fn of_all(bytes: Bytes) -> Self {
        Self {
            len_bytes: bytes.len(),
            inner: Arc::new(bytes),
            offset_bytes: 0,
        }
    }

    /// The bytes `[start, end)` of the window.
    pub fn window(&self, start: usize, end: usize) -> Self {
        Self {
            inner: self.inner.clone(),
            offset_bytes: self.offset_bytes + start,
            len_bytes: end - start,
        }
    }

    /// The window's bytes, read from the shared ones as `policy` allows.
    ///
    /// # Errors
    ///
    /// As [`Bytes::read`] answers for the shared bytes.
    pub fn read(&self, policy: AccessPolicy) -> Result<&[u8], AccessError> {
        let shared = self.inner.read(Reader::from_policy(policy))?;
        Ok(&shared[self.offset_bytes..self.offset_bytes + self.len_bytes])
    }

    /// What the window's memory is, read off the shared bytes' without materializing them.
    pub fn facts(&self) -> MemoryFacts {
        let shared = self.inner.facts();
        MemoryFacts {
            align_bytes: offset_align(shared.align_bytes, self.offset_bytes),
            capacity_bytes: self.len_bytes,
            property: shared.property,
            may_alias_mutable_storage: shared.may_alias_mutable_storage,
            detach_align_bytes: None,
        }
    }
}

/// The bytes of a [`SharedWindow`], copied into a private buffer by the first write.
pub struct SharedMemoryProvider {
    window: SharedWindow,
    copier: Copier,
}

impl SharedMemoryProvider {
    /// The bytes of `window`, not copied yet.
    pub fn new(window: SharedWindow) -> Self {
        Self {
            window,
            copier: Copier::new(),
        }
    }
}

impl MemoryProvider for SharedMemoryProvider {
    fn facts(&self) -> MemoryFacts {
        match self.copier.copied() {
            // The private copy is what the bytes are now, though never handed over.
            Some(copy) => MemoryFacts {
                property: self.window.facts().property,
                detach_align_bytes: None,
                ..copy.facts()
            },
            None => self.window.facts(),
        }
    }

    fn provide(&self, policy: AccessPolicy) -> Result<&[MaybeUninit<u8>], AccessError> {
        match self.copier.copied() {
            Some(copy) => copy.provide(policy),
            None => self.window.read(policy).map(as_uninit),
        }
    }

    unsafe fn provide_mut(
        &mut self,
        policy: AccessPolicy,
    ) -> Result<&mut [MaybeUninit<u8>], AccessError> {
        let copy = self
            .copier
            .copy_for_write(policy, || self.window.read(policy))?;
        // SAFETY: the caller writes only initialized bytes.
        unsafe { copy.provide_mut(policy) }
    }

    fn split_at(
        &mut self,
        offset: usize,
    ) -> Result<(Box<dyn MemoryProvider>, Box<dyn MemoryProvider>), SplitError> {
        // Once copied, the bytes are no longer the shared ones.
        if self.copier.copied().is_some() {
            return Err(SplitError::Unsupported);
        }
        let left = self.window.window(0, offset);
        let right = self.window.window(offset, self.window.len_bytes);
        Ok((Box::new(Self::new(left)), Box::new(Self::new(right))))
    }

    fn view(&self, start: usize, end: usize) -> Option<Box<dyn MemoryProvider>> {
        // Once copied, the bytes are no longer the shared ones.
        if self.copier.copied().is_some() {
            return None;
        }
        Some(Box::new(Self::new(self.window.window(start, end))))
    }

    fn duplicate(&self) -> Option<Box<dyn MemoryProvider>> {
        // Once copied, the bytes can't be shared without a copy.
        if self.copier.copied().is_some() {
            return None;
        }
        Some(Box::new(Self::new(self.window.clone())))
    }

    unsafe fn copy_into(&self, buf: &mut [u8]) {
        let Some(copy) = self.copier.copied() else {
            let shared = self
                .window
                .read(AccessPolicy::default())
                .expect("the shared bytes should be readable on the host");
            return buf.copy_from_slice(&shared[..buf.len()]);
        };
        // SAFETY: the caller's `buf` is no longer than the bytes, all of them initialized.
        unsafe { copy.copy_into(buf) }
    }
}

/// The alignment of the byte `offset` bytes past one aligned to `align`.
fn offset_align(align: usize, offset: usize) -> usize {
    match offset {
        0 => align,
        _ => align.min(1 << offset.trailing_zeros()),
    }
}

// The type is no-std; its tests need std (test_log, std collections).
#[cfg(all(test, feature = "std"))]
mod tests {
    use super::super::{
        AccessError, AccessPolicy, AllocationProperty, Bytes, MemoryFacts, MemoryProvider, Reader,
        SplitPolicy, ViewError, Writer,
    };
    use alloc::{boxed::Box, string::ToString, vec};
    use core::mem::MaybeUninit;

    /// Lazy memory that never materializes.
    struct Unreadable;

    impl MemoryProvider for Unreadable {
        fn facts(&self) -> MemoryFacts {
            MemoryFacts {
                align_bytes: 1,
                capacity_bytes: 4,
                property: AllocationProperty::Device,
                may_alias_mutable_storage: false,
                detach_align_bytes: None,
            }
        }

        fn provide(&self, policy: AccessPolicy) -> Result<&[MaybeUninit<u8>], AccessError> {
            match policy.copy_allowed() {
                true => Err(AccessError::Read("unreadable".to_string())),
                false => Err(AccessError::WouldCopy),
            }
        }

        unsafe fn provide_mut(
            &mut self,
            policy: AccessPolicy,
        ) -> Result<&mut [MaybeUninit<u8>], AccessError> {
            match policy.copy_allowed() {
                true => Err(AccessError::Read("unreadable".to_string())),
                false => Err(AccessError::WouldCopy),
            }
        }
    }

    fn unreadable() -> Bytes {
        // SAFETY: the four bytes are never read, and the provider never hands memory over.
        unsafe { Bytes::from_provider(Box::new(Unreadable), 4) }.into_shared()
    }

    #[test_log::test]
    fn shared_bytes_read_as_they_were() {
        let shared = Bytes::from_elems(vec![1u8, 2, 3, 4]).into_shared();
        assert_eq!(&shared[..], &[1, 2, 3, 4]);
    }

    #[test_log::test]
    fn a_no_copy_read_of_resident_shared_bytes_is_served() {
        let shared = Bytes::from_elems(vec![1u8, 2, 3, 4]).into_shared();
        assert_eq!(shared.read(Reader::new().no_copy()).unwrap(), &[1, 2, 3, 4]);
    }

    #[test_log::test]
    fn a_no_copy_read_of_shared_lazy_bytes_is_refused() {
        assert_eq!(
            unreadable().read(Reader::new().no_copy()),
            Err(AccessError::WouldCopy)
        );
    }

    #[test_log::test]
    fn a_failed_read_of_shared_lazy_bytes_is_an_error() {
        assert!(matches!(
            unreadable().read(Reader::new()),
            Err(AccessError::Read(_))
        ));
    }

    #[test_log::test]
    fn a_failed_write_of_shared_lazy_bytes_is_an_error() {
        assert!(matches!(
            unreadable().write(Writer::new()),
            Err(AccessError::Read(_))
        ));
    }

    #[test_log::test]
    fn a_no_copy_write_of_shared_bytes_is_refused() {
        let mut shared = Bytes::from_elems(vec![1u8, 2, 3, 4]).into_shared();
        assert_eq!(
            shared.write(Writer::new().no_copy()).err(),
            Some(AccessError::WouldCopy)
        );
    }

    #[test_log::test]
    fn a_no_copy_write_after_a_copy_is_served() {
        let mut shared = Bytes::from_elems(vec![1u8, 2, 3, 4]).into_shared();
        shared.write(Writer::new()).unwrap()[0] = 9;
        assert_eq!(
            shared.write(Writer::new().no_copy()).unwrap(),
            &[9, 2, 3, 4]
        );
    }

    #[test_log::test]
    fn writing_a_clone_leaves_the_shared_bytes_unchanged() {
        let shared = Bytes::from_elems(vec![1u8, 2, 3, 4]).into_shared();
        let mut clone = shared.clone();
        clone[0] = 99;
        assert_eq!(
            (&clone[..], &shared[..]),
            (&[99, 2, 3, 4][..], &[1, 2, 3, 4][..])
        );
    }

    #[test_log::test]
    fn shared_bytes_never_turn_into_a_vec() {
        let shared = Bytes::from_elems(vec![1u8, 2, 3, 4]).into_shared();
        assert!(shared.try_into_vec::<u8>().is_err());
    }

    #[test_log::test]
    fn shared_bytes_split_into_their_halves() {
        let shared = Bytes::from_elems(vec![0u8, 1, 2, 3, 4, 5, 6, 7]).into_shared();
        let (left, right) = shared.split(3, SplitPolicy::Shared).unwrap();
        assert_eq!(
            (&left[..], &right[..]),
            (&[0, 1, 2][..], &[3, 4, 5, 6, 7][..])
        );
    }

    #[test_log::test]
    fn a_view_of_shared_bytes_reads_its_window() {
        let shared = Bytes::from_elems(vec![0u8, 1, 2, 3, 4, 5]).into_shared();
        assert_eq!(&shared.view(1, 4).unwrap()[..], &[1, 2, 3]);
    }

    #[test_log::test]
    fn a_view_at_an_offset_reports_the_alignment_of_its_first_byte() {
        let shared = Bytes::zeroed_aligned(4096, 4096).unwrap().into_shared();
        assert_eq!(shared.view(3, 100).unwrap().align(), 1);
    }

    /// Written, the bytes are no longer the shared ones, which a view would read.
    #[test_log::test]
    fn a_view_after_a_write_is_refused() {
        let mut shared = Bytes::from_elems(vec![0u8, 1, 2, 3]).into_shared();
        shared[0] = 9;
        assert!(matches!(shared.view(0, 2), Err(ViewError::Unsupported)));
    }

    /// Written, the bytes are no longer the shared ones, so the halves share the written
    /// ones.
    #[test_log::test]
    fn a_split_after_a_write_keeps_the_write() {
        let mut shared = Bytes::from_elems(vec![0u8, 1, 2, 3]).into_shared();
        shared[0] = 9;
        let (left, _) = shared.split(2, SplitPolicy::Shared).unwrap();
        assert_eq!(&left[..], &[9, 1]);
    }

    /// Written, the bytes are no longer the shared ones, so a clone copies the written ones.
    #[test_log::test]
    fn a_clone_after_a_write_copies_the_written_bytes() {
        let mut shared = Bytes::from_elems(vec![0u8, 1, 2, 3]).into_shared();
        shared[0] = 9;
        assert_eq!(&shared.clone()[..], &[9, 1, 2, 3]);
    }

    #[test_log::test]
    fn extending_shared_bytes_copies_them_into_room_to_grow() {
        let mut shared = Bytes::from_elems(vec![1u8, 2, 3]).into_shared();
        shared.extend_from_byte_slice(&[4, 5, 6]);
        assert_eq!(&shared[..], &[1, 2, 3, 4, 5, 6]);
    }

    /// The doubled capacity, 40, is no multiple of the alignment, 16, until it is rounded.
    #[test_log::test]
    fn extending_shared_bytes_past_twice_their_length_rounds_the_capacity() {
        let mut shared = Bytes::from_bytes_vec(vec![0; 20]).into_shared();
        shared.extend_from_byte_slice(&[1]);
        assert_eq!(shared.len(), 21);
    }
}
