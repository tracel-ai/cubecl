use super::{
    AccessError, AccessPolicy,
    native::{MAX_ALIGN_BYTES, NativeMemoryProvider},
};

/// The private copy a provider of shared memory writes to: made from the shared bytes by
/// the first write that may copy, and served instead of them from then on.
///
/// # Guarantees
///
/// - The copy is made once, at [`MAX_ALIGN_BYTES`].
pub struct Copier {
    /// The copy, once made.
    copy: Option<NativeMemoryProvider>,
}

impl Copier {
    /// No copy yet.
    pub fn new() -> Self {
        Self { copy: None }
    }

    /// The copy, once a write made it.
    pub fn copied(&self) -> Option<&NativeMemoryProvider> {
        self.copy.as_ref()
    }

    /// The copy, for writing: made from the bytes `shared` reads on the first call.
    ///
    /// # Errors
    ///
    /// - [`AccessError::WouldCopy`] when no copy is made yet and `policy` forbids copying.
    /// - The error `shared` answers, leaving no copy made.
    pub fn copy_for_write<'s>(
        &mut self,
        policy: AccessPolicy,
        shared: impl FnOnce() -> Result<&'s [u8], AccessError>,
    ) -> Result<&mut NativeMemoryProvider, AccessError> {
        if self.copy.is_none() && !policy.copy_allowed() {
            return Err(AccessError::WouldCopy);
        }
        let copy = self.copy.take().map_or_else(|| shared().map(copy_of), Ok)?;
        Ok(self.copy.insert(copy))
    }
}

/// A private copy of `shared`, at [`MAX_ALIGN_BYTES`].
fn copy_of(shared: &[u8]) -> NativeMemoryProvider {
    NativeMemoryProvider::with_data(shared, MAX_ALIGN_BYTES)
        .expect("a copy of shared bytes should have a valid layout")
}

#[cfg(test)]
mod tests {
    use alloc::string::ToString;

    use super::super::{MemoryProvider, initialized};
    use super::*;

    fn bytes_of(copy: &NativeMemoryProvider) -> &[u8] {
        let memory = copy.provide(AccessPolicy::default()).unwrap();
        // SAFETY: the copy's first three bytes were copied in.
        unsafe { initialized(&memory[..3]) }
    }

    #[test]
    fn a_write_that_may_not_copy_is_refused_before_the_copy() {
        let mut copier = Copier::new();
        let copied = copier.copy_for_write(AccessPolicy::zero_copy(), || Ok(&[1, 2, 3]));
        assert!(matches!(copied, Err(AccessError::WouldCopy)));
    }

    #[test]
    fn the_first_write_copies_the_shared_bytes() {
        let mut copier = Copier::new();
        let copy = copier
            .copy_for_write(AccessPolicy::allow_copy(), || Ok(&[1, 2, 3]))
            .unwrap();
        assert_eq!(bytes_of(copy), &[1, 2, 3]);
    }

    /// The copy is served from then on: the shared bytes are not read again, and a write
    /// that may not copy is served.
    #[test]
    fn a_later_write_is_served_the_copy() {
        let mut copier = Copier::new();
        copier
            .copy_for_write(AccessPolicy::allow_copy(), || Ok(&[1, 2, 3]))
            .unwrap();
        let copy = copier
            .copy_for_write(AccessPolicy::zero_copy(), || unreachable!())
            .unwrap();
        assert_eq!(bytes_of(copy), &[1, 2, 3]);
    }

    #[test]
    fn a_failed_read_leaves_no_copy() {
        let mut copier = Copier::new();
        let read = || Err(AccessError::Read("unreadable".to_string()));
        assert!(
            copier
                .copy_for_write(AccessPolicy::allow_copy(), read)
                .is_err()
        );
        assert!(copier.copied().is_none());
    }
}
