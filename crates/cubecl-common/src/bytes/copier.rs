use super::{AccessError, AccessPolicy, AllocationError, memory::Memory};

/// The private copy a provider of shared memory writes to: made from the shared bytes by
/// the first write that may copy, and served instead of them from then on.
///
/// # Guarantees
///
/// - The copy is made once, where the provider places it: [`copy_global`] places it in the
///   global allocator at [`MAX_ALIGN_BYTES`](super::native::MAX_ALIGN_BYTES).
pub struct Copier {
    /// The copy, once made.
    copy: Option<Memory>,
}

impl Copier {
    /// No copy yet.
    pub fn new() -> Self {
        Self { copy: None }
    }

    /// The copy, once a write made it.
    pub fn copied(&self) -> Option<&Memory> {
        self.copy.as_ref()
    }

    /// The copy, for writing: made by `place` from the bytes `shared` reads on the first
    /// call.
    ///
    /// # Errors
    ///
    /// - [`AccessError::WouldCopy`] when no copy is made yet and `policy` forbids copying.
    /// - The error `shared` answers, leaving no copy made.
    ///
    /// # Panics
    ///
    /// When `place` has no memory for the copy.
    pub fn copy_for_write<'s>(
        &mut self,
        policy: AccessPolicy,
        shared: impl FnOnce() -> Result<&'s [u8], AccessError>,
        place: impl FnOnce(&[u8]) -> Result<Memory, AllocationError>,
    ) -> Result<&mut Memory, AccessError> {
        if self.copy.is_none() {
            if !policy.copy_allowed() {
                return Err(AccessError::WouldCopy);
            }
            let shared = shared()?;
            let copy = place(shared).unwrap_or_else(|err| {
                panic!(
                    "failed to allocate a copy-on-write buffer of {} bytes: {err}",
                    shared.len()
                )
            });
            self.copy = Some(copy);
        }
        Ok(self.copy.as_mut().expect("the copy should be made above"))
    }
}

/// A private copy of `shared` in the global allocator, at [`MAX_ALIGN_BYTES`](super::native::MAX_ALIGN_BYTES).
///
/// # Errors
///
/// When the size is too large for a layout.
#[cfg(any(feature = "shared-bytes", test))]
pub fn copy_global(shared: &[u8]) -> Result<Memory, AllocationError> {
    Memory::copy_global(shared, super::native::MAX_ALIGN_BYTES)
}

#[cfg(test)]
mod tests {
    use alloc::string::ToString;

    use super::super::initialized;
    use super::*;

    fn bytes_of(copy: &Memory) -> &[u8] {
        let memory = copy.provide(AccessPolicy::default()).unwrap();
        // SAFETY: the copy's first three bytes were copied in.
        unsafe { initialized(&memory[..3]) }
    }

    #[test]
    fn a_write_that_may_not_copy_is_refused_before_the_copy() {
        let mut copier = Copier::new();
        let refused =
            copier.copy_for_write(AccessPolicy::zero_copy(), || Ok(&[1, 2, 3]), copy_global);
        assert!(matches!(refused, Err(AccessError::WouldCopy)));
    }

    #[test]
    fn the_first_write_copies_the_shared_bytes() {
        let mut copier = Copier::new();
        let copy = copier
            .copy_for_write(AccessPolicy::allow_copy(), || Ok(&[1, 2, 3]), copy_global)
            .unwrap();
        assert_eq!(bytes_of(copy), &[1, 2, 3]);
    }

    /// The copy is served from then on: the shared bytes are not read again, and a write
    /// that may not copy is served.
    #[test]
    fn a_later_write_is_served_the_copy() {
        let mut copier = Copier::new();
        copier
            .copy_for_write(AccessPolicy::allow_copy(), || Ok(&[1, 2, 3]), copy_global)
            .unwrap();
        let copy = copier
            .copy_for_write(AccessPolicy::zero_copy(), || unreachable!(), copy_global)
            .unwrap();
        assert_eq!(bytes_of(copy), &[1, 2, 3]);
    }

    #[test]
    fn a_failed_read_leaves_no_copy() {
        let mut copier = Copier::new();
        let read = || Err(AccessError::Read("unreadable".to_string()));
        assert!(
            copier
                .copy_for_write(AccessPolicy::allow_copy(), read, copy_global)
                .is_err()
        );
        assert!(copier.copied().is_none());
    }
}
