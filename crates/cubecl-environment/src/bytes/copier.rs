use super::{
    AccessError, AccessPolicy,
    native::{MAX_ALIGN_BYTES, NativeMemoryProvider},
};
use spin::Once;

/// The private copy a provider of shared memory writes to: made from the shared bytes by
/// the first write that may copy, and served instead of them from then on.
///
/// # Guarantees
///
/// - The copy is made once, at [`MAX_ALIGN_BYTES`], however many threads ask at once.
pub struct Copier {
    /// The copy, once made.
    copy: Once<NativeMemoryProvider>,
}

impl Copier {
    /// No copy yet.
    pub fn new() -> Self {
        Self { copy: Once::new() }
    }

    /// The copy, once a write made it.
    pub fn copied(&self) -> Option<&NativeMemoryProvider> {
        self.copy.get()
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
        if !self.copy.is_completed() && !policy.copy_allowed() {
            return Err(AccessError::WouldCopy);
        }
        self.copy.try_call_once(|| shared().map(copy_of))?;
        Ok(self
            .copy
            .get_mut()
            .expect("the copy should be made once the call succeeded"))
    }
}

/// A private copy of `shared`, at [`MAX_ALIGN_BYTES`].
fn copy_of(shared: &[u8]) -> NativeMemoryProvider {
    NativeMemoryProvider::with_data(shared, MAX_ALIGN_BYTES)
        .expect("a copy of shared bytes should have a valid layout")
}
