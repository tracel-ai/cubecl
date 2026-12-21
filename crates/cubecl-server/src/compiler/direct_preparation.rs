//! Zero-sized identity [`DevicePreparer`] for backends that load directly on the device thread.

use core::marker::PhantomData;

use super::{ArtifactId, CompilationError, DevicePreparer};

/// Identity [`DevicePreparer`] for backends (CUDA, HIP, CPU) whose driver loading runs directly in
/// [`DeviceLoader::load`](super::DeviceLoader::load) on the device thread.
///
/// # Guarantees
///
/// [`DevicePreparer::prepare`] always returns `Ok(())` without allocating or blocking, and
/// [`DevicePreparer::NEEDS_PREPARATION`] is `false`.
pub struct DirectPreparation<V, A> {
    _marker: PhantomData<fn() -> (V, A)>,
}

impl<V, A> DirectPreparation<V, A> {
    /// Creates a new identity preparer.
    pub fn new() -> Self {
        Self {
            _marker: PhantomData,
        }
    }
}

impl<V, A> Default for DirectPreparation<V, A> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V, A> Clone for DirectPreparation<V, A> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<V, A> Copy for DirectPreparation<V, A> {}

impl<V, A> core::fmt::Debug for DirectPreparation<V, A> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DirectPreparation").finish()
    }
}

impl<V: Send + Sync + 'static, A: Send + Sync + 'static> DevicePreparer
    for DirectPreparation<V, A>
{
    type Variant = V;
    type Artifact = A;
    type Prepared = ();

    const NEEDS_PREPARATION: bool = false;

    fn prepare(&self, _id: &ArtifactId<V>, _artifact: &A) -> Result<(), CompilationError> {
        Ok(())
    }
}
