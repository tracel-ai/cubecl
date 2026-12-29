//! Device-thread module and kernel loading strategy.

use super::{ArtifactCompiler, ArtifactId, CompilationError, DevicePreparer};

/// The [`ArtifactCompiler`] associated with a [`DeviceLoader`].
pub type CompilerOf<L> = <L as DeviceLoader>::Compiler;
/// The [`DevicePreparer`] associated with a [`DeviceLoader`].
pub type PreparerOf<L> = <L as DeviceLoader>::Preparer;
/// The specialization variant associated with a [`DeviceLoader`].
pub type VariantOf<L> = <CompilerOf<L> as ArtifactCompiler>::Variant;
/// The device-independent artifact associated with a [`DeviceLoader`].
pub type ArtifactOf<L> = <CompilerOf<L> as ArtifactCompiler>::Artifact;
/// The persisted storage representation associated with a [`DeviceLoader`].
pub type StoredOf<L> = <CompilerOf<L> as ArtifactCompiler>::Stored;
/// The prepared per-device object associated with a [`DeviceLoader`].
pub type PreparedOf<L> = <PreparerOf<L> as DevicePreparer>::Prepared;

/// Device-thread loading strategy turning a prepared compiled artifact into a dispatchable kernel.
///
/// # Assumptions
///
/// [`load`](Self::load) runs serialized on the owning device thread with the device's driver
/// context current.
///
/// # Guarantees
///
/// Loading failures leave the device's previously loaded kernels intact.
pub trait DeviceLoader {
    /// Device-independent compiler producing shared artifacts.
    type Compiler: ArtifactCompiler;
    /// Per-device preparer running on the worker pool before [`load`](Self::load).
    type Preparer: DevicePreparer<Variant = VariantOf<Self>, Artifact = ArtifactOf<Self>>;
    /// Dispatchable handle cloned on every launch.
    type Loaded: Clone;

    /// Loads `prepared` and `artifact` for `id` on the owning device thread.
    ///
    /// # Errors
    ///
    /// Returns a [`CompilationError`] when the device driver rejects the module or function.
    fn load(
        &mut self,
        id: &ArtifactId<VariantOf<Self>>,
        prepared: PreparedOf<Self>,
        artifact: &ArtifactOf<Self>,
    ) -> Result<Self::Loaded, CompilationError>;
}
