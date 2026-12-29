//! Thread-safe per-device pipeline preparation executed on the compilation server's worker pool.

use super::{ArtifactId, CompilationError};

/// Thread-safe per-device preparation run on worker threads after a shared artifact is ready.
///
/// Backends whose driver API allows concurrent pipeline creation across threads (such as Metal and
/// WGPU) build compute pipelines here so fresh compiles, peer shares, and store hits all build
/// pipelines in parallel on the shared worker pool while isolating device-lost errors per device.
/// Backends whose driver loads must stay on the device thread use
/// [`DirectPreparation`](super::DirectPreparation).
///
/// # Assumptions
///
/// [`prepare`](Self::prepare) may run concurrently on arbitrary worker threads for the owning
/// device and must not re-entrantly wait on the compilation service that invoked it.
///
/// # Guarantees
///
/// Failures in [`prepare`](Self::prepare) affect only the owning device and never mutate the
/// shared `artifact`.
pub trait DevicePreparer: Send + Sync + 'static {
    /// Specialization variant identifying the pipeline layout to prepare.
    type Variant: Send + Sync + 'static;
    /// Device-independent artifact produced by [`ArtifactCompiler`](super::ArtifactCompiler).
    type Artifact: Send + Sync + 'static;
    /// Prepared per-device object handed to [`DeviceLoader::load`](super::DeviceLoader::load).
    type Prepared: Send + 'static;

    /// Whether [`prepare`](Self::prepare) performs real driver work worth scheduling on the
    /// worker pool for store hits and peer shares.
    const NEEDS_PREPARATION: bool = true;

    /// Prepares a per-device object from the shared read-only `artifact` for `id`.
    ///
    /// # Errors
    ///
    /// Returns a [`CompilationError`] when the owning device fails to build the prepared pipeline
    /// or shader object.
    fn prepare(
        &self,
        id: &ArtifactId<Self::Variant>,
        artifact: &Self::Artifact,
    ) -> Result<Self::Prepared, CompilationError>;
}
