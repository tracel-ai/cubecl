//! Device-independent backend compilation strategy executed on the compilation server.

use core::any::TypeId;
use core::fmt::Debug;
use core::hash::Hash;

use cubecl_environment::environment::BuildStamp;
use cubecl_environment::persistence::StoreValue;

use super::{ArtifactId, CompilationRecording, KernelCacheKey, SpillReport};
use crate::kernel::CubeKernel;
use crate::logging::ServerLogger;
use crate::server::LaunchError;

/// Device-independent compilation from a [`CubeKernel`] to a shareable compiled artifact.
///
/// # Assumptions
///
/// - [`compile_ir`](Self::compile_ir) and [`compile_artifact`](Self::compile_artifact) may run
///   concurrently on arbitrary worker threads and must not re-entrantly wait on the compilation
///   service that invoked them.
///
/// # Guarantees
///
/// - Every produced [`Artifact`](Self::Artifact) carries no device-bound handles and remains valid
///   to pass to any compatible device's [`DevicePreparer::prepare`](super::DevicePreparer::prepare)
///   and [`DeviceLoader::load`](super::DeviceLoader::load).
/// - [`spill_report`](Self::spill_report) returns `Some` with zero `spill_store_bytes` when the
///   compiler reported that registers fit, and `None` only when no report is available.
/// - [`store_key`](Self::store_key) returns a fixed-size `Copy` [`KernelCacheKey`] without
///   allocating.
/// - [`decode_stored`](Self::decode_stored) returns `None` rather than panicking on corrupted
///   persisted entries.
pub trait ArtifactCompiler: Send + Sync + 'static {
    /// Specialization key accompanying a [`KernelId`](crate::id::KernelId) in [`ArtifactId`].
    type Variant: Clone + Eq + Hash + Debug + Send + Sync + 'static;
    /// Intermediate lowered kernel representation before final backend artifact compilation.
    type Lowered: Send + 'static;
    /// Device-independent compiled artifact shared across compatible devices.
    type Artifact: Send + Sync + 'static;
    /// Serializable representation kept in persistent compilation storage.
    type Stored: StoreValue + Send + Sync + 'static;

    /// Validates `kernel`, expands it to IR, and lowers it to this backend's intermediate
    /// representation, updating `recording` and emitting compilation logs to `logger`.
    ///
    /// # Errors
    ///
    /// Returns a [`LaunchError`] when validation, expansion, or IR lowering fails.
    fn compile_ir(
        &self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<Self::Variant>,
        recording: &mut CompilationRecording,
        logger: &ServerLogger,
    ) -> Result<Self::Lowered, LaunchError>;

    /// Compiles `lowered` for `id` into the device-independent compiled artifact.
    ///
    /// # Errors
    ///
    /// Returns a [`LaunchError`] when backend assembly or code generation fails.
    fn compile_artifact(
        &self,
        id: &ArtifactId<Self::Variant>,
        lowered: Self::Lowered,
    ) -> Result<Self::Artifact, LaunchError>;

    /// Borrows optional reusable source text from `lowered` when distinct kernels expanding to
    /// identical text can share one [`compile_artifact`](Self::compile_artifact) invocation.
    fn reusable_source(lowered: &Self::Lowered) -> Option<&str> {
        let _ = lowered;
        None
    }

    /// Extracts register spill metrics reported by the compiler for `artifact`, if available.
    fn spill_report(artifact: &Self::Artifact) -> Option<SpillReport> {
        let _ = artifact;
        None
    }

    /// Derives the persistent and in-flight [`KernelCacheKey`] for `id` and `built_by`.
    ///
    /// Defaults to variant zero when `Self::Variant` is `()` and hashes `id.variant` otherwise.
    fn store_key(&self, id: &ArtifactId<Self::Variant>, built_by: BuildStamp) -> KernelCacheKey {
        match TypeId::of::<Self::Variant>() == TypeId::of::<()>() {
            true => KernelCacheKey::new(&id.kernel, built_by),
            false => KernelCacheKey::from_artifact_id(id, built_by),
        }
    }

    /// Encodes `artifact` for persistent storage, returning `None` when this artifact should not
    /// be persisted.
    fn encode_stored(&self, artifact: &Self::Artifact) -> Option<Self::Stored> {
        let _ = artifact;
        None
    }

    /// Decodes a persisted `stored` entry for `id` back into an in-memory artifact, returning
    /// `None` when the entry is invalid or corrupted so it is purged and recompiled.
    fn decode_stored(
        &self,
        id: &ArtifactId<Self::Variant>,
        stored: Self::Stored,
    ) -> Option<Self::Artifact> {
        let _ = (id, stored);
        None
    }
}
