//! Exchange HIP compiler outputs before the first launch.
pub use crate::compute::artifact::HipArtifact;
use cubecl_server::compiler::ArtifactCache;

/// Keyed by the kernel and HIP architecture string, including feature suffixes.
pub static CACHE: ArtifactCache<String, HipArtifact> = ArtifactCache::new();
