//! Exchange CUDA compiler outputs before the first launch.
pub use crate::compute::artifact::CudaArtifact;
use cubecl_server::compiler::ArtifactCache;

/// Keyed by the kernel and CUDA compute capability.
pub static CACHE: ArtifactCache<u32, CudaArtifact> = ArtifactCache::new();
