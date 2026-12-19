//! Exchange Metal source or an offline library for a particular device.
pub use crate::compute::artifact::MslCacheEntry;
use cubecl_server::compiler::ArtifactCache;
use cubecl_server::kernel::BufferIOAttr;

/// A compiled Metal library.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct Library {
    pub binary: Vec<u8>,
    pub entrypoint_name: String,
    pub io: Option<Vec<BufferIOAttr>>,
}

/// The runtime exports MSL. Offline compilers may supply a metallib.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub enum MetalArtifact {
    Source(MslCacheEntry),
    Library(Library),
}

/// Keyed by the exact Metal device name.
pub static CACHE: ArtifactCache<String, MetalArtifact> = ArtifactCache::new();
