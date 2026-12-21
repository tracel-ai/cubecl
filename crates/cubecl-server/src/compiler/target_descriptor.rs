//! Passive target descriptor and persistent compilation store configuration.

use alloc::string::String;
use cubecl_environment::persistence::ArtifactRoot;

use super::CompilationScope;

/// Namespace roots for a target persisting artifacts both by kernel and by reusable source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StoreNames {
    /// Root namespace mapping each kernel cache key to its stored artifact.
    pub kernels: ArtifactRoot,
    /// Root namespace mapping each reusable source hash to the kernel key that finalized it.
    pub sources: ArtifactRoot,
}

/// How a compilation scope persists compiled artifacts between process runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PersistenceSpec {
    /// Artifacts are not persisted between runs.
    Disabled,
    /// Artifacts persist keyed by kernel under `root` and `fingerprint`.
    ByKernel {
        /// Namespace root for the backend's compiled artifacts.
        root: ArtifactRoot,
        /// Hardware and compiler fingerprint scoping the namespace.
        fingerprint: String,
    },
    /// Artifacts persist keyed both by kernel and by reusable source text.
    ByKernelAndSource {
        /// Namespace roots for the kernel and source maps.
        names: StoreNames,
        /// Hardware and compiler fingerprint scoping both namespaces.
        fingerprint: String,
    },
}

impl PersistenceSpec {
    /// Whether durable artifact persistence is active for this specification under the current
    /// build features and runtime configuration.
    ///
    /// # Guarantees
    ///
    /// Returns `false` for [`Self::Disabled`], on builds without durable compilation caching, or
    /// when `compilation.cache` is disabled in the runtime configuration.
    pub fn is_active(&self) -> bool {
        match self {
            Self::Disabled => false,
            Self::ByKernel { .. } | Self::ByKernelAndSource { .. } => cache_enabled_in_build(),
        }
    }
}

/// Target sharing and persistence settings supplied when opening a
/// [`KernelLoader`](super::KernelLoader).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetDescriptor {
    /// Optional compatibility scope for cross-device compilation sharing.
    ///
    /// `None` isolates this loader into a private scope that shares neither in-flight
    /// compilations nor persistent store state with other loaders.
    pub scope: Option<CompilationScope>,
    /// Persistent store configuration for compiled artifacts in this scope.
    pub persistence: PersistenceSpec,
}

impl TargetDescriptor {
    /// Descriptor with no cross-device sharing and persistence disabled.
    pub fn unshared() -> Self {
        Self {
            scope: None,
            persistence: PersistenceSpec::Disabled,
        }
    }
}

/// Whether durable compilation caching is compiled in and enabled in runtime configuration.
fn cache_enabled_in_build() -> bool {
    #[cfg(compilation_cache)]
    {
        use crate::config::{CubeClRuntimeConfig, RuntimeConfig};
        CubeClRuntimeConfig::get().compilation.cache
    }
    #[cfg(not(compilation_cache))]
    {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_persistence_is_never_active() {
        assert!(!PersistenceSpec::Disabled.is_active());
    }

    #[test]
    fn enabled_variants_follow_build_and_config() {
        let by_kernel = PersistenceSpec::ByKernel {
            root: ArtifactRoot::Metal,
            fingerprint: String::from("msl_test"),
        };
        let by_source = PersistenceSpec::ByKernelAndSource {
            names: StoreNames {
                kernels: ArtifactRoot::Cuda,
                sources: ArtifactRoot::CudaSources,
            },
            fingerprint: String::from("ptx_sm90-llvm"),
        };
        assert_eq!(by_kernel.is_active(), cache_enabled_in_build());
        assert_eq!(by_source.is_active(), cache_enabled_in_build());
    }
}
