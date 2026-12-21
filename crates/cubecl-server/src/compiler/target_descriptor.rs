//! Passive descriptor of a compilation target's sharing scope and persistence configuration.

use super::{CompilationScope, PersistenceSpec};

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
