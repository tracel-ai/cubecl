//! Canonical target compatibility scope for cross-device compilation sharing.

use alloc::string::String;
use cubecl_environment::persistence::{ArtifactRoot, Namespace};

/// Non-empty identifier naming a target's hardware, compiler backend, and compilation options.
///
/// Two loaders carrying equal scopes share in-flight compilations, reusable source finalizations,
/// and the persistent compilation store for their artifact type.
///
/// # Assumptions
///
/// The string passed to [`new`](Self::new) is non-empty and uniquely identifies every hardware
/// capability, compiler backend, and compilation option that affects generated code.
///
/// # Guarantees
///
/// [`as_str`](Self::as_str) returns the exact canonical scope string for the lifetime of this
/// value and is always non-empty.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CompilationScope {
    name: String,
}

impl CompilationScope {
    /// Builds a scope from a non-empty canonical name.
    ///
    /// # Panics
    ///
    /// When `name` is empty, violating the Assumption that a compilation scope is non-empty.
    pub fn new(name: impl Into<String>) -> Self {
        let name = name.into();
        assert!(
            !name.is_empty(),
            "compilation scope name should not be empty"
        );
        Self { name }
    }

    /// Builds a scope from an [`ArtifactRoot`] and target `fingerprint`, matching the namespace
    /// layout used by persistent artifact stores.
    pub fn from_root(root: ArtifactRoot, fingerprint: &str) -> Self {
        let namespace = Namespace::scoped(root.as_str(), fingerprint);
        Self::new(namespace.as_str())
    }

    /// Borrows the canonical scope name.
    pub fn as_str(&self) -> &str {
        self.name.as_str()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_preserves_canonical_name() {
        let scope = CompilationScope::new("cuda/ptx_sm90-llvm-tc-ibv");
        assert_eq!(scope.as_str(), "cuda/ptx_sm90-llvm-tc-ibv");
    }

    #[test]
    fn from_root_matches_scoped_namespace() {
        let scope = CompilationScope::from_root(ArtifactRoot::Hip, "gfx1201-llvm");
        let expected = Namespace::scoped(ArtifactRoot::Hip.as_str(), "gfx1201-llvm");
        assert_eq!(scope.as_str(), expected.as_str());
    }

    #[test]
    #[should_panic(expected = "should not be empty")]
    fn new_rejects_empty_scope() {
        let _ = CompilationScope::new("");
    }
}
