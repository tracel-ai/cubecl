//! Where a backend keeps the artifacts it compiled, between runs.

use super::{ArtifactRoot, KernelCacheKey};
#[cfg(std_io)]
use crate::config::{CubeClRuntimeConfig, RuntimeConfig};
use crate::id::KernelId;
use cubecl_common::hash::{StableHash, StableHasher};
use cubecl_environment::environment::BuildStamp;
#[cfg(compilation_cache)]
use cubecl_environment::persistence::{CacheOption, StoreOptions};
use cubecl_environment::persistence::{Namespace, Store, StoreKey, StoreValue};

/// A store for compiled artifacts under `root`, or `None` when compilation
/// caching is disabled or the target has nowhere durable to put them.
///
/// `fingerprint` names what the artifacts were built for — an architecture, a
/// device — and becomes part of the namespace. Compiled code is not portable
/// across those, so this is what keeps a bundle shipped between machines from
/// serving the wrong binary. It needs no sanitizing: a namespace is a database
/// column, never a path.
pub fn compilation_store<K: StoreKey, V: StoreValue>(
    root: ArtifactRoot,
    fingerprint: impl AsRef<str>,
) -> Option<Store<K, V>> {
    persistent_store(artifact_namespace(root, fingerprint.as_ref()))
}

/// Builds the scoped storage namespace for compiled artifacts under `root` and `fingerprint`.
fn artifact_namespace(root: ArtifactRoot, fingerprint: &str) -> Namespace {
    Namespace::scoped(root.as_str(), fingerprint)
}

/// A store over `namespace` in the active environment, read lazily, or `None`
/// when compilation caching is disabled or the target has nowhere durable to
/// put it: the one switch every store the compilers keep between runs opens
/// under, their artifacts and what is recorded beside them.
pub(crate) fn persistent_store<K: StoreKey, V: StoreValue>(
    namespace: Namespace,
) -> Option<Store<K, V>> {
    #[cfg(std_io)]
    if !CubeClRuntimeConfig::get().compilation.cache {
        return None;
    }

    #[cfg(compilation_cache)]
    {
        Some(Store::new(
            StoreOptions::new()
                .storage(namespace)
                .cache(CacheOption::Lazy),
        ))
    }

    #[cfg(not(compilation_cache))]
    {
        #[cfg(std_io)]
        {
            static WARN: std::sync::Once = std::sync::Once::new();
            WARN.call_once(|| {
                log::warn!(
                    "Ignoring compilation.cache = true because cubecl-server was built without \
                     the 'persistence' feature. Enable 'cubecl/persistence' to cache compiled \
                     kernels between runs."
                );
            });
        }
        let _ = namespace;
        None
    }
}

/// Stores a freshly compiled artifact, logging rather than failing, and says
/// whether the store took it.
///
/// A refused write is routine, not exceptional: another process sharing the
/// environment may have written the key first, or the backing store may have
/// declined it. The artifact was just compiled either way, so the whole cost
/// is compiling it again next run.
pub fn store_compiled<K: StoreKey, V: StoreValue>(
    store: &mut Store<K, V>,
    key: K,
    value: V,
) -> bool {
    match store.insert(key, value) {
        Ok(()) => true,
        Err(err) => {
            log::warn!("Unable to cache the compiled kernel: {}", err.reason());
            false
        }
    }
}

/// What an [`ArtifactStore`] kept by kernel and by source names its two maps,
/// as [`compilation_store`] takes a root.
#[derive(Debug, Clone, Copy)]
pub struct StoreNames {
    /// The map from kernel to artifact.
    pub kernels: ArtifactRoot,
    /// The map from source to the kernel that first finalized it.
    pub sources: ArtifactRoot,
}

/// The compiled artifacts of one backend and device, kept by kernel and, for a
/// backend that opts in, by the source each was finalized from — see
/// [`ArtifactCompiler::source`](super::ArtifactCompiler::source).
///
/// Holds nothing when compilation caching is disabled or the target has
/// nowhere durable to put it: every take then misses and every keep refuses.
#[derive(Debug)]
pub struct ArtifactStore<A> {
    namespace: Namespace,
    by_kernel: Option<Store<KernelCacheKey, A>>,
    /// Maps a source's hash to the key of the kernel that first finalized it.
    by_source: Option<Store<StableHash, KernelCacheKey>>,
    built_by: BuildStamp,
}

impl<A: StoreValue> ArtifactStore<A> {
    /// The artifacts compiled for `fingerprint`, kept by kernel only, under
    /// `root`. See [`compilation_store`] for what the two name.
    pub fn new(root: ArtifactRoot, fingerprint: impl AsRef<str>) -> Self {
        let fingerprint = fingerprint.as_ref();
        Self {
            namespace: artifact_namespace(root, fingerprint),
            by_kernel: compilation_store(root, fingerprint),
            by_source: None,
            built_by: BuildStamp::current(),
        }
    }

    /// The artifacts compiled for `fingerprint`, kept by kernel and by
    /// source, each map under its name in `names`.
    pub fn with_sources(names: StoreNames, fingerprint: impl AsRef<str>) -> Self {
        let fingerprint = fingerprint.as_ref();
        let by_kernel = compilation_store(names.kernels, fingerprint);
        let by_source = by_kernel
            .is_some()
            .then(|| compilation_store(names.sources, fingerprint))
            .flatten();
        Self {
            namespace: artifact_namespace(names.kernels, fingerprint),
            by_kernel,
            by_source,
            built_by: BuildStamp::current(),
        }
    }

    /// Target scope naming the scoped namespace this store addresses.
    ///
    /// # Guarantees
    ///
    /// Returns the same scoped namespace string for the lifetime of this store even when
    /// compilation caching is disabled.
    pub fn scope(&self) -> &str {
        self.namespace.as_str()
    }

    /// Whether anything is kept between runs, which is what binds a backend's
    /// loaded kernels to the active environment.
    pub fn persists(&self) -> bool {
        self.by_kernel.is_some()
    }

    /// Whether the compilation store is enabled for this backend.
    pub fn is_enabled(&self) -> bool {
        self.by_kernel.is_some()
    }

    /// Takes the artifact kept for `kernel` out of the store, to be loaded.
    pub fn take(&mut self, kernel: &KernelId) -> Option<A> {
        let key = KernelCacheKey::new(kernel, self.built_by);
        let artifact = self.by_kernel.as_mut()?.remove(&key)?;
        log::trace!("Using the compilation store");
        Some(artifact)
    }

    /// Takes the artifact kept for `id` (kernel and variant) out of the store, to be loaded.
    pub fn take_variant<V: core::hash::Hash>(&mut self, id: &super::ArtifactId<V>) -> Option<A> {
        let key = KernelCacheKey::from_artifact_id(id, self.built_by);
        let artifact = self.by_kernel.as_mut()?.remove(&key)?;
        log::trace!("Using the compilation store for variant");
        Some(artifact)
    }

    /// Stores `artifact` under `id` (kernel and variant).
    pub fn store_variant<V: core::hash::Hash>(
        &mut self,
        id: &super::ArtifactId<V>,
        artifact: A,
    ) -> bool {
        let Some(by_kernel) = self.by_kernel.as_mut() else {
            return false;
        };
        let key = KernelCacheKey::from_artifact_id(id, self.built_by);
        store_compiled(by_kernel, key, artifact)
    }

    /// Purges a corrupted or invalid entry for `kernel`.
    pub fn purge(&mut self, kernel: &KernelId) {
        if let Some(by_kernel) = self.by_kernel.as_mut() {
            let key = KernelCacheKey::new(kernel, self.built_by);
            by_kernel.purge_key(&key);
        }
    }

    /// Purges a corrupted or invalid entry for `id` (kernel and variant).
    pub fn purge_variant<V: core::hash::Hash>(&mut self, id: &super::ArtifactId<V>) {
        if let Some(by_kernel) = self.by_kernel.as_mut() {
            let key = KernelCacheKey::from_artifact_id(id, self.built_by);
            by_kernel.purge_key(&key);
        }
    }

    /// The artifact another kernel finalized from `source`, for
    /// [`keep`](Self::keep) to put under the kernel asking.
    ///
    /// A kernel of this build keeps its own entry: it is as live as the one
    /// asking, and two kernel ids of one build that expand to one source —
    /// several of them in one batch — each keep theirs. One of an earlier
    /// build is moved, deleted under its key: nothing will ask for that key
    /// again.
    pub fn take_by_source(&mut self, source: &str) -> Option<A> {
        let by_kernel = self.by_kernel.as_mut()?;
        let by_source = self.by_source.as_mut()?;
        let hash = StableHasher::hash_one(&source);
        // `get_mut`, not `get`: a lazy store reads through to its storage
        // only there, and the compilation stores are lazy.
        let key = *by_source.get_mut(&hash)?;

        let artifact = if key.built_by == self.built_by {
            by_kernel.get_mut(&key)?.clone()
        } else {
            by_source.purge_key(&hash);
            by_kernel.purge_key(&key)?
        };
        log::trace!("Using the compilation store, by source");
        Some(artifact)
    }

    /// Keeps `artifact` under `kernel` and, when given, under the `source` it
    /// was finalized from. Whether the store took it, as [`store_compiled`]
    /// answers: `false` with nothing to keep it in.
    pub fn keep(&mut self, kernel: &KernelId, artifact: A, source: Option<&str>) -> bool {
        let Some(by_kernel) = self.by_kernel.as_mut() else {
            return false;
        };
        let key = KernelCacheKey::new(kernel, self.built_by);
        let stored = store_compiled(by_kernel, key, artifact);
        if let Some(source) = source
            && let Some(by_source) = self.by_source.as_mut()
        {
            store_compiled(by_source, StableHasher::hash_one(&source), key);
        }
        stored
    }
}

#[cfg(all(test, compilation_cache))]
mod tests {
    use super::*;
    // `serial_test`'s macro expands to `vec!`, which a `no_std` crate has to
    // bring in itself.
    use alloc::vec;

    struct First;
    struct Second;
    struct Third;

    /// Stores as [`compilation_store`] opens them: lazy, over storage in an
    /// environment rooted at `root`, which only holds what it is written.
    fn store(root: &std::path::Path) -> ArtifactStore<u32> {
        fn lazy<K: StoreKey, V: StoreValue>(namespace: &str) -> Store<K, V> {
            Store::new(
                StoreOptions::new()
                    .storage(Namespace::new(namespace))
                    .cache(CacheOption::Lazy),
            )
        }

        cubecl_environment::environment::set_root(root);
        ArtifactStore {
            namespace: Namespace::new("kernels"),
            by_kernel: Some(lazy("kernels")),
            by_source: Some(lazy("sources")),
            built_by: BuildStamp::current(),
        }
    }

    /// Kernels of one build that expand to one source each keep the artifact:
    /// taking it for one leaves it to the others.
    #[test]
    #[serial_test::serial(records)]
    fn kernels_sharing_a_source_each_keep_it() {
        let root = tempfile::tempdir().unwrap();
        let mut store = store(root.path());
        let kernels = [
            KernelId::new::<First>(),
            KernelId::new::<Second>(),
            KernelId::new::<Third>(),
        ];
        store.keep(&kernels[0], 7, Some("shared"));
        for kernel in &kernels[1..] {
            let artifact = store.take_by_source("shared").expect("kept by source");
            store.keep(kernel, artifact, Some("shared"));
        }
        for kernel in &kernels {
            assert_eq!(store.take(kernel), Some(7));
        }
    }

    /// A kernel of an earlier build gives its artifact up: nothing asks for
    /// its key again.
    #[test]
    #[serial_test::serial(records)]
    fn an_earlier_build_is_moved() {
        let root = tempfile::tempdir().unwrap();
        let mut store = store(root.path());
        let current = store.built_by;
        let kernel = KernelId::new::<First>();
        store.built_by = BuildStamp {
            hash: StableHasher::hash_one(&"an earlier build"),
        };
        store.keep(&kernel, 7, Some("shared"));

        store.built_by = current;
        assert_eq!(store.take_by_source("shared"), Some(7));
        store.built_by = BuildStamp {
            hash: StableHasher::hash_one(&"an earlier build"),
        };
        assert_eq!(store.take(&kernel), None, "moved out");
    }
}

#[cfg(test)]
mod scope_tests {
    use super::*;

    #[test]
    fn scope_returns_root_and_fingerprint_even_without_store() {
        let expected = artifact_namespace(ArtifactRoot::Hip, "gfx1201-llvm");
        let store: ArtifactStore<u32> = ArtifactStore {
            namespace: expected.clone(),
            by_kernel: None,
            by_source: None,
            built_by: BuildStamp::current(),
        };

        assert!(!store.persists());
        assert_eq!(store.scope(), expected.as_str());
    }

    #[test]
    fn new_sets_scope_from_root_and_fingerprint() {
        let expected = artifact_namespace(ArtifactRoot::Metal, "msl_apple_m3");
        let store: ArtifactStore<u32> = ArtifactStore::new(ArtifactRoot::Metal, "msl_apple_m3");

        assert_eq!(store.scope(), expected.as_str());
    }

    #[test]
    fn with_sources_sets_scope_from_kernels_root_and_fingerprint() {
        let expected = artifact_namespace(ArtifactRoot::Cuda, "ptx_sm90-llvm");
        let store: ArtifactStore<u32> = ArtifactStore::with_sources(
            StoreNames {
                kernels: ArtifactRoot::Cuda,
                sources: ArtifactRoot::CudaSources,
            },
            "ptx_sm90-llvm",
        );

        assert_eq!(store.scope(), expected.as_str());
    }
}
