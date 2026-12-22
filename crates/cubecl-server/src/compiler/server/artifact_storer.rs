//! Crate-private persistent artifact store manager owned by each compilation scope.

use cubecl_common::hash::{StableHash, StableHasher};
#[cfg(compilation_cache)]
use cubecl_environment::environment::UsedContent;
use cubecl_environment::environment::{BuildStamp, WorkUses};
#[cfg(compilation_cache)]
use cubecl_environment::persistence::{CacheOption, StoreOptions};
use cubecl_environment::persistence::{Namespace, Store, StoreKey, StoreValue};

use super::super::{ArtifactRoot, KernelCacheKey, PersistenceSpec};
use crate::config::compilation::KernelNames;
use crate::config::{CubeClRuntimeConfig, RuntimeConfig};

/// Manages persistent kernel and reusable-source stores for a single compilation scope.
#[derive(Debug)]
pub struct ArtifactStorer<S> {
    by_kernel: Option<Store<KernelCacheKey, S>>,
    by_source: Option<Store<StableHash, KernelCacheKey>>,
    built_by: BuildStamp,
}

impl<S: StoreValue> ArtifactStorer<S> {
    /// Opens persistent stores matching `persistence` under the active build configuration.
    pub fn open(persistence: &PersistenceSpec) -> Self {
        let (by_kernel, by_source) = match persistence {
            PersistenceSpec::Disabled => (None, None),
            PersistenceSpec::ByKernel { root, fingerprint } => {
                (open_scoped(*root, fingerprint), None)
            }
            PersistenceSpec::ByKernelAndSource { names, fingerprint } => {
                open_kernel_and_source_stores(names.kernels, names.sources, fingerprint)
            }
        };
        Self {
            by_kernel,
            by_source,
            built_by: BuildStamp::current(),
        }
    }

    /// Opens the persistent [`WorkUses`] store tracking work-launched kernels when `persistence`
    /// is active.
    pub fn open_work_uses(persistence: &PersistenceSpec) -> Option<WorkUses<StableHash>> {
        if !persistence.is_active() {
            return None;
        }
        #[cfg(compilation_cache)]
        {
            open_lazy_store(UsedContent::Kernels.namespace(BuildStamp::current()))
                .map(WorkUses::from_store)
        }
        #[cfg(not(compilation_cache))]
        {
            None
        }
    }

    /// Whether durable artifact persistence is open for this scope.
    pub fn persists(&self) -> bool {
        self.by_kernel.is_some()
    }

    /// Takes the stored artifact for `key` out of memory, reading through to durable storage on a
    /// lazy store without deleting the durable entry.
    pub fn take(&mut self, key: &KernelCacheKey) -> Option<S> {
        let artifact = self.by_kernel.as_mut()?.remove(key)?;
        log::trace!("Using the compilation store");
        Some(artifact)
    }

    /// Takes a stored artifact finalized from `source` by another kernel along with its cache key.
    ///
    /// Entries from the current build are cloned so the original kernel keeps its entry; entries
    /// from earlier builds are moved out and purged under their stale build key.
    pub fn take_by_source(&mut self, source: &str) -> Option<(KernelCacheKey, S)> {
        let by_kernel = self.by_kernel.as_mut()?;
        let by_source = self.by_source.as_mut()?;
        let hash = StableHasher::hash_one(&source);
        // `get_mut`, not `get`: a lazy store reads through to durable storage only via `get_mut`.
        let key = *by_source.get_mut(&hash)?;
        let artifact = match key.built_by == self.built_by {
            true => by_kernel.get_mut(&key)?.clone(),
            false => purge_prior_build_entry(by_kernel, by_source, hash, &key)?,
        };
        log::trace!("Using the compilation store, by source");
        Some((key, artifact))
    }

    /// Persists `value` under `key` and, when present and source indexing is enabled, records
    /// `source` pointing to `key`. Returns whether the kernel store accepted the write.
    pub fn store(&mut self, key: KernelCacheKey, value: S, source: Option<&str>) -> bool {
        let Some(by_kernel) = self.by_kernel.as_mut() else {
            return false;
        };
        let stored = insert_logged(by_kernel, key, value);
        if let (Some(source), Some(by_source)) = (source, self.by_source.as_mut()) {
            let _ = insert_logged(by_source, StableHasher::hash_one(&source), key);
        }
        stored
    }

    /// Durably removes a corrupted or invalid entry for `key`.
    pub fn purge(&mut self, key: &KernelCacheKey) {
        if let Some(by_kernel) = self.by_kernel.as_mut() {
            by_kernel.purge_key(key);
        }
    }

    /// Durably removes a corrupted or invalid source-indexed entry and its kernel artifact.
    pub fn purge_source(&mut self, source: &str, key: &KernelCacheKey) {
        let hash = StableHasher::hash_one(&source);
        if let Some(by_source) = self.by_source.as_mut() {
            by_source.purge_key(&hash);
        }
        self.purge(key);
    }
}

#[cfg(test)]
impl<S: StoreValue> ArtifactStorer<S> {
    /// Constructs a storer from explicit test stores.
    pub fn with_stores(
        by_kernel: Option<Store<KernelCacheKey, S>>,
        by_source: Option<Store<StableHash, KernelCacheKey>>,
        built_by: BuildStamp,
    ) -> Self {
        Self {
            by_kernel,
            by_source,
            built_by,
        }
    }

    /// Replaces the build stamp used to distinguish current-build and prior-build source entries.
    pub fn set_built_by(&mut self, built_by: BuildStamp) {
        self.built_by = built_by;
    }
}

type OpenedStores<S> = (
    Option<Store<KernelCacheKey, S>>,
    Option<Store<StableHash, KernelCacheKey>>,
);

/// Opens paired kernel and reusable-source stores under `fingerprint`.
fn open_kernel_and_source_stores<S: StoreValue>(
    kernels_root: ArtifactRoot,
    sources_root: ArtifactRoot,
    fingerprint: &str,
) -> OpenedStores<S> {
    let kernels = open_scoped(kernels_root, fingerprint);
    let sources = kernels
        .is_some()
        .then(|| open_scoped(sources_root, fingerprint))
        .flatten();
    (kernels, sources)
}

/// Opens a lazy store under `(root, fingerprint)`.
fn open_scoped<K: StoreKey, V: StoreValue>(
    root: ArtifactRoot,
    fingerprint: &str,
) -> Option<Store<K, V>> {
    let names = CubeClRuntimeConfig::get().compilation.kernel_names;
    open_lazy_store(artifact_namespace(root, fingerprint, names))
}

/// The namespace of the compiled artifacts of `root` under `fingerprint`, apart for each
/// [kernel naming mode](KernelNames::tag_namespace).
fn artifact_namespace(root: ArtifactRoot, fingerprint: &str, names: KernelNames) -> Namespace {
    Namespace::scoped(root.as_str(), names.tag_namespace(fingerprint))
}

/// Purges a source entry and its artifact from an earlier build, handing the artifact out owned.
fn purge_prior_build_entry<S: StoreValue>(
    by_kernel: &mut Store<KernelCacheKey, S>,
    by_source: &mut Store<StableHash, KernelCacheKey>,
    hash: StableHash,
    key: &KernelCacheKey,
) -> Option<S> {
    by_source.purge_key(&hash);
    by_kernel.purge_key(key)
}

/// Inserts an entry into `store`, logging benign or backend refusals rather than failing.
fn insert_logged<K: StoreKey, V: StoreValue>(store: &mut Store<K, V>, key: K, value: V) -> bool {
    if let Err(err) = store.insert(key, value) {
        log::warn!("Unable to cache the compiled kernel: {}", err.reason());
        return false;
    }
    true
}

/// Opens a lazy persistent store over `namespace` when compilation caching is enabled and
/// available, warning once on `std_io` builds lacking the `persistence` feature.
fn open_lazy_store<K: StoreKey, V: StoreValue>(namespace: Namespace) -> Option<Store<K, V>> {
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
        warn_missing_persistence_once();
        let _ = namespace;
        None
    }
}

#[cfg(all(std_io, not(compilation_cache)))]
fn warn_missing_persistence_once() {
    static WARN: std::sync::Once = std::sync::Once::new();
    WARN.call_once(|| {
        log::warn!(
            "Ignoring compilation.cache = true because cubecl-server was built without \
             the 'persistence' feature. Enable 'cubecl/persistence' to cache compiled \
             kernels between runs."
        );
    });
}

#[cfg(all(not(std_io), not(compilation_cache)))]
fn warn_missing_persistence_once() {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::id::KernelId;
    use cubecl_environment::persistence::{CacheOption, StoreOptions};

    struct First;
    struct Second;

    fn in_memory_storer() -> ArtifactStorer<u32> {
        let by_kernel = Store::new(StoreOptions::new().cache(CacheOption::Lazy));
        let by_source = Store::new(StoreOptions::new().cache(CacheOption::Lazy));
        ArtifactStorer::with_stores(Some(by_kernel), Some(by_source), BuildStamp::current())
    }

    /// The same key, from the same kernel id, finds nothing stored in another mode.
    #[test]
    fn an_artifact_stored_in_one_naming_mode_is_not_read_in_another() {
        // Shared memory lives in this process only, so this fingerprint is the test's own.
        let open = |names| {
            let namespace = artifact_namespace(ArtifactRoot::Cpu, "kernel-naming-test", names);
            Store::<KernelCacheKey, u32>::new(StoreOptions::new().shared_memory(namespace))
        };
        let key = KernelCacheKey::new(&KernelId::new::<First>(), BuildStamp::current());

        open(KernelNames::Full).insert(key, 7).unwrap();
        assert_eq!(open(KernelNames::Typed).remove(&key), None);
        assert_eq!(open(KernelNames::Plain).remove(&key), None);
        assert_eq!(open(KernelNames::Full).remove(&key), Some(7));
    }

    #[test]
    fn disabled_spec_opens_non_persisting_storer() {
        let mut storer: ArtifactStorer<u32> = ArtifactStorer::open(&PersistenceSpec::Disabled);
        let key = KernelCacheKey::new(&KernelId::new::<First>(), BuildStamp::current());
        assert!(!storer.persists());
        assert!(!storer.store(key, 7, Some("src")));
        assert_eq!(storer.take(&key), None);
        assert_eq!(storer.take_by_source("src"), None);
    }

    #[test]
    fn in_memory_storer_round_trips_and_purges_entries() {
        let mut storer = in_memory_storer();
        let first = KernelCacheKey::new(&KernelId::new::<First>(), BuildStamp::current());
        let second = KernelCacheKey::new(&KernelId::new::<Second>(), BuildStamp::current());

        assert!(storer.persists());
        assert!(storer.store(first, 11, Some("shared")));
        assert_eq!(storer.take_by_source("shared"), Some((first, 11)));
        assert!(storer.store(second, 11, Some("shared")));
        storer.purge(&first);
        assert_eq!(storer.take(&first), None);
        assert_eq!(storer.take(&second), Some(11));

        storer.purge_source("shared", &second);
        assert_eq!(storer.take_by_source("shared"), None);
        assert_eq!(storer.take(&second), None);
    }
}
