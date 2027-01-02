//! Crate-private in-memory cache of loaded device kernels bound to the active environment.

use core::hash::Hash;

use cubecl_environment::collections::HashMap;

use super::{ArtifactId, SpillReport};

/// One loaded kernel held by [`KernelCacher`], together with its work-use flag and optional
/// register spill report.
#[derive(Debug)]
pub struct LoadedKernel<L> {
    /// Device-loaded handle cloned on every launch.
    pub kernel: L,
    /// Whether real work has launched this kernel at least once.
    pub recorded: bool,
    /// Compiler spill report when the kernel spills registers and some launch may refuse it.
    pub spill: Option<SpillReport>,
}

/// Environment-bound in-memory cache of loaded kernels for a single device.
///
/// When bound to a persistent store (`generation.is_some()`), entries drop when the active
/// environment generation advances so the in-memory cache never serves kernels from a previous
/// environment.
#[derive(Debug)]
pub struct KernelCacher<V, L> {
    /// Loaded kernels indexed by artifact id. Keyed Usage: lookup, insert, and retain.
    entries: HashMap<ArtifactId<V>, LoadedKernel<L>>,
    /// Environment generation the entries were loaded under, or `None` when unbound.
    generation: Option<u32>,
}

impl<V: Eq + Hash, L> KernelCacher<V, L> {
    /// Creates an empty cache bound to `generation` when `Some`, or unbound when `None`.
    pub fn new(generation: Option<u32>) -> Self {
        Self {
            entries: HashMap::new(),
            generation,
        }
    }

    /// Drops all cached entries if the active environment generation has changed since the last
    /// synchronization.
    pub fn sync_environment(&mut self) {
        let Some(generation) = self.generation else {
            return;
        };
        let current = cubecl_environment::environment::generation();
        if current == generation {
            return;
        }
        log::debug!("Environment switched, dropping the in-memory compilation cache");
        self.generation = Some(current);
        self.entries.clear();
    }

    /// Inserts `loaded` under `id`, synchronizing with the active environment first.
    pub fn cache(&mut self, id: ArtifactId<V>, loaded: LoadedKernel<L>) {
        self.sync_environment();
        self.entries.insert(id, loaded);
    }

    /// Borrows the loaded entry for `id` without mutating cache state, returning `None` if the
    /// bound environment generation is stale.
    pub fn get_mut(&mut self, id: &ArtifactId<V>) -> Option<&mut LoadedKernel<L>> {
        if self.is_stale() {
            return None;
        }
        self.entries.get_mut(id)
    }

    /// Whether `id` is cached for the current environment generation.
    pub fn contains(&self, id: &ArtifactId<V>) -> bool {
        !self.is_stale() && self.entries.contains_key(id)
    }

    /// Evicts loaded kernels that were never launched by real work, synchronizing first.
    pub fn evict_unrecorded(&mut self) {
        self.sync_environment();
        self.entries.retain(|_, loaded| loaded.recorded);
    }

    /// Empties cached entries without synchronizing or modifying the bound environment generation.
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

impl<V, L> KernelCacher<V, L> {
    fn is_stale(&self) -> bool {
        self.generation
            .is_some_and(|generation| generation != cubecl_environment::environment::generation())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::id::KernelId;

    struct DummyKernel;

    fn key(tag: u32) -> ArtifactId<u32> {
        ArtifactId {
            kernel: KernelId::new::<DummyKernel>(),
            variant: tag,
        }
    }

    fn loaded(value: u32, recorded: bool) -> LoadedKernel<u32> {
        LoadedKernel {
            kernel: value,
            recorded,
            spill: None,
        }
    }

    #[test]
    fn kernel_cacher_resets_on_environment_generation_change() {
        let current = cubecl_environment::environment::generation();
        let stale = current.wrapping_sub(1);

        let mut bound = KernelCacher::new(Some(current));
        bound.cache(key(1), loaded(10, true));
        assert!(bound.contains(&key(1)));
        assert_eq!(bound.get_mut(&key(1)).map(|entry| entry.kernel), Some(10));

        // Simulate an environment switch by setting the recorded generation behind current.
        bound.generation = Some(stale);
        assert!(!bound.contains(&key(1)), "stale cache must report miss");
        assert!(
            bound.get_mut(&key(1)).is_none(),
            "stale get_mut must return None without mutating"
        );
        assert_eq!(
            bound.generation,
            Some(stale),
            "contains and get_mut must not mutate generation"
        );

        bound.sync_environment();
        assert_eq!(bound.generation, Some(current));
        assert!(!bound.contains(&key(1)));

        // Unbound cacher never resets.
        let mut unbound = KernelCacher::new(None);
        unbound.cache(key(2), loaded(20, false));
        unbound.sync_environment();
        assert!(unbound.contains(&key(2)));
    }

    #[test]
    fn evict_unrecorded_keeps_only_recorded_entries() {
        let mut cacher = KernelCacher::new(None);
        cacher.cache(key(1), loaded(1, true));
        cacher.cache(key(2), loaded(2, false));

        cacher.evict_unrecorded();

        assert!(cacher.contains(&key(1)));
        assert!(!cacher.contains(&key(2)));
    }

    #[test]
    fn clear_drops_all_entries() {
        let mut cacher = KernelCacher::new(None);
        cacher.cache(key(1), loaded(1, true));
        cacher.cache(key(2), loaded(2, false));

        cacher.clear();

        assert!(!cacher.contains(&key(1)));
        assert!(!cacher.contains(&key(2)));
    }
}
