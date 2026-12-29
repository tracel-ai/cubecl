use super::Namespace;

/// How a [`Store`](super::Store) populates its in-memory map from its keeper.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CacheOption {
    /// Scan everything at open. Reads are complete: a miss is a miss and
    /// never queries the keeper.
    #[default]
    Eager,
    /// Fault entries in from the keeper on first access. Right when the
    /// values are large enough that loading all of them eagerly is wasteful,
    /// typically compilation artifacts.
    Lazy,
}

/// Where a [`Store`](super::Store) keeps its entries.
#[derive(Debug, Default)]
pub enum StorageOption {
    /// Nowhere: the in-memory map is all there is.
    #[default]
    InMemory,
    /// The active environment's keeper of this namespace.
    Environment(Namespace),
    /// This process's memory, under this namespace, shared by every store given it.
    SharedMemory(Namespace),
}

/// How [`Store::new`](super::Store::new) makes a store: where it keeps its entries, and
/// how it populates its map from them.
#[derive(Debug, Default)]
pub struct StoreOptions {
    storage: StorageOption,
    cache: CacheOption,
}

impl StoreOptions {
    /// Options for a store with no keeper, holding everything in its own map.
    pub fn new() -> Self {
        Self::default()
    }

    /// Keeps entries under `namespace` in the active environment, following it when it
    /// switches.
    pub fn storage<N: Into<Namespace>>(mut self, namespace: N) -> Self {
        self.storage = StorageOption::Environment(namespace.into());
        self
    }

    /// Keeps entries under `namespace` in this process's memory, instead of an
    /// environment: for callers that want no persistence, yet several stores over one set
    /// of entries.
    ///
    /// # Guarantees
    ///
    /// - The entries live in this process only: none outlives it.
    /// - Every store given the same namespace shares its entries, whichever environment is
    ///   active, and none of them follows an environment switch.
    pub fn shared_memory<N: Into<Namespace>>(mut self, namespace: N) -> Self {
        self.storage = StorageOption::SharedMemory(namespace.into());
        self
    }

    /// How the in-memory map is populated from the keeper. Meaningless
    /// without one: a store with no keeper holds everything regardless.
    pub fn cache(mut self, cache: CacheOption) -> Self {
        self.cache = cache;
        self
    }
}

impl StoreOptions {
    /// Where the store keeps its entries, and how it populates its map.
    pub(crate) fn into_parts(self) -> (StorageOption, CacheOption) {
        (self.storage, self.cache)
    }
}
