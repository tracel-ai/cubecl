use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::ops::Range;

use hashbrown::HashMap;

use super::{EntryKeeper, Insertion, Namespace, NamespaceSummary, Origin};
use crate::bytes::Bytes;
use crate::sync::{Arc, LazyLock, Mutex};

/// The entries of every namespace kept in memory in this process, by key: a namespace's
/// own for a keeper of every environment, the active environment's scope and the
/// namespace for one of an environment.
///
/// Shared globally so that a namespace opened twice, or imported and then read, sees the
/// same entries. Without a file system that is the only way an import can outlive the call
/// that performed it.
static MEMORY: LazyLock<Mutex<HashMap<String, Arc<Mutex<Entries>>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// One namespace's entries, by key, with where each came from.
pub type Entries = HashMap<Vec<u8>, (Bytes, Origin)>;

/// The [`EntryKeeper`] contract applied to an in-memory namespace.
mod entries {
    use super::{Bytes, Entries, Insertion, Origin};

    pub fn get(entries: &Entries, key: &[u8]) -> Option<Bytes> {
        entries.get(key).map(|(value, _)| value.clone())
    }

    pub fn keep(entries: &mut Entries, key: &[u8], value: Bytes, origin: Origin) -> Insertion {
        if let Some((existing, existing_origin)) = entries.get(key)
            && !replaces(origin, *existing_origin)
        {
            return Insertion::Conflict(existing.clone());
        }

        entries.insert(key.to_vec(), (value, origin));

        Insertion::Stored
    }

    pub fn replace(entries: &mut Entries, key: &[u8], value: Bytes, origin: Origin) -> Insertion {
        entries.insert(key.to_vec(), (value, origin));

        Insertion::Stored
    }

    pub fn scan(entries: &Entries, visit: &mut dyn FnMut(&[u8], &[u8])) {
        for (key, (value, _)) in entries.iter() {
            visit(key, value);
        }
    }

    /// Whether a write of `incoming` may overwrite an entry of `existing`: only a locally
    /// computed value replacing an imported one, which keeps a stale bundle entry from
    /// wedging the application.
    fn replaces(incoming: Origin, existing: Origin) -> bool {
        matches!((incoming, existing), (Origin::Local, Origin::Imported))
    }
}

/// The entries of one namespace kept in memory for the life of the process.
///
/// Where nothing durable is available (no-std, or a cache root that can't be opened), and
/// for a store asked to keep its entries in memory. Entries do not survive a restart, so an
/// imported bundle has to be imported again on the next run, which costs nothing but time.
#[derive(Debug, Clone)]
pub struct MemoryEntryKeeper {
    namespace: String,
    /// The namespace's entries, shared with every keeper of it: a Keyed Usage by entry key,
    /// and visits of every entry in no order (`scan`).
    entries: Arc<Mutex<Entries>>,
}

impl MemoryEntryKeeper {
    /// The entries of `namespace` in memory, shared by every keeper of it in the process,
    /// whichever environment is active.
    pub fn new(namespace: &Namespace) -> Self {
        Self::with_key(namespace.as_str().to_string(), namespace)
    }

    /// The entries of `namespace` in memory, shared by every keeper of it in the process
    /// while the same environment is active.
    ///
    /// The database keys its entries by the environment's file path, so a switch reopens
    /// a different file; memory has no file, so it folds the environment
    /// [`scope`](crate::environment::scope) into its global key to get the same
    /// isolation. Without this, a bound store that resets after a switch would reopen the
    /// memory and re-ingest the previous environment's entries.
    pub fn in_environment(namespace: &Namespace) -> Self {
        Self::with_key(scoped_namespace_key(namespace.as_str()), namespace)
    }

    /// Every namespace the active environment holds entries of in memory: only the active
    /// environment's, though the process holds other environments' and unscoped ones too,
    /// and none emptied, by a purge or otherwise.
    pub fn namespaces() -> Vec<NamespaceSummary> {
        active_entries()
            .into_iter()
            .map(|(namespace, entries)| {
                let entries = entries.lock();
                NamespaceSummary {
                    namespace,
                    entry_count: entries.len() as u64,
                    bytes: entries
                        .iter()
                        .map(|(key, (value, _))| (key.len() + value.len()) as u64)
                        .sum(),
                }
            })
            .filter(|summary| summary.entry_count > 0)
            .collect()
    }

    /// Deletes every namespace in `namespaces`, compared as bytes, that the active
    /// environment holds in memory.
    pub fn purge_range(namespaces: Range<&str>) {
        active_entries()
            .into_iter()
            .filter(|(namespace, _)| namespaces.contains(&namespace.as_str()))
            .for_each(|(_, entries)| entries.lock().clear());
    }
}

impl MemoryEntryKeeper {
    /// The keeper of the entries `MEMORY` holds under `key`, made empty when it holds none.
    fn with_key(key: String, namespace: &Namespace) -> Self {
        let entries = MEMORY
            .lock()
            .entry(key)
            .or_insert_with(|| Arc::new(Mutex::new(HashMap::new())))
            .clone();

        Self {
            namespace: namespace.as_str().to_string(),
            entries,
        }
    }
}

impl EntryKeeper for MemoryEntryKeeper {
    fn get(&self, key: &[u8]) -> Option<Bytes> {
        entries::get(&self.entries.lock(), key)
    }

    fn keep(&self, key: &[u8], value: Bytes, origin: Origin) -> Insertion {
        entries::keep(&mut self.entries.lock(), key, value, origin)
    }

    fn replace(&self, key: &[u8], value: Bytes, origin: Origin) -> Insertion {
        entries::replace(&mut self.entries.lock(), key, value, origin)
    }

    fn scan(&self, visit: &mut dyn FnMut(&[u8], &[u8])) {
        entries::scan(&self.entries.lock(), visit)
    }

    fn purge(&self) {
        self.entries.lock().clear();
    }

    fn purge_key(&self, key: &[u8]) {
        self.entries.lock().remove(key);
    }

    fn describe(&self) -> String {
        alloc::format!("memory ({})", self.namespace)
    }
}

#[cfg(all(test, std_io, not(miri)))]
mod medium_tests;

/// Every namespace the active environment holds in memory, with its entries, taken from
/// `MEMORY` and let go of it before any entries are locked: a visit that opens a keeper
/// while it holds a namespace's entries takes `MEMORY` after them.
fn active_entries() -> Vec<(String, Arc<Mutex<Entries>>)> {
    let prefix = scoped_namespace_key("");
    MEMORY
        .lock()
        .iter()
        .filter_map(|(key, entries)| {
            Some((key.strip_prefix(&prefix)?.to_string(), entries.clone()))
        })
        .collect()
}

/// The key `MEMORY` holds `namespace` under for the active environment.
///
/// `\u{1f}` (unit separator) can appear in neither a `/`-separated namespace nor a
/// file-system path, so the split back out is unambiguous.
fn scoped_namespace_key(namespace: &str) -> String {
    alloc::format!("{}\u{1f}{namespace}", crate::environment::scope())
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    fn value_of_byte(byte: u8) -> Bytes {
        Bytes::from_elems(vec![byte])
    }

    /// Entries holding `value_of_byte(1)` under `b"key"`, kept with `origin`.
    fn holding(origin: Origin) -> Entries {
        let mut entries = Entries::new();
        entries::keep(&mut entries, b"key", value_of_byte(1), origin);
        entries
    }

    #[test]
    fn a_local_value_replaces_an_imported_one() {
        let mut entries = holding(Origin::Imported);
        assert_eq!(
            entries::keep(&mut entries, b"key", value_of_byte(2), Origin::Local),
            Insertion::Stored
        );
        assert_eq!(entries::get(&entries, b"key"), Some(value_of_byte(2)));
    }

    #[test]
    fn an_imported_value_conflicts_with_a_local_one() {
        let mut entries = holding(Origin::Local);
        assert_eq!(
            entries::keep(&mut entries, b"key", value_of_byte(2), Origin::Imported),
            Insertion::Conflict(value_of_byte(1))
        );
    }

    #[test]
    fn a_local_value_conflicts_with_a_local_one() {
        let mut entries = holding(Origin::Local);
        assert_eq!(
            entries::keep(&mut entries, b"key", value_of_byte(2), Origin::Local),
            Insertion::Conflict(value_of_byte(1))
        );
    }

    #[test]
    fn a_replacement_never_conflicts() {
        let mut entries = holding(Origin::Local);
        assert_eq!(
            entries::replace(&mut entries, b"key", value_of_byte(2), Origin::Imported),
            Insertion::Stored
        );
    }

    /// Two keepers of one namespace, made apart, share its entries.
    #[test]
    fn keepers_of_one_namespace_share_its_entries() {
        let namespace = Namespace::from("memory-entry-keeper-tests/shared");
        MemoryEntryKeeper::new(&namespace).keep(b"key", value_of_byte(1), Origin::Local);
        assert_eq!(
            MemoryEntryKeeper::new(&namespace).get(b"key"),
            Some(value_of_byte(1))
        );
    }
}
