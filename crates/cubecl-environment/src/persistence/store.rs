use core::{fmt::Display, hash::Hash};

use alloc::boxed::Box;
use alloc::string::String;

use hashbrown::{HashMap, HashSet};
use serde::{Serialize, de::DeserializeOwned};

use super::codec::{decode, decode_entry, encode};
use super::store_options::StorageOption;
use super::{
    CacheOption, EntryKeeper, Insertion, MemoryEntryKeeper, Namespace, Origin, StoreOptions,
};

/// Error related to a [`Store`].
#[derive(Debug)]
pub enum StoreError<K, V> {
    /// This process already stored a different value under that key: the same
    /// function was computed twice with disagreeing results.
    #[allow(missing_docs)]
    DuplicatedKey {
        key: K,
        value_previous: V,
        value_updated: V,
    },
    /// The durable entry was written by someone else — another process sharing
    /// the cache root, or a bundle import — before this insert reached it.
    /// Benign: the two values are equally valid and the stored one stays.
    #[allow(missing_docs)]
    KeyOutOfSync {
        key: K,
        value_previous: V,
        value_updated: V,
    },
    /// The storage backend refused the write, so the entry is not durable and
    /// will be recomputed on the next run.
    #[allow(missing_docs)]
    Backend { key: K, error: String },
}

impl<K, V> StoreError<K, V> {
    /// Why the write failed, without the key or the value.
    ///
    /// [`Display`] renders both, which is right for small entries and wrong
    /// for a compiled kernel: those values are megabytes of binary, and a log
    /// line must not carry one. Callers storing large values report this
    /// instead.
    pub fn reason(&self) -> &str {
        match self {
            Self::DuplicatedKey { .. } => "the key was already stored with a different value",
            Self::KeyOutOfSync { .. } => "another process stored the key first",
            Self::Backend { error, .. } => error,
        }
    }
}

impl<K: core::fmt::Debug, V: core::fmt::Debug> Display for StoreError<K, V> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::DuplicatedKey {
                key,
                value_previous,
                value_updated,
            } => write!(
                f,
                "key {key:?} was already stored with a different value: \
                 kept {value_previous:?}, dropped {value_updated:?}"
            ),
            Self::KeyOutOfSync {
                key,
                value_previous,
                value_updated,
            } => write!(
                f,
                "key {key:?} was stored concurrently: kept {value_previous:?}, \
                 dropped {value_updated:?}"
            ),
            Self::Backend { key, error } => {
                write!(f, "storing key {key:?} failed: {error}")
            }
        }
    }
}

impl<K: core::fmt::Debug, V: core::fmt::Debug> core::error::Error for StoreError<K, V> {}

/// What a [`Store`] keys its entries by.
///
/// # Assumptions
///
/// - A key serializes without failing.
/// - Equal keys serialize to equal bytes: a keeper arbitrates writes by the bytes.
/// - A key's bytes deserialize back to an equal key.
pub trait StoreKey: Serialize + DeserializeOwned + PartialEq + Eq + Hash + Clone {}
/// What a [`Store`] holds under each key.
///
/// # Assumptions
///
/// - A value serializes without failing.
/// - A value's bytes deserialize back to an equal value.
pub trait StoreValue: Serialize + DeserializeOwned + PartialEq + Eq + Clone {}

impl<T: Serialize + DeserializeOwned + PartialEq + Eq + Clone + Hash> StoreKey for T {}
impl<T: Serialize + DeserializeOwned + PartialEq + Eq + Clone> StoreValue for T {}

/// A typed key-value map in memory, over a keeper of its entries: an `SQLite` database on
/// native targets and a Turso one in the browser (feature `persistence`), this process's
/// memory, or nothing at all.
///
/// Reads follow `HashMap`'s shape and mutation rules, with no interior mutability:
/// [`get`](Store::get) serves shared references from memory, while everything that may
/// change the store — [`insert`](Store::insert), [`get_mut`](Store::get_mut),
/// [`remove`](Store::remove), [`sync`](Store::sync) — requires `&mut self`. Share a store by
/// wrapping it in a lock, not by cloning it.
///
/// [`remove`](Store::remove) and [`clear`](Store::clear) act on memory alone; their
/// durable mirrors [`purge_key`](Store::purge_key) and [`purge`](Store::purge) also delete
/// from the keeper.
///
/// [`CacheOption`] decides how the map is populated: [`Eager`](CacheOption::Eager) ingests
/// the whole namespace at open and serves every read from memory,
/// [`Lazy`](CacheOption::Lazy) reads one key at a time on demand.
///
/// # Guarantees
///
/// - A stored value never changes: there is no update, and reinserting a key with a
///   different value is an error, except as [`insert`](Store::insert) says.
/// - Mutating a value through [`get_mut`](Store::get_mut) changes only the in-memory
///   copy, never the keeper.
/// - A store opened on the active environment follows it, not the keeper it opened: once
///   [`crate::environment`] switches ([`activate`](crate::environment::activate),
///   [`load`](crate::environment::load), ...), reads miss instead of serving the old
///   environment's entries, and the next `&mut` call drops the in-memory state and reopens
///   the keeper of the new one. Detecting a switch is one relaxed atomic load.
/// - A store with no keeper, or over [shared memory](StoreOptions::shared_memory), follows
///   no environment and never resets.
pub struct Store<K, V> {
    memoizer: Memoizer<K, V>,
    persister: Persister,
}

impl<K: StoreKey, V: StoreValue> Store<K, V> {
    /// The store `options` describe. With an [`Eager`](CacheOption::Eager) cache over a
    /// keeper, everything the keeper holds is ingested before returning.
    pub fn new(options: StoreOptions) -> Self {
        let (storage, cache) = options.into_parts();
        let persister = Persister::open(storage);
        Self {
            memoizer: Memoizer::opened(cache, &persister),
            persister,
        }
    }

    /// The namespace this store addresses, if it has a keeper.
    pub fn namespace(&self) -> Option<&Namespace> {
        self.persister.namespace()
    }

    /// The value stored for `key` under `namespace` in `bundle`, decoded as `V`, or `None` when
    /// absent or unreadable.
    ///
    /// # Assumptions
    ///
    /// - Keys serialize: see [`StoreKey`].
    ///
    /// # Guarantees
    ///
    /// - Reads `bundle` directly without activating or modifying any environment.
    ///
    /// # Panics
    ///
    /// When the key fails to serialize, which breaks the Assumption above.
    pub fn get_from_bundle(
        bundle: &dyn crate::bundle::Bundle,
        namespace: &Namespace,
        key: &K,
    ) -> Option<V> {
        bundle_entry(bundle, namespace, key)
    }

    /// Fetch an item from memory.
    ///
    /// Never touches the keeper: on an eager store the map is complete, so a miss is a
    /// miss. On a lazy store this only serves entries a previous
    /// [`get_mut`](Store::get_mut) faulted in; use `get_mut` to read through.
    pub fn get(&self, key: &K) -> Option<&V> {
        if self.persister.is_stale() {
            return None;
        }
        self.memoizer.get(key)
    }

    /// Fetch an item, reading it from the keeper on the first lookup of a lazy store and
    /// memoizing it afterwards.
    ///
    /// # Assumptions
    ///
    /// - Keys serialize: see [`StoreKey`].
    ///
    /// # Panics
    ///
    /// When the key fails to serialize, which breaks the Assumption above.
    pub fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        self.memoizer.get_mut(key, &mut self.persister)
    }

    /// Take an item out of memory, reading through to the keeper on a lazy store, and hand
    /// it out owned: the read for a value consumed once per process — a compiled kernel
    /// about to be loaded — because nothing is cloned and nothing stays memoized.
    ///
    /// # Guarantees
    ///
    /// - The keeper is untouched; deleting durably is [`purge_key`](Store::purge_key).
    /// - The key stays known to the store, so a different value reinserted is a
    ///   [`StoreError::DuplicatedKey`], unless the keeper refused its value: nothing
    ///   durable backs that key, so it is forgotten and a later insert is a fresh one.
    ///
    /// # Panics
    ///
    /// As [`get_mut`](Store::get_mut) does.
    pub fn remove(&mut self, key: &K) -> Option<V> {
        self.memoizer.remove(key, &mut self.persister)
    }

    /// Insert a new item into the store.
    ///
    /// # Guarantees
    ///
    /// - A key absent is written to the keeper; one present with the same value writes
    ///   nothing.
    /// - A different value leaves the stored one untouched.
    /// - An entry that came from a bundle is replaced by the value, so a stale bundle never
    ///   wedges the application that imported it.
    /// - A value the keeper refuses is still served by an eager store for the rest of the
    ///   run, and reinserting it retries the write; a lazy store drops it, as it drops
    ///   every value it writes.
    ///
    /// # Errors
    ///
    /// - [`StoreError::DuplicatedKey`] when this process wrote or read a different value
    ///   under the key.
    /// - [`StoreError::KeyOutOfSync`] when another process sharing the environment wrote a
    ///   different value first.
    /// - [`StoreError::Backend`] when the keeper refused the write.
    ///
    /// The first two are routine, not bugs.
    ///
    /// # Panics
    ///
    /// When the key or the value fails to serialize, which breaks the Assumption of
    /// [`StoreKey`] and [`StoreValue`] that they serialize.
    pub fn insert(&mut self, key: K, value: V) -> Result<(), StoreError<K, V>> {
        self.memoizer.insert(key, value, &mut self.persister)
    }

    /// Deletes one entry, in memory and durably, and hands it out owned:
    /// [`remove`](Store::remove)'s durable mirror. The key is then gone for every process
    /// sharing the environment, and free to reinsert.
    ///
    /// # Panics
    ///
    /// As [`get_mut`](Store::get_mut) does.
    pub fn purge_key(&mut self, key: &K) -> Option<V> {
        self.memoizer.purge_key(key, &mut self.persister)
    }

    /// Evicts every in-memory entry, leaving the keeper untouched.
    ///
    /// `clear` is to [`purge`](Store::purge) what [`remove`](Store::remove) is to
    /// [`purge_key`](Store::purge_key): the in-memory half only. On an eager store the
    /// entries come back on the next [`sync`](Store::sync); the keys stay known, exactly as
    /// with `remove`. Entries the keeper refused are forgotten instead, since no sync can
    /// bring them back.
    pub fn clear(&mut self) {
        self.memoizer.clear(&mut self.persister);
    }

    /// Deletes everything this store addresses, in memory and durably:
    /// [`clear`](Store::clear)'s durable mirror. After a purge the namespace is empty for
    /// every process sharing the environment, and every key is free to reinsert. Only this
    /// namespace is touched, never the rest of the environment. Other stores on the same
    /// namespace keep what they already ingested until they sync.
    pub fn purge(&mut self) {
        self.memoizer.purge(&mut self.persister);
    }

    /// Ingests everything the keeper holds into memory, overwriting what memory holds
    /// under the same keys.
    ///
    /// This is what makes an eager store complete, and [`new`](Store::new) performs it;
    /// call it again to ingest content another store or process wrote to the keeper since.
    pub fn sync(&mut self) {
        self.memoizer.sync(&mut self.persister);
    }

    /// Visits every entry the keeper holds, decoded and handed out owned, retaining none of
    /// them in memory; a store with no keeper visits its map.
    ///
    /// The read-through counterpart of [`for_each`](Store::for_each): where `for_each`
    /// walks the in-memory map, this walks the keeper. It is the hydration read for a caller
    /// keeping its own index over a [`Lazy`](CacheOption::Lazy) store — everything is
    /// visited once, and nothing stays resident afterwards.
    ///
    /// # Assumptions
    ///
    /// - `func` makes no call on any store of this namespace: every store of a namespace kept
    ///   in memory shares one lock, which the visit holds.
    pub fn scan<F: FnMut(K, V)>(&mut self, func: F) {
        self.memoizer.scan(func, &mut self.persister);
    }

    /// Iterate over all in-memory entries of the store; none after an environment switch.
    pub fn for_each<F: FnMut(&K, &V)>(&self, func: F) {
        if self.persister.is_stale() {
            return;
        }
        self.memoizer.for_each(func);
    }

    /// How many entries are in memory; none after an environment switch.
    pub fn len(&self) -> usize {
        if self.persister.is_stale() {
            return 0;
        }
        self.memoizer.len()
    }

    /// Whether nothing is in memory.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<K: StoreKey, V: StoreValue> Store<K, V> {
    /// A store over `keeper`, addressing `namespace`, following no environment.
    #[cfg(test)]
    pub(crate) fn with_keeper(
        keeper: Box<dyn EntryKeeper>,
        namespace: Namespace,
        cache: CacheOption,
    ) -> Self {
        let persister = Persister {
            keeper: Some(keeper),
            namespace: Some(namespace),
            generation: None,
        };
        Self {
            memoizer: Memoizer::opened(cache, &persister),
            persister,
        }
    }
}

impl<K, V> core::fmt::Debug for Store<K, V> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.memoizer.fmt_store(f, &self.persister)
    }
}

impl<K: StoreKey, V: StoreValue> Display for Store<K, V> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.persister.fmt_store(f, self.len())
    }
}

/// What a store holds in memory, and the keys it knows its keeper holds without holding
/// their values.
struct Memoizer<K, V> {
    /// The values held, and whether the keeper holds each too: a Keyed Usage by key, and
    /// visits of every value in no order (`for_each`).
    entries: HashMap<K, MemoryEntry<V>>,
    /// Keys this process interacted with without the map holding their value, a Membership
    /// Usage: [`CacheOption::Lazy`] inserts, which drop the value rather
    /// than retain megabytes of compiled artifacts never read again, and
    /// [`remove`](Store::remove)d entries. What tells a reinsert collision
    /// [`StoreError::DuplicatedKey`] apart from [`StoreError::KeyOutOfSync`].
    known: HashSet<K>,
    cache: CacheOption,
}

impl<K: StoreKey, V: StoreValue> Memoizer<K, V> {
    /// Memoizes a value the keeper accepted: an eager store holds it, and a lazy one only
    /// knows its key, dropping freshly compiled artifacts this process typically never
    /// reads again.
    pub fn memoize(&mut self, key: K, value: V) {
        if self.cache == CacheOption::Eager {
            self.entries.insert(key, MemoryEntry::Stored(value));
        } else {
            self.known.insert(key);
        }
    }
}

impl<K: StoreKey, V: StoreValue> Memoizer<K, V> {
    /// Nothing in memory yet, then everything `persister` holds when eager.
    fn opened(cache: CacheOption, persister: &Persister) -> Self {
        let mut memoizer = Self {
            entries: HashMap::new(),
            known: HashSet::new(),
            cache,
        };
        memoizer.ingest_when_eager(persister);
        memoizer
    }

    /// Ingests everything `persister` holds when the cache is eager.
    fn ingest_when_eager(&mut self, persister: &Persister) {
        if self.cache == CacheOption::Eager {
            self.ingest(persister);
        }
    }

    fn get(&self, key: &K) -> Option<&V> {
        self.entries.get(key).map(MemoryEntry::value)
    }

    fn get_mut(&mut self, key: &K, persister: &mut Persister) -> Option<&mut V> {
        self.reset_if_stale(persister);
        if self.cache == CacheOption::Lazy
            && !self.entries.contains_key(key)
            && let Some(value) = persister.fetch(key)
        {
            self.entries.insert(key.clone(), MemoryEntry::Stored(value));
        }
        self.entries.get_mut(key).map(|entry| match entry {
            MemoryEntry::Stored(value) | MemoryEntry::Unwritten(value) => value,
        })
    }

    fn remove(&mut self, key: &K, persister: &mut Persister) -> Option<V> {
        self.reset_if_stale(persister);
        let entry = self.take(key, persister);
        // Only when durable: with no keeper, or for an entry the keeper refused, the
        // entry is simply gone, and reinserting the key is a fresh insert.
        if persister.is_durable() && entry.as_ref().is_some_and(MemoryEntry::is_stored) {
            self.known.insert(key.clone());
        }
        entry.map(MemoryEntry::into_value)
    }

    fn insert(
        &mut self,
        key: K,
        value: V,
        persister: &mut Persister,
    ) -> Result<(), StoreError<K, V>> {
        self.reset_if_stale(persister);
        let known = match self.entries.get(&key) {
            Some(MemoryEntry::Stored(existing)) if existing == &value => return Ok(()),
            Some(MemoryEntry::Stored(_)) => true,
            // Only memory holds the value, so only memory arbitrates.
            Some(MemoryEntry::Unwritten(existing)) if existing != &value => {
                return Err(StoreError::DuplicatedKey {
                    value_previous: existing.clone(),
                    value_updated: value,
                    key,
                });
            }
            // The same value again retries the write. The keeper never took it, so the
            // key is as fresh as it was before the refusal.
            Some(MemoryEntry::Unwritten(_)) | None => self.known.contains(&key),
        };
        // Only memory is consulted above: the keeper is asked atomically by the write, so
        // reading it first would cost a second round trip and still not know whether the
        // existing entry is imported.
        match persister.persist(&key, &value) {
            None => self.hold(key, value),
            Some(WriteOutcome::Stored) => self.stored(key, value),
            Some(WriteOutcome::Failed(error)) => Err(self.unwritten(key, value, error)),
            Some(WriteOutcome::Conflict(existing)) => {
                Err(self.conflicted(key, value, existing, known))
            }
        }
    }

    /// Holds `value` in memory alone, which arbitrates: a different value under a held key
    /// is a duplicate.
    fn hold(&mut self, key: K, value: V) -> Result<(), StoreError<K, V>> {
        let Some(existing) = self.entries.get(&key) else {
            self.entries.insert(key, MemoryEntry::Stored(value));
            return Ok(());
        };
        Err(StoreError::DuplicatedKey {
            value_previous: existing.value().clone(),
            value_updated: value,
            key,
        })
    }

    /// The keeper accepted `value`.
    fn stored(&mut self, key: K, value: V) -> Result<(), StoreError<K, V>> {
        self.memoize(key, value);
        Ok(())
    }

    /// The keeper refused `value`: an eager store holds it anyway, since it is read from
    /// memory alone and would recompute it on every lookup; a lazy store drops what it
    /// writes regardless.
    fn unwritten(&mut self, key: K, value: V, error: String) -> StoreError<K, V> {
        if self.cache == CacheOption::Eager {
            self.entries
                .insert(key.clone(), MemoryEntry::Unwritten(value));
        }
        StoreError::Backend { key, error }
    }

    /// The keeper holds `existing` under `key`, which stays: a later read must serve it, so
    /// it is memoized, the clone paid on this cold path only. `known` tells the two
    /// conflicts apart: this process saw the key before, or someone else stored it first,
    /// a routine multi-process race.
    fn conflicted(&mut self, key: K, value: V, existing: V, known: bool) -> StoreError<K, V> {
        self.memoize(key.clone(), existing.clone());
        match known {
            true => StoreError::DuplicatedKey {
                key,
                value_previous: existing,
                value_updated: value,
            },
            false => StoreError::KeyOutOfSync {
                key,
                value_previous: existing,
                value_updated: value,
            },
        }
    }

    fn purge_key(&mut self, key: &K, persister: &mut Persister) -> Option<V> {
        self.reset_if_stale(persister);
        let value = self.take(key, persister).map(MemoryEntry::into_value);
        // A purged key is a fresh key, and the keeper is asked regardless of what memory
        // held: another process may have written it since.
        self.known.remove(key);
        persister.purge_key(key);
        value
    }

    fn clear(&mut self, persister: &mut Persister) {
        self.reset_if_stale(persister);
        let durable = persister.is_durable();
        self.known.extend(
            self.entries
                .drain()
                .filter(|(_, entry)| durable && entry.is_stored())
                .map(|(key, _)| key),
        );
    }

    fn purge(&mut self, persister: &mut Persister) {
        self.reset_if_stale(persister);
        self.entries.clear();
        self.known.clear();
        persister.purge();
    }

    fn sync(&mut self, persister: &mut Persister) {
        // A reset re-ingests an eager store on its own.
        if self.reset_if_stale(persister) && self.cache == CacheOption::Eager {
            return;
        }
        self.ingest(persister);
    }

    /// Reads every entry of the keeper into memory: a durable value replaces one the
    /// keeper refused earlier.
    fn ingest(&mut self, persister: &Persister) {
        let entries = &mut self.entries;
        persister.scan(|key, value| {
            entries.insert(key, MemoryEntry::Stored(value));
        });
    }

    fn scan(&mut self, mut func: impl FnMut(K, V), persister: &mut Persister) {
        self.reset_if_stale(persister);
        if !persister.is_durable() {
            return self.for_each(|key, value| func(key.clone(), value.clone()));
        }
        persister.scan(func);
    }

    fn for_each(&self, mut func: impl FnMut(&K, &V)) {
        for (key, entry) in self.entries.iter() {
            func(key, entry.value());
        }
    }

    fn len(&self) -> usize {
        self.entries.len()
    }

    /// Takes an entry out of memory, reading through to the keeper on a lazy store.
    fn take(&mut self, key: &K, persister: &Persister) -> Option<MemoryEntry<V>> {
        let cache = self.cache;
        self.entries.remove(key).or_else(|| match cache {
            CacheOption::Eager => None,
            CacheOption::Lazy => persister.fetch(key).map(MemoryEntry::Stored),
        })
    }

    /// Drops everything of an environment no longer active, and reopens the keeper of the
    /// active one, re-ingesting it when eager: whether it did.
    fn reset_if_stale(&mut self, persister: &mut Persister) -> bool {
        if !persister.rebind_if_stale() {
            return false;
        }
        self.entries.clear();
        self.known.clear();
        self.ingest_when_eager(persister);
        true
    }
}

impl<K, V> Memoizer<K, V> {
    /// Writes the store `Debug` shows, with its keeper's side from `persister`.
    fn fmt_store(
        &self,
        f: &mut core::fmt::Formatter<'_>,
        persister: &Persister,
    ) -> core::fmt::Result {
        f.debug_struct("Store")
            .field("namespace", &persister.namespace())
            .field("cache", &self.cache)
            .field("entries", &self.entries.len())
            .field("known", &self.known.len())
            .field("keeper", &persister.keeper())
            .finish()
    }
}

/// The keeper a store writes through, and the environment it was opened in, which it
/// follows when bound to it: the keeper of the active one is reopened after a switch.
struct Persister {
    keeper: Option<Box<dyn EntryKeeper>>,
    namespace: Option<Namespace>,
    /// The environment generation the keeper belongs to, for a store following the
    /// active environment; `None` for one following none. A mismatch with the current
    /// generation means the keeper is an environment's no longer active.
    generation: Option<u32>,
}

impl Persister {
    /// Writes `value` through to the keeper under `key` and lets it arbitrate, or `None`
    /// with no keeper.
    ///
    /// The keeper decides what a collision does: it lets a local value replace an imported
    /// one, and otherwise refuses to overwrite. Eager and lazy stores both write through
    /// here, so the rule is the same for both.
    pub fn persist<K: Serialize, V: StoreValue>(
        &self,
        key: &K,
        value: &V,
    ) -> Option<WriteOutcome<V>> {
        let keeper = self.keeper.as_deref()?;
        let key = encode(key);
        Some(match keeper.keep(&key, encode(value), Origin::Local) {
            Insertion::Stored => WriteOutcome::Stored,
            Insertion::Failed(error) => WriteOutcome::Failed(error),
            Insertion::Conflict(existing) => Self::settled(keeper, &key, &existing, value),
        })
    }
}

impl Persister {
    /// No keeper, a memory one, or the active environment's, as `storage` says.
    fn open(storage: StorageOption) -> Self {
        match storage {
            StorageOption::InMemory => Self {
                keeper: None,
                namespace: None,
                generation: None,
            },
            StorageOption::Environment(namespace) => Self::bound(namespace),
            StorageOption::SharedMemory(namespace) => Self {
                keeper: Some(Box::new(MemoryEntryKeeper::new(&namespace))),
                namespace: Some(namespace),
                generation: None,
            },
        }
    }

    /// The active environment's keeper of `namespace`, bound to the environment.
    fn bound(namespace: Namespace) -> Self {
        // Sampled before the keeper opens: a switch landing in between leaves a stale
        // generation, which reads as "reset", never as "this keeper belongs to the new
        // environment".
        let generation = crate::environment::generation();
        Self {
            keeper: Some(namespace.open_keeper()),
            namespace: Some(namespace),
            generation: Some(generation),
        }
    }

    /// What a declined write of `value` settles to, against the `existing` bytes the
    /// keeper holds under `key`.
    fn settled<V: StoreValue>(
        keeper: &dyn EntryKeeper,
        key: &[u8],
        existing: &[u8],
        value: &V,
    ) -> WriteOutcome<V> {
        match decode::<V>(existing) {
            Some(existing) if &existing != value => WriteOutcome::Conflict(existing),
            Some(_) => WriteOutcome::Stored,
            // Bytes that don't decode are bytes no later write could ever agree with, so
            // leaving them in place would refuse every write for this key forever — a
            // permanent recompile for a lazily read key. Repair the row instead.
            None => WriteOutcome::from_repair(keeper.replace(key, encode(value), Origin::Local)),
        }
    }

    fn namespace(&self) -> Option<&Namespace> {
        self.namespace.as_ref()
    }

    fn keeper(&self) -> Option<&dyn EntryKeeper> {
        self.keeper.as_deref()
    }

    fn is_durable(&self) -> bool {
        self.keeper.is_some()
    }

    /// Whether the keeper is an environment's no longer active: one relaxed atomic load for
    /// a store following the environment, and never for one that doesn't.
    fn is_stale(&self) -> bool {
        self.generation
            .is_some_and(|generation| generation != crate::environment::generation())
    }

    /// Reopens the keeper of the active environment when it switched: whether it did.
    fn rebind_if_stale(&mut self) -> bool {
        if !self.is_stale() {
            return false;
        }
        // Being stale takes a generation, which only a namespace bound to the environment
        // has.
        let Some(namespace) = &self.namespace else {
            return false;
        };
        log::debug!("Environment switched, resetting the store for {namespace}");
        // Generation first, keeper second, mirroring `bound`: a switch landing in between
        // reads as stale again, never as up to date.
        self.generation = Some(crate::environment::generation());
        self.keeper = Some(namespace.open_keeper());
        true
    }

    /// The value the keeper holds under `key`, decoded.
    fn fetch<V: DeserializeOwned>(&self, key: &impl Serialize) -> Option<V> {
        decode(&self.keeper.as_deref()?.get(&encode(key))?)
    }

    fn purge_key(&self, key: &impl Serialize) {
        if let Some(keeper) = self.keeper.as_deref() {
            keeper.purge_key(&encode(key));
        }
    }

    fn purge(&self) {
        if let Some(keeper) = self.keeper.as_deref() {
            keeper.purge();
        }
    }

    /// Visits every entry the keeper holds that decodes; nothing with no keeper.
    fn scan<K: DeserializeOwned, V: DeserializeOwned>(&self, mut visit: impl FnMut(K, V)) {
        let Some(keeper) = self.keeper.as_deref() else {
            return;
        };
        keeper.scan(&mut |key, value| {
            if let Some((key, value)) = decode_entry(key, value) {
                visit(key, value);
            }
        });
    }

    /// Writes the store `Display` shows, holding `len` entries.
    fn fmt_store(&self, f: &mut core::fmt::Formatter<'_>, len: usize) -> core::fmt::Result {
        match (&self.namespace, &self.keeper) {
            (Some(namespace), Some(keeper)) => {
                write!(f, "{namespace} ({len} entries in {})", keeper.describe())
            }
            _ => write!(f, "in-memory ({len} entries)"),
        }
    }
}

/// A value a [`Store`] holds in memory, and whether its keeper holds it too.
enum MemoryEntry<V> {
    /// The store accepted the value: its keeper holds it, or it has none.
    Stored(V),
    /// The keeper refused the value, so only memory holds it. An eager store keeps serving
    /// it rather than recompute it on every lookup, and a reinsert retries the write.
    Unwritten(V),
}

impl<V> MemoryEntry<V> {
    fn value(&self) -> &V {
        match self {
            Self::Stored(value) | Self::Unwritten(value) => value,
        }
    }

    fn into_value(self) -> V {
        match self {
            Self::Stored(value) | Self::Unwritten(value) => value,
        }
    }

    fn is_stored(&self) -> bool {
        matches!(self, Self::Stored(_))
    }
}

/// What writing an entry through to its keeper did.
enum WriteOutcome<V> {
    /// The keeper now holds this value, or already held an identical one.
    Stored,
    /// The keeper kept a different value, which is the durable one.
    Conflict(V),
    /// The backend refused the write; nothing is durable.
    Failed(String),
}

impl<V> WriteOutcome<V> {
    /// What a repair that wrote `insertion` did.
    fn from_repair(insertion: Insertion) -> Self {
        match insertion {
            Insertion::Failed(error) => Self::Failed(error),
            _ => Self::Stored,
        }
    }
}

#[cfg(all(test, native_cache, not(miri)))]
mod medium_tests;

/// Reads and decodes one entry of `namespace` from `bundle`.
fn bundle_entry<K: StoreKey, V: StoreValue>(
    bundle: &dyn crate::bundle::Bundle,
    namespace: &Namespace,
    key: &K,
) -> Option<V> {
    let bytes = bundle.get(namespace.as_str(), &encode(key))?;
    decode(&bytes)
}

#[cfg(test)]
mod tests {
    use alloc::string::ToString;
    use alloc::vec::Vec;
    use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use super::*;
    use crate::bytes::Bytes;
    use crate::sync::{Arc, Mutex};

    /// A keeper that refuses writes until told to accept them, counts the calls made of
    /// it, and is shared between a test and its store.
    #[derive(Debug, Clone, Default)]
    struct CountingEntryKeeper(Arc<Counts>);

    #[derive(Debug, Default)]
    struct Counts {
        entries: Mutex<HashMap<Vec<u8>, Bytes>>,
        accepts: AtomicBool,
        gets: AtomicUsize,
        writes: AtomicUsize,
        scans: AtomicUsize,
    }

    impl CountingEntryKeeper {
        fn accepting() -> Self {
            let keeper = Self::default();
            keeper.accept();
            keeper
        }

        fn accept(&self) {
            self.0.accepts.store(true, Ordering::Relaxed);
        }

        fn gets(&self) -> usize {
            self.0.gets.load(Ordering::Relaxed)
        }

        fn writes(&self) -> usize {
            self.0.writes.load(Ordering::Relaxed)
        }

        fn scans(&self) -> usize {
            self.0.scans.load(Ordering::Relaxed)
        }

        fn durable(&self) -> usize {
            self.0.entries.lock().len()
        }

        fn store(&self, cache: CacheOption) -> Store<String, u32> {
            Store::with_keeper(Box::new(self.clone()), Namespace::from("counted/ns"), cache)
        }

        fn write(&self, key: &[u8], value: Bytes, replace: bool) -> Insertion {
            self.0.writes.fetch_add(1, Ordering::Relaxed);
            if !self.0.accepts.load(Ordering::Relaxed) {
                return Insertion::Failed(String::from("attempt to write a readonly database"));
            }
            let mut entries = self.0.entries.lock();
            if !replace && let Some(existing) = entries.get(key) {
                return Insertion::Conflict(existing.clone());
            }
            entries.insert(key.to_vec(), value);
            Insertion::Stored
        }
    }

    impl EntryKeeper for CountingEntryKeeper {
        fn get(&self, key: &[u8]) -> Option<Bytes> {
            self.0.gets.fetch_add(1, Ordering::Relaxed);
            self.0.entries.lock().get(key).cloned()
        }

        fn keep(&self, key: &[u8], value: Bytes, _origin: Origin) -> Insertion {
            self.write(key, value, false)
        }

        fn replace(&self, key: &[u8], value: Bytes, _origin: Origin) -> Insertion {
            self.write(key, value, true)
        }

        fn scan(&self, visit: &mut dyn FnMut(&[u8], &[u8])) {
            self.0.scans.fetch_add(1, Ordering::Relaxed);
            for (key, value) in self.0.entries.lock().iter() {
                visit(key, value);
            }
        }

        fn purge(&self) {
            self.0.entries.lock().clear();
        }

        fn purge_key(&self, key: &[u8]) {
            self.0.entries.lock().remove(key);
        }

        fn describe(&self) -> String {
            String::from("counting")
        }
    }

    fn key() -> String {
        "key".to_string()
    }

    #[test]
    fn a_store_with_no_keeper_reads_what_it_holds() {
        let mut store = Store::<String, u32>::new(StoreOptions::new());
        store.insert(key(), 1).unwrap();
        assert_eq!(store.get(&key()), Some(&1));
    }

    #[test]
    fn a_store_with_no_keeper_takes_the_same_value_again() {
        let mut store = Store::<String, u32>::new(StoreOptions::new());
        store.insert(key(), 1).unwrap();
        assert!(store.insert(key(), 1).is_ok());
    }

    #[test]
    fn a_store_with_no_keeper_refuses_a_different_value() {
        let mut store = Store::<String, u32>::new(StoreOptions::new());
        store.insert(key(), 1).unwrap();
        assert!(matches!(
            store.insert(key(), 2),
            Err(StoreError::DuplicatedKey { .. })
        ));
    }

    /// Nothing durable is behind the map: a removed entry is gone and the key free again.
    #[test]
    fn a_key_removed_from_a_store_with_no_keeper_is_fresh() {
        let mut store = Store::<String, u32>::new(StoreOptions::new());
        store.insert(key(), 1).unwrap();
        assert_eq!(store.remove(&key()), Some(1));
        store.insert(key(), 2).unwrap();
        assert_eq!(store.get(&key()), Some(&2));
    }

    /// Two stores of one shared-memory namespace read each other's entries.
    #[test]
    fn stores_of_one_shared_memory_namespace_share_their_entries() {
        let options = || StoreOptions::new().shared_memory("store-tests/shared");
        let mut writer = Store::<String, u32>::new(options());
        writer.purge();
        writer.insert(key(), 7).unwrap();
        assert_eq!(Store::<String, u32>::new(options()).get(&key()), Some(&7));
    }

    /// The refusal is reported, and an eager store serves the value from then on.
    #[test]
    fn an_eager_store_serves_a_refused_value() {
        let keeper = CountingEntryKeeper::default();
        let mut store = keeper.store(CacheOption::Eager);
        assert!(matches!(
            store.insert(key(), 1),
            Err(StoreError::Backend { .. })
        ));
        assert_eq!(store.get(&key()), Some(&1));
    }

    /// Reinserting a refused value retries the write.
    #[test]
    fn a_refused_value_is_written_again_on_reinsert() {
        let keeper = CountingEntryKeeper::default();
        let mut store = keeper.store(CacheOption::Eager);
        assert!(store.insert(key(), 1).is_err());
        keeper.accept();
        store.insert(key(), 1).unwrap();
        assert_eq!((keeper.writes(), keeper.durable()), (2, 1));
    }

    /// Once durable, a reinsert is the usual in-memory no-op.
    #[test]
    fn a_durable_value_is_not_written_again() {
        let keeper = CountingEntryKeeper::accepting();
        let mut store = keeper.store(CacheOption::Eager);
        store.insert(key(), 1).unwrap();
        store.insert(key(), 1).unwrap();
        assert_eq!(keeper.writes(), 1);
    }

    /// A different value for a key memory holds is a duplicate, whether or not the keeper
    /// took the first one, and the keeper isn't asked.
    #[test]
    fn a_different_value_after_a_refusal_is_a_duplicate() {
        let keeper = CountingEntryKeeper::default();
        let mut store = keeper.store(CacheOption::Eager);
        assert!(store.insert(key(), 1).is_err());
        assert!(matches!(
            store.insert(key(), 2),
            Err(StoreError::DuplicatedKey { .. })
        ));
        assert_eq!(keeper.writes(), 1);
    }

    /// Removing a refused value forgets it: nothing durable backs the key, so a later
    /// insert is a fresh one.
    #[test]
    fn a_removed_refused_value_leaves_the_key_fresh() {
        let keeper = CountingEntryKeeper::default();
        let mut store = keeper.store(CacheOption::Eager);
        assert!(store.insert(key(), 1).is_err());
        store.remove(&key());
        keeper.accept();
        store.insert(key(), 2).unwrap();
        assert_eq!(store.get(&key()), Some(&2));
    }

    /// A lazy store drops what it writes, a refused value included: its callers keep their
    /// own map in front of it, and retaining compiled artifacts here would hold them twice.
    #[test]
    fn a_lazy_store_does_not_retain_a_refused_value() {
        let keeper = CountingEntryKeeper::default();
        let mut store = keeper.store(CacheOption::Lazy);
        assert!(store.insert(key(), 1).is_err());
        assert_eq!(store.get_mut(&key()), None);
    }

    /// Once a store is open, reads are pure memory: a lookup that reached the keeper would
    /// take a lock and possibly the disk, on the autotune and kernel-launch paths.
    #[test]
    fn reads_never_reach_the_keeper() {
        let keeper = CountingEntryKeeper::accepting();
        let mut store = keeper.store(CacheOption::Eager);
        for index in 0..100u32 {
            store.insert(alloc::format!("key{index}"), index).unwrap();
        }
        let store = keeper.store(CacheOption::Eager);
        let scans = keeper.scans();

        for index in 0..200u32 {
            let _ = store.get(&alloc::format!("key{index}"));
        }
        store.for_each(|_, _| {});

        assert_eq!((keeper.gets(), keeper.scans()), (0, scans));
    }

    /// Bytes that no longer decode are repaired by the next write, rather than refuse it
    /// forever.
    #[test]
    fn an_undecodable_entry_is_repaired_by_a_write() {
        let keeper = CountingEntryKeeper::accepting();
        keeper.keep(
            &encode(&key()),
            Bytes::from_elems(alloc::vec![0xffu8]),
            Origin::Local,
        );
        let mut store = keeper.store(CacheOption::Lazy);
        store.insert(key(), 1).unwrap();
        assert_eq!(
            keeper.store(CacheOption::Lazy).get_mut(&key()),
            Some(&mut 1)
        );
    }

    /// A key this store never saw, held by the keeper under another value, was stored by
    /// someone else first.
    #[test]
    fn a_different_value_kept_by_someone_else_is_out_of_sync() {
        let keeper = CountingEntryKeeper::accepting();
        keeper.keep(&encode(&key()), encode(&2u32), Origin::Local);
        let mut store = keeper.store(CacheOption::Lazy);
        assert!(matches!(
            store.insert(key(), 1),
            Err(StoreError::KeyOutOfSync { .. })
        ));
    }

    /// With no keeper, what memory holds is all there is to visit.
    #[test]
    fn a_scan_with_no_keeper_visits_what_memory_holds() {
        let mut store = Store::<String, u32>::new(StoreOptions::new());
        store.insert(key(), 1).unwrap();
        let mut visited = Vec::new();
        store.scan(|key, value| visited.push((key, value)));
        assert_eq!(visited, alloc::vec![(key(), 1)]);
    }

    /// A bundle exposing one keeper's entries under a fixed namespace, for testing
    /// `Store::get_from_bundle` against what `Store::insert` writes.
    #[derive(Debug)]
    struct KeeperBundle {
        namespace: Namespace,
        keeper: CountingEntryKeeper,
    }

    impl crate::bundle::Bundle for KeeperBundle {
        fn get(&self, namespace: &str, key: &[u8]) -> Option<Bytes> {
            (namespace == self.namespace.as_str())
                .then(|| self.keeper.get(key))
                .flatten()
        }

        fn scan(&self, _namespace: &str, _visit: &mut dyn FnMut(&[u8], &[u8])) {}

        fn namespaces(&self) -> Vec<String> {
            alloc::vec![self.namespace.as_str().to_string()]
        }

        fn describe(&self) -> String {
            String::from("keeper")
        }
    }

    /// `Store::get_from_bundle` decodes the exact key and value bytes that `Store::insert`
    /// writes to its keeper.
    #[test]
    fn get_from_bundle_reads_what_insert_writes_to_the_keeper() {
        let keeper = CountingEntryKeeper::accepting();
        let mut store = keeper.store(CacheOption::Eager);
        let namespace = store
            .namespace()
            .expect("keeper store should have a namespace")
            .clone();
        store.insert(key(), 42).unwrap();
        let bundle = KeeperBundle {
            namespace: namespace.clone(),
            keeper,
        };

        assert_eq!(
            Store::<String, u32>::get_from_bundle(&bundle, &namespace, &key()),
            Some(42)
        );
    }

    /// Corrupted value bytes under a matching key read back as `None`.
    #[test]
    fn get_from_bundle_rejects_corrupted_value_bytes() {
        let keeper = CountingEntryKeeper::accepting();
        let namespace = Namespace::from("counted/ns");
        keeper.keep(
            &encode(&key()),
            Bytes::from_elems(alloc::vec![0xffu8]),
            Origin::Local,
        );
        let bundle = KeeperBundle {
            namespace: namespace.clone(),
            keeper,
        };

        assert_eq!(
            Store::<String, u32>::get_from_bundle(&bundle, &namespace, &key()),
            None
        );
    }
}
