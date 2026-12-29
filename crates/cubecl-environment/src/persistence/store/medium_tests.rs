use std::string::{String, ToString};
use std::vec;

use super::*;
use crate::bytes::Bytes;

fn eager(path: &str) -> StoreOptions {
    StoreOptions::new().storage(Namespace::new(path))
}

fn lazy(path: &str) -> StoreOptions {
    eager(path).cache(CacheOption::Lazy)
}

fn key(name: &str) -> String {
    name.to_string()
}

/// A fresh environment root, made active; the directory is removed when it drops.
fn root() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    crate::environment::set_root(dir.path());
    dir
}

/// A lazy store of `path` holding the kernels `a`, `[1, 2, 3]`, and `b`, `[4, 5]`,
/// reopened.
fn lazy_kernels(path: &str) -> Store<String, Bytes> {
    let mut cache = Store::<String, Bytes>::new(lazy(path));
    cache
        .insert(key("a"), Bytes::from_bytes_vec(vec![1, 2, 3]))
        .unwrap();
    cache
        .insert(key("b"), Bytes::from_bytes_vec(vec![4, 5]))
        .unwrap();
    Store::new(lazy(path))
}

#[test_log::test]
#[serial_test::serial]
#[cfg_attr(miri, ignore)]
fn stored_values_are_read_back() {
    let _root = root();
    let mut cache = Store::<String, String>::new(eager("test"));
    cache.insert(key("key1"), key("value1")).unwrap();
    cache.insert(key("key2"), key("value2")).unwrap();
    assert_eq!(
        (cache.get(&key("key1")), cache.get(&key("key2"))),
        (Some(&key("value1")), Some(&key("value2")))
    );
}

#[test_log::test]
#[serial_test::serial]
#[cfg_attr(miri, ignore)]
fn a_different_value_for_a_stored_key_is_refused() {
    let _root = root();
    let mut cache = Store::<String, String>::new(eager("test"));
    cache.insert(key("key1"), key("value1")).unwrap();
    assert!(matches!(
        cache.insert(key("key1"), key("value2")),
        Err(StoreError::DuplicatedKey { .. })
    ));
}

/// Guards the on-disk contract: the exact namespace a given set of options resolves to.
/// Breaking it invalidates every existing cache on users' machines.
#[test_log::test]
#[serial_test::serial]
#[cfg_attr(miri, ignore)]
fn the_namespace_is_the_one_on_disk() {
    let _root = root();
    let cache = Store::<String, u32>::new(
        StoreOptions::new().storage(Namespace::scoped("golden", "device0/matmul")),
    );
    let expected = std::format!("golden/{}/device0/matmul", env!("CARGO_PKG_VERSION"));
    assert_eq!(cache.namespace().unwrap().as_str(), expected);
}

/// Guards the on-disk contract: the database file's location.
#[test_log::test]
#[serial_test::serial]
#[cfg_attr(miri, ignore)]
fn the_database_lies_at_the_environment_path() {
    let _root = root();
    let mut cache = Store::<String, u32>::new(eager("golden"));
    cache.insert(key("shape=2x2"), 42).unwrap();
    let path = crate::environment::path();
    assert!(path.exists(), "Database missing at {path:?}");
}

/// A store reopened over the same root sees what the previous one wrote, addressed by
/// namespace and encoded key alone.
#[test_log::test]
#[serial_test::serial]
#[cfg_attr(miri, ignore)]
fn entries_survive_reopen() {
    let _root = root();
    let mut cache = Store::<String, u32>::new(eager("reopen"));
    cache.insert(key("key"), 7).unwrap();
    drop(cache);

    let cache = Store::<String, u32>::new(eager("reopen"));
    assert_eq!(cache.get(&key("key")), Some(&7));
}

/// Two namespaces in the same root do not see each other's entries.
#[test_log::test]
#[serial_test::serial]
#[cfg_attr(miri, ignore)]
fn stores_of_two_namespaces_are_isolated() {
    let _root = root();
    let mut first = Store::<String, u32>::new(eager("device0/matmul"));
    first.insert(key("key"), 1).unwrap();
    assert_eq!(
        Store::<String, u32>::new(eager("device1/matmul")).get(&key("key")),
        None
    );
}

#[test_log::test]
#[serial_test::serial]
#[cfg_attr(miri, ignore)]
fn a_lazy_insert_retains_nothing() {
    let _root = root();
    let mut cache = Store::<String, Bytes>::new(lazy("ptx_sm90"));
    cache
        .insert(key("kernel"), Bytes::from_bytes_vec(vec![1, 2, 3]))
        .unwrap();
    assert!(cache.is_empty());
}

#[test_log::test]
#[serial_test::serial]
#[cfg_attr(miri, ignore)]
fn a_reopened_lazy_store_reads_nothing_until_asked() {
    let _root = root();
    assert!(lazy_kernels("ptx_sm90").is_empty());
}

#[test_log::test]
#[serial_test::serial]
#[cfg_attr(miri, ignore)]
fn get_mut_on_a_lazy_store_reads_through() {
    let _root = root();
    let mut cache = lazy_kernels("ptx_sm90");
    assert_eq!(
        cache.get_mut(&key("a")).map(|value| value.to_vec()),
        Some(vec![1, 2, 3])
    );
}

#[test_log::test]
#[serial_test::serial]
#[cfg_attr(miri, ignore)]
fn get_mut_on_a_lazy_store_memoizes_what_it_read() {
    let _root = root();
    let mut cache = lazy_kernels("ptx_sm90");
    cache.get_mut(&key("a"));
    assert_eq!(cache.len(), 1);
}

#[test_log::test]
#[serial_test::serial]
#[cfg_attr(miri, ignore)]
fn remove_on_a_lazy_store_reads_through() {
    let _root = root();
    let mut cache = lazy_kernels("ptx_sm90");
    assert_eq!(
        cache.remove(&key("b")).map(|value| value.to_vec()),
        Some(vec![4, 5])
    );
}

#[test_log::test]
#[serial_test::serial]
#[cfg_attr(miri, ignore)]
fn remove_on_a_lazy_store_memoizes_nothing() {
    let _root = root();
    let mut cache = lazy_kernels("ptx_sm90");
    cache.remove(&key("b"));
    assert!(cache.is_empty());
}

#[test_log::test]
#[serial_test::serial]
#[cfg_attr(miri, ignore)]
fn a_lazy_store_refuses_a_different_value() {
    let _root = root();
    let mut cache = Store::<String, Bytes>::new(lazy("ptx_sm90"));
    let kernel = |byte: u8| Bytes::from_bytes_vec(vec![byte]);
    cache.insert(key("kernel"), kernel(1)).unwrap();
    assert!(matches!(
        cache.insert(key("kernel"), kernel(2)),
        Err(StoreError::DuplicatedKey { .. })
    ));
}

/// Taking the value out doesn't forget the key: the entry is still durable, so a
/// disagreeing reinsert stays a duplicate.
#[test_log::test]
#[serial_test::serial]
#[cfg_attr(miri, ignore)]
fn a_removed_lazy_key_stays_known() {
    let _root = root();
    let mut cache = Store::<String, Bytes>::new(lazy("ptx_sm90"));
    let kernel = |byte: u8| Bytes::from_bytes_vec(vec![byte]);
    cache.insert(key("kernel"), kernel(1)).unwrap();
    cache.remove(&key("kernel"));
    assert!(matches!(
        cache.insert(key("kernel"), kernel(2)),
        Err(StoreError::DuplicatedKey { .. })
    ));
}

/// A bound store never serves the old environment after a switch.
#[test_log::test]
#[serial_test::serial]
#[cfg_attr(miri, ignore)]
fn a_switch_makes_reads_miss() {
    let first = root();
    let mut store = Store::<String, u32>::new(eager("reset"));
    store.insert(key("key"), 1).unwrap();

    let _second = root();
    assert_eq!((store.get(&key("key")), store.len()), (None, 0));
    drop(first);
}

/// The next write after a switch lands in the new environment, with no conflict against
/// the value the old one holds.
#[test_log::test]
#[serial_test::serial]
#[cfg_attr(miri, ignore)]
fn a_write_after_a_switch_lands_in_the_new_environment() {
    let first = root();
    let mut store = Store::<String, u32>::new(eager("reset"));
    store.insert(key("key"), 1).unwrap();

    let _second = root();
    store.insert(key("key"), 2).unwrap();
    assert_eq!(store.get(&key("key")), Some(&2));
    drop(first);
}

#[test_log::test]
#[serial_test::serial]
#[cfg_attr(miri, ignore)]
fn switching_back_serves_the_first_environment() {
    let first = root();
    let mut store = Store::<String, u32>::new(eager("reset"));
    store.insert(key("key"), 1).unwrap();
    let second = root();
    store.insert(key("key"), 2).unwrap();

    crate::environment::set_root(first.path());
    store.sync();
    assert_eq!(store.get(&key("key")), Some(&1));
    drop(second);
}

/// A store with no keeper is not bound to the environment, and doesn't reset on a switch.
#[test_log::test]
#[serial_test::serial]
#[cfg_attr(miri, ignore)]
fn a_store_with_no_keeper_survives_environment_switches() {
    let mut store = Store::<String, u32>::new(StoreOptions::new());
    store.insert(key("key"), 1).unwrap();

    let _root = root();
    assert_eq!(store.get(&key("key")), Some(&1));
}

#[test_log::test]
#[serial_test::serial]
#[cfg_attr(miri, ignore)]
fn purge_key_hands_the_entry_out() {
    let _root = root();
    let mut store = Store::<String, u32>::new(eager("purge_key"));
    store.insert(key("gone"), 1).unwrap();
    assert_eq!(store.purge_key(&key("gone")), Some(1));
}

/// A purged key is fresh: a different value is a plain insert, not a duplicate.
#[test_log::test]
#[serial_test::serial]
#[cfg_attr(miri, ignore)]
fn a_purged_key_is_fresh() {
    let _root = root();
    let mut store = Store::<String, u32>::new(eager("purge_key"));
    store.insert(key("gone"), 1).unwrap();
    store.purge_key(&key("gone"));
    store.insert(key("gone"), 3).unwrap();
    assert_eq!(store.get(&key("gone")), Some(&3));
}

#[test_log::test]
#[serial_test::serial]
#[cfg_attr(miri, ignore)]
fn purge_key_deletes_the_entry_durably() {
    let _root = root();
    let mut store = Store::<String, u32>::new(eager("purge_key"));
    store.insert(key("gone"), 1).unwrap();
    store.insert(key("kept"), 2).unwrap();
    store.purge_key(&key("gone"));
    drop(store);

    let store = Store::<String, u32>::new(eager("purge_key"));
    assert_eq!(
        (store.get(&key("gone")), store.get(&key("kept"))),
        (None, Some(&2))
    );
}

#[test_log::test]
#[serial_test::serial]
#[cfg_attr(miri, ignore)]
fn clear_evicts_memory() {
    let _root = root();
    let mut store = Store::<String, u32>::new(eager("clear"));
    store.insert(key("key"), 1).unwrap();
    store.clear();
    assert!(store.is_empty());
}

/// Still durable, so still known: a disagreeing reinsert is a duplicate.
#[test_log::test]
#[serial_test::serial]
#[cfg_attr(miri, ignore)]
fn a_cleared_key_stays_known() {
    let _root = root();
    let mut store = Store::<String, u32>::new(eager("clear"));
    store.insert(key("key"), 1).unwrap();
    store.clear();
    assert!(matches!(
        store.insert(key("key"), 2),
        Err(StoreError::DuplicatedKey { .. })
    ));
}

#[test_log::test]
#[serial_test::serial]
#[cfg_attr(miri, ignore)]
fn a_sync_after_clear_brings_the_entries_back() {
    let _root = root();
    let mut store = Store::<String, u32>::new(eager("clear"));
    store.insert(key("key"), 1).unwrap();
    store.clear();
    store.sync();
    assert_eq!(store.get(&key("key")), Some(&1));
}

#[test_log::test]
#[serial_test::serial]
#[cfg_attr(miri, ignore)]
fn purge_deletes_the_namespace_durably() {
    let _root = root();
    let mut store = Store::<String, u32>::new(eager("purge"));
    store.insert(key("gone"), 2).unwrap();
    store.purge();
    drop(store);
    assert_eq!(
        Store::<String, u32>::new(eager("purge")).get(&key("gone")),
        None
    );
}

/// A purged key is a fresh key, even with a different value.
#[test_log::test]
#[serial_test::serial]
#[cfg_attr(miri, ignore)]
fn purge_frees_the_keys() {
    let _root = root();
    let mut store = Store::<String, u32>::new(eager("purge"));
    store.insert(key("kept"), 1).unwrap();
    store.purge();
    store.insert(key("kept"), 3).unwrap();
    assert_eq!(store.get(&key("kept")), Some(&3));
}

#[test_log::test]
#[serial_test::serial]
#[cfg_attr(miri, ignore)]
fn purge_leaves_other_namespaces() {
    let _root = root();
    let mut other = Store::<String, u32>::new(eager("other"));
    other.insert(key("kept"), 9).unwrap();
    Store::<String, u32>::new(eager("purge")).purge();
    assert_eq!(
        Store::<String, u32>::new(eager("other")).get(&key("kept")),
        Some(&9)
    );
}

/// `scan` visits the whole keeper owned — the hydration read for consumers keeping their
/// own index.
#[test_log::test]
#[serial_test::serial]
#[cfg_attr(miri, ignore)]
fn scan_visits_every_entry() {
    let _root = root();
    let mut store = Store::<String, u32>::new(lazy("scan"));
    store.insert(key("a"), 1).unwrap();
    store.insert(key("b"), 2).unwrap();

    let mut seen = std::vec::Vec::new();
    store.scan(|key, value| seen.push((key, value)));
    seen.sort();

    assert_eq!(seen, vec![(key("a"), 1), (key("b"), 2)]);
}

#[test_log::test]
#[serial_test::serial]
#[cfg_attr(miri, ignore)]
fn scan_retains_nothing() {
    let _root = root();
    let mut store = Store::<String, u32>::new(lazy("scan"));
    store.insert(key("a"), 1).unwrap();
    store.scan(|_, _| {});
    assert!(store.is_empty());
}
