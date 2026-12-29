use alloc::vec;

use super::*;
use crate::persistence::EntryKeeper;

/// A fresh environment root, made active; the directory is removed when it drops.
fn root() -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("a temporary directory should be created");
    crate::environment::set_root(dir.path());
    dir
}

/// The active environment's keeper of `namespace`, holding one entry.
fn holding_one(namespace: &str) -> MemoryEntryKeeper {
    let keeper = MemoryEntryKeeper::in_environment(&Namespace::from(namespace));
    keeper.keep(b"key", Bytes::from_elems(vec![1u8]), Origin::Local);
    keeper
}

fn names() -> Vec<String> {
    let mut names: Vec<String> = MemoryEntryKeeper::namespaces()
        .into_iter()
        .map(|summary| summary.namespace)
        .collect();
    names.sort();
    names
}

#[test]
#[serial_test::serial]
fn a_range_purge_empties_the_namespaces_from_its_start_to_before_its_end() {
    let _root = root();
    let keepers = ["a/x", "b/", "b/y", "b0"].map(holding_one);

    MemoryEntryKeeper::purge_range("b/".."b0");

    let held = keepers.map(|keeper| keeper.get(b"key").is_some());
    assert_eq!(held, [true, false, false, true]);
}

/// Another environment's namespaces, and the unscoped ones, are no part of the active
/// environment's range.
#[test]
#[serial_test::serial]
fn a_range_purge_leaves_what_the_active_environment_does_not_hold() {
    let first = root();
    let other = holding_one("b/y");
    let unscoped = MemoryEntryKeeper::new(&Namespace::from("b/z"));
    unscoped.keep(b"key", Bytes::from_elems(vec![1u8]), Origin::Local);

    let _second = root();
    MemoryEntryKeeper::purge_range("b/".."b0");

    assert!(other.get(b"key").is_some() && unscoped.get(b"key").is_some());
    drop(first);
}

#[test]
#[serial_test::serial]
fn the_namespaces_are_the_active_environments_only() {
    let first = root();
    let _other = holding_one("first/only");
    let unscoped = MemoryEntryKeeper::new(&Namespace::from("memory-unscoped/only"));
    unscoped.keep(b"key", Bytes::from_elems(vec![1u8]), Origin::Local);

    let _second = root();
    let _held = holding_one("second/only");

    assert_eq!(names(), vec!["second/only".to_string()]);
    drop(first);
}

#[test]
#[serial_test::serial]
fn a_purged_namespace_is_not_listed() {
    let _root = root();
    let _held = ["kept", "purged"].map(holding_one);

    MemoryEntryKeeper::purge_range("purged".."purged0");

    assert_eq!(names(), vec!["kept".to_string()]);
}
