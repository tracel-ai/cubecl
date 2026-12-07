//! The active environment's keepers, by namespace: the database's, or memory when it can't
//! be opened.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::ops::Range;

use super::{EntryKeeper, MemoryEntryKeeper, Namespace};

/// The keeper serving `namespace` in the active environment, degrading to memory scoped to
/// the environment when the database can't be opened.
pub fn open(namespace: &Namespace) -> Box<dyn EntryKeeper> {
    cfg_if::cfg_if! {
        if #[cfg(any(native_cache, browser_cache))] {
            match super::DatabaseEntryKeeper::open(namespace) {
                Ok(keeper) => Box::new(keeper),
                Err(error) => memory_after(namespace, &error),
            }
        } else {
            Box::new(MemoryEntryKeeper::in_environment(namespace))
        }
    }
}

/// The memory keeper of `namespace` in the active environment, standing in for a database
/// that failed to open with `error`, which is logged.
#[cfg(any(native_cache, browser_cache))]
fn memory_after(namespace: &Namespace, error: &str) -> Box<dyn EntryKeeper> {
    log::warn!(
        "Unable to open the {} cache for '{namespace}', using memory: {error}",
        super::sql::ENGINE
    );
    Box::new(MemoryEntryKeeper::in_environment(namespace))
}

/// Every namespace the active environment holds durably: none without a durable backend.
pub fn durable_names() -> Vec<String> {
    cfg_if::cfg_if! {
        if #[cfg(any(native_cache, browser_cache))] {
            super::database::namespaces()
        } else {
            Vec::new()
        }
    }
}

/// Deletes every namespace in `namespaces`, compared as bytes, that the active environment
/// holds, durably and in the memory a database that failed to open falls back to.
pub fn purge_range(namespaces: Range<&str>) {
    #[cfg(any(native_cache, browser_cache))]
    super::database::purge_range(namespaces.clone());
    MemoryEntryKeeper::purge_range(namespaces);
}
