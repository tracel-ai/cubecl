//! Key-value persistence.
//!
//! A [`Store`] is a typed in-memory map that syncs its content to an optional
//! keeper: an embedded SQL database (feature `persistence`) on a file
//! system natively and on OPFS in the browser, this process's memory, or nothing
//! at all. [`CacheOption`] decides whether the whole namespace is ingested at
//! open or entries are faulted in one key at a time.
//!
//! Every cache is identified by a [`Namespace`], a `/`-separated string such
//! as `autotune/0.11.0/layout-v1/cuda_ptx-sm89_NVIDIA-L4_par58/matmul`. All
//! the namespaces of an environment share one database file and are told apart
//! by a column rather than by a directory tree. Entries are looked up per key,
//! and shipping a subset of them is a query away (see [`crate::bundle`]).
//! Several processes can write to one root where the engine shares a WAL
//! between them.
//! Where it doesn't (Windows, network file systems), the first process to open
//! the file holds it, and the others open it read-only: they read what it
//! stored but can't add to it.

mod active;
mod codec;
mod entry;
mod entry_keeper;
mod memory_entry_keeper;
mod namespace;
mod namespace_root;
mod store;
mod store_options;

pub use entry::{InsertSummary, Insertion, NamespaceSummary, Origin};
pub(crate) use entry_keeper::EntryKeeper;
pub use namespace::Namespace;
pub use namespace_root::{ArtifactRoot, NamespaceContent, NamespaceRoot};
pub use store::{Store, StoreError, StoreKey, StoreValue};
pub use store_options::{CacheOption, StoreOptions};

#[cfg(any(native_cache, browser_cache))]
pub(crate) use codec::encode;
pub(crate) use memory_entry_keeper::MemoryEntryKeeper;

/// The database file shared by every namespace of an environment.
#[cfg(any(native_cache, browser_cache))]
pub(crate) mod database;

#[cfg(any(native_cache, browser_cache))]
mod database_entry_keeper;

#[cfg(any(native_cache, browser_cache))]
pub use database::{Access, Database};

#[cfg(any(native_cache, browser_cache))]
pub(crate) use database_entry_keeper::DatabaseEntryKeeper;

/// The SQL engine under the database.
#[cfg(any(native_cache, browser_cache))]
pub(crate) mod sql;

#[cfg(browser_cache)]
mod turso_browser;

/// Cache root location selection.
///
/// Available wherever there is a file system, not only when the database
/// backend is compiled in: the root is what names an environment on disk, and
/// [`crate::environment`] exposes it independently of how entries are stored.
#[cfg(std_io)]
mod root;

#[cfg(std_io)]
pub use root::CacheConfig;
