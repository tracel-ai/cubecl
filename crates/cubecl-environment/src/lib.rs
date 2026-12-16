#![no_std]
#![warn(missing_docs)]

//! # `CubeCL` Environment Library
//!
//! A cohesive API over the environment the code runs on: sync/std/thread,
//! async/tokio, async/wasm and no-std.
//!
//! The crate is organized in pillars:
//! - Compatibility shims mirroring `std` module names: [`sync`], [`collections`],
//!   [`time`], [`thread`], [`future`], plus [`rand`] and [`backtrace`].
//! - [`bytes`]: byte payloads, [`bytes::Bytes`], read and written as an
//!   [`AccessPolicy`](bytes::AccessPolicy) allows, through a [`Reader`](bytes::Reader)
//!   or a [`Writer`](bytes::Writer); with `std` they read lazily from a path or from an
//!   `OpenedFile`, the `FileReads` of a file following the reads.
//! - [`stream`]: stream identity and policies, including tokio task-stable streams.
//! - [`config`]: global configuration loading (`cubecl.toml` and friends).
//! - [`persistence`]: key-value caches, each a [`Store`](persistence::Store) made from
//!   [`StoreOptions`](persistence::StoreOptions), kept up to date in memory and synced
//!   under a [`Namespace`](persistence::Namespace) to the file system (std), browser
//!   storage (wasm) or nothing (no-std); a [`NamespaceRoot`](persistence::NamespaceRoot)
//!   says who wrote a namespace, and with `persistence` a `Database` reads and writes an
//!   environment's file whole.
//! - [`bundle`]: named environment bundles that ship pre-warmed caches.
//! - [`records`]: what an environment remembers of how it was built.

#[cfg(feature = "std")]
extern crate std;

extern crate alloc;

/// Synchronization primitives working across std, no-std and wasm environments.
pub use cubecl_common::sync;

/// Byte buffers with allocation properties, zero-copy views and optional
/// file-backed lazy loading. The type to use for byte payloads, never `Vec<u8>`.
pub use cubecl_common::bytes;

/// Hash map and set types with the environment's default hasher.
pub use cubecl_common::collections;

/// Time types working across std, wasm and embedded environments.
pub use cubecl_common::time;

/// Thread spawning, on the targets that have threads. Empty elsewhere: use
/// [`future::spawn_detached`], which is portable.
pub use cubecl_common::thread;

/// Future utils with a compatible API for native, non-std and wasm environments.
pub use cubecl_common::future;

/// Rand module contains types for random number generation for non-std environments and for
/// std environments.
pub use cubecl_common::rand;

/// Backtrace module to build error reports.
pub use cubecl_common::backtrace;

/// Stream identity, policies and manual stream management.
pub use cubecl_common::stream;

/// Named environments: the local store everything is warmed into, one active
/// at a time.
pub mod environment;

/// Runtime configuration trait shared across crates.
pub mod config;

/// Key-value persistence: in-memory stores synced to the file system, browser
/// storage or kept memory-only depending on the environment.
pub mod persistence;

/// Named environment bundles: ship pre-warmed autotune and compilation caches.
pub mod bundle;

pub mod records;
