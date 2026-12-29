#![no_std]
#![warn(missing_docs)]

//! # `CubeCL` Environment Library
//!
//! Runtime configuration, durable key-value persistence, named environments,
//! pre-warmed environment bundles, and build records across std, no-std, wasm
//! and tokio.
//!
//! The nine core portability modules ([`sync`], [`bytes`], [`collections`],
//! [`time`], [`thread`], [`future`], [`rand`], [`backtrace`], and [`stream`])
//! are re-exported from `cubecl-common`.
//!
//! The environment-specific modules define:
//! - [`config`]: global TOML configuration via
//!   [`RuntimeConfig`](config::RuntimeConfig) and deduplicated log sinks via
//!   [`LoggerSinks`](config::logger::LoggerSinks).
//! - [`persistence`]: typed caches as [`Store`](persistence::Store) built from
//!   [`StoreOptions`](persistence::StoreOptions) under a
//!   [`Namespace`](persistence::Namespace) and
//!   [`NamespaceRoot`](persistence::NamespaceRoot), backed on native/browser
//!   persistence builds by `Database` and on filesystem targets by
//!   `CacheConfig`.
//! - [`environment`]: named environments addressed by
//!   [`EnvironmentId`](environment::EnvironmentId), serialized whole as
//!   [`EnvironmentBundle`](environment::EnvironmentBundle), stamped with
//!   [`BuildStamp`](environment::BuildStamp), tracked with
//!   [`WorkUses`](environment::WorkUses), and captured natively with `Bundle`.
//! - [`bundle`]: pre-warmed cache archives implementing
//!   [`Bundle`](bundle::Bundle), including [`EmbeddedBundle`](bundle::EmbeddedBundle)
//!   with [`BundleManifest`](bundle::BundleManifest) and (with native
//!   `persistence`) `SqliteBundle`.
//! - [`records`]: build history organized into [`Session`](records::Session)
//!   records, timed with [`Span`](records::Span) and [`Mark`](records::Mark),
//!   and read back natively through `Records`.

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
