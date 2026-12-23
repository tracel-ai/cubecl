#![no_std]
#![warn(missing_docs)]

//! # `CubeCL` Common Library
//!
//! Shared primitives, numeric formats, quantization types, device handles, and
//! portable platform shims across std, no-std, wasm and tokio:
//! - [`sync`]: [`Mutex`](sync::Mutex), [`RwLock`](sync::RwLock),
//!   [`SyncOnceCell`](sync::SyncOnceCell), [`ThreadId`](sync::ThreadId), and
//!   (with `std`) `ReentrantMutex`.
//! - [`bytes`]: byte payloads ([`Bytes`](bytes::Bytes)) read and written through
//!   [`Reader`](bytes::Reader) and [`Writer`](bytes::Writer) under an
//!   [`AccessPolicy`](bytes::AccessPolicy), and (with `std`) lazy file handles
//!   `OpenedFile` and `FileReads`.
//! - [`collections`], [`time`] ([`Instant`](time::Instant),
//!   [`Duration`](time::Duration)), [`thread`], [`future`], [`rand`], and
//!   [`backtrace`] ([`BackTrace`](backtrace::BackTrace)).
//! - [`stream`]: [`Stream`](stream::Stream), [`StreamFuture`](stream::StreamFuture),
//!   [`StreamId`](stream::StreamId), and (with `std`) `StreamJoinHandle`.
//! - [`device`] and [`device_handle`]: [`DeviceHandle`](device_handle::DeviceHandle),
//!   [`SpawnedCall`](device_handle::SpawnedCall), and (with `std`) `ProcessCpus`.
//! - Memory and pooling: [`LeasePool`](pool::LeasePool) and
//!   [`LeaseHandle`](pool::LeaseHandle) in [`pool`], and (with `std`) `Arena`,
//!   `arena::Bytes`, `ReservedMemory`, and `UninitReservedMemory` in `arena`.
//! - Profiling and benchmarking: [`ProfileDuration`](profile::ProfileDuration)
//!   and [`ProfileTicks`](profile::ProfileTicks) in [`profile`],
//!   [`BenchmarkDurations`](benchmark::BenchmarkDurations),
//!   [`BenchmarkComputations`](benchmark::BenchmarkComputations), and
//!   [`BenchmarkResult`](benchmark::BenchmarkResult) in [`benchmark`], and
//!   [`Work`](work::Work) in [`work`].
//! - Quantization and hashing: [`QuantScheme`](quant::scheme::QuantScheme),
//!   [`BlockScale`](quant::scheme::BlockScale), and
//!   [`BlockSize`](quant::scheme::BlockSize) in [`quant`], and (with `hash`)
//!   `StableHasher` in `hash`.
//! - Numeric formats at the crate root: [`Ratio`], [`ComptimeFloat`], [`flex32`],
//!   [`tf32`], [`e2m1`], [`e2m1x2`], [`e2m3`], [`e3m2`], [`ue8m0`], and
//!   (with `fp8`) `e4m3` and `e5m2`.
//!
//! Environment configuration, persistence, bundles and records live in the
//! `cubecl-environment` crate.

#[cfg(feature = "std")]
extern crate std;

#[macro_use]
extern crate derive_new;

mod obfuscation;

/// Synchronization primitives working across std, no-std and wasm environments.
pub mod sync;

/// Byte buffers with allocation properties, zero-copy views and optional
/// file-backed lazy loading. The type to use for byte payloads, never `Vec<u8>`.
pub mod bytes;

/// Hash map and set types with the default hasher.
pub mod collections;

/// Time types working across std, wasm and embedded environments.
pub mod time;

/// Thread spawning, on the targets that have threads. Empty elsewhere: use
/// [`future::spawn_detached`], which is portable.
pub mod thread;

/// Future utilities with a compatible API for native, non-std and wasm environments.
pub mod future;

/// Random number generation for std and no-std environments.
pub mod rand;

/// Backtrace capture for error reports.
pub mod backtrace;

/// Stream identity, policies and manual stream management.
pub mod stream;

/// A circular, allocation-free arena for reusable memory blocks.
#[cfg(feature = "std")]
pub mod arena;

/// Device module.
pub mod device;

/// Device handle module.
pub mod device_handle {
    pub use super::device::handle::{
        CallError, CallResultExt, DeviceHandle, ServiceCloseError, ServiceCreationError,
        SpawnedCall,
    };
    #[cfg(feature = "std")]
    pub use super::device::handle::{ProcessCpus, sleep_when_idle};
}

/// Module for benchmark timings
pub mod benchmark;

/// The work a benchmark or a kernel performs, for scoring against measured peaks.
pub mod work;

/// Module for profiling any executable part
pub mod profile;

/// A dynamically-growing pool that leases exclusive, reusable single-cell items.
pub mod pool;

/// Quantization primitives required outside of `cubecl-quant`
pub mod quant;

/// Format utilities.
pub mod format;

/// Various utilities to create ID's.
extern crate alloc;

/// Hashing helper for stable, collision resistant hashes
#[cfg(feature = "hash")]
pub mod hash;

/// Custom float implementations
mod float;

pub use float::*;

/// An exact ratio of two integers.
mod ratio;

pub use ratio::*;

/// Polyfills for things that aren't great in normal Rust (just powi right now)
mod polyfill;

pub use polyfill::*;
