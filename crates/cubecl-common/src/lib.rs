#![no_std]
#![warn(missing_docs)]

//! # `CubeCL` Common Library
//!
//! Shared primitives, numeric formats, quantization types, device handles, and
//! portable platform shims across std, no-std, wasm and tokio:
//! - Compatibility shims mirroring `std` module names: [`sync`], [`collections`],
//!   [`time`], [`thread`], [`future`], plus [`rand`] and [`backtrace`].
//! - [`bytes`]: byte payloads ([`bytes::Bytes`]), read and written through a
//!   [`Reader`](bytes::Reader) or [`Writer`](bytes::Writer) under an
//!   [`AccessPolicy`](bytes::AccessPolicy).
//! - [`stream`]: stream identity and policies, including tokio task-stable streams.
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
    #[cfg(feature = "std")]
    pub use super::device::handle::ProcessCpus;
    pub use super::device::handle::{
        CallError, CallResultExt, DeviceHandle, ServiceCloseError, ServiceCreationError,
        SpawnedCall,
    };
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
