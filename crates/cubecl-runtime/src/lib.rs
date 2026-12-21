#![no_std]
#![warn(missing_docs)]

//! The runtime API of `CubeCL`: what a kernel author compiles against.
//!
//! A [`Client`](client::Client) reaches a device, a [`Handle`](server::Handle)
//! names memory on it, and a [`CubeKernel`](kernel::CubeKernel) is what a
//! launch hands over. The [`Server`](server::Server) trait is the contract a
//! runtime implements, and everything an implementation needs beyond the
//! contract — memory pools, streams, drivers, the compilation pipeline — lives
//! in `cubecl-server`, so that user code never depends on it.
//!
//! A [`LocalTuner`](tune::LocalTuner) autotunes one call site: it runs the
//! [`Tunable`](tune::Tunable)s of a [`TunableSet`](tune::TunableSet), ranked by their
//! [`TuneGroup`](tune::TuneGroup)s, on inputs the [`TuneInputs`](tune::TuneInputs) family
//! names, and keys each answer by sizes an [`Anchor`](tune::Anchor) rounds.
//!
//! A [`HostRange`](storage::HostRange) is host memory a device imports, which its kernels read
//! in place, a [`HostAtomicRange`](storage::HostAtomicRange) is host memory of atomic words
//! the host stores to while they do, and a [`HostFileRange`](storage::HostFileRange) is a
//! read-only file-backed byte range a unified-memory device may map in place.
//!
//! # Error handling
//!
//! A failure belongs to the memory that work left unwritten and travels the
//! dataflow from there: nothing here holds error state beside the buffers.
//! `Taint`, `ErrorGraph`, `Failures` and `ExecuteScope` in `cubecl-server` are
//! the four pieces, and `ERROR_HANDLING.md` at the repository root is the
//! argument for why they are shaped that way — read it before changing any of
//! them.

#[cfg(feature = "std")]
extern crate std;

extern crate alloc;

#[macro_use]
extern crate derive_new;

/// The source directory of the kernel debug data.
#[cfg(feature = "std")]
pub mod debug_source;

/// Various identifier types used in `CubeCL`.
pub mod id;

/// Kernel related traits.
pub mod kernel;

/// Throughput related utilities.
pub mod throughput;

/// Compute client module.
pub mod client;

/// The device type of each runtime, and which hardware a device is.
pub mod device;

#[cfg(persistence)]
mod namespace_version;

#[cfg(feature = "std")]
mod panic_message;

pub mod tune;

/// Memory management value types: reports, configuration and the managed
/// handle. The pools behind them are `cubecl-server`'s.
pub mod memory_management;
/// Compute server module.
pub mod server;
/// Compute Storage contract.
pub mod storage;

/// `CubeCL` config module.
pub mod config;

/// Benchmarks: one device's, and one timed on several devices at once.
pub mod benchmark;

/// Logging utilities to be used by a compute server.
pub mod logging;

/// TMA-related runtime types
pub mod tma;

/// Compiler trait and related types
pub mod compiler;
/// Device identity and properties.
pub mod description;
pub mod execution;
/// The payload every error type carries when the device is poisoned.
pub mod poison;
/// Runtime trait and related types
pub mod runtime;
