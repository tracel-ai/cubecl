//! Persisted environment records describing kernel and batch compilations.

use cubecl_environment::records::Record;

use super::KernelCacheKey;

/// One kernel's trip through a backend's compilation path, as the environment records it:
/// compiled fresh, loaded from the compilation store, or rekeyed from an artifact the store held
/// for the same source.
///
/// A kernel the [`KernelLoader`](super::KernelLoader) already holds is not a trip and is not
/// recorded: nothing here runs per launch. Neither is a trip that fails: the launch error carries
/// that account, and the environment holds nothing of it.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CompilationRecord {
    /// The kernel's type name.
    pub kernel: alloc::string::String,
    /// The kernel and the build the artifact is stored under, in variant zero whatever variant a
    /// backend stores it in: what tells two instances of one kernel type apart.
    pub key: KernelCacheKey,
    /// The kernel as cubecl defined it, before the backend's compiler — the IR's textual form —
    /// captured at full recording level.
    pub ir: Option<alloc::string::String>,
    /// How the artifact was obtained.
    pub outcome: CompilationOutcome,
    /// The work obtaining it took: its own lowering, finalizing, preparing, and loading,
    /// excluding time spent waiting in a queue or on another device.
    ///
    /// Also read from `duration`, the name older records carry.
    #[serde(alias = "duration")]
    pub work: core::time::Duration,
    /// The source the backend compiled, captured at full recording level.
    pub source: Option<alloc::string::String>,
}

/// How a backend obtained a kernel's artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum CompilationOutcome {
    /// Compiled from its definition: expanded, compiled by the backend's compiler, and loaded on
    /// the device.
    Compiled,
    /// Read from the compilation store or shared from an in-flight peer compilation and loaded on
    /// the device.
    Loaded,
    /// Expanded to a reusable source already finalized by another kernel and loaded without
    /// re-running backend artifact compilation.
    Rekeyed,
}

impl Record for CompilationRecord {
    const KIND: &'static str = "compilation";
}

/// One batch of kernels a server obtained together — compiled, or read from the compilation
/// store, and loaded — as the environment records it.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CompilationBatchRecord {
    /// How many kernels the batch was asked for, failures included.
    pub kernels: u32,
    /// How many threads compiled at once: one when at most one kernel had to be compiled and the
    /// rest read from the store.
    pub threads: u32,
    /// The wall-clock time from the batch's start to its last kernel loaded.
    pub wall: core::time::Duration,
}

impl Record for CompilationBatchRecord {
    const KIND: &'static str = "compilation_batch";
}
