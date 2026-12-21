//! Crate-private submission options, in-flight deduplication keys, and completion payloads.

use alloc::sync::Arc;
use core::any::TypeId;

use cubecl_common::hash::StableHash;

use super::super::{CompilationScope, CompilationTrace, KernelCacheKey, SpillReport};
use super::CompilationReceipt;
use crate::server::LaunchError;

/// Per-request compilation options supplied by a [`KernelResolver`](super::super::KernelResolver).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubmissionOptions {
    /// Skips [`DevicePreparer::prepare`](super::super::DevicePreparer::prepare) when an artifact
    /// reports register spills that the device thread will refuse unconditionally.
    pub skip_prepare_on_spill: bool,
    /// Captures IR and source text on the compiling worker for full environment recording.
    pub capture_code: bool,
}

/// Map key identifying one in-flight or ready kernel compilation within a scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InFlightKernelKey {
    /// Active environment generation when persistence is enabled, or `None` when unbound.
    pub environment_generation: Option<u32>,
    /// Backend-derived cache key for the kernel, variant, and current build.
    pub cache_key: KernelCacheKey,
}

/// Map key identifying one in-flight reusable source finalization within a scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InFlightSourceKey {
    /// Active environment generation when persistence is enabled, or `None` when unbound.
    pub environment_generation: Option<u32>,
    /// Stable hash of the reusable source text.
    pub source_hash: StableHash,
}

/// Registry key uniquely identifying one shared [`ScopeTracker`](super::ScopeTracker).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ScopeId {
    /// Canonical compatibility scope naming hardware, compiler backend, and options.
    pub scope: CompilationScope,
    /// Concrete `Artifact` type produced in this scope.
    pub artifact_type: TypeId,
    /// Concrete `Stored` type persisted in this scope.
    pub stored_type: TypeId,
}

/// Result of one submitted kernel compilation delivered to a device thread's
/// [`BatchReceiver`](super::BatchReceiver).
pub enum CompletedItem<A, S, P> {
    /// Artifact compiled, shared, or loaded from storage and optionally prepared for the device.
    Ready {
        /// Dense index of the request within the submitting batch.
        request_index: usize,
        /// Shared read-only compiled artifact.
        artifact: Arc<A>,
        /// Per-device prepared object, or `None` when skipped due to unconditional spill refusal.
        prepared: Option<P>,
        /// Compiler register-spill report when the artifact spills registers.
        spill: Option<SpillReport>,
        /// Post-load persistence and slot-retirement handle.
        receipt: CompilationReceipt<A, S>,
        /// Worker-captured compilation trace for environment recording.
        trace: CompilationTrace,
    },
    /// Compilation or per-device preparation failed.
    Failed {
        /// Dense index of the request within the submitting batch.
        request_index: usize,
        /// Failure produced by compilation or per-device preparation.
        error: LaunchError,
        /// Optional slot-retirement receipt keeping a deterministic source failure visible to
        /// sibling kernels in the same batch until the batch settles.
        receipt: CompilationReceipt<A, S>,
    },
    /// Borrowed waiter's leader hit a device-local failure with no owned fallback peer, so the
    /// borrowed caller should retry compilation locally.
    RetryLocally {
        /// Dense index of the request within the submitting batch.
        request_index: usize,
    },
}
