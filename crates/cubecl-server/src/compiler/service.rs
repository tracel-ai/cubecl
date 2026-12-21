//! Public handle to the process-wide (or standalone/inline) compilation service.

use alloc::sync::Arc;
#[cfg(multi_threading)]
use std::sync::LazyLock;

use super::server::CompilationCoordinator;
#[cfg(multi_threading)]
use crate::config::{CubeClRuntimeConfig, RuntimeConfig};

/// Handle to a compilation service that schedules backend compilation and per-device preparation
/// across devices while enforcing a shared CPU concurrency cap.
///
/// # Assumptions
///
/// Submitted [`ArtifactCompiler`](super::ArtifactCompiler) and
/// [`DevicePreparer`](super::DevicePreparer) callbacks do not re-entrantly block waiting on this
/// same [`CompilationService`].
///
/// # Guarantees
///
/// - Under `multi_threading`, total concurrent compiler and preparer executions (pooled workers
///   plus inline borrowed compilations) never exceed [`worker_count`](Self::worker_count) across
///   all devices and heterogeneous backends sharing this handle.
/// - Inline borrowed compilations receive priority for the next available execution slot over
///   queued background work.
/// - Standalone instances join all spawned worker threads when the last handle drops.
/// - On single-threaded builds, [`for_runtime`](Self::for_runtime) returns a fresh zero-thread
///   inline service with no global state.
#[derive(Debug, Clone)]
pub struct CompilationService {
    coordinator: Arc<CompilationCoordinator>,
}

impl CompilationService {
    /// Returns the process-wide shared compilation service under `multi_threading`, or a fresh
    /// inline service on single-threaded targets.
    pub fn global() -> Self {
        #[cfg(multi_threading)]
        {
            static GLOBAL: LazyLock<Arc<CompilationCoordinator>> = LazyLock::new(|| {
                let worker_count = CubeClRuntimeConfig::get().compilation.parallelism();
                Arc::new(CompilationCoordinator::with_worker_count(worker_count))
            });
            Self {
                coordinator: Arc::clone(&GLOBAL),
            }
        }
        #[cfg(not(multi_threading))]
        {
            Self::inline()
        }
    }

    /// Returns the default service for a device runtime: [`global`](Self::global) under
    /// `multi_threading`, or a fresh [`inline`](Self::inline) instance on single-threaded builds.
    pub fn for_runtime() -> Self {
        #[cfg(multi_threading)]
        {
            Self::global()
        }
        #[cfg(not(multi_threading))]
        {
            Self::inline()
        }
    }

    /// Creates a standalone zero-thread service executing every compilation synchronously on the
    /// calling thread.
    pub fn inline() -> Self {
        Self {
            coordinator: Arc::new(CompilationCoordinator::inline()),
        }
    }

    /// Creates a standalone service capped at `worker_count.max(1)` concurrent executions.
    pub fn with_worker_count(worker_count: usize) -> Self {
        Self {
            coordinator: Arc::new(CompilationCoordinator::with_worker_count(worker_count)),
        }
    }

    /// Maximum concurrent compilation and preparation executions permitted by this service.
    pub fn worker_count(&self) -> usize {
        self.coordinator.worker_count()
    }
}

impl CompilationService {
    pub(crate) fn coordinator(&self) -> &Arc<CompilationCoordinator> {
        &self.coordinator
    }
}
