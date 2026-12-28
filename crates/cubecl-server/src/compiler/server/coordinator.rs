//! Crate-private process-wide compilation coordinator managing the task dispatcher and scopes.

use alloc::sync::{Arc, Weak};
use core::any::{Any, TypeId};
#[cfg(multi_threading)]
use std::sync::LazyLock;

use cubecl_common::sync::Mutex;
use cubecl_environment::collections::HashMap;
use cubecl_environment::persistence::StoreValue;

use super::super::{
    ArtifactCompiler, ArtifactId, CompilationScope, DevicePreparer, SharedKernel, TargetDescriptor,
};
use super::{
    ArtifactStorer, CompletedItem, CompletionSender, ScopeTracker, SubmissionOptions,
    TaskDispatcher,
};
#[cfg(multi_threading)]
use crate::config::{CubeClRuntimeConfig, RuntimeConfig};
use crate::kernel::CubeKernel;
use crate::logging::ServerLogger;

type WeakScope = Weak<dyn Any + Send + Sync>;

/// Registry key uniquely identifying one shared [`ScopeTracker`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ScopeId {
    pub scope: CompilationScope,
    pub artifact_type: TypeId,
    pub stored_type: TypeId,
}

/// Coordinates the single shared [`TaskDispatcher`] and weak registry of active [`ScopeTracker`]s
/// across all devices and heterogeneous backends in the process.
pub struct CompilationCoordinator {
    dispatcher: Arc<TaskDispatcher>,
    /// Active scopes held weakly so scopes auto-reclaim once all loaders drop. Keyed Usage.
    scopes: Mutex<HashMap<ScopeId, WeakScope>>,
}

impl CompilationCoordinator {
    /// Returns the process-wide shared coordinator under `multi_threading`, or a fresh inline
    /// coordinator on single-threaded targets.
    pub fn global() -> Arc<Self> {
        #[cfg(multi_threading)]
        {
            static GLOBAL: LazyLock<Arc<CompilationCoordinator>> = LazyLock::new(|| {
                let worker_count = CubeClRuntimeConfig::get().compilation.parallelism();
                Arc::new(CompilationCoordinator::with_worker_count(worker_count))
            });
            Arc::clone(&GLOBAL)
        }
        #[cfg(not(multi_threading))]
        {
            Arc::new(Self::inline())
        }
    }

    /// Creates a coordinator backed by a worker pool capped at `worker_count.max(1)` (or an
    /// inline executor on single-threaded targets).
    pub fn with_worker_count(worker_count: usize) -> Self {
        Self {
            dispatcher: Arc::new(TaskDispatcher::with_worker_count(worker_count)),
            scopes: Mutex::new(HashMap::new()),
        }
    }

    /// Creates a zero-thread inline coordinator with no worker threads.
    pub fn inline() -> Self {
        Self {
            dispatcher: Arc::new(TaskDispatcher::inline()),
            scopes: Mutex::new(HashMap::new()),
        }
    }

    /// Maximum concurrent compilation/preparation executions permitted by this coordinator.
    pub fn worker_count(&self) -> usize {
        self.dispatcher.worker_count()
    }

    /// Looks up or creates the [`ScopeTracker`] for `target`, returning an isolated unshared
    /// tracker when `target.scope` is `None`.
    pub fn coordinate_scope<A, S>(&self, target: &TargetDescriptor) -> Arc<ScopeTracker<A, S>>
    where
        A: Send + Sync + 'static,
        S: StoreValue + Send + Sync + 'static,
    {
        self.coordinate_scope_with(target.scope.as_ref(), || {
            ArtifactStorer::open(&target.persistence)
        })
    }

    /// Submits an owned kernel compilation to `tracker` over this coordinator's dispatcher.
    #[allow(clippy::too_many_arguments)]
    pub fn coordinate_owned<C, P>(
        &self,
        tracker: &Arc<ScopeTracker<C::Artifact, C::Stored>>,
        request_index: usize,
        id: ArtifactId<C::Variant>,
        kernel: SharedKernel,
        compiler: Arc<C>,
        preparer: Arc<P>,
        logger: Arc<ServerLogger>,
        options: SubmissionOptions,
        sender: CompletionSender<C::Artifact, C::Stored, P::Prepared>,
    ) where
        C: ArtifactCompiler,
        P: DevicePreparer<Variant = C::Variant, Artifact = C::Artifact>,
    {
        tracker.track_owned(
            request_index,
            id,
            kernel,
            compiler,
            preparer,
            logger,
            &self.dispatcher,
            options,
            sender,
        );
    }

    /// Resolves a borrowed kernel compilation through `tracker` over this coordinator's
    /// dispatcher.
    #[allow(clippy::too_many_arguments)]
    pub fn coordinate_borrowed<C, P>(
        &self,
        tracker: &Arc<ScopeTracker<C::Artifact, C::Stored>>,
        request_index: usize,
        id: ArtifactId<C::Variant>,
        kernel: &dyn CubeKernel,
        compiler: Arc<C>,
        preparer: Arc<P>,
        logger: Arc<ServerLogger>,
        options: SubmissionOptions,
    ) -> CompletedItem<C::Artifact, C::Stored, P::Prepared>
    where
        C: ArtifactCompiler,
        P: DevicePreparer<Variant = C::Variant, Artifact = C::Artifact>,
    {
        tracker.track_borrowed(
            request_index,
            id,
            kernel,
            compiler,
            preparer,
            logger,
            &self.dispatcher,
            options,
        )
    }
}

#[cfg(test)]
impl CompilationCoordinator {
    /// Looks up or creates a [`ScopeTracker`] initialized with a test-supplied [`ArtifactStorer`].
    pub fn coordinate_scope_with_storer<A, S>(
        &self,
        scope: Option<CompilationScope>,
        storer: ArtifactStorer<S>,
    ) -> Arc<ScopeTracker<A, S>>
    where
        A: Send + Sync + 'static,
        S: StoreValue + Send + Sync + 'static,
    {
        self.coordinate_scope_with(scope.as_ref(), || storer)
    }
}

impl CompilationCoordinator {
    fn coordinate_scope_with<A, S>(
        &self,
        scope: Option<&CompilationScope>,
        build_storer: impl FnOnce() -> ArtifactStorer<S>,
    ) -> Arc<ScopeTracker<A, S>>
    where
        A: Send + Sync + 'static,
        S: StoreValue + Send + Sync + 'static,
    {
        let Some(scope) = scope else {
            return Arc::new(ScopeTracker::new(build_storer()));
        };
        let scope_id = ScopeId {
            scope: scope.clone(),
            artifact_type: TypeId::of::<A>(),
            stored_type: TypeId::of::<S>(),
        };
        let mut registry = self.scopes.lock();
        registry.retain(|_, weak| weak.strong_count() > 0);
        if let Some(existing) = lookup_scope::<A, S>(&registry, &scope_id) {
            return existing;
        }
        let tracker = Arc::new(ScopeTracker::new(build_storer()));
        let erased: Arc<dyn Any + Send + Sync> = tracker.clone();
        registry.insert(scope_id, Arc::downgrade(&erased));
        tracker
    }
}

impl core::fmt::Debug for CompilationCoordinator {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CompilationCoordinator")
            .field("worker_count", &self.worker_count())
            .finish_non_exhaustive()
    }
}

/// Attempts to upgrade and downcast an existing weak scope tracker entry.
fn lookup_scope<A: Send + Sync + 'static, S: Send + Sync + 'static>(
    registry: &HashMap<ScopeId, WeakScope>,
    scope_id: &ScopeId,
) -> Option<Arc<ScopeTracker<A, S>>> {
    registry
        .get(scope_id)?
        .upgrade()?
        .downcast::<ScopeTracker<A, S>>()
        .ok()
}
