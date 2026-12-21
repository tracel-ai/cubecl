//! Crate-private process-wide compilation coordinator managing the task dispatcher and scopes.

use alloc::sync::{Arc, Weak};
use core::any::{Any, TypeId};

use cubecl_environment::collections::HashMap;
use cubecl_environment::persistence::StoreValue;

#[cfg(test)]
use super::super::CompilationScope;
use super::super::{ArtifactCompiler, ArtifactId, DevicePreparer, SharedKernel, TargetDescriptor};
use super::{
    ArtifactStorer, CompletedItem, CompletionSender, ScopeId, ScopeLock, ScopeTracker,
    SubmissionOptions, TaskDispatcher,
};
use crate::kernel::CubeKernel;
use crate::logging::ServerLogger;

type WeakScope = Weak<dyn Any + Send + Sync>;

/// Coordinates the single shared [`TaskDispatcher`] and weak registry of active [`ScopeTracker`]s
/// across all devices and heterogeneous backends in the process.
pub struct CompilationCoordinator {
    dispatcher: Arc<TaskDispatcher>,
    /// Active scopes held weakly so scopes auto-reclaim once all loaders drop. Keyed Usage.
    scopes: ScopeLock<HashMap<ScopeId, WeakScope>>,
}

impl CompilationCoordinator {
    /// Creates a coordinator backed by a worker pool capped at `worker_count.max(1)` (or an
    /// inline executor on single-threaded targets).
    pub fn with_worker_count(worker_count: usize) -> Self {
        Self {
            dispatcher: Arc::new(TaskDispatcher::with_worker_count(worker_count)),
            scopes: ScopeLock::new(HashMap::new()),
        }
    }

    /// Creates a zero-thread inline coordinator with no worker threads.
    pub fn inline() -> Self {
        Self {
            dispatcher: Arc::new(TaskDispatcher::inline()),
            scopes: ScopeLock::new(HashMap::new()),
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
        let Some(scope) = &target.scope else {
            return Arc::new(ScopeTracker::new(ArtifactStorer::open(&target.persistence)));
        };
        let scope_id = ScopeId {
            scope: scope.clone(),
            artifact_type: TypeId::of::<A>(),
            stored_type: TypeId::of::<S>(),
        };
        self.scopes.with(|registry| {
            registry.retain(|_, weak| weak.strong_count() > 0);
            if let Some(existing) = lookup_scope::<A, S>(registry, &scope_id) {
                return existing;
            }
            let tracker = Arc::new(ScopeTracker::new(ArtifactStorer::open(&target.persistence)));
            let erased: Arc<dyn Any + Send + Sync> = tracker.clone();
            registry.insert(scope_id, Arc::downgrade(&erased));
            tracker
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
        let Some(scope) = scope else {
            return Arc::new(ScopeTracker::new(storer));
        };
        let scope_id = ScopeId {
            scope,
            artifact_type: TypeId::of::<A>(),
            stored_type: TypeId::of::<S>(),
        };
        self.scopes.with(|registry| {
            registry.retain(|_, weak| weak.strong_count() > 0);
            if let Some(existing) = lookup_scope::<A, S>(registry, &scope_id) {
                return existing;
            }
            let tracker = Arc::new(ScopeTracker::new(storer));
            let erased: Arc<dyn Any + Send + Sync> = tracker.clone();
            registry.insert(scope_id, Arc::downgrade(&erased));
            tracker
        })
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
