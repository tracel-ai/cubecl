//! Handle owning one claimed active kernel compilation.

use crate::server::LaunchError;

#[cfg(multi_threading)]
use alloc::boxed::Box;
#[cfg(multi_threading)]
use alloc::sync::Arc;

#[cfg(multi_threading)]
use super::publisher::{CompilationKey, CompilationPublisher};
#[cfg(multi_threading)]
use super::tracker::CompilationTracker;

/// Handle held by the loader that claimed compilation of a kernel.
///
/// Publishes the compiled artifact or error as soon as compilation finishes so waiting peers wake
/// immediately, while keeping the entry registered until this handle drops (after the compiling
/// loader has stored the artifact in the compilation store). Dropping without publishing marks
/// the compilation abandoned so waiting peers compile locally instead of hanging.
pub struct ActiveCompilation {
    #[cfg(multi_threading)]
    registration: Option<(Arc<CompilationTracker>, CompilationKey)>,
    #[cfg(multi_threading)]
    publisher: Arc<CompilationPublisher>,
    #[cfg(multi_threading)]
    published: bool,
}

#[cfg(multi_threading)]
impl ActiveCompilation {
    /// Owns compilation of `key` on `tracker`, publishing through `publisher`.
    pub fn new(
        tracker: Arc<CompilationTracker>,
        key: CompilationKey,
        publisher: Arc<CompilationPublisher>,
    ) -> Self {
        Self {
            registration: Some((tracker, key)),
            publisher,
            published: false,
        }
    }

    /// Whether an artifact, error, or abandonment has already been published on this handle.
    pub fn is_published(&self) -> bool {
        self.published
    }

    /// Publishes a shareable artifact to waiting peers.
    pub fn publish_artifact<A: Send + 'static>(&mut self, artifact: A) {
        self.publish_boxed(Box::new(artifact));
    }

    /// Publishes a compilation failure to waiting peers.
    pub fn publish_failure(&mut self, error: LaunchError) {
        self.publish_error(error);
    }

    /// Claims exclusive responsibility for persisting this compilation's artifact into the store.
    pub fn try_claim_store(&self) -> bool {
        self.publisher.try_claim_store()
    }

    /// Records that this compilation's artifact has been persisted into the compilation store.
    pub fn mark_stored(&self) {
        self.publisher.mark_stored();
    }

    /// Releases an unfinished store claim so another loader sharing this compilation may persist
    /// it.
    pub fn release_store_claim(&self) {
        self.publisher.release_store_claim();
    }

    /// Abandons sharing and retires this entry immediately so waiting peers fall back to local
    /// compilation.
    pub fn abandon(&mut self) {
        self.abandon_entry();
    }
}

#[cfg(not(multi_threading))]
impl ActiveCompilation {
    /// Creates a no-op handle for single-threaded targets.
    pub fn new() -> Self {
        Self {}
    }

    /// Always returns `false` on single-threaded targets.
    pub fn is_published(&self) -> bool {
        false
    }

    /// No-op on single-threaded targets.
    pub fn publish_artifact<A: Send + 'static>(&mut self, artifact: A) {
        let _ = artifact;
    }

    /// No-op on single-threaded targets.
    pub fn publish_failure(&mut self, error: LaunchError) {
        let _ = error;
    }

    /// Always grants the store claim on single-threaded targets.
    pub fn try_claim_store(&self) -> bool {
        true
    }

    /// No-op on single-threaded targets.
    pub fn mark_stored(&self) {}

    /// No-op on single-threaded targets.
    pub fn release_store_claim(&self) {}

    /// No-op on single-threaded targets.
    pub fn abandon(&mut self) {}
}

#[cfg(multi_threading)]
impl ActiveCompilation {
    fn publish_boxed(&mut self, artifact: Box<dyn core::any::Any + Send>) {
        self.published = true;
        self.publisher.publish_ready(artifact);
    }

    fn publish_error(&mut self, error: LaunchError) {
        self.published = true;
        self.publisher.publish_failed(error);
    }

    fn abandon_entry(&mut self) {
        self.published = true;
        self.retire_entry();
        self.publisher.publish_abandoned();
    }

    fn retire_entry(&mut self) {
        let Some((tracker, key)) = self.registration.take() else {
            return;
        };
        tracker.retire(&key, &self.publisher);
    }
}

#[cfg(multi_threading)]
impl Drop for ActiveCompilation {
    fn drop(&mut self) {
        self.retire_entry();
        if self.published {
            return;
        }
        self.publisher.publish_abandoned();
    }
}

#[cfg(all(test, multi_threading))]
mod tests {
    use super::super::publisher::WaitOutcome;
    use super::super::tracker::CompilationClaim;
    use super::*;
    use crate::compiler::{CompilationError, KernelCacheKey};
    use core::any::TypeId;
    use cubecl_environment::backtrace::BackTrace;
    use cubecl_environment::environment::BuildStamp;

    fn key(id: u128) -> CompilationKey {
        CompilationKey {
            scope: alloc::string::String::from("hip/gfx1201-llvm"),
            environment_generation: Some(1),
            artifact_type: TypeId::of::<u32>(),
            cache_key: KernelCacheKey {
                id,
                variant: 0,
                built_by: BuildStamp { hash: 1 },
            },
        }
    }

    #[test]
    fn publish_failure_propagates_error_to_waiting_peer() {
        let tracker = Arc::new(CompilationTracker::new());
        let CompilationClaim::Compile(mut active) = tracker.track(key(1)) else {
            panic!("first claim should compile");
        };
        let CompilationClaim::Wait(pending) = tracker.track(key(1)) else {
            panic!("second claim should wait");
        };

        let error = LaunchError::CompilationError(CompilationError::Generic {
            reason: alloc::string::String::from("boom"),
            backtrace: BackTrace::capture(),
        });
        active.publish_failure(error);
        assert!(active.is_published());
        assert!(matches!(
            pending.wait::<u32>(|v| Some(*v)),
            WaitOutcome::Failed(_)
        ));
    }

    #[test]
    fn abandon_wakes_waiting_peer_and_retires_once_on_drop() {
        let tracker = Arc::new(CompilationTracker::new());
        let CompilationClaim::Compile(mut active) = tracker.track(key(2)) else {
            panic!("first claim should compile");
        };
        let CompilationClaim::Wait(pending) = tracker.track(key(2)) else {
            panic!("second claim should wait");
        };

        active.abandon();
        assert!(active.is_published());
        assert_eq!(tracker.retired_count(), 1);
        assert!(matches!(
            pending.wait::<u32>(|v| Some(*v)),
            WaitOutcome::Abandoned
        ));

        drop(active);
        assert_eq!(tracker.retired_count(), 1);
    }

    #[test]
    fn dropping_unpublished_active_compilation_abandons_waiting_peers() {
        let tracker = Arc::new(CompilationTracker::new());
        let CompilationClaim::Compile(active) = tracker.track(key(11)) else {
            panic!("first claim should compile");
        };
        let CompilationClaim::Wait(pending) = tracker.track(key(11)) else {
            panic!("second claim should wait");
        };

        drop(active);
        assert!(matches!(
            pending.wait::<u32>(|v| Some(*v)),
            WaitOutcome::Abandoned
        ));
    }

    #[test]
    fn mark_stored_records_store_completion_for_waiting_peers() {
        let tracker = Arc::new(CompilationTracker::new());
        let CompilationClaim::Compile(mut active) = tracker.track(key(3)) else {
            panic!("first claim should compile");
        };
        let CompilationClaim::Wait(pending) = tracker.track(key(3)) else {
            panic!("second claim should wait");
        };

        active.publish_artifact(42u32);
        assert!(active.try_claim_store());
        active.mark_stored();
        drop(active);
        assert!(pending.is_stored());
        assert!(!pending.try_claim_store());
    }

    #[test]
    fn release_store_claim_hands_persistence_to_waiting_peer() {
        let tracker = Arc::new(CompilationTracker::new());
        let CompilationClaim::Compile(mut active) = tracker.track(key(4)) else {
            panic!("first claim should compile");
        };
        let CompilationClaim::Wait(pending) = tracker.track(key(4)) else {
            panic!("second claim should wait");
        };

        active.publish_artifact(42u32);
        assert!(active.try_claim_store());
        assert!(!pending.try_claim_store());
        active.release_store_claim();
        assert!(pending.try_claim_store());
        pending.mark_stored();
        assert!(pending.is_stored());
    }
}
