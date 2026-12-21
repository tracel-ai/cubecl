//! Leader handle owning one claimed in-flight kernel compilation.

use crate::server::LaunchError;

#[cfg(multi_threading)]
use alloc::boxed::Box;
#[cfg(multi_threading)]
use alloc::sync::Arc;

#[cfg(multi_threading)]
use super::coordinator::FlightCoordinator;
#[cfg(multi_threading)]
use super::publisher::{FlightKey, FlightPublisher};

/// Handle held by the loader that claimed compilation of a kernel.
///
/// Publishes the compiled artifact or error as soon as compilation finishes so waiting peers wake
/// immediately, while keeping the entry registered until this handle drops (after the leader has
/// stored the artifact in the compilation store). Dropping without publishing marks the flight
/// abandoned so waiting peers compile locally instead of hanging.
pub struct FlightLeader {
    #[cfg(multi_threading)]
    registration: Option<(Arc<FlightCoordinator>, FlightKey)>,
    #[cfg(multi_threading)]
    publisher: Arc<FlightPublisher>,
    #[cfg(multi_threading)]
    published: bool,
}

#[cfg(multi_threading)]
impl FlightLeader {
    /// Owns leadership of `key` on `coordinator`, publishing through `publisher`.
    pub fn new(
        coordinator: Arc<FlightCoordinator>,
        key: FlightKey,
        publisher: Arc<FlightPublisher>,
    ) -> Self {
        Self {
            registration: Some((coordinator, key)),
            publisher,
            published: false,
        }
    }

    /// Whether an artifact, error, or abandonment has already been published on this handle.
    pub fn is_published(&self) -> bool {
        self.published
    }

    /// Publishes a shareable artifact to waiting followers.
    pub fn publish_artifact<A: Send + 'static>(&mut self, artifact: A) {
        self.publish_boxed(Box::new(artifact));
    }

    /// Publishes a compilation failure to waiting followers.
    pub fn publish_failure(&mut self, error: LaunchError) {
        self.publish_error(error);
    }

    /// Claims exclusive responsibility for persisting this flight's artifact into the store.
    pub fn try_claim_store(&self) -> bool {
        self.publisher.try_claim_store()
    }

    /// Records that this flight's artifact has been persisted into the compilation store.
    pub fn mark_stored(&self) {
        self.publisher.mark_stored();
    }

    /// Releases an unfinished store claim so another loader sharing this flight may persist it.
    pub fn release_store_claim(&self) {
        self.publisher.release_store_claim();
    }

    /// Abandons sharing and retires this entry immediately so followers fall back to local
    /// compilation.
    pub fn abandon(&mut self) {
        self.abandon_entry();
    }
}

#[cfg(not(multi_threading))]
impl FlightLeader {
    /// Creates a no-op leader handle for single-threaded targets.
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
impl FlightLeader {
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
        let Some((coordinator, key)) = self.registration.take() else {
            return;
        };
        coordinator.retire(&key, &self.publisher);
    }
}

#[cfg(multi_threading)]
impl Drop for FlightLeader {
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
    use super::super::coordinator::FlightClaim;
    use super::super::publisher::FlightOutcome;
    use super::*;
    use crate::compiler::{CompilationError, KernelCacheKey};
    use core::any::TypeId;
    use cubecl_environment::backtrace::BackTrace;
    use cubecl_environment::environment::BuildStamp;

    fn key(id: u128) -> FlightKey {
        FlightKey {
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
    fn publish_failure_propagates_error_to_follower() {
        let coordinator = Arc::new(FlightCoordinator::new());
        let FlightClaim::Lead(mut leader) = coordinator.coordinate(key(1)) else {
            panic!("first claim should lead");
        };
        let FlightClaim::Follow(follower) = coordinator.coordinate(key(1)) else {
            panic!("second claim should follow");
        };

        let error = LaunchError::CompilationError(CompilationError::Generic {
            reason: alloc::string::String::from("boom"),
            backtrace: BackTrace::capture(),
        });
        leader.publish_failure(error);
        assert!(leader.is_published());
        assert!(matches!(
            follower.wait::<u32>(|v| Some(*v)),
            FlightOutcome::Failed(_)
        ));
    }

    #[test]
    fn abandon_wakes_follower_and_retires_once_on_drop() {
        let coordinator = Arc::new(FlightCoordinator::new());
        let FlightClaim::Lead(mut leader) = coordinator.coordinate(key(2)) else {
            panic!("first claim should lead");
        };
        let FlightClaim::Follow(follower) = coordinator.coordinate(key(2)) else {
            panic!("second claim should follow");
        };

        leader.abandon();
        assert!(leader.is_published());
        assert_eq!(coordinator.retired_count(), 1);
        assert!(matches!(
            follower.wait::<u32>(|v| Some(*v)),
            FlightOutcome::Abandoned
        ));

        drop(leader);
        assert_eq!(coordinator.retired_count(), 1);
    }

    #[test]
    fn dropping_unpublished_leader_abandons_waiting_followers() {
        let coordinator = Arc::new(FlightCoordinator::new());
        let FlightClaim::Lead(leader) = coordinator.coordinate(key(11)) else {
            panic!("first claim should lead");
        };
        let FlightClaim::Follow(follower) = coordinator.coordinate(key(11)) else {
            panic!("second claim should follow");
        };

        drop(leader);
        assert!(matches!(
            follower.wait::<u32>(|v| Some(*v)),
            FlightOutcome::Abandoned
        ));
    }

    #[test]
    fn mark_stored_records_store_completion_for_followers() {
        let coordinator = Arc::new(FlightCoordinator::new());
        let FlightClaim::Lead(mut leader) = coordinator.coordinate(key(3)) else {
            panic!("first claim should lead");
        };
        let FlightClaim::Follow(follower) = coordinator.coordinate(key(3)) else {
            panic!("second claim should follow");
        };

        leader.publish_artifact(42u32);
        assert!(leader.try_claim_store());
        leader.mark_stored();
        drop(leader);
        assert!(follower.is_stored());
        assert!(!follower.try_claim_store());
    }

    #[test]
    fn release_store_claim_hands_persistence_to_follower() {
        let coordinator = Arc::new(FlightCoordinator::new());
        let FlightClaim::Lead(mut leader) = coordinator.coordinate(key(4)) else {
            panic!("first claim should lead");
        };
        let FlightClaim::Follow(follower) = coordinator.coordinate(key(4)) else {
            panic!("second claim should follow");
        };

        leader.publish_artifact(42u32);
        assert!(leader.try_claim_store());
        assert!(!follower.try_claim_store());
        leader.release_store_claim();
        assert!(follower.try_claim_store());
        follower.mark_stored();
        assert!(follower.is_stored());
    }
}
