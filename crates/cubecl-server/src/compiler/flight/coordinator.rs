//! Coordinator assigning each concurrent kernel compilation to one leader and zero or more
//! followers.

use alloc::sync::Arc;
#[cfg(multi_threading)]
use core::sync::atomic::{AtomicU64, Ordering};
#[cfg(multi_threading)]
use cubecl_environment::collections::HashMap;
#[cfg(multi_threading)]
use std::sync::{LazyLock, Mutex, PoisonError};

use super::follower::FlightFollower;
use super::leader::FlightLeader;
use super::publisher::FlightKey;
#[cfg(multi_threading)]
use super::publisher::FlightPublisher;

/// Outcome of coordinating a kernel compilation with [`FlightCoordinator::coordinate`].
pub enum FlightClaim {
    /// This loader owns compilation of the kernel and must publish its result.
    Lead(FlightLeader),
    /// Another loader is already compiling the kernel; wait on this handle instead of compiling.
    #[cfg_attr(
        not(multi_threading),
        allow(dead_code, reason = "constructed only when multi_threading is enabled")
    )]
    Follow(FlightFollower),
}

/// Coordinates in-flight kernel compilations across loaders sharing a compilation target scope.
///
/// # Guarantees
///
/// For any [`FlightKey`], at most one active [`FlightLeader`] exists at a time; concurrent callers
/// receive a [`FlightFollower`] attached to that leader's publisher until the leader retires.
/// [`retired_count`](Self::retired_count) increases monotonically as leaders retire.
pub struct FlightCoordinator {
    /// Keyed Usage: active and recently published compilation publishers keyed by [`FlightKey`].
    #[cfg(multi_threading)]
    active: Mutex<HashMap<FlightKey, Arc<FlightPublisher>>>,
    #[cfg(multi_threading)]
    retired_count: AtomicU64,
}

impl FlightCoordinator {
    /// A standalone coordinator with no active flights.
    pub fn new() -> Self {
        Self {
            #[cfg(multi_threading)]
            active: Mutex::new(HashMap::new()),
            #[cfg(multi_threading)]
            retired_count: AtomicU64::new(0),
        }
    }

    /// The process-wide coordinator shared by every [`KernelLoader`](super::super::KernelLoader).
    pub fn global() -> Arc<Self> {
        #[cfg(multi_threading)]
        {
            static GLOBAL: LazyLock<Arc<FlightCoordinator>> =
                LazyLock::new(|| Arc::new(FlightCoordinator::new()));
            Arc::clone(&GLOBAL)
        }
        #[cfg(not(multi_threading))]
        {
            Arc::new(Self::new())
        }
    }

    /// Claims leadership of `key` if no loader is compiling it, or joins the active flight as a
    /// follower.
    pub fn coordinate(self: &Arc<Self>, key: FlightKey) -> FlightClaim {
        #[cfg(multi_threading)]
        {
            let (publisher, is_leader) = self.claim_or_join(&key);
            match is_leader {
                true => FlightClaim::Lead(FlightLeader::new(Arc::clone(self), key, publisher)),
                false => FlightClaim::Follow(FlightFollower::new(publisher)),
            }
        }
        #[cfg(not(multi_threading))]
        {
            let _ = key;
            FlightClaim::Lead(FlightLeader::new())
        }
    }

    /// Monotonic count of leader flights retired since creation, used to detect store writes that
    /// landed between a loader's cache lookup and its flight claim.
    pub fn retired_count(&self) -> u64 {
        #[cfg(multi_threading)]
        {
            self.retired_count.load(Ordering::Acquire)
        }
        #[cfg(not(multi_threading))]
        {
            0
        }
    }

    /// Removes `key` if it still points to `publisher`, advancing
    /// [`retired_count`](Self::retired_count).
    #[cfg(multi_threading)]
    pub fn retire(&self, key: &FlightKey, publisher: &Arc<FlightPublisher>) {
        let mut active = self.active.lock().unwrap_or_else(PoisonError::into_inner);
        let matches_slot = active
            .get(key)
            .is_some_and(|existing| Arc::ptr_eq(existing, publisher));
        if !matches_slot {
            return;
        }
        publisher.mark_retired();
        active.remove(key);
        self.retired_count.fetch_add(1, Ordering::Release);
    }
}

#[cfg(multi_threading)]
impl FlightCoordinator {
    /// Returns an existing publisher for `key` to follow, or inserts and returns a fresh one to
    /// lead.
    fn claim_or_join(&self, key: &FlightKey) -> (Arc<FlightPublisher>, bool) {
        let mut active = self.active.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(existing) = active.get(key) {
            return (Arc::clone(existing), false);
        }
        let publisher = Arc::new(FlightPublisher::in_flight());
        active.insert(key.clone(), Arc::clone(&publisher));
        (publisher, true)
    }
}

#[cfg(all(test, multi_threading))]
mod tests {
    use super::super::publisher::FlightOutcome;
    use super::*;
    use crate::compiler::KernelCacheKey;
    use core::any::TypeId;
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
    fn coordinate_assigns_one_leader_and_shares_published_artifact() {
        let coordinator = Arc::new(FlightCoordinator::new());
        let FlightClaim::Lead(mut leader) = coordinator.coordinate(key(7)) else {
            panic!("first claim should lead");
        };
        let FlightClaim::Follow(follower) = coordinator.coordinate(key(7)) else {
            panic!("second claim should follow");
        };

        leader.publish_artifact(99u32);
        assert!(matches!(
            follower.wait::<u32>(|v| Some(*v)),
            FlightOutcome::Ready(99)
        ));
    }

    #[test]
    fn dropping_leader_increments_retired_count() {
        let coordinator = Arc::new(FlightCoordinator::new());
        let FlightClaim::Lead(leader) = coordinator.coordinate(key(8)) else {
            panic!("first claim should lead");
        };
        assert_eq!(coordinator.retired_count(), 0);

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
    fn distinct_scopes_lead_independently() {
        let coordinator = Arc::new(FlightCoordinator::new());
        let first = key(1);
        let other_scope = FlightKey {
            scope: alloc::string::String::from("hip/gfx1100-llvm"),
            ..first.clone()
        };

        assert!(matches!(
            coordinator.coordinate(first),
            FlightClaim::Lead(_)
        ));
        assert!(matches!(
            coordinator.coordinate(other_scope),
            FlightClaim::Lead(_)
        ));
    }

    #[test]
    fn distinct_generations_lead_independently() {
        let coordinator = Arc::new(FlightCoordinator::new());
        let first = key(1);
        let other_gen = FlightKey {
            environment_generation: Some(2),
            ..first.clone()
        };

        assert!(matches!(
            coordinator.coordinate(first),
            FlightClaim::Lead(_)
        ));
        assert!(matches!(
            coordinator.coordinate(other_gen),
            FlightClaim::Lead(_)
        ));
    }

    #[test]
    fn global_returns_shared_coordinator() {
        assert!(Arc::ptr_eq(
            &FlightCoordinator::global(),
            &FlightCoordinator::global()
        ));
    }

    #[test]
    fn retire_ignores_mismatched_publisher() {
        let coordinator = Arc::new(FlightCoordinator::new());
        let flight_key = key(21);
        let FlightClaim::Lead(_active_leader) = coordinator.coordinate(flight_key.clone()) else {
            panic!("first claim should lead");
        };
        let unrelated = Arc::new(FlightPublisher::in_flight());

        coordinator.retire(&flight_key, &unrelated);
        assert_eq!(coordinator.retired_count(), 0);
        assert!(matches!(
            coordinator.coordinate(flight_key),
            FlightClaim::Follow(_)
        ));
    }
}
