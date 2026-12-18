//! Coordinator assigning each concurrent kernel compilation to one leader and zero or more
//! followers.

use super::follower::FlightFollower;
use super::leader::FlightLeader;
use super::slot::FlightKey;

#[cfg(multi_threading)]
use super::slot::FlightTable;
use alloc::sync::Arc;
#[cfg(multi_threading)]
use std::sync::LazyLock;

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
/// receive a [`FlightFollower`] attached to that leader's slot until the leader retires.
pub struct FlightCoordinator {
    #[cfg(multi_threading)]
    table: Arc<FlightTable>,
}

impl FlightCoordinator {
    /// A standalone coordinator with no active flights.
    pub fn new() -> Self {
        Self {
            #[cfg(multi_threading)]
            table: Arc::new(FlightTable::new()),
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
    pub fn coordinate(&self, key: FlightKey) -> FlightClaim {
        #[cfg(multi_threading)]
        {
            let (slot, is_leader) = self.table.claim_or_join(&key);
            match is_leader {
                true => FlightClaim::Lead(FlightLeader::new(Arc::clone(&self.table), key, slot)),
                false => FlightClaim::Follow(FlightFollower::new(slot)),
            }
        }
        #[cfg(not(multi_threading))]
        {
            let _ = key;
            FlightClaim::Lead(FlightLeader::new())
        }
    }

    /// Monotonic count of leader flights retired since creation.
    pub fn retired_count(&self) -> u64 {
        #[cfg(multi_threading)]
        {
            self.table.retired_count()
        }
        #[cfg(not(multi_threading))]
        {
            0
        }
    }
}

#[cfg(all(test, multi_threading))]
mod tests {
    use super::super::slot::FlightOutcome;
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
        let coordinator = FlightCoordinator::new();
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
    fn distinct_scopes_and_generations_lead_independently() {
        let coordinator = FlightCoordinator::new();
        let first = key(1);
        let other_scope = FlightKey {
            scope: alloc::string::String::from("hip/gfx1100-llvm"),
            ..first.clone()
        };
        let other_gen = FlightKey {
            environment_generation: Some(2),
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
        assert!(matches!(
            coordinator.coordinate(other_gen),
            FlightClaim::Lead(_)
        ));
    }
}
