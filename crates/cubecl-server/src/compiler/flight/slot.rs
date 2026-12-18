//! Shared key, outcome, slot, and table primitives for in-flight kernel compilation.

use alloc::string::String;
use core::any::TypeId;

use crate::compiler::KernelCacheKey;
use crate::server::LaunchError;

#[cfg(multi_threading)]
use alloc::boxed::Box;
#[cfg(multi_threading)]
use alloc::sync::Arc;
#[cfg(multi_threading)]
use core::any::Any;
#[cfg(multi_threading)]
use core::sync::atomic::{AtomicU64, Ordering};
#[cfg(multi_threading)]
use cubecl_environment::collections::HashMap;
#[cfg(multi_threading)]
use std::sync::{Condvar, Mutex};

/// Identifies a kernel artifact across loaders sharing the same compilation target and
/// environment.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FlightKey {
    /// Target scope identifying hardware, backend, and compilation options.
    pub scope: String,
    /// Active environment generation when bound to a persistent store, or `None` when unbound.
    pub environment_generation: Option<u32>,
    /// Concrete artifact type, guaranteeing type-safe downcasts across loaders.
    pub artifact_type: TypeId,
    /// Stable cache key of the kernel id, variant, and executable build stamp.
    pub cache_key: KernelCacheKey,
}

/// Result observed by a follower waiting on another loader's in-flight compilation.
pub enum FlightOutcome<A> {
    /// The leader compiled a shareable artifact ready to load on this device.
    #[cfg_attr(
        not(multi_threading),
        allow(dead_code, reason = "constructed only when multi_threading is enabled")
    )]
    Ready(A),
    /// The leader failed to compile the kernel.
    #[cfg_attr(
        not(multi_threading),
        allow(dead_code, reason = "constructed only when multi_threading is enabled")
    )]
    Failed(LaunchError),
    /// The leader could not share its artifact or dropped before publishing; compile locally.
    Abandoned,
}

/// Synchronization cell holding one in-flight kernel's shared state.
#[cfg(multi_threading)]
pub struct FlightSlot {
    state: Mutex<FlightState>,
    changed: Condvar,
}

#[cfg(multi_threading)]
enum FlightState {
    InFlight,
    Ready(Box<dyn Any + Send>),
    Failed(LaunchError),
    Abandoned,
}

#[cfg(multi_threading)]
impl FlightSlot {
    /// A slot whose leader has not finished compiling yet.
    pub fn in_flight() -> Self {
        Self {
            state: Mutex::new(FlightState::InFlight),
            changed: Condvar::new(),
        }
    }

    /// Publishes a shareable artifact and wakes every waiting follower.
    pub fn publish_ready(&self, artifact: Box<dyn Any + Send>) {
        self.transition(FlightState::Ready(artifact));
    }

    /// Publishes a compilation error and wakes every waiting follower.
    pub fn publish_failed(&self, error: LaunchError) {
        self.transition(FlightState::Failed(error));
    }

    /// Marks the slot abandoned so waiting followers fall back to local compilation.
    pub fn publish_abandoned(&self) {
        self.transition(FlightState::Abandoned);
    }

    /// Waits until the leader publishes or abandons this slot, then clones the artifact via `share`.
    pub fn wait<A: Send + 'static>(&self, share: impl FnOnce(&A) -> Option<A>) -> FlightOutcome<A> {
        let mut state = self.state.lock().unwrap_or_else(|err| err.into_inner());
        while matches!(*state, FlightState::InFlight) {
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(|err| err.into_inner());
        }
        match &*state {
            FlightState::Ready(boxed) => extract_shared(boxed.as_ref(), share),
            FlightState::Failed(error) => FlightOutcome::Failed(error.clone()),
            FlightState::Abandoned => FlightOutcome::Abandoned,
            FlightState::InFlight => unreachable!("loop exits only once no longer in flight"),
        }
    }
}

#[cfg(multi_threading)]
impl FlightSlot {
    /// Transitions from `InFlight` to `next` once and wakes every waiter.
    fn transition(&self, next: FlightState) {
        let mut state = self.state.lock().unwrap_or_else(|err| err.into_inner());
        if !matches!(*state, FlightState::InFlight) {
            return;
        }
        *state = next;
        self.changed.notify_all();
    }
}

#[cfg(multi_threading)]
fn extract_shared<A: Send + 'static>(
    boxed: &(dyn Any + Send),
    share: impl FnOnce(&A) -> Option<A>,
) -> FlightOutcome<A> {
    let Some(artifact) = boxed.downcast_ref::<A>() else {
        return FlightOutcome::Abandoned;
    };
    match share(artifact) {
        Some(cloned) => FlightOutcome::Ready(cloned),
        None => FlightOutcome::Abandoned,
    }
}

/// Process-wide table of active and recently published in-flight compilations.
#[cfg(multi_threading)]
pub struct FlightTable {
    /// Keyed Usage: active and recently published compilation slots keyed by [`FlightKey`].
    active: Mutex<HashMap<FlightKey, Arc<FlightSlot>>>,
    retired_count: AtomicU64,
}

#[cfg(multi_threading)]
impl FlightTable {
    /// An empty table with no active flights.
    pub fn new() -> Self {
        Self {
            active: Mutex::new(HashMap::new()),
            retired_count: AtomicU64::new(0),
        }
    }

    /// Monotonic count of leader slots retired since creation, used to detect store writes that
    /// landed between a loader's cache lookup and its flight claim.
    pub fn retired_count(&self) -> u64 {
        self.retired_count.load(Ordering::Acquire)
    }

    /// Returns an existing slot for `key` to follow, or inserts and returns a fresh slot to lead.
    pub fn claim_or_join(&self, key: &FlightKey) -> (Arc<FlightSlot>, bool) {
        let mut active = self.active.lock().unwrap_or_else(|err| err.into_inner());
        if let Some(existing) = active.get(key) {
            return (Arc::clone(existing), false);
        }
        let slot = Arc::new(FlightSlot::in_flight());
        active.insert(key.clone(), Arc::clone(&slot));
        (slot, true)
    }

    /// Removes `key` if it still points to `slot`, advancing [`retired_count`](Self::retired_count).
    pub fn retire(&self, key: &FlightKey, slot: &Arc<FlightSlot>) {
        let mut active = self.active.lock().unwrap_or_else(|err| err.into_inner());
        let matches_slot = active
            .get(key)
            .is_some_and(|existing| Arc::ptr_eq(existing, slot));
        if !matches_slot {
            return;
        }
        active.remove(key);
        self.retired_count.fetch_add(1, Ordering::Release);
    }
}
