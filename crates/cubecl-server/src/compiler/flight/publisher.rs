//! Shared key, outcome, and single-shot publication cell for an in-flight kernel compilation.

use alloc::string::String;
use core::any::TypeId;

use crate::compiler::KernelCacheKey;
use crate::server::LaunchError;

#[cfg(multi_threading)]
use alloc::boxed::Box;
#[cfg(multi_threading)]
use core::any::Any;
#[cfg(multi_threading)]
use core::sync::atomic::{AtomicBool, Ordering};
#[cfg(multi_threading)]
use std::sync::{Condvar, Mutex, PoisonError};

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

/// Type-erased shareable artifact held inside an active [`FlightPublisher`].
#[cfg(multi_threading)]
struct SharedArtifact(Box<dyn Any + Send>);

#[cfg(multi_threading)]
impl SharedArtifact {
    fn new(artifact: Box<dyn Any + Send>) -> Self {
        Self(artifact)
    }

    fn downcast_ref<A: 'static>(&self) -> Option<&A> {
        self.0.downcast_ref::<A>()
    }
}

#[cfg(multi_threading)]
enum FlightState {
    InFlight,
    Ready(SharedArtifact),
    Failed(LaunchError),
    Abandoned,
}

/// Publishes one in-flight kernel compilation's outcome to waiting followers and tracks whether
/// the leader persisted it before retiring.
///
/// # Guarantees
///
/// At most one transition out of the in-flight state takes effect; later publish calls are
/// ignored. Calls to [`wait`](Self::wait) serialize `share` access so `!Sync` artifacts remain
/// sound to share.
#[cfg(multi_threading)]
pub struct FlightPublisher {
    state: Mutex<FlightState>,
    changed: Condvar,
    stored: AtomicBool,
    retired: AtomicBool,
}

#[cfg(multi_threading)]
impl FlightPublisher {
    /// A publisher whose leader has not finished compiling yet.
    pub fn in_flight() -> Self {
        Self {
            state: Mutex::new(FlightState::InFlight),
            changed: Condvar::new(),
            stored: AtomicBool::new(false),
            retired: AtomicBool::new(false),
        }
    }

    /// Publishes a shareable artifact and wakes every waiting follower.
    pub fn publish_ready(&self, artifact: Box<dyn Any + Send>) {
        self.transition(FlightState::Ready(SharedArtifact::new(artifact)));
    }

    /// Publishes a compilation error and wakes every waiting follower.
    pub fn publish_failed(&self, error: LaunchError) {
        self.transition(FlightState::Failed(error));
    }

    /// Marks the flight abandoned so waiting followers fall back to local compilation.
    pub fn publish_abandoned(&self) {
        self.transition(FlightState::Abandoned);
    }

    /// Records that the leader persisted its artifact into the compilation store.
    pub fn mark_stored(&self) {
        self.stored.store(true, Ordering::Release);
    }

    /// Records that the leader has retired from the coordinator table.
    pub fn mark_retired(&self) {
        self.retired.store(true, Ordering::Release);
    }

    /// Whether the leader already retired without persisting the artifact to the store.
    pub fn retired_without_storing(&self) -> bool {
        self.retired.load(Ordering::Acquire) && !self.stored.load(Ordering::Acquire)
    }

    /// Blocks until the leader publishes or abandons, then clones the artifact via `share`.
    pub fn wait<A: Send + 'static>(&self, share: impl FnOnce(&A) -> Option<A>) -> FlightOutcome<A> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        while matches!(*state, FlightState::InFlight) {
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        match &*state {
            FlightState::Ready(shared) => extract_shared(shared, share),
            FlightState::Failed(error) => FlightOutcome::Failed(error.clone()),
            FlightState::Abandoned => FlightOutcome::Abandoned,
            FlightState::InFlight => unreachable!("loop exits only once no longer in flight"),
        }
    }
}

#[cfg(multi_threading)]
impl FlightPublisher {
    /// Transitions from `InFlight` to `next` once and wakes every waiter.
    fn transition(&self, next: FlightState) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if !matches!(*state, FlightState::InFlight) {
            return;
        }
        *state = next;
        self.changed.notify_all();
    }
}

#[cfg(multi_threading)]
fn extract_shared<A: Send + 'static>(
    shared: &SharedArtifact,
    share: impl FnOnce(&A) -> Option<A>,
) -> FlightOutcome<A> {
    let Some(artifact) = shared.downcast_ref::<A>() else {
        return FlightOutcome::Abandoned;
    };
    match share(artifact) {
        Some(cloned) => FlightOutcome::Ready(cloned),
        None => FlightOutcome::Abandoned,
    }
}

#[cfg(all(test, multi_threading))]
mod tests {
    use super::*;

    #[test]
    fn second_publish_after_terminal_state_is_ignored() {
        let publisher = FlightPublisher::in_flight();
        publisher.publish_ready(Box::new(10u32));
        publisher.publish_abandoned();

        assert!(matches!(
            publisher.wait::<u32>(|v| Some(*v)),
            FlightOutcome::Ready(10)
        ));
    }

    #[test]
    fn wait_abandons_on_artifact_type_mismatch() {
        let publisher = FlightPublisher::in_flight();
        publisher.publish_ready(Box::new(10u32));

        assert!(matches!(
            publisher.wait::<u64>(|v| Some(*v)),
            FlightOutcome::Abandoned
        ));
    }

    #[test]
    fn wait_abandons_when_share_returns_none() {
        let publisher = FlightPublisher::in_flight();
        publisher.publish_ready(Box::new(10u32));

        assert!(matches!(
            publisher.wait::<u32>(|_| None),
            FlightOutcome::Abandoned
        ));
    }

    #[test]
    fn retired_without_storing_is_true_only_after_retire_without_store() {
        let unstored = FlightPublisher::in_flight();
        assert!(!unstored.retired_without_storing());
        unstored.mark_retired();
        assert!(unstored.retired_without_storing());

        let stored = FlightPublisher::in_flight();
        stored.mark_stored();
        stored.mark_retired();
        assert!(!stored.retired_without_storing());
    }
}
