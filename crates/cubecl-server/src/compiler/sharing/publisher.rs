//! Shared key, wait outcome, and single-shot publication cell for a shared kernel compilation.

use alloc::string::String;
use core::any::TypeId;

use crate::compiler::KernelCacheKey;
use crate::server::LaunchError;

#[cfg(multi_threading)]
use alloc::boxed::Box;
#[cfg(multi_threading)]
use core::any::Any;
#[cfg(multi_threading)]
use core::sync::atomic::{AtomicU8, Ordering};
#[cfg(multi_threading)]
use std::sync::{Condvar, Mutex, PoisonError};

/// Identifies a kernel artifact across loaders sharing the same compilation target and
/// environment.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CompilationKey {
    /// Target scope identifying hardware, backend, and compilation options.
    pub scope: String,
    /// Active environment generation when bound to a persistent store, or `None` when unbound.
    pub environment_generation: Option<u32>,
    /// Concrete artifact type, guaranteeing type-safe downcasts across loaders.
    pub artifact_type: TypeId,
    /// Stable cache key of the kernel id, variant, and executable build stamp.
    pub cache_key: KernelCacheKey,
}

/// Result observed by a loader waiting on another loader's active compilation.
pub enum WaitOutcome<A> {
    /// The compiling loader produced a shareable artifact ready to load on this device.
    #[cfg_attr(
        not(multi_threading),
        allow(dead_code, reason = "constructed only when multi_threading is enabled")
    )]
    Ready(A),
    /// The compiling loader failed to compile the kernel.
    #[cfg_attr(
        not(multi_threading),
        allow(dead_code, reason = "constructed only when multi_threading is enabled")
    )]
    Failed(LaunchError),
    /// The compiling loader could not share its artifact or dropped before publishing; compile
    /// locally.
    Abandoned,
}

/// Type-erased shareable artifact held inside an active [`CompilationPublisher`].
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
enum PublicationState {
    Compiling,
    Ready(SharedArtifact),
    Failed(LaunchError),
    Abandoned,
}

#[cfg(multi_threading)]
const STORE_PENDING: u8 = 0;
#[cfg(multi_threading)]
const STORE_CLAIMED: u8 = 1;
#[cfg(multi_threading)]
const STORE_DONE: u8 = 2;

/// Publishes one active kernel compilation's outcome to waiting peers and coordinates
/// single-writer persistence into the compilation store.
///
/// # Guarantees
///
/// At most one transition out of the compiling state takes effect; later publish calls are
/// ignored. Calls to [`wait`](Self::wait) serialize `share` access so `!Sync` artifacts remain
/// sound to share. At most one caller holds the store claim at any time until it is released or
/// marked stored.
#[cfg(multi_threading)]
pub struct CompilationPublisher {
    state: Mutex<PublicationState>,
    changed: Condvar,
    store_state: AtomicU8,
}

#[cfg(multi_threading)]
impl CompilationPublisher {
    /// A publisher whose compilation has not finished yet.
    pub fn new() -> Self {
        Self {
            state: Mutex::new(PublicationState::Compiling),
            changed: Condvar::new(),
            store_state: AtomicU8::new(STORE_PENDING),
        }
    }

    /// Publishes a shareable artifact and wakes every waiting peer.
    pub fn publish_ready(&self, artifact: Box<dyn Any + Send>) {
        self.transition(PublicationState::Ready(SharedArtifact::new(artifact)));
    }

    /// Publishes a compilation error and wakes every waiting peer.
    pub fn publish_failed(&self, error: LaunchError) {
        self.transition(PublicationState::Failed(error));
    }

    /// Marks the compilation abandoned so waiting peers fall back to local compilation.
    pub fn publish_abandoned(&self) {
        self.transition(PublicationState::Abandoned);
    }

    /// Claims exclusive responsibility for persisting this compilation's artifact into the store.
    pub fn try_claim_store(&self) -> bool {
        self.store_state
            .compare_exchange(
                STORE_PENDING,
                STORE_CLAIMED,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
    }

    /// Records that this compilation's artifact has been persisted into the compilation store.
    pub fn mark_stored(&self) {
        self.store_state.store(STORE_DONE, Ordering::Release);
    }

    /// Releases an unfinished store claim so another loader sharing this compilation may persist
    /// it.
    pub fn release_store_claim(&self) {
        let _ = self.store_state.compare_exchange(
            STORE_CLAIMED,
            STORE_PENDING,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }

    /// Whether this compilation's artifact has already been persisted into the compilation store.
    #[cfg(test)]
    pub fn is_stored(&self) -> bool {
        self.store_state.load(Ordering::Acquire) == STORE_DONE
    }

    /// Blocks until the compiling loader publishes or abandons, then clones the artifact via
    /// `share`.
    ///
    /// # Assumptions
    ///
    /// `share` is non-reentrant with respect to this publisher.
    pub fn wait<A: Send + 'static>(&self, share: impl FnOnce(&A) -> Option<A>) -> WaitOutcome<A> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        while matches!(*state, PublicationState::Compiling) {
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        match &*state {
            PublicationState::Ready(shared) => extract_shared(shared, share),
            PublicationState::Failed(error) => WaitOutcome::Failed(error.clone()),
            PublicationState::Abandoned => WaitOutcome::Abandoned,
            PublicationState::Compiling => unreachable!("loop exits only once no longer compiling"),
        }
    }
}

#[cfg(multi_threading)]
impl CompilationPublisher {
    /// Transitions from `Compiling` to `next` once and wakes every waiter.
    fn transition(&self, next: PublicationState) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if !matches!(*state, PublicationState::Compiling) {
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
) -> WaitOutcome<A> {
    let Some(artifact) = shared.downcast_ref::<A>() else {
        return WaitOutcome::Abandoned;
    };
    match share(artifact) {
        Some(cloned) => WaitOutcome::Ready(cloned),
        None => WaitOutcome::Abandoned,
    }
}

#[cfg(all(test, multi_threading))]
mod tests {
    use super::*;

    #[test]
    fn second_publish_after_terminal_state_is_ignored() {
        let publisher = CompilationPublisher::new();
        publisher.publish_ready(Box::new(10u32));
        publisher.publish_abandoned();

        assert!(matches!(
            publisher.wait::<u32>(|v| Some(*v)),
            WaitOutcome::Ready(10)
        ));
    }

    #[test]
    fn wait_abandons_on_artifact_type_mismatch() {
        let publisher = CompilationPublisher::new();
        publisher.publish_ready(Box::new(10u32));

        assert!(matches!(
            publisher.wait::<u64>(|v| Some(*v)),
            WaitOutcome::Abandoned
        ));
    }

    #[test]
    fn wait_abandons_when_share_returns_none() {
        let publisher = CompilationPublisher::new();
        publisher.publish_ready(Box::new(10u32));

        assert!(matches!(
            publisher.wait::<u32>(|_| None),
            WaitOutcome::Abandoned
        ));
    }

    #[test]
    fn publish_failed_returns_error_to_waiter() {
        let publisher = CompilationPublisher::new();
        publisher.publish_failed(LaunchError::Unknown {
            reason: alloc::string::String::from("failed"),
            backtrace: cubecl_environment::backtrace::BackTrace::capture(),
        });

        assert!(matches!(
            publisher.wait::<u32>(|v| Some(*v)),
            WaitOutcome::Failed(LaunchError::Unknown { .. })
        ));
    }

    #[test]
    fn publish_abandoned_returns_abandoned_to_waiter() {
        let publisher = CompilationPublisher::new();
        publisher.publish_abandoned();

        assert!(matches!(
            publisher.wait::<u32>(|v| Some(*v)),
            WaitOutcome::Abandoned
        ));
    }

    #[test]
    fn try_claim_store_grants_only_first_claimer() {
        let publisher = CompilationPublisher::new();
        assert!(publisher.try_claim_store());
        assert!(!publisher.try_claim_store());
        assert!(!publisher.is_stored());
    }

    #[test]
    fn release_store_claim_allows_another_claimer() {
        let publisher = CompilationPublisher::new();
        assert!(publisher.try_claim_store());
        publisher.release_store_claim();
        assert!(publisher.try_claim_store());
    }

    #[test]
    fn mark_stored_sets_is_stored_and_blocks_claims() {
        let publisher = CompilationPublisher::new();
        assert!(publisher.try_claim_store());
        publisher.mark_stored();
        assert!(publisher.is_stored());
        assert!(!publisher.try_claim_store());
    }

    #[test]
    fn release_store_claim_does_not_clear_stored_state() {
        let publisher = CompilationPublisher::new();
        publisher.mark_stored();
        publisher.release_store_claim();
        assert!(publisher.is_stored());
        assert!(!publisher.try_claim_store());
    }
}
