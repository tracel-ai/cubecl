//! Follower handle waiting on another loader's in-flight kernel compilation.

use super::publisher::FlightOutcome;

#[cfg(multi_threading)]
use alloc::sync::Arc;

#[cfg(multi_threading)]
use super::publisher::FlightPublisher;

/// Handle held by a loader waiting for another loader to finish compiling the same kernel.
pub struct FlightFollower {
    #[cfg(multi_threading)]
    publisher: Arc<FlightPublisher>,
}

impl FlightFollower {
    /// Attaches to an in-flight leader's publisher so [`wait`](Self::wait) observes its outcome.
    #[cfg(multi_threading)]
    pub fn new(publisher: Arc<FlightPublisher>) -> Self {
        Self { publisher }
    }

    /// Blocks until the leader publishes or abandons the compilation, cloning a shareable artifact
    /// via `share`.
    ///
    /// # Assumptions
    ///
    /// `share` is non-reentrant with respect to the underlying flight publisher.
    pub fn wait<A: Send + 'static>(&self, share: impl FnOnce(&A) -> Option<A>) -> FlightOutcome<A> {
        #[cfg(multi_threading)]
        {
            self.publisher.wait(share)
        }
        #[cfg(not(multi_threading))]
        {
            let _ = share;
            FlightOutcome::Abandoned
        }
    }

    /// Claims exclusive responsibility for persisting this flight's artifact into the store.
    pub fn try_claim_store(&self) -> bool {
        #[cfg(multi_threading)]
        {
            self.publisher.try_claim_store()
        }
        #[cfg(not(multi_threading))]
        {
            false
        }
    }

    /// Records that this flight's artifact has been persisted into the compilation store.
    pub fn mark_stored(&self) {
        #[cfg(multi_threading)]
        {
            self.publisher.mark_stored();
        }
    }

    /// Releases an unfinished store claim so another loader sharing this flight may persist it.
    pub fn release_store_claim(&self) {
        #[cfg(multi_threading)]
        {
            self.publisher.release_store_claim();
        }
    }

    /// Whether this flight's artifact has already been persisted into the compilation store.
    #[cfg(test)]
    pub fn is_stored(&self) -> bool {
        #[cfg(multi_threading)]
        {
            self.publisher.is_stored()
        }
        #[cfg(not(multi_threading))]
        {
            false
        }
    }
}
