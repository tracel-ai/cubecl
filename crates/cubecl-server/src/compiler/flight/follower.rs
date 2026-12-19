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

    /// Whether the leader already retired without persisting the artifact to the compilation store.
    pub fn retired_without_storing(&self) -> bool {
        #[cfg(multi_threading)]
        {
            self.publisher.retired_without_storing()
        }
        #[cfg(not(multi_threading))]
        {
            false
        }
    }
}
