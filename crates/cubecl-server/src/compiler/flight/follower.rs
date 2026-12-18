//! Follower handle waiting on another loader's in-flight kernel compilation.

use super::slot::FlightOutcome;

#[cfg(multi_threading)]
use alloc::sync::Arc;

#[cfg(multi_threading)]
use super::slot::FlightSlot;

/// Handle held by a loader waiting for another loader to finish compiling the same kernel.
pub struct FlightFollower {
    #[cfg(multi_threading)]
    slot: Arc<FlightSlot>,
}

impl FlightFollower {
    /// Creates a follower handle attached to `slot`.
    #[cfg(multi_threading)]
    pub fn new(slot: Arc<FlightSlot>) -> Self {
        Self { slot }
    }

    /// Blocks until the leader publishes or abandons the compilation, cloning a shareable artifact
    /// via `share`.
    pub fn wait<A: Send + 'static>(&self, share: impl FnOnce(&A) -> Option<A>) -> FlightOutcome<A> {
        #[cfg(multi_threading)]
        {
            self.slot.wait(share)
        }
        #[cfg(not(multi_threading))]
        {
            let _ = share;
            FlightOutcome::Abandoned
        }
    }
}
