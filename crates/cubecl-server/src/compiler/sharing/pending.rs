//! Handle waiting on another loader's active kernel compilation.

use super::publisher::WaitOutcome;

#[cfg(multi_threading)]
use alloc::sync::Arc;

#[cfg(multi_threading)]
use super::publisher::CompilationPublisher;

/// Handle held by a loader waiting for another loader to finish compiling the same kernel.
pub struct PendingCompilation {
    #[cfg(multi_threading)]
    publisher: Arc<CompilationPublisher>,
}

impl PendingCompilation {
    /// Attaches to an active compilation's publisher so [`wait`](Self::wait) observes its outcome.
    #[cfg(multi_threading)]
    pub fn new(publisher: Arc<CompilationPublisher>) -> Self {
        Self { publisher }
    }

    /// Blocks until the compiling loader publishes or abandons the compilation, cloning a
    /// shareable artifact via `share`.
    ///
    /// # Assumptions
    ///
    /// `share` is non-reentrant with respect to the underlying compilation publisher.
    pub fn wait<A: Send + 'static>(&self, share: impl FnOnce(&A) -> Option<A>) -> WaitOutcome<A> {
        #[cfg(multi_threading)]
        {
            self.publisher.wait(share)
        }
        #[cfg(not(multi_threading))]
        {
            let _ = share;
            WaitOutcome::Abandoned
        }
    }

    /// Claims exclusive responsibility for persisting this compilation's artifact into the store.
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

    /// Records that this compilation's artifact has been persisted into the compilation store.
    pub fn mark_stored(&self) {
        #[cfg(multi_threading)]
        {
            self.publisher.mark_stored();
        }
    }

    /// Releases an unfinished store claim so another loader sharing this compilation may persist
    /// it.
    pub fn release_store_claim(&self) {
        #[cfg(multi_threading)]
        {
            self.publisher.release_store_claim();
        }
    }

    /// Whether this compilation's artifact has already been persisted into the compilation store.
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
