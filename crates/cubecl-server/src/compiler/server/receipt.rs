//! Crate-private handle coordinating post-load persistence and in-flight slot retirement.

use alloc::sync::Arc;
use cubecl_environment::persistence::StoreValue;

use super::{InFlightKernelKey, InFlightSourceKey, ScopeTracker};

/// Pure data state carried by [`ReceiptConfirmer`] describing what slot holds and persistence
/// payload a receipt tracks.
enum ReceiptState<A> {
    /// No active slot hold.
    Inert,
    /// Ready kernel (and optional reusable-source text and counted source-slot hold) that may
    /// persist on confirmation and releases its slot holds on drop.
    Ready {
        key: InFlightKernelKey,
        artifact: Arc<A>,
        source: Option<Arc<str>>,
        source_hold: Option<(InFlightSourceKey, u64)>,
        confirmed: bool,
    },
    /// Deterministic reusable-source failure hold released once the batch settles so sibling
    /// kernels in the same batch do not re-run a failed finalization.
    SourceFailure {
        source_key: InFlightSourceKey,
        slot_id: u64,
    },
}

/// Behavior struct executing post-load persistence confirmation and in-flight slot release against
/// [`ScopeTracker`].
struct ReceiptConfirmer<A, S> {
    tracker: Option<Arc<ScopeTracker<A, S>>>,
    state: ReceiptState<A>,
}

impl<A, S> ReceiptConfirmer<A, S> {
    pub fn inert() -> Self {
        Self {
            tracker: None,
            state: ReceiptState::Inert,
        }
    }

    pub fn ready(
        tracker: Arc<ScopeTracker<A, S>>,
        key: InFlightKernelKey,
        artifact: Arc<A>,
        source: Option<Arc<str>>,
        source_hold: Option<(InFlightSourceKey, u64)>,
    ) -> Self {
        Self {
            tracker: Some(tracker),
            state: ReceiptState::Ready {
                key,
                artifact,
                source,
                source_hold,
                confirmed: false,
            },
        }
    }

    pub fn source_failure(
        tracker: Arc<ScopeTracker<A, S>>,
        source_key: InFlightSourceKey,
        slot_id: u64,
    ) -> Self {
        Self {
            tracker: Some(tracker),
            state: ReceiptState::SourceFailure {
                source_key,
                slot_id,
            },
        }
    }

    pub fn confirm(&mut self, encode: impl FnOnce(&A) -> Option<S>) -> bool
    where
        A: Send + Sync + 'static,
        S: StoreValue + Send + Sync + 'static,
    {
        let Some(tracker) = self.tracker.as_ref() else {
            return false;
        };
        let ReceiptState::Ready {
            key,
            artifact,
            source,
            confirmed,
            ..
        } = &mut self.state
        else {
            return false;
        };
        if *confirmed {
            return false;
        }
        *confirmed = true;
        tracker.confirm_loaded(*key, Arc::clone(artifact), source.clone(), encode)
    }

    pub fn release(&mut self) {
        let Some(tracker) = self.tracker.take() else {
            return;
        };
        match core::mem::replace(&mut self.state, ReceiptState::Inert) {
            ReceiptState::Inert => {}
            ReceiptState::Ready {
                key, source_hold, ..
            } => tracker.release_receipt(key, source_hold),
            ReceiptState::SourceFailure {
                source_key,
                slot_id,
            } => tracker.release_source_failure(source_key, slot_id),
        }
    }
}

/// Handle confirming that a device loaded an artifact so it may be persisted at most once per
/// environment generation, and retiring its in-flight slot holds when dropped.
///
/// # Assumptions
///
/// [`confirm_loaded`](Self::confirm_loaded) is called only after device loading succeeded and
/// spill refusal passed.
///
/// # Guarantees
///
/// - Persists at most once per `(KernelCacheKey, current_env_generation)` across all peers, and
///   persists again if the active environment generation switched since the artifact was produced.
/// - Dropping decrements the slot's active receipt count and retires the slot once no live
///   receipts remain.
pub struct CompilationReceipt<A, S> {
    confirmer: ReceiptConfirmer<A, S>,
}

impl<A, S> CompilationReceipt<A, S> {
    /// Creates an inert receipt for store hits or failures needing no slot hold.
    pub fn noop() -> Self {
        Self {
            confirmer: ReceiptConfirmer::inert(),
        }
    }

    /// Creates an armed ready receipt bound to `key` in `tracker`, carrying optional reusable
    /// source text for persistence and an optional counted source-slot hold.
    pub fn new(
        tracker: Arc<ScopeTracker<A, S>>,
        key: InFlightKernelKey,
        artifact: Arc<A>,
        source: Option<Arc<str>>,
        source_hold: Option<(InFlightSourceKey, u64)>,
    ) -> Self {
        Self {
            confirmer: ReceiptConfirmer::ready(tracker, key, artifact, source, source_hold),
        }
    }

    /// Creates a batch hold keeping a deterministic source failure visible until dropped.
    pub fn source_failure(
        tracker: Arc<ScopeTracker<A, S>>,
        source_key: InFlightSourceKey,
        slot_id: u64,
    ) -> Self {
        Self {
            confirmer: ReceiptConfirmer::source_failure(tracker, source_key, slot_id),
        }
    }

    /// Confirms that the artifact loaded on the device, persisting it immediately if this
    /// generation has not already persisted it. Slot retirement occurs when this receipt drops.
    pub fn confirm_loaded(&mut self, encode: impl FnOnce(&A) -> Option<S>) -> bool
    where
        A: Send + Sync + 'static,
        S: StoreValue + Send + Sync + 'static,
    {
        self.confirmer.confirm(encode)
    }
}

impl<A, S> Drop for CompilationReceipt<A, S> {
    fn drop(&mut self) {
        self.confirmer.release();
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{KernelCacheKey, PersistenceSpec};
    use super::super::ArtifactStorer;
    use super::*;
    use crate::id::KernelId;
    use cubecl_common::hash::StableHasher;
    use cubecl_environment::environment::BuildStamp;
    use cubecl_environment::persistence::{CacheOption, Store, StoreOptions};

    struct Dummy;

    #[test]
    fn compilation_receipt_retires_unpersisted_slot_on_drop() {
        let tracker = Arc::new(ScopeTracker::<u32, ()>::new(ArtifactStorer::open(
            &PersistenceSpec::Disabled,
        )));
        let key = InFlightKernelKey {
            environment_generation: None,
            cache_key: KernelCacheKey::new(&KernelId::new::<Dummy>(), BuildStamp::current()),
        };

        let (r1, r2) = tracker.insert_ready_slot_for_test(key, Arc::new(7), 2);
        assert_eq!(tracker.active_kernel_count(), 1);

        drop(r1);
        assert_eq!(
            tracker.active_kernel_count(),
            1,
            "slot should stay alive while one receipt remains"
        );

        drop(r2);
        assert_eq!(
            tracker.active_kernel_count(),
            0,
            "slot should retire once the last unpersisted receipt drops"
        );
    }

    #[test]
    fn compilation_receipt_noop_and_source_failure_skip_confirmation() {
        let mut noop: CompilationReceipt<u32, u32> = CompilationReceipt::noop();
        assert!(!noop.confirm_loaded(|v| Some(*v)));

        let tracker = Arc::new(ScopeTracker::<u32, u32>::new(ArtifactStorer::open(
            &PersistenceSpec::Disabled,
        )));
        let source_key = InFlightSourceKey {
            environment_generation: None,
            source_hash: StableHasher::hash_one(&"src"),
        };
        let mut failure = CompilationReceipt::source_failure(tracker, source_key, 1);
        assert!(!failure.confirm_loaded(|v| Some(*v)));
    }

    #[test]
    fn compilation_receipt_confirm_loaded_persists_once_on_double_call() {
        let by_kernel = Store::new(StoreOptions::new().cache(CacheOption::Lazy));
        let storer = ArtifactStorer::with_stores(Some(by_kernel), None, BuildStamp::current());
        let tracker = Arc::new(ScopeTracker::<u32, u32>::new(storer));
        let key = InFlightKernelKey {
            environment_generation: Some(cubecl_environment::environment::generation()),
            cache_key: KernelCacheKey::new(&KernelId::new::<Dummy>(), BuildStamp::current()),
        };

        let (mut r1, r2) = tracker.insert_ready_slot_for_test(key, Arc::new(42), 2);
        assert!(r1.confirm_loaded(|v| Some(*v)));
        assert!(
            !r1.confirm_loaded(|v| Some(*v)),
            "confirming the same receipt a second time should be a no-op"
        );
        drop(r1);
        drop(r2);
        assert_eq!(tracker.active_kernel_count(), 0);
    }
}
