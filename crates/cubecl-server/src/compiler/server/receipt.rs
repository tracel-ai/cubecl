//! Crate-private handle coordinating post-load persistence and active slot retirement.

use alloc::sync::Arc;
use cubecl_environment::persistence::StoreValue;

use super::{ActiveKernelKey, ActiveSourceKey, ScopeTracker};

/// Pure data state carried by [`CompilationReceipt`] describing what slot holds and persistence
/// payload a receipt tracks.
enum ReceiptState<A> {
    /// No active slot hold.
    Inert,
    /// Ready kernel carrying its optional unconfirmed persistence payload and slot holds.
    Ready {
        key: ActiveKernelKey,
        payload: Option<(Arc<A>, Option<Arc<str>>)>,
        source_hold: Option<(ActiveSourceKey, u64)>,
    },
    /// Deterministic reusable-source failure hold released once the batch settles so sibling
    /// kernels in the same batch do not re-run a failed finalization.
    SourceFailure {
        source_key: ActiveSourceKey,
        slot_id: u64,
    },
}

/// Handle confirming that a device loaded an artifact so it may be persisted at most once per
/// environment generation, and retiring its active slot holds when dropped.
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
    tracker: Option<Arc<ScopeTracker<A, S>>>,
    state: ReceiptState<A>,
}

impl<A, S> CompilationReceipt<A, S> {
    /// Creates an inert receipt for store hits or failures needing no slot hold.
    pub fn noop() -> Self {
        Self {
            tracker: None,
            state: ReceiptState::Inert,
        }
    }

    /// Creates an armed ready receipt bound to `key` in `tracker`, carrying optional reusable
    /// source text for persistence and an optional counted source-slot hold.
    pub fn new(
        tracker: Arc<ScopeTracker<A, S>>,
        key: ActiveKernelKey,
        artifact: Arc<A>,
        source: Option<Arc<str>>,
        source_hold: Option<(ActiveSourceKey, u64)>,
    ) -> Self {
        Self {
            tracker: Some(tracker),
            state: ReceiptState::Ready {
                key,
                payload: Some((artifact, source)),
                source_hold,
            },
        }
    }

    /// Creates a batch hold keeping a deterministic source failure visible until dropped.
    pub fn source_failure(
        tracker: Arc<ScopeTracker<A, S>>,
        source_key: ActiveSourceKey,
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

    /// Whether this receipt holds a reusable-source slot (either a ready shared-source hold or a
    /// deterministic source failure hold) that should stay live until the enclosing batch settles.
    pub fn holds_shared_source(&self) -> bool {
        matches!(
            self.state,
            ReceiptState::Ready {
                source_hold: Some(_),
                ..
            } | ReceiptState::SourceFailure { .. }
        )
    }

    /// Confirms that the artifact loaded on the device, persisting it immediately if this
    /// generation has not already persisted it. Slot retirement occurs when this receipt drops.
    pub fn confirm_loaded(&mut self, encode: impl FnOnce(&A) -> Option<S>) -> bool
    where
        A: Send + Sync + 'static,
        S: StoreValue + Send + Sync + 'static,
    {
        let Some(tracker) = self.tracker.as_ref() else {
            return false;
        };
        let ReceiptState::Ready { key, payload, .. } = &mut self.state else {
            return false;
        };
        let Some((artifact, source)) = payload.take() else {
            return false;
        };
        tracker.confirm_loaded(*key, artifact, source, encode)
    }
}

impl<A, S> Drop for CompilationReceipt<A, S> {
    fn drop(&mut self) {
        let Some(tracker) = self.tracker.take() else {
            return;
        };
        release_state(
            &tracker,
            core::mem::replace(&mut self.state, ReceiptState::Inert),
        );
    }
}

/// Releases the slot holds owned by `state` back to `tracker`.
fn release_state<A, S>(tracker: &ScopeTracker<A, S>, state: ReceiptState<A>) {
    match state {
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

#[cfg(test)]
mod tests {
    use super::super::super::{CompilationError, KernelCacheKey, PersistenceSpec};
    use super::super::ArtifactStorer;
    use super::*;
    use crate::id::KernelId;
    use crate::server::LaunchError;
    use alloc::string::String;
    use cubecl_common::hash::StableHasher;
    use cubecl_environment::environment::BuildStamp;
    use cubecl_environment::persistence::{CacheOption, Store, StoreOptions};

    struct Dummy;

    #[test]
    fn compilation_receipt_retires_unpersisted_slot_on_drop() {
        let tracker = Arc::new(ScopeTracker::<u32, ()>::new(ArtifactStorer::open(
            &PersistenceSpec::Disabled,
        )));
        let key = ActiveKernelKey {
            environment_generation: None,
            cache_key: KernelCacheKey::new(&KernelId::new::<Dummy>(), BuildStamp::current()),
        };

        let (r1, r2) = tracker.insert_ready_slot_for_test(key, Arc::new(7), 2);
        assert_eq!(tracker.active_slot_counts().kernel_count, 1);

        drop(r1);
        assert_eq!(
            tracker.active_slot_counts().kernel_count,
            1,
            "slot should stay alive while one receipt remains"
        );

        drop(r2);
        assert_eq!(
            tracker.active_slot_counts().kernel_count,
            0,
            "slot should retire once the last unpersisted receipt drops"
        );
    }

    #[test]
    fn compilation_receipt_noop_skips_confirmation() {
        let mut noop: CompilationReceipt<u32, u32> = CompilationReceipt::noop();
        assert!(!noop.confirm_loaded(|v| Some(*v)));
    }

    #[test]
    fn compilation_receipt_source_failure_skips_confirmation() {
        let tracker = Arc::new(ScopeTracker::<u32, u32>::new(ArtifactStorer::open(
            &PersistenceSpec::Disabled,
        )));
        let source_key = ActiveSourceKey {
            environment_generation: None,
            source_hash: StableHasher::hash_one(&"src"),
        };
        let mut failure = CompilationReceipt::source_failure(tracker, source_key, 1);
        assert!(!failure.confirm_loaded(|v| Some(*v)));
    }

    #[test]
    fn compilation_receipt_source_failure_releases_failed_source_slot_on_drop() {
        let tracker = Arc::new(ScopeTracker::<u32, u32>::new(ArtifactStorer::open(
            &PersistenceSpec::Disabled,
        )));
        let source_key = ActiveSourceKey {
            environment_generation: None,
            source_hash: StableHasher::hash_one(&"failed-src"),
        };
        let error = LaunchError::CompilationError(CompilationError::Generic {
            reason: String::from("deterministic failure"),
            backtrace: cubecl_environment::backtrace::BackTrace::capture(),
        });
        let mut failure = tracker.insert_failed_source_slot_for_test(source_key, error);
        assert_eq!(tracker.active_slot_counts().source_count, 1);
        assert!(!failure.confirm_loaded(|v| Some(*v)));

        drop(failure);
        assert_eq!(
            tracker.active_slot_counts().source_count,
            0,
            "failed source slot should retire once its batch hold receipt drops"
        );
    }

    #[test]
    fn compilation_receipt_confirm_loaded_persists_once_on_double_call() {
        let by_kernel = Store::new(StoreOptions::new().cache(CacheOption::Lazy));
        let storer = ArtifactStorer::with_stores(Some(by_kernel), None, BuildStamp::current());
        let tracker = Arc::new(ScopeTracker::<u32, u32>::new(storer));
        let key = ActiveKernelKey {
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
        assert_eq!(tracker.active_slot_counts().kernel_count, 0);
    }

    #[test]
    fn holds_shared_source_reflects_source_slot_ownership() {
        let tracker = Arc::new(ScopeTracker::<u32, u32>::new(ArtifactStorer::open(
            &PersistenceSpec::Disabled,
        )));
        let key = ActiveKernelKey {
            environment_generation: None,
            cache_key: KernelCacheKey::new(&KernelId::new::<Dummy>(), BuildStamp::current()),
        };
        let source_key = ActiveSourceKey {
            environment_generation: None,
            source_hash: StableHasher::hash_one(&"shared-src"),
        };

        let noop: CompilationReceipt<u32, u32> = CompilationReceipt::noop();
        assert!(!noop.holds_shared_source());

        let ready_no_source =
            CompilationReceipt::new(Arc::clone(&tracker), key, Arc::new(1), None, None);
        assert!(!ready_no_source.holds_shared_source());

        let ready_with_source = CompilationReceipt::new(
            Arc::clone(&tracker),
            key,
            Arc::new(1),
            Some(Arc::from("shared-src")),
            Some((source_key, 1)),
        );
        assert!(ready_with_source.holds_shared_source());

        let source_failure = CompilationReceipt::source_failure(tracker, source_key, 2);
        assert!(source_failure.holds_shared_source());
    }
}
