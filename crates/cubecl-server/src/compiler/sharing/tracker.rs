//! Tracker assigning each concurrent kernel compilation to one compiling loader and zero or more
//! waiting peers.

use alloc::sync::Arc;
#[cfg(multi_threading)]
use core::sync::atomic::{AtomicU64, Ordering};
#[cfg(multi_threading)]
use cubecl_environment::collections::HashMap;
#[cfg(multi_threading)]
use std::sync::{LazyLock, Mutex, PoisonError};

use super::active::ActiveCompilation;
use super::pending::PendingCompilation;
use super::publisher::CompilationKey;
#[cfg(multi_threading)]
use super::publisher::CompilationPublisher;

/// Outcome of tracking a kernel compilation with [`CompilationTracker::track`].
pub enum CompilationClaim {
    /// This loader owns compilation of the kernel and must publish its result.
    Compile(ActiveCompilation),
    /// Another loader is already compiling the kernel; wait on this handle instead of compiling.
    #[cfg_attr(
        not(multi_threading),
        allow(dead_code, reason = "constructed only when multi_threading is enabled")
    )]
    Wait(PendingCompilation),
}

/// Tracks active kernel compilations across loaders sharing a compilation target scope.
///
/// # Guarantees
///
/// For any [`CompilationKey`], at most one [`ActiveCompilation`] exists at a time; concurrent
/// callers receive a [`PendingCompilation`] attached to that compilation's publisher until it
/// retires. [`retired_count`](Self::retired_count) increases monotonically as active compilations
/// retire.
pub struct CompilationTracker {
    /// Keyed Usage: active and recently published compilation publishers keyed by
    /// [`CompilationKey`].
    #[cfg(multi_threading)]
    active: Mutex<HashMap<CompilationKey, Arc<CompilationPublisher>>>,
    #[cfg(multi_threading)]
    retired_count: AtomicU64,
}

impl CompilationTracker {
    /// A standalone tracker with no active compilations.
    pub fn new() -> Self {
        Self {
            #[cfg(multi_threading)]
            active: Mutex::new(HashMap::new()),
            #[cfg(multi_threading)]
            retired_count: AtomicU64::new(0),
        }
    }

    /// The process-wide tracker shared by every [`KernelLoader`](super::super::KernelLoader).
    pub fn global() -> Arc<Self> {
        #[cfg(multi_threading)]
        {
            static GLOBAL: LazyLock<Arc<CompilationTracker>> =
                LazyLock::new(|| Arc::new(CompilationTracker::new()));
            Arc::clone(&GLOBAL)
        }
        #[cfg(not(multi_threading))]
        {
            Arc::new(Self::new())
        }
    }

    /// Claims compilation of `key` if no loader is compiling it, or attaches to the active
    /// compilation to wait for its result.
    pub fn track(self: &Arc<Self>, key: CompilationKey) -> CompilationClaim {
        #[cfg(multi_threading)]
        {
            let (publisher, owns_compilation) = self.claim_or_join(&key);
            match owns_compilation {
                true => CompilationClaim::Compile(ActiveCompilation::new(
                    Arc::clone(self),
                    key,
                    publisher,
                )),
                false => CompilationClaim::Wait(PendingCompilation::new(publisher)),
            }
        }
        #[cfg(not(multi_threading))]
        {
            let _ = key;
            CompilationClaim::Compile(ActiveCompilation::new())
        }
    }

    /// Monotonic count of active compilations retired since creation, used to detect store writes
    /// that landed between a loader's cache lookup and its tracking claim.
    pub fn retired_count(&self) -> u64 {
        #[cfg(multi_threading)]
        {
            self.retired_count.load(Ordering::Acquire)
        }
        #[cfg(not(multi_threading))]
        {
            0
        }
    }

    /// Removes `key` if it still points to `publisher`, advancing
    /// [`retired_count`](Self::retired_count).
    #[cfg(multi_threading)]
    pub fn retire(&self, key: &CompilationKey, publisher: &Arc<CompilationPublisher>) {
        let mut active = self.active.lock().unwrap_or_else(PoisonError::into_inner);
        let matches_slot = active
            .get(key)
            .is_some_and(|existing| Arc::ptr_eq(existing, publisher));
        if !matches_slot {
            return;
        }
        active.remove(key);
        self.retired_count.fetch_add(1, Ordering::Release);
    }
}

#[cfg(multi_threading)]
impl CompilationTracker {
    /// Returns an existing publisher for `key` to wait on, or inserts and returns a fresh one to
    /// compile.
    fn claim_or_join(&self, key: &CompilationKey) -> (Arc<CompilationPublisher>, bool) {
        let mut active = self.active.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(existing) = active.get(key) {
            return (Arc::clone(existing), false);
        }
        let publisher = Arc::new(CompilationPublisher::new());
        active.insert(key.clone(), Arc::clone(&publisher));
        (publisher, true)
    }
}

#[cfg(all(test, multi_threading))]
mod tests {
    use super::super::publisher::WaitOutcome;
    use super::*;
    use crate::compiler::KernelCacheKey;
    use core::any::TypeId;
    use cubecl_environment::environment::BuildStamp;

    fn key(id: u128) -> CompilationKey {
        CompilationKey {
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
    fn track_assigns_one_compiler_and_shares_published_artifact() {
        let tracker = Arc::new(CompilationTracker::new());
        let CompilationClaim::Compile(mut active) = tracker.track(key(7)) else {
            panic!("first claim should compile");
        };
        let CompilationClaim::Wait(pending) = tracker.track(key(7)) else {
            panic!("second claim should wait");
        };

        active.publish_artifact(99u32);
        assert!(matches!(
            pending.wait::<u32>(|v| Some(*v)),
            WaitOutcome::Ready(99)
        ));
    }

    #[test]
    fn dropping_active_compilation_increments_retired_count() {
        let tracker = Arc::new(CompilationTracker::new());
        let CompilationClaim::Compile(active) = tracker.track(key(8)) else {
            panic!("first claim should compile");
        };
        assert_eq!(tracker.retired_count(), 0);

        drop(active);
        assert_eq!(tracker.retired_count(), 1);
    }

    #[test]
    fn distinct_scopes_compile_independently() {
        let tracker = Arc::new(CompilationTracker::new());
        let first = key(1);
        let other_scope = CompilationKey {
            scope: alloc::string::String::from("hip/gfx1100-llvm"),
            ..first.clone()
        };

        assert!(matches!(tracker.track(first), CompilationClaim::Compile(_)));
        assert!(matches!(
            tracker.track(other_scope),
            CompilationClaim::Compile(_)
        ));
    }

    #[test]
    fn distinct_generations_compile_independently() {
        let tracker = Arc::new(CompilationTracker::new());
        let first = key(1);
        let other_gen = CompilationKey {
            environment_generation: Some(2),
            ..first.clone()
        };

        assert!(matches!(tracker.track(first), CompilationClaim::Compile(_)));
        assert!(matches!(
            tracker.track(other_gen),
            CompilationClaim::Compile(_)
        ));
    }

    #[test]
    fn global_returns_shared_tracker() {
        assert!(Arc::ptr_eq(
            &CompilationTracker::global(),
            &CompilationTracker::global()
        ));
    }

    #[test]
    fn retire_ignores_mismatched_publisher() {
        let tracker = Arc::new(CompilationTracker::new());
        let compilation_key = key(21);
        let CompilationClaim::Compile(_active) = tracker.track(compilation_key.clone()) else {
            panic!("first claim should compile");
        };
        let unrelated = Arc::new(CompilationPublisher::new());

        tracker.retire(&compilation_key, &unrelated);
        assert_eq!(tracker.retired_count(), 0);
        assert!(matches!(
            tracker.track(compilation_key),
            CompilationClaim::Wait(_)
        ));
    }
}
