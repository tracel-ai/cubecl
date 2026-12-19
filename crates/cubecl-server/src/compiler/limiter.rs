//! Process-wide concurrency limit for parallel kernel compilation.
//!
//! Each device runs its own [`KernelLoader`](super::KernelLoader), so several devices entering
//! batch compilation at once would otherwise each spawn `parallelism` worker threads and
//! oversubscribe the host's CPU cores. [`CompilationLimiter`] caps the number of active compiler
//! invocations across every loader sharing it.

use alloc::sync::Arc;
#[cfg(multi_threading)]
use core::num::NonZeroUsize;
#[cfg(multi_threading)]
use std::sync::{Condvar, LazyLock, Mutex, PoisonError};

/// Caps how many kernel compilations run concurrently across all loaders sharing it.
///
/// # Guarantees
///
/// For any call to [`limit`](Self::limit), `work` enters only while fewer than
/// `max_concurrency.max(1)` closures are active across all callers sharing this limiter. A
/// panicking closure still releases its slot so waiting threads make progress.
#[derive(Debug)]
pub struct CompilationLimiter {
    #[cfg(multi_threading)]
    active_count: Mutex<usize>,
    #[cfg(multi_threading)]
    released: Condvar,
}

impl CompilationLimiter {
    /// A standalone limiter with zero active compilations.
    pub fn new() -> Self {
        Self {
            #[cfg(multi_threading)]
            active_count: Mutex::new(0),
            #[cfg(multi_threading)]
            released: Condvar::new(),
        }
    }

    /// The process-wide limiter shared by every [`KernelLoader`](super::KernelLoader).
    pub fn global() -> Arc<Self> {
        #[cfg(multi_threading)]
        {
            static GLOBAL: LazyLock<Arc<CompilationLimiter>> =
                LazyLock::new(|| Arc::new(CompilationLimiter::new()));
            Arc::clone(&GLOBAL)
        }
        #[cfg(not(multi_threading))]
        {
            Arc::new(Self::new())
        }
    }

    /// Runs `work` once fewer than `max_concurrency.max(1)` compilations are active, releasing the
    /// slot when `work` returns or unwinds.
    ///
    /// # Assumptions
    ///
    /// `work` is non-reentrant with respect to this limiter and runs independently of any thread
    /// waiting to acquire a permit from it.
    pub fn limit<R>(&self, max_concurrency: usize, work: impl FnOnce() -> R) -> R {
        #[cfg(multi_threading)]
        {
            let cap = NonZeroUsize::new(max_concurrency).unwrap_or(NonZeroUsize::MIN);
            let _guard = self.acquire(cap);
            work()
        }
        #[cfg(not(multi_threading))]
        {
            let _ = max_concurrency;
            work()
        }
    }
}

#[cfg(multi_threading)]
impl CompilationLimiter {
    /// Blocks until fewer than `cap` slots are held, then claims one until the guard drops.
    fn acquire(&self, cap: NonZeroUsize) -> PermitGuard<'_> {
        let limit = cap.get();
        let mut active = self
            .active_count
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        while *active >= limit {
            active = self
                .released
                .wait(active)
                .unwrap_or_else(PoisonError::into_inner);
        }
        *active += 1;
        PermitGuard(self)
    }

    /// Releases one acquired slot and wakes waiting threads.
    ///
    /// # Assumptions
    ///
    /// At least one slot is currently active.
    fn release(&self) {
        let mut active = self
            .active_count
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        debug_assert!(
            *active >= 1,
            "release should only run for an acquired permit"
        );
        *active -= 1;
        // Wake all waiters because callers may wait on different concurrency caps; waking only a
        // lower-cap waiter could leave a higher-cap waiter blocked despite available capacity.
        self.released.notify_all();
    }
}

#[cfg(multi_threading)]
struct PermitGuard<'a>(&'a CompilationLimiter);

#[cfg(multi_threading)]
impl Drop for PermitGuard<'_> {
    fn drop(&mut self) {
        self.0.release();
    }
}

#[cfg(all(test, multi_threading))]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Barrier;
    use std::time::Duration;

    #[test]
    fn limit_caps_concurrent_executions_across_threads() {
        let limiter = Arc::new(CompilationLimiter::new());
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let cap = 2usize;

        std::thread::scope(|scope| {
            for _ in 0..8 {
                let limiter = Arc::clone(&limiter);
                let active = Arc::clone(&active);
                let peak = Arc::clone(&peak);
                scope.spawn(move || {
                    limiter.limit(cap, || {
                        let now = active.fetch_add(1, Ordering::SeqCst) + 1;
                        peak.fetch_max(now, Ordering::SeqCst);
                        std::thread::sleep(Duration::from_millis(20));
                        active.fetch_sub(1, Ordering::SeqCst);
                    });
                });
            }
        });

        assert_eq!(active.load(Ordering::SeqCst), 0);
        assert!(
            peak.load(Ordering::SeqCst) <= cap,
            "peak concurrency {} exceeded cap {cap}",
            peak.load(Ordering::SeqCst)
        );
    }

    #[test]
    fn limit_releases_slot_after_panic() {
        let limiter = CompilationLimiter::new();
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            limiter.limit(1, || -> () {
                panic!("simulated failure");
            });
        }));
        assert!(panicked.is_err());

        let result = limiter.limit(1, || 42usize);
        assert_eq!(result, 42);
    }

    #[test]
    fn limit_clamps_zero_concurrency_to_one() {
        let limiter = CompilationLimiter::new();
        let result = limiter.limit(0, || 7usize);
        assert_eq!(result, 7);
    }

    #[test]
    fn global_returns_shared_limiter() {
        assert!(Arc::ptr_eq(
            &CompilationLimiter::global(),
            &CompilationLimiter::global()
        ));
    }

    #[test]
    fn release_wakes_higher_cap_waiter_past_lower_cap_waiter() {
        let limiter = Arc::new(CompilationLimiter::new());
        let two_held = Arc::new(Barrier::new(3));
        let release_first = Arc::new(Barrier::new(2));
        let high_cap_entered = Arc::new(Barrier::new(2));
        let release_second = Arc::new(AtomicBool::new(false));

        std::thread::scope(|scope| {
            // Holder 1 & 2 fill active_count to 2 under cap 2.
            let h1 = {
                let limiter = Arc::clone(&limiter);
                let two_held = Arc::clone(&two_held);
                let release_first = Arc::clone(&release_first);
                scope.spawn(move || {
                    limiter.limit(2, || {
                        two_held.wait();
                        release_first.wait();
                    });
                })
            };
            let h2 = {
                let limiter = Arc::clone(&limiter);
                let two_held = Arc::clone(&two_held);
                let release_second = Arc::clone(&release_second);
                scope.spawn(move || {
                    limiter.limit(2, || {
                        two_held.wait();
                        while !release_second.load(Ordering::Acquire) {
                            std::thread::sleep(Duration::from_millis(5));
                        }
                    });
                })
            };

            two_held.wait();

            // Low-cap waiter (cap 1) blocks while active == 2 (and stays blocked at active == 1).
            let low_cap = {
                let limiter = Arc::clone(&limiter);
                scope.spawn(move || limiter.limit(1, || 1usize))
            };
            // High-cap waiter (cap 2) blocks while active == 2, then must wake at active == 1.
            let high_cap = {
                let limiter = Arc::clone(&limiter);
                let high_cap_entered = Arc::clone(&high_cap_entered);
                scope.spawn(move || {
                    limiter.limit(2, || {
                        high_cap_entered.wait();
                        2usize
                    })
                })
            };

            // Give both waiters a moment to enter the condvar wait queue, then release Holder 1.
            std::thread::sleep(Duration::from_millis(20));
            release_first.wait();
            h1.join().expect("holder 1 should not panic");

            // High-cap waiter must make progress while Holder 2 still holds a slot (active == 1).
            high_cap_entered.wait();
            assert_eq!(
                high_cap.join().expect("high-cap waiter should not panic"),
                2
            );

            release_second.store(true, Ordering::Release);
            h2.join().expect("holder 2 should not panic");
            assert_eq!(low_cap.join().expect("low-cap waiter should not panic"), 1);
        });
    }
}
