//! Process-wide concurrency limit for parallel kernel compilation.
//!
//! Each device runs its own [`KernelLoader`](super::KernelLoader), so several devices entering
//! batch compilation at once would otherwise each spawn `parallelism` worker threads and
//! oversubscribe the host's CPU cores. [`CompilationLimiter`] caps the number of active compiler
//! invocations across every loader sharing it.

use alloc::sync::Arc;
#[cfg(multi_threading)]
use std::sync::{Condvar, LazyLock, Mutex};

/// Caps how many kernel compilations run concurrently across all loaders sharing it.
///
/// # Guarantees
///
/// At most `max_concurrency.max(1)` closures passed to [`limit`](Self::limit) execute
/// simultaneously when every caller passes the same `max_concurrency`. A panicking closure still
/// releases its slot so waiting threads make progress.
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
    pub fn limit<R>(&self, max_concurrency: usize, work: impl FnOnce() -> R) -> R {
        #[cfg(multi_threading)]
        {
            let _guard = self.acquire(max_concurrency.max(1));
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
    fn acquire(&self, cap: usize) -> PermitGuard<'_> {
        let mut active = self
            .active_count
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        while *active >= cap {
            active = self
                .released
                .wait(active)
                .unwrap_or_else(|err| err.into_inner());
        }
        *active += 1;
        PermitGuard(self)
    }

    /// Releases one slot and wakes a waiting thread.
    fn release(&self) {
        let mut active = self
            .active_count
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        *active -= 1;
        self.released.notify_one();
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
    use core::sync::atomic::{AtomicUsize, Ordering};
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
}
