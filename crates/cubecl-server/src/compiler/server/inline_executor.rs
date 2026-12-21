//! Crate-private zero-thread inline executor for single-threaded and `no_std` targets.

use alloc::boxed::Box;

/// Zero-thread executor that runs every submitted compilation task synchronously on the calling
/// thread.
#[derive(Debug, Default)]
pub struct InlineExecutor;

impl InlineExecutor {
    /// Creates an inline executor.
    pub fn new() -> Self {
        Self
    }

    /// Always returns `1`, since inline execution runs one task at a time on the caller thread.
    pub fn worker_count(&self) -> usize {
        1
    }

    /// Runs `task` immediately on the calling thread.
    pub fn execute(&self, task: Box<dyn FnOnce() + Send + 'static>) {
        task();
    }

    /// Runs `work` immediately on the calling thread.
    pub fn execute_inline<R>(&self, work: impl FnOnce() -> R) -> R {
        work()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn inline_executor_runs_immediately_on_caller_thread() {
        let executor = InlineExecutor::new();
        assert_eq!(executor.worker_count(), 1);

        let ran = alloc::sync::Arc::new(AtomicUsize::new(0));
        let ran_clone = alloc::sync::Arc::clone(&ran);
        executor.execute(Box::new(move || {
            ran_clone.fetch_add(1, Ordering::SeqCst);
        }));
        assert_eq!(ran.load(Ordering::SeqCst), 1);

        let value = executor.execute_inline(|| 99usize);
        assert_eq!(value, 99);
    }
}
