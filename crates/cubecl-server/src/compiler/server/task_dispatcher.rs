//! Crate-private task dispatcher selecting pooled worker execution or zero-thread inline execution.

use alloc::boxed::Box;

use super::InlineExecutor;
#[cfg(multi_threading)]
use super::PoolExecutor;

/// Dispatches compilation tasks to either a shared worker pool or an inline executor.
#[derive(Debug)]
pub struct TaskDispatcher {
    dispatch: TaskDispatcherDispatch,
}

impl TaskDispatcher {
    /// Creates a pooled dispatcher under `multi_threading`, or an inline dispatcher otherwise.
    pub fn with_worker_count(worker_count: usize) -> Self {
        #[cfg(multi_threading)]
        let dispatch = TaskDispatcherDispatch::Pool(PoolExecutor::with_worker_count(worker_count));
        #[cfg(not(multi_threading))]
        let dispatch = {
            let _ = worker_count;
            TaskDispatcherDispatch::Inline(InlineExecutor::new())
        };
        Self { dispatch }
    }

    /// Creates a zero-thread inline dispatcher.
    pub fn inline() -> Self {
        Self {
            dispatch: TaskDispatcherDispatch::Inline(InlineExecutor::new()),
        }
    }

    /// Maximum concurrent executions permitted by this dispatcher.
    pub fn worker_count(&self) -> usize {
        match &self.dispatch {
            #[cfg(multi_threading)]
            TaskDispatcherDispatch::Pool(pool) => pool.worker_count(),
            TaskDispatcherDispatch::Inline(inline) => inline.worker_count(),
        }
    }

    /// Dispatches an owned `'static` task for execution.
    pub fn dispatch(&self, task: Box<dyn FnOnce() + Send + 'static>) {
        match &self.dispatch {
            #[cfg(multi_threading)]
            TaskDispatcherDispatch::Pool(pool) => pool.execute(task),
            TaskDispatcherDispatch::Inline(inline) => inline.execute(task),
        }
    }

    /// Executes `work` on the caller thread under the dispatcher's concurrency limit.
    pub fn dispatch_inline<R>(&self, work: impl FnOnce() -> R) -> R {
        match &self.dispatch {
            #[cfg(multi_threading)]
            TaskDispatcherDispatch::Pool(pool) => pool.execute_inline(work),
            TaskDispatcherDispatch::Inline(inline) => inline.execute_inline(work),
        }
    }
}

/// Private behavior enum selecting between pooled and inline executors.
#[derive(Debug)]
enum TaskDispatcherDispatch {
    #[cfg(multi_threading)]
    Pool(PoolExecutor),
    Inline(InlineExecutor),
}
