//! Crate-private fixed-size worker pool and inline-priority concurrency executor.

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::sync::Arc;
use alloc::vec::Vec;
use std::sync::{Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;

type QueuedTask = Box<dyn FnOnce() + Send + 'static>;

/// Fixed-size lazy worker pool enforcing `active_workers + active_inline_permits <= worker_count`
/// globally across all devices and backends, giving inline callers priority over queued backlog.
pub struct PoolExecutor {
    scheduler: Arc<SlotScheduler>,
}

impl PoolExecutor {
    /// Creates a lazy pool capped at `worker_count.max(1)` concurrent executions.
    pub fn with_worker_count(worker_count: usize) -> Self {
        Self {
            scheduler: Arc::new(SlotScheduler::with_worker_count(worker_count.max(1))),
        }
    }

    /// Configured maximum concurrent executions across workers and inline callers.
    pub fn worker_count(&self) -> usize {
        self.scheduler.worker_count()
    }

    /// Enqueues `task` on the worker pool, lazily spawning a worker thread when below capacity and
    /// falling back to inline execution if thread creation fails with zero live workers.
    pub fn execute(&self, task: QueuedTask) {
        if self.scheduler.schedule_queued(task) {
            self.scheduler.spawn_worker();
        }
    }

    /// Runs `work` on the caller thread once a concurrency slot is available, taking priority over
    /// queued background tasks so inline borrowed compilations never starve or deadlock.
    pub fn execute_inline<R>(&self, work: impl FnOnce() -> R) -> R {
        self.scheduler.schedule_inline();
        let _permit = WorkerSlotGuard {
            scheduler: &self.scheduler,
        };
        work()
    }
}

impl Drop for PoolExecutor {
    fn drop(&mut self) {
        self.scheduler.shutdown_and_join();
    }
}

impl core::fmt::Debug for PoolExecutor {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PoolExecutor")
            .field("worker_count", &self.worker_count())
            .finish_non_exhaustive()
    }
}

/// RAII guard releasing an execution slot on task completion or unwind.
struct WorkerSlotGuard<'a> {
    scheduler: &'a SlotScheduler,
}

impl Drop for WorkerSlotGuard<'_> {
    fn drop(&mut self) {
        self.scheduler.release_slot();
    }
}

/// RAII guard decrementing spawned worker count and respawning a replacement worker if a worker
/// thread exits via unwind while queued tasks remain.
struct WorkerExitGuard<'a> {
    scheduler: &'a Arc<SlotScheduler>,
}

impl Drop for WorkerExitGuard<'_> {
    fn drop(&mut self) {
        self.scheduler.finish_worker();
    }
}

/// Worker loop executed by each spawned compiler thread.
fn run_worker_loop(scheduler: Arc<SlotScheduler>) {
    cubecl_common::device_handle::ProcessCpus::get().spread_current_thread();
    let _exit_guard = WorkerExitGuard {
        scheduler: &scheduler,
    };
    while let Some(task) = scheduler.take_next() {
        let _slot_guard = WorkerSlotGuard {
            scheduler: &scheduler,
        };
        task();
    }
}

/// Coordinates the shared task queue and inline-priority execution slots across threads.
struct SlotScheduler {
    worker_count: usize,
    queuer: Mutex<TaskQueuer>,
    available: Condvar,
    /// Spawned worker thread handles joined on drop. Arrival Usage: pushed on spawn, drained on
    /// drop.
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl SlotScheduler {
    pub fn with_worker_count(worker_count: usize) -> Self {
        Self {
            worker_count,
            queuer: Mutex::new(TaskQueuer::new(worker_count)),
            available: Condvar::new(),
            workers: Mutex::new(Vec::new()),
        }
    }

    pub fn worker_count(&self) -> usize {
        self.worker_count
    }

    pub fn schedule_queued(&self, task: QueuedTask) -> bool {
        let mut queuer = self.queuer.lock().unwrap_or_else(PoisonError::into_inner);
        let should_spawn = queuer.queue(task);
        self.available.notify_one();
        should_spawn
    }

    pub fn spawn_worker(self: &Arc<Self>) {
        let scheduler = Arc::clone(self);
        let spawned = std::thread::Builder::new()
            .name(alloc::string::String::from("cubecl-compiler"))
            .spawn(move || run_worker_loop(scheduler));
        match spawned {
            Ok(handle) => self.push_worker(handle),
            Err(error) => self.handle_spawn_failure(error),
        }
    }

    pub fn schedule_inline(&self) {
        let mut queuer = self.queuer.lock().unwrap_or_else(PoisonError::into_inner);
        queuer.enter_inline_wait();
        while !queuer.try_claim_inline() {
            queuer = self
                .available
                .wait(queuer)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    pub fn take_next(&self) -> Option<QueuedTask> {
        let mut queuer = self.queuer.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if let Some(next) = queuer.try_take_next() {
                return next;
            }
            queuer = self
                .available
                .wait(queuer)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    pub fn release_slot(&self) {
        let mut queuer = self.queuer.lock().unwrap_or_else(PoisonError::into_inner);
        queuer.release_slot();
        self.available.notify_all();
    }

    pub fn finish_worker(self: &Arc<Self>) {
        if !std::thread::panicking() {
            return;
        }
        let should_respawn = {
            let mut queuer = self.queuer.lock().unwrap_or_else(PoisonError::into_inner);
            let respawn = queuer.rollback_and_check_replacement();
            self.available.notify_all();
            respawn
        };
        if should_respawn {
            self.spawn_worker();
        }
    }

    pub fn shutdown_and_join(&self) {
        {
            let mut queuer = self.queuer.lock().unwrap_or_else(PoisonError::into_inner);
            queuer.mark_closed();
            self.available.notify_all();
        }
        loop {
            let handles: Vec<JoinHandle<()>> = self
                .workers
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .drain(..)
                .collect();
            if handles.is_empty() {
                break;
            }
            for handle in handles {
                let _ = handle.join();
            }
        }
    }
}

impl SlotScheduler {
    fn push_worker(&self, handle: JoinHandle<()>) {
        self.workers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(handle);
    }

    fn handle_spawn_failure(&self, error: std::io::Error) {
        log::warn!("Unable to spawn compilation worker thread ({error}); falling back");
        if self.rollback_spawn() {
            self.drain_queued_inline();
        }
    }

    fn rollback_spawn(&self) -> bool {
        let mut queuer = self.queuer.lock().unwrap_or_else(PoisonError::into_inner);
        let zero_workers = queuer.rollback_spawn();
        self.available.notify_all();
        zero_workers
    }

    fn drain_queued_inline(&self) {
        while let Some(task) = self.take_next_inline() {
            let _permit = WorkerSlotGuard { scheduler: self };
            task();
        }
    }

    fn take_next_inline(&self) -> Option<QueuedTask> {
        let mut queuer = self.queuer.lock().unwrap_or_else(PoisonError::into_inner);
        queuer.enter_inline_wait();
        loop {
            if let Some(next) = queuer.try_take_next_inline() {
                return next;
            }
            queuer = self
                .available
                .wait(queuer)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

/// Protected queue and concurrency-slot accounting inside [`SlotScheduler`].
struct TaskQueuer {
    /// Pending worker tasks in FIFO order. Arrival Usage: pushed at back, popped from front.
    tasks: VecDeque<QueuedTask>,
    worker_count: usize,
    active_count: usize,
    waiting_inline_count: usize,
    spawned_worker_count: usize,
    closed: bool,
}

impl TaskQueuer {
    pub fn new(worker_count: usize) -> Self {
        Self {
            tasks: VecDeque::new(),
            worker_count,
            active_count: 0,
            waiting_inline_count: 0,
            spawned_worker_count: 0,
            closed: false,
        }
    }

    #[cfg(test)]
    pub fn is_closed(&self) -> bool {
        self.closed
    }

    pub fn queue(&mut self, task: QueuedTask) -> bool {
        self.tasks.push_back(task);
        let needed = self.active_count.saturating_add(self.tasks.len());
        let should_spawn = !self.closed
            && self.spawned_worker_count < self.worker_count
            && self.spawned_worker_count < needed;
        if should_spawn {
            self.spawned_worker_count += 1;
        }
        should_spawn
    }

    pub fn rollback_spawn(&mut self) -> bool {
        self.spawned_worker_count = self.spawned_worker_count.saturating_sub(1);
        self.spawned_worker_count == 0
    }

    pub fn rollback_and_check_replacement(&mut self) -> bool {
        self.spawned_worker_count = self.spawned_worker_count.saturating_sub(1);
        let should_respawn =
            !self.closed && self.spawned_worker_count == 0 && !self.tasks.is_empty();
        if should_respawn {
            self.spawned_worker_count += 1;
        }
        should_respawn
    }

    pub fn enter_inline_wait(&mut self) {
        self.waiting_inline_count += 1;
    }

    pub fn try_claim_inline(&mut self) -> bool {
        if self.active_count >= self.worker_count {
            return false;
        }
        self.waiting_inline_count = self.waiting_inline_count.saturating_sub(1);
        self.active_count += 1;
        true
    }

    pub fn try_take_next(&mut self) -> Option<Option<QueuedTask>> {
        if self.active_count < self.worker_count
            && self.waiting_inline_count == 0
            && let Some(task) = self.tasks.pop_front()
        {
            self.active_count += 1;
            return Some(Some(task));
        }
        if self.closed && self.tasks.is_empty() {
            return Some(None);
        }
        None
    }

    pub fn try_take_next_inline(&mut self) -> Option<Option<QueuedTask>> {
        if self.tasks.is_empty() {
            self.waiting_inline_count = self.waiting_inline_count.saturating_sub(1);
            return Some(None);
        }
        if self.active_count >= self.worker_count {
            return None;
        }
        self.waiting_inline_count = self.waiting_inline_count.saturating_sub(1);
        self.active_count += 1;
        Some(self.tasks.pop_front())
    }

    pub fn release_slot(&mut self) {
        debug_assert!(
            self.active_count >= 1,
            "release_slot should only run for an active execution permit"
        );
        self.active_count -= 1;
    }

    pub fn mark_closed(&mut self) {
        self.closed = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Barrier, mpsc};
    use std::time::Duration;

    #[test]
    fn pool_executor_caps_combined_workers_and_inline_permits() {
        let cap = 2usize;
        let pool = Arc::new(PoolExecutor::with_worker_count(cap));
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let (done_tx, done_rx) = mpsc::channel();

        for _ in 0..8 {
            let active = Arc::clone(&active);
            let peak = Arc::clone(&peak);
            let done_tx = done_tx.clone();
            pool.execute(Box::new(move || {
                let now = active.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(now, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(15));
                active.fetch_sub(1, Ordering::SeqCst);
                let _ = done_tx.send(());
            }));
        }

        std::thread::scope(|scope| {
            for _ in 0..4 {
                let pool = Arc::clone(&pool);
                let active = Arc::clone(&active);
                let peak = Arc::clone(&peak);
                scope.spawn(move || {
                    pool.execute_inline(|| {
                        let now = active.fetch_add(1, Ordering::SeqCst) + 1;
                        peak.fetch_max(now, Ordering::SeqCst);
                        std::thread::sleep(Duration::from_millis(15));
                        active.fetch_sub(1, Ordering::SeqCst);
                    });
                });
            }
        });

        for _ in 0..8 {
            done_rx.recv().expect("queued task should finish");
        }

        assert_eq!(active.load(Ordering::SeqCst), 0);
        assert!(
            peak.load(Ordering::SeqCst) <= cap,
            "peak concurrency {} exceeded cap {cap}",
            peak.load(Ordering::SeqCst)
        );
    }

    #[test]
    fn pool_executor_inline_caller_has_priority_over_queued_backlog() {
        let pool = Arc::new(PoolExecutor::with_worker_count(1));
        let first_started = Arc::new(Barrier::new(2));
        let release_first = Arc::new(Barrier::new(2));
        let backlog_ran = Arc::new(AtomicUsize::new(0));
        let (done_tx, done_rx) = mpsc::channel();

        // Occupy the single worker with task 0.
        {
            let first_started = Arc::clone(&first_started);
            let release_first = Arc::clone(&release_first);
            let done_tx = done_tx.clone();
            pool.execute(Box::new(move || {
                first_started.wait();
                release_first.wait();
                let _ = done_tx.send(());
            }));
        }
        first_started.wait();

        // Enqueue a backlog of 6 tasks behind task 0.
        for _ in 0..6 {
            let backlog_ran = Arc::clone(&backlog_ran);
            let done_tx = done_tx.clone();
            pool.execute(Box::new(move || {
                backlog_ran.fetch_add(1, Ordering::SeqCst);
                let _ = done_tx.send(());
            }));
        }

        // Enter inline wait while task 0 still holds the single slot, then release task 0.
        let inline_seen_backlog = std::thread::scope(|scope| {
            let pool = Arc::clone(&pool);
            let backlog_ran = Arc::clone(&backlog_ran);
            let handle =
                scope.spawn(move || pool.execute_inline(|| backlog_ran.load(Ordering::SeqCst)));
            std::thread::sleep(Duration::from_millis(20));
            release_first.wait();
            handle.join().expect("inline thread should not panic")
        });

        assert_eq!(
            inline_seen_backlog, 0,
            "inline caller should run before queued backlog tasks"
        );
        for _ in 0..7 {
            done_rx.recv().expect("queued task should finish");
        }
        assert_eq!(backlog_ran.load(Ordering::SeqCst), 6);
    }

    #[test]
    fn pool_executor_releases_inline_permit_on_unwind() {
        let pool = PoolExecutor::with_worker_count(1);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.execute_inline(|| -> () {
                panic!("simulated inline panic");
            });
        }));
        assert!(panicked.is_err());

        let result = pool.execute_inline(|| 42usize);
        assert_eq!(result, 42);
    }

    #[test]
    fn pool_executor_joins_workers_on_drop() {
        let completed = Arc::new(AtomicBool::new(false));
        let scheduler = {
            let pool = PoolExecutor::with_worker_count(2);
            let completed = Arc::clone(&completed);
            pool.execute(Box::new(move || {
                std::thread::sleep(Duration::from_millis(20));
                completed.store(true, Ordering::SeqCst);
            }));
            Arc::clone(&pool.scheduler)
        };
        assert!(completed.load(Ordering::SeqCst));
        assert!(
            scheduler
                .queuer
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .is_closed()
        );
    }

    #[test]
    fn pool_executor_clamps_zero_worker_count_to_one() {
        let pool = PoolExecutor::with_worker_count(0);
        assert_eq!(pool.worker_count(), 1);
        let (tx, rx) = mpsc::channel();
        pool.execute(Box::new(move || {
            let _ = tx.send(7usize);
        }));
        assert_eq!(rx.recv().expect("task should run"), 7);
    }

    #[test]
    fn pool_executor_respawns_worker_after_task_panic_at_worker_count_one() {
        let pool = PoolExecutor::with_worker_count(1);
        let task_queued = Arc::new(Barrier::new(2));
        let (tx, rx) = mpsc::channel();

        let barrier = Arc::clone(&task_queued);
        pool.execute(Box::new(move || {
            barrier.wait();
            panic!("simulated unexpected worker task panic");
        }));
        pool.execute(Box::new(move || {
            let _ = tx.send(99usize);
        }));
        task_queued.wait();

        assert_eq!(
            rx.recv_timeout(Duration::from_secs(5))
                .expect("replacement worker should drain queued task after panic"),
            99
        );
    }
}
