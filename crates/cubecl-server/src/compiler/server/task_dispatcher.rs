//! Crate-private task dispatcher running compilation tasks on a shared lazy worker pool or
//! synchronously on the calling thread.

use alloc::boxed::Box;
#[cfg(multi_threading)]
use alloc::{collections::VecDeque, sync::Arc, vec::Vec};
#[cfg(multi_threading)]
use std::{
    sync::{Condvar, Mutex, MutexGuard, PoisonError},
    thread::JoinHandle,
    time::Duration,
};

type QueuedTask = Box<dyn FnOnce() + Send + 'static>;

/// Duration a compilation worker thread waits with an empty queue before exiting so idle
/// compiler threads release their thread-local C++/LLVM/driver allocator arenas back to the OS.
#[cfg(multi_threading)]
const WORKER_IDLE_TIMEOUT: Duration = Duration::from_secs(5);

/// Dispatches compilation tasks to either a fixed-size lazy worker pool (enforcing
/// `active_workers + active_inline_permits <= worker_count` with inline priority) or
/// synchronously on the calling thread.
pub struct TaskDispatcher {
    #[cfg(multi_threading)]
    scheduler: Option<Arc<SlotScheduler>>,
}

impl TaskDispatcher {
    /// Creates a pooled dispatcher capped at `worker_count.max(1)` under `multi_threading`, or a
    /// zero-thread inline dispatcher on single-threaded targets.
    pub fn with_worker_count(worker_count: usize) -> Self {
        #[cfg(multi_threading)]
        {
            Self::with_worker_count_and_idle_timeout(worker_count, WORKER_IDLE_TIMEOUT)
        }
        #[cfg(not(multi_threading))]
        {
            let _ = worker_count;
            Self {}
        }
    }

    /// Creates a zero-thread inline dispatcher executing every task on the calling thread.
    pub fn inline() -> Self {
        Self {
            #[cfg(multi_threading)]
            scheduler: None,
        }
    }

    /// Maximum concurrent executions permitted by this dispatcher.
    pub fn worker_count(&self) -> usize {
        #[cfg(multi_threading)]
        if let Some(scheduler) = &self.scheduler {
            return scheduler.worker_count;
        }
        1
    }

    /// Dispatches an owned `'static` task for execution, lazily spawning a worker thread when
    /// below capacity and falling back to inline execution if thread creation fails with zero
    /// live workers.
    pub fn dispatch(&self, task: QueuedTask) {
        #[cfg(multi_threading)]
        if let Some(scheduler) = &self.scheduler {
            scheduler.schedule_queued(task);
            return;
        }
        task();
    }

    /// Executes `work` on the caller thread once a concurrency slot is available, taking priority
    /// over queued background tasks so inline borrowed compilations never starve or deadlock.
    pub fn dispatch_inline<R>(&self, work: impl FnOnce() -> R) -> R {
        #[cfg(multi_threading)]
        if let Some(scheduler) = &self.scheduler {
            return scheduler.schedule_inline(work);
        }
        work()
    }
}

#[cfg(multi_threading)]
impl TaskDispatcher {
    fn with_worker_count_and_idle_timeout(worker_count: usize, idle_timeout: Duration) -> Self {
        Self {
            scheduler: Some(Arc::new(SlotScheduler::with_worker_count(
                worker_count.max(1),
                idle_timeout,
            ))),
        }
    }
}

#[cfg(multi_threading)]
impl Drop for TaskDispatcher {
    fn drop(&mut self) {
        if let Some(scheduler) = &self.scheduler {
            scheduler.shutdown_and_join();
        }
    }
}

impl core::fmt::Debug for TaskDispatcher {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("TaskDispatcher")
            .field("workers", &self.worker_count())
            .finish()
    }
}

/// RAII guard releasing an execution slot on task completion or unwind.
#[cfg(multi_threading)]
struct WorkerSlotGuard<'a> {
    scheduler: &'a SlotScheduler,
}

#[cfg(multi_threading)]
impl Drop for WorkerSlotGuard<'_> {
    fn drop(&mut self) {
        self.scheduler.release_slot();
    }
}

/// RAII guard decrementing spawned worker count and respawning a replacement worker if a worker
/// thread exits via unwind while queued tasks remain.
#[cfg(multi_threading)]
struct WorkerExitGuard<'a> {
    scheduler: &'a Arc<SlotScheduler>,
}

#[cfg(multi_threading)]
impl Drop for WorkerExitGuard<'_> {
    fn drop(&mut self) {
        self.scheduler.finish_worker();
    }
}

/// Worker loop executed by each spawned compiler thread.
#[cfg(multi_threading)]
fn run_worker_loop(scheduler: Arc<SlotScheduler>) {
    cubecl_common::device_handle::ProcessCpus::get().spread_current_thread();
    let _exit_guard = WorkerExitGuard {
        scheduler: &scheduler,
    };
    let trim_heap = loop {
        match scheduler.take_next() {
            Ok(task) => run_worker_task(&scheduler, task),
            Err(trim_heap) => break trim_heap,
        }
    };
    if trim_heap {
        trim_process_heap();
    }
}

#[cfg(multi_threading)]
fn run_worker_task(scheduler: &SlotScheduler, task: QueuedTask) {
    let _slot_guard = WorkerSlotGuard { scheduler };
    task();
}

/// Releases free heap pages held by glibc arenas back to the OS once all compiler workers go idle.
#[cfg(all(multi_threading, target_os = "linux", target_env = "gnu"))]
fn trim_process_heap() {
    unsafe extern "C" {
        fn malloc_trim(pad: usize) -> core::ffi::c_int;
    }
    // SAFETY: `malloc_trim(0)` is a thread-safe glibc heap-reclamation call with no pointer
    // arguments.
    unsafe {
        let _ = malloc_trim(0);
    }
}

#[cfg(all(multi_threading, not(all(target_os = "linux", target_env = "gnu"))))]
fn trim_process_heap() {}

/// Coordinates the shared task queue and inline-priority execution slots across threads.
#[cfg(multi_threading)]
struct SlotScheduler {
    worker_count: usize,
    idle_timeout: Duration,
    queuer: Mutex<TaskQueuer>,
    available: Condvar,
}

#[cfg(multi_threading)]
impl SlotScheduler {
    pub fn schedule_queued(self: &Arc<Self>, task: QueuedTask) {
        let should_spawn = {
            let mut queuer = self.lock_queuer();
            let spawn = queuer.queue(task);
            self.available.notify_one();
            spawn
        };
        if should_spawn {
            self.spawn_worker();
        }
    }

    pub fn schedule_inline<R>(&self, work: impl FnOnce() -> R) -> R {
        let mut queuer = self.lock_queuer();
        queuer.waiting_inline_count += 1;
        self.wait_for(queuer, |q| q.try_claim_inline().then_some(()));
        let _permit = WorkerSlotGuard { scheduler: self };
        work()
    }
}

#[cfg(multi_threading)]
impl SlotScheduler {
    fn with_worker_count(worker_count: usize, idle_timeout: Duration) -> Self {
        Self {
            worker_count,
            idle_timeout,
            queuer: Mutex::new(TaskQueuer::with_worker_count(worker_count)),
            available: Condvar::new(),
        }
    }

    fn lock_queuer(&self) -> MutexGuard<'_, TaskQueuer> {
        self.queuer.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn wait_for<R>(
        &self,
        mut queuer: MutexGuard<'_, TaskQueuer>,
        mut poll: impl FnMut(&mut TaskQueuer) -> Option<R>,
    ) -> R {
        loop {
            if let Some(value) = poll(&mut queuer) {
                return value;
            }
            queuer = self
                .available
                .wait(queuer)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    fn take_next(&self) -> Result<QueuedTask, bool> {
        let deadline = std::time::Instant::now() + self.idle_timeout;
        let mut queuer = self.lock_queuer();
        loop {
            if let Some(decision) = queuer.try_take_next() {
                return decision;
            }
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            if remaining.is_zero()
                && let Some(trim_heap) = queuer.try_retire_idle_worker()
            {
                return Err(trim_heap);
            }
            queuer = self.wait_for_next(queuer, remaining);
        }
    }

    fn wait_for_next<'a>(
        &self,
        queuer: MutexGuard<'a, TaskQueuer>,
        remaining: Duration,
    ) -> MutexGuard<'a, TaskQueuer> {
        if remaining.is_zero() {
            return self
                .available
                .wait(queuer)
                .unwrap_or_else(PoisonError::into_inner);
        }
        self.available
            .wait_timeout(queuer, remaining)
            .unwrap_or_else(PoisonError::into_inner)
            .0
    }

    fn pop_finished_worker(&self) -> Option<JoinHandle<()>> {
        self.lock_queuer().pop_finished_worker()
    }

    fn reap_finished_workers(&self) {
        while let Some(handle) = self.pop_finished_worker() {
            let _ = handle.join();
        }
    }

    fn pop_worker(&self) -> Option<JoinHandle<()>> {
        self.lock_queuer().workers.pop()
    }

    fn spawn_worker(self: &Arc<Self>) {
        self.reap_finished_workers();
        let scheduler = Arc::clone(self);
        let spawned = std::thread::Builder::new()
            .name(alloc::string::String::from("cubecl-compiler"))
            .spawn(move || run_worker_loop(scheduler));
        match spawned {
            Ok(handle) => self.lock_queuer().workers.push(handle),
            Err(error) => self.handle_spawn_failure(error),
        }
    }

    fn release_slot(&self) {
        let mut queuer = self.lock_queuer();
        debug_assert!(
            queuer.active_count >= 1,
            "release_slot should only run for an active execution permit"
        );
        queuer.active_count -= 1;
        self.available.notify_all();
    }

    fn finish_worker(self: &Arc<Self>) {
        if !std::thread::panicking() {
            return;
        }
        let should_respawn = {
            let mut queuer = self.lock_queuer();
            let respawn = queuer.rollback_and_check_replacement();
            self.available.notify_all();
            respawn
        };
        if should_respawn {
            self.spawn_worker();
        }
    }

    fn shutdown_and_join(&self) {
        self.lock_queuer().closed = true;
        self.available.notify_all();
        while let Some(handle) = self.pop_worker() {
            let _ = handle.join();
        }
    }

    fn handle_spawn_failure(&self, error: std::io::Error) {
        log::warn!("Unable to spawn compilation worker thread ({error}); falling back");
        let zero_workers = {
            let mut queuer = self.lock_queuer();
            queuer.spawned_worker_count = queuer.spawned_worker_count.saturating_sub(1);
            let zero = queuer.spawned_worker_count == 0;
            self.available.notify_all();
            zero
        };
        if zero_workers {
            self.drain_queued_inline();
        }
    }

    fn drain_queued_inline(&self) {
        while let Some(task) = self.take_next_inline() {
            let _permit = WorkerSlotGuard { scheduler: self };
            task();
        }
    }

    fn take_next_inline(&self) -> Option<QueuedTask> {
        let mut queuer = self.lock_queuer();
        queuer.waiting_inline_count += 1;
        self.wait_for(queuer, TaskQueuer::try_take_next_inline)
    }
}

/// Protected queue, worker handles, and concurrency-slot accounting inside [`SlotScheduler`].
#[cfg(multi_threading)]
struct TaskQueuer {
    /// Pending worker tasks in FIFO order. Arrival Usage: pushed at back, popped from front.
    tasks: VecDeque<QueuedTask>,
    /// Spawned worker thread handles reaped on spawn and joined on drop. Arrival Usage: pushed
    /// on spawn, popped on drop; Position Usage: indexed and swap-removed when finished.
    workers: Vec<JoinHandle<()>>,
    worker_count: usize,
    active_count: usize,
    waiting_inline_count: usize,
    spawned_worker_count: usize,
    closed: bool,
}

#[cfg(multi_threading)]
impl TaskQueuer {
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
}

#[cfg(multi_threading)]
impl TaskQueuer {
    fn with_worker_count(worker_count: usize) -> Self {
        Self {
            tasks: VecDeque::new(),
            workers: Vec::new(),
            worker_count,
            active_count: 0,
            waiting_inline_count: 0,
            spawned_worker_count: 0,
            closed: false,
        }
    }

    fn try_retire_idle_worker(&mut self) -> Option<bool> {
        if self.closed || !self.tasks.is_empty() {
            return None;
        }
        self.spawned_worker_count = self.spawned_worker_count.saturating_sub(1);
        Some(self.spawned_worker_count == 0 && self.active_count == 0)
    }

    fn pop_finished_worker(&mut self) -> Option<JoinHandle<()>> {
        let index = self.workers.iter().position(JoinHandle::is_finished)?;
        Some(self.workers.swap_remove(index))
    }

    fn rollback_and_check_replacement(&mut self) -> bool {
        self.spawned_worker_count = self.spawned_worker_count.saturating_sub(1);
        let should_respawn =
            !self.closed && self.spawned_worker_count == 0 && !self.tasks.is_empty();
        if should_respawn {
            self.spawned_worker_count += 1;
        }
        should_respawn
    }

    fn try_claim_inline(&mut self) -> bool {
        if self.active_count >= self.worker_count {
            return false;
        }
        self.waiting_inline_count = self.waiting_inline_count.saturating_sub(1);
        self.active_count += 1;
        true
    }

    fn try_take_next(&mut self) -> Option<Result<QueuedTask, bool>> {
        if self.active_count < self.worker_count
            && self.waiting_inline_count == 0
            && let Some(task) = self.tasks.pop_front()
        {
            self.active_count += 1;
            return Some(Ok(task));
        }
        if self.closed && self.tasks.is_empty() {
            return Some(Err(false));
        }
        None
    }

    fn try_take_next_inline(&mut self) -> Option<Option<QueuedTask>> {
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn inline_executor_runs_immediately_on_caller_thread() {
        let executor = TaskDispatcher::inline();
        assert_eq!(executor.worker_count(), 1);

        let ran = alloc::sync::Arc::new(AtomicUsize::new(0));
        let ran_clone = alloc::sync::Arc::clone(&ran);
        executor.dispatch(Box::new(move || {
            ran_clone.fetch_add(1, Ordering::SeqCst);
        }));
        assert_eq!(ran.load(Ordering::SeqCst), 1);

        let value = executor.dispatch_inline(|| 99usize);
        assert_eq!(value, 99);
    }

    #[cfg(multi_threading)]
    mod pooled_tests {
        use super::*;
        use core::sync::atomic::AtomicBool;
        use std::sync::{Barrier, mpsc};
        use std::time::Duration;

        #[test]
        fn pool_executor_caps_combined_workers_and_inline_permits() {
            let cap = 2usize;
            let pool = Arc::new(TaskDispatcher::with_worker_count(cap));
            let active = Arc::new(AtomicUsize::new(0));
            let peak = Arc::new(AtomicUsize::new(0));
            let (done_tx, done_rx) = mpsc::channel();

            for _ in 0..8 {
                let active = Arc::clone(&active);
                let peak = Arc::clone(&peak);
                let done_tx = done_tx.clone();
                pool.dispatch(Box::new(move || {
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
                        pool.dispatch_inline(|| {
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
            let pool = Arc::new(TaskDispatcher::with_worker_count(1));
            let first_started = Arc::new(Barrier::new(2));
            let release_first = Arc::new(Barrier::new(2));
            let backlog_ran = Arc::new(AtomicUsize::new(0));
            let (done_tx, done_rx) = mpsc::channel();

            // Occupy the single worker with task 0.
            {
                let first_started = Arc::clone(&first_started);
                let release_first = Arc::clone(&release_first);
                let done_tx = done_tx.clone();
                pool.dispatch(Box::new(move || {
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
                pool.dispatch(Box::new(move || {
                    backlog_ran.fetch_add(1, Ordering::SeqCst);
                    let _ = done_tx.send(());
                }));
            }

            // Enter inline wait while task 0 still holds the single slot, then release task 0.
            let inline_seen_backlog = std::thread::scope(|scope| {
                let pool = Arc::clone(&pool);
                let backlog_ran = Arc::clone(&backlog_ran);
                let handle = scope
                    .spawn(move || pool.dispatch_inline(|| backlog_ran.load(Ordering::SeqCst)));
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
            let pool = TaskDispatcher::with_worker_count(1);
            let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                pool.dispatch_inline(|| -> () {
                    panic!("simulated inline panic");
                });
            }));
            assert!(panicked.is_err());

            let result = pool.dispatch_inline(|| 42usize);
            assert_eq!(result, 42);
        }

        #[test]
        fn pool_executor_joins_workers_on_drop() {
            let completed = Arc::new(AtomicBool::new(false));
            let scheduler = {
                let pool = TaskDispatcher::with_worker_count(2);
                let completed = Arc::clone(&completed);
                pool.dispatch(Box::new(move || {
                    std::thread::sleep(Duration::from_millis(20));
                    completed.store(true, Ordering::SeqCst);
                }));
                Arc::clone(
                    pool.scheduler
                        .as_ref()
                        .expect("pooled dispatcher should have scheduler"),
                )
            };
            assert!(completed.load(Ordering::SeqCst));
            assert!(scheduler.lock_queuer().closed);
        }

        #[test]
        fn pool_executor_clamps_zero_worker_count_to_one() {
            let pool = TaskDispatcher::with_worker_count(0);
            assert_eq!(pool.worker_count(), 1);
            let (tx, rx) = mpsc::channel();
            pool.dispatch(Box::new(move || {
                let _ = tx.send(7usize);
            }));
            assert_eq!(rx.recv().expect("task should run"), 7);
        }

        #[test]
        fn pool_executor_respawns_worker_after_task_panic_at_worker_count_one() {
            let pool = TaskDispatcher::with_worker_count(1);
            let task_queued = Arc::new(Barrier::new(2));
            let (tx, rx) = mpsc::channel();

            let barrier = Arc::clone(&task_queued);
            pool.dispatch(Box::new(move || {
                barrier.wait();
                panic!("simulated unexpected worker task panic");
            }));
            pool.dispatch(Box::new(move || {
                let _ = tx.send(99usize);
            }));
            task_queued.wait();

            assert_eq!(
                rx.recv_timeout(Duration::from_secs(5))
                    .expect("replacement worker should drain queued task after panic"),
                99
            );
        }

        #[test]
        fn pool_executor_retires_idle_workers_after_timeout() {
            let pool =
                TaskDispatcher::with_worker_count_and_idle_timeout(2, Duration::from_millis(25));
            let scheduler = Arc::clone(
                pool.scheduler
                    .as_ref()
                    .expect("pooled dispatcher should have scheduler"),
            );
            let (tx, rx) = mpsc::channel();
            pool.dispatch(Box::new(move || {
                let _ = tx.send(1usize);
            }));
            assert_eq!(rx.recv_timeout(Duration::from_secs(5)).unwrap(), 1);

            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            while scheduler.lock_queuer().spawned_worker_count > 0 {
                assert!(
                    std::time::Instant::now() < deadline,
                    "idle worker should retire after timeout"
                );
                std::thread::sleep(Duration::from_millis(10));
            }
        }

        #[test]
        fn pool_executor_respawns_and_reaps_after_idle_retirement() {
            let pool =
                TaskDispatcher::with_worker_count_and_idle_timeout(2, Duration::from_millis(25));
            let scheduler = Arc::clone(
                pool.scheduler
                    .as_ref()
                    .expect("pooled dispatcher should have scheduler"),
            );
            let (tx, rx) = mpsc::channel();
            pool.dispatch(Box::new(move || {
                let _ = tx.send(1usize);
            }));
            assert_eq!(rx.recv_timeout(Duration::from_secs(5)).unwrap(), 1);

            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            loop {
                let retired_and_exited = {
                    let queuer = scheduler.lock_queuer();
                    queuer.spawned_worker_count == 0
                        && queuer.workers.iter().all(JoinHandle::is_finished)
                };
                if retired_and_exited {
                    break;
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "idle worker should retire and finish exiting after timeout"
                );
                std::thread::sleep(Duration::from_millis(10));
            }

            let (tx2, rx2) = mpsc::channel();
            pool.dispatch(Box::new(move || {
                let _ = tx2.send(2usize);
            }));
            assert_eq!(rx2.recv_timeout(Duration::from_secs(5)).unwrap(), 2);
            assert_eq!(scheduler.lock_queuer().workers.len(), 1);
        }

        #[test]
        fn pool_executor_retires_idle_workers_despite_periodic_inline_wakeups() {
            let pool =
                TaskDispatcher::with_worker_count_and_idle_timeout(2, Duration::from_millis(60));
            let scheduler = Arc::clone(
                pool.scheduler
                    .as_ref()
                    .expect("pooled dispatcher should have scheduler"),
            );
            let (tx, rx) = mpsc::channel();
            pool.dispatch(Box::new(move || {
                let _ = tx.send(1usize);
            }));
            assert_eq!(rx.recv_timeout(Duration::from_secs(5)).unwrap(), 1);

            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            while scheduler.lock_queuer().spawned_worker_count > 0 {
                assert!(
                    std::time::Instant::now() < deadline,
                    "periodic inline slot releases should not prevent idle workers from retiring"
                );
                pool.dispatch_inline(|| {});
                std::thread::sleep(Duration::from_millis(10));
            }
        }

        #[test]
        fn task_queuer_refuses_idle_retirement_when_tasks_queued() {
            let mut queuer = TaskQueuer::with_worker_count(2);
            queuer.queue(Box::new(|| {}));
            assert_eq!(
                queuer.try_retire_idle_worker(),
                None,
                "worker should not retire while tasks remain queued"
            );
            assert_eq!(queuer.spawned_worker_count, 1);
        }

        #[test]
        fn task_queuer_refuses_idle_retirement_when_closed() {
            let mut queuer = TaskQueuer::with_worker_count(2);
            queuer.queue(Box::new(|| {}));
            queuer.tasks.clear();
            queuer.closed = true;
            assert_eq!(
                queuer.try_retire_idle_worker(),
                None,
                "worker should not retire via idle path once closed"
            );
            assert_eq!(queuer.spawned_worker_count, 1);
        }

        #[test]
        fn task_queuer_retires_idle_worker_when_open_and_empty() {
            let mut queuer = TaskQueuer::with_worker_count(2);
            queuer.queue(Box::new(|| {}));
            queuer.tasks.clear();
            assert_eq!(
                queuer.try_retire_idle_worker(),
                Some(true),
                "last idle worker should retire and request a heap trim"
            );
            assert_eq!(queuer.spawned_worker_count, 0);
        }

        #[test]
        fn task_queuer_idle_retirement_skips_heap_trim_while_other_workers_remain() {
            let mut queuer = TaskQueuer::with_worker_count(2);
            queuer.queue(Box::new(|| {}));
            queuer.queue(Box::new(|| {}));
            queuer.tasks.clear();
            assert_eq!(
                queuer.try_retire_idle_worker(),
                Some(false),
                "non-final retiring worker should not trigger heap trim"
            );
            assert_eq!(queuer.spawned_worker_count, 1);
        }

        #[test]
        fn task_queuer_pop_finished_worker_removes_only_finished_handles() {
            let mut queuer = TaskQueuer::with_worker_count(2);
            let (release_tx, release_rx) = mpsc::channel();
            let live = std::thread::spawn(move || {
                let _ = release_rx.recv();
            });
            let finished = std::thread::spawn(|| {});
            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            while !finished.is_finished() {
                assert!(
                    std::time::Instant::now() < deadline,
                    "finished helper thread should exit"
                );
                std::thread::sleep(Duration::from_millis(5));
            }

            queuer.workers.push(live);
            queuer.workers.push(finished);

            let popped = queuer
                .pop_finished_worker()
                .expect("finished handle should be popped");
            assert!(popped.is_finished());
            assert!(popped.join().is_ok());
            assert!(
                queuer.pop_finished_worker().is_none(),
                "live handle should stay in workers"
            );
            assert_eq!(queuer.workers.len(), 1);

            let _ = release_tx.send(());
            for handle in queuer.workers.drain(..) {
                handle.join().expect("live helper thread should exit");
            }
        }
    }
}
