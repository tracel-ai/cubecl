use super::{ScheduledStreamCreator, SchedulerStrategy, TaskEnqueuer};
use crate::config::streaming::StreamingLogLevel;
use crate::memory_management::{ErrorGraph, ManagedMemoryId};
use crate::server::BufferBinding;
use crate::stream::{PoolTainter, StreamPool};
use alloc::{format, vec::Vec};
use cubecl_environment::collections::HashMap;
use cubecl_environment::stream::StreamId;

/// A queued write into a buffer another stream owns.
#[derive(Debug)]
pub struct ForeignWrite {
    /// The stream that queued the write.
    pub writer: StreamId,
    /// The slot the writer folds onto.
    pub writer_slot: usize,
}

/// One stream's tasks, as the scheduler runs them.
pub struct Schedule<T> {
    /// The tasks. Arrival usage: drained in order, or reversed and popped in order.
    pub tasks: Vec<T>,
    /// The slot of the stream that queued them.
    pub slot: usize,
}

/// Queues tasks per stream and runs them, in order across the streams whose buffers they share.
///
/// # Guarantees
///
/// - A task runs after every task queued earlier on the stream of a buffer it binds, and after
///   every task queued earlier on another stream that writes that buffer.
/// - A stream runs its queued tasks once it holds `max_task_count` of them.
/// - While a stream requires isolation, its tasks run on it alone, and no other stream's on it.
///
/// Not guaranteed: a write is not ordered after another stream's earlier read of the same
/// buffer.
pub struct Scheduler<B: TaskEnqueuer> {
    strategy: SchedulerStrategy,
    max_task_count: usize,
    /// The writer of each queued write into a buffer another stream owns. Keyed usage, by owner
    /// and memory.
    foreign_writes: HashMap<(StreamId, ManagedMemoryId), ForeignWrite>,
    /// The slots about to execute. Scratch usage: filled and read within one execution, with
    /// a membership test over a handful of slots.
    slots: Vec<usize>,
    /// The schedule of each slot about to execute. Scratch usage: filled and drained within
    /// one execution.
    schedules: Vec<Schedule<B::Task>>,
    /// Emptied task lists, kept to take the next execution's tasks. Arrival usage: popped per
    /// schedule, pushed back once it ran.
    spare_tasks: Vec<Vec<B::Task>>,
}

impl<B: TaskEnqueuer> core::fmt::Debug for Scheduler<B> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Scheduler")
            .field("strategy", &self.strategy)
            .field("max_task_count", &self.max_task_count)
            .field("foreign_writes", &self.foreign_writes)
            .finish()
    }
}

impl<B: TaskEnqueuer> Scheduler<B> {
    /// A scheduler running tasks by `strategy`, a stream at a time once it holds
    /// `max_task_count` of them.
    pub fn new(strategy: SchedulerStrategy, max_task_count: usize) -> Self {
        Self {
            strategy,
            max_task_count,
            foreign_writes: HashMap::default(),
            slots: Vec::new(),
            schedules: Vec::new(),
            spare_tasks: Vec::new(),
        }
    }

    /// Queue `task` on `stream_id`, after running the tasks of every other stream in
    /// `args_streams`, and note that it writes `written`.
    pub fn schedule(
        &mut self,
        tainter: &mut PoolTainter<ScheduledStreamCreator<B>>,
        stream_id: StreamId,
        task: B::Task,
        args_streams: &[StreamId],
        written: &[BufferBinding],
    ) {
        self.align(tainter, stream_id, args_streams);
        for binding in written {
            self.record_write(tainter.parts().pool, stream_id, binding);
        }
        let queued = tainter.pool_mut().get_or_insert(&stream_id).push(task);
        if queued >= self.max_task_count {
            self.execute(tainter, &[stream_id]);
        }
    }

    /// The streams a task using `binding` must follow: the one that owns it, and the one with a
    /// queued write into it when that is another.
    pub fn streams_to_align(&self, binding: &BufferBinding) -> impl Iterator<Item = StreamId> {
        let key = (binding.stream, binding.memory.descriptor().id());
        let writer = self.foreign_writes.get(&key).map(|write| write.writer);
        core::iter::once(binding.stream).chain(writer)
    }

    /// Run the queued tasks of `stream_ids`.
    pub fn execute(
        &mut self,
        tainter: &mut PoolTainter<ScheduledStreamCreator<B>>,
        stream_ids: &[StreamId],
    ) {
        self.slots.clear();
        for id in stream_ids {
            let slot = tainter.parts().pool.slot_of(id);
            push_once(&mut self.slots, slot);
        }
        self.execute_slots(tainter);
    }

    /// Run every stream's queued tasks, then flush each stream with the backend: what a caller
    /// about to touch memory any stream may use waits on first.
    pub fn flush_all(&mut self, tainter: &mut PoolTainter<ScheduledStreamCreator<B>>) {
        self.slots.clear();
        let pool = tainter.parts().pool;
        let slots = pool.stream_ids().map(|id| pool.slot_of(&id));
        self.slots.extend(slots);
        self.execute_slots(tainter);
        for stream in tainter.pool_mut().streams_mut() {
            B::flush(stream.stream_mut());
        }
    }
}

impl<B: TaskEnqueuer> Scheduler<B> {
    /// Run the queued tasks of every other stream in `args_streams` before `stream_id` queues
    /// more.
    fn align(
        &mut self,
        tainter: &mut PoolTainter<ScheduledStreamCreator<B>>,
        stream_id: StreamId,
        args_streams: &[StreamId],
    ) {
        let (pool, _, logger) = tainter.parts_mut();
        let current = pool.slot_of(&stream_id);
        self.slots.clear();
        let foreign = args_streams
            .iter()
            .map(|arg_stream| (arg_stream, pool.slot_of(arg_stream)))
            .filter(|(_, slot)| *slot != current);
        for (arg_stream, slot) in foreign {
            logger.log_streaming(
                |level| matches!(level, StreamingLogLevel::Full),
                || format!("Binding on {arg_stream} is shared on {stream_id}"),
            );
            push_once(&mut self.slots, slot);
        }
        if self.slots.is_empty() {
            return;
        }
        logger.log_streaming(
            |level| !matches!(level, StreamingLogLevel::Disabled),
            || {
                format!(
                    "Flushing slots {:?} before registering more tasks on {stream_id}",
                    self.slots
                )
            },
        );
        self.execute_slots(tainter);
    }

    /// Note that a task queued on `writer` writes `binding`, which a later user of the binding
    /// then aligns with until `writer` executes. A write by the owner replaces any foreign
    /// write: it already aligned with it.
    fn record_write(
        &mut self,
        pool: &StreamPool<ScheduledStreamCreator<B>>,
        writer: StreamId,
        binding: &BufferBinding,
    ) {
        let key = (binding.stream, binding.memory.descriptor().id());
        self.foreign_writes.remove(&key);
        let writer_slot = pool.slot_of(&writer);
        if pool.slot_of(&binding.stream) == writer_slot {
            return;
        }
        self.foreign_writes.insert(
            key,
            ForeignWrite {
                writer,
                writer_slot,
            },
        );
    }

    /// Run the queued tasks of every slot in `slots`: by the strategy, or each on its own
    /// stream in sequence while one of those streams requires isolation.
    fn execute_slots(&mut self, tainter: &mut PoolTainter<ScheduledStreamCreator<B>>) {
        if self.slots.is_empty() {
            return;
        }
        let slots = &self.slots;
        self.foreign_writes
            .retain(|_, write| !slots.contains(&write.writer_slot));
        let (pool, graph, _) = tainter.parts_mut();
        self.schedules.clear();
        let mut isolation = false;
        for &slot in &self.slots {
            let stream = pool.get_or_insert(&StreamId { value: slot as u64 });
            isolation |= B::requires_isolation(stream.stream());
            let mut tasks = self.spare_tasks.pop().unwrap_or_default();
            stream.move_tasks(&mut tasks);
            self.schedules.push(Schedule { tasks, slot });
        }
        match (&self.strategy, isolation) {
            (SchedulerStrategy::Interleave, false) => self.interleave(pool, graph),
            _ => self.sequence(pool, graph),
        }
        let emptied = self.schedules.drain(..).map(|schedule| schedule.tasks);
        self.spare_tasks.extend(emptied);
    }

    /// Run each schedule on its own stream, in turn.
    fn sequence(
        &mut self,
        pool: &mut StreamPool<ScheduledStreamCreator<B>>,
        graph: &mut ErrorGraph,
    ) {
        for schedule in self.schedules.iter_mut() {
            let stream = pool
                .get_mut_slot(schedule.slot)
                .expect("a scheduled stream should be created")
                .stream_mut();
            for task in schedule.tasks.drain(..) {
                B::enqueue(task, stream, graph);
            }
            // Makes sure the tasks are ordered on the compute queue.
            B::flush(stream);
        }
    }

    /// Run every schedule on the first one's stream, alternating tasks from each, after flushing
    /// every other stream: most tasks then interleave on the compute queue all streams share.
    fn interleave(
        &mut self,
        pool: &mut StreamPool<ScheduledStreamCreator<B>>,
        graph: &mut ErrorGraph,
    ) {
        for schedule in self.schedules.iter().skip(1) {
            let stream = pool
                .get_mut_slot(schedule.slot)
                .expect("a scheduled stream should be created");
            B::flush(stream.stream_mut());
        }
        let execution = self.schedules[0].slot;
        let stream = pool
            .get_mut_slot(execution)
            .expect("a scheduled stream should be created")
            .stream_mut();
        let task_count_max = self
            .schedules
            .iter()
            .map(|schedule| schedule.tasks.len())
            .max()
            .unwrap_or(0);
        // Reversed, so popping takes each schedule's tasks in order.
        for schedule in self.schedules.iter_mut() {
            schedule.tasks.reverse();
        }
        for _ in 0..task_count_max {
            for task in self
                .schedules
                .iter_mut()
                .filter_map(|schedule| schedule.tasks.pop())
            {
                B::enqueue(task, stream, graph);
            }
        }
        // Making sure all tasks are registered to the queue.
        B::flush(stream);
    }
}

/// Push `slot` onto `slots` unless it is there already.
fn push_once(slots: &mut Vec<usize>, slot: usize) {
    if !slots.contains(&slot) {
        slots.push(slot);
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_backend::{MAX_TASK_COUNT, MockTaskEnqueuer, scheduler, scheduler_with};
    use super::*;
    use crate::stream::SchedulerMultiStream;
    use crate::stream::test_harness::binding_on;

    const STREAM: StreamId = StreamId { value: 1 };
    const OTHER: StreamId = StreamId { value: 2 };

    fn enqueued(
        scheduler: &mut SchedulerMultiStream<MockTaskEnqueuer>,
        stream: StreamId,
    ) -> Vec<u32> {
        scheduler.get_or_insert(&stream).enqueued.clone()
    }

    #[test]
    fn a_stream_runs_its_tasks_once_it_holds_max_task_count() {
        let mut scheduler = scheduler();
        let tasks = 0..MAX_TASK_COUNT as u32;
        for task in tasks.clone().take(MAX_TASK_COUNT - 1) {
            scheduler.register(STREAM, task, &[], &[]);
        }
        assert!(enqueued(&mut scheduler, STREAM).is_empty(), "still queued");

        scheduler.register(STREAM, MAX_TASK_COUNT as u32 - 1, &[], &[]);

        assert_eq!(enqueued(&mut scheduler, STREAM), tasks.collect::<Vec<_>>());
    }

    #[test]
    fn a_task_runs_after_the_tasks_of_the_streams_it_binds() {
        let mut scheduler = scheduler();
        scheduler.register(OTHER, 1, &[], &[]);
        scheduler.register(STREAM, 2, &[STREAM], &[]);
        assert!(
            enqueued(&mut scheduler, OTHER).is_empty(),
            "nothing binds it yet"
        );

        scheduler.register(STREAM, 3, &[OTHER], &[]);

        assert_eq!(enqueued(&mut scheduler, OTHER), [1]);
        assert!(enqueued(&mut scheduler, STREAM).is_empty());
    }

    #[test]
    fn a_later_user_of_a_buffer_follows_its_foreign_writer_until_it_runs() {
        let mut scheduler = scheduler();
        let owned = binding_on(STREAM);
        scheduler.register(OTHER, 1, &[STREAM], core::slice::from_ref(&owned));
        let streams: Vec<_> = scheduler.streams_to_align(&owned).collect();
        assert_eq!(streams, [STREAM, OTHER]);

        scheduler.execute_streams(&[OTHER]);

        let streams: Vec<_> = scheduler.streams_to_align(&owned).collect();
        assert_eq!(streams, [STREAM]);
    }

    #[test]
    fn a_write_by_the_owner_replaces_a_foreign_write() {
        let mut scheduler = scheduler();
        let owned = binding_on(STREAM);
        scheduler.register(OTHER, 1, &[STREAM], core::slice::from_ref(&owned));

        scheduler.register(STREAM, 2, &[STREAM, OTHER], core::slice::from_ref(&owned));

        let streams: Vec<_> = scheduler.streams_to_align(&owned).collect();
        assert_eq!(streams, [STREAM]);
    }

    /// Run the tasks queued as 1 and 2 on [`STREAM`] and 3 on [`OTHER`] together.
    fn run_two_streams(scheduler: &mut SchedulerMultiStream<MockTaskEnqueuer>) {
        scheduler.register(STREAM, 1, &[], &[]);
        scheduler.register(STREAM, 2, &[], &[]);
        scheduler.register(OTHER, 3, &[], &[]);
        scheduler.execute_streams(&[STREAM, OTHER]);
    }

    #[test]
    fn interleaving_runs_every_stream_on_the_first_alternately() {
        let mut scheduler = scheduler_with(SchedulerStrategy::Interleave);

        run_two_streams(&mut scheduler);

        assert_eq!(enqueued(&mut scheduler, STREAM), [1, 3, 2]);
        assert!(enqueued(&mut scheduler, OTHER).is_empty());
        assert!(
            scheduler.get_or_insert(&OTHER).flushes >= 1,
            "flushed first"
        );
    }

    #[test]
    fn a_sequence_runs_each_stream_on_itself() {
        let mut scheduler = scheduler();

        run_two_streams(&mut scheduler);

        assert_eq!(enqueued(&mut scheduler, STREAM), [1, 2]);
        assert_eq!(enqueued(&mut scheduler, OTHER), [3]);
    }

    #[test]
    fn an_isolated_stream_turns_interleaving_into_a_sequence() {
        let mut scheduler = scheduler_with(SchedulerStrategy::Interleave);
        scheduler.get_or_insert(&OTHER).isolated = true;

        run_two_streams(&mut scheduler);

        assert_eq!(enqueued(&mut scheduler, STREAM), [1, 2]);
        assert_eq!(enqueued(&mut scheduler, OTHER), [3]);
    }

    #[test]
    fn a_write_from_a_stream_folded_onto_the_same_slot_is_not_foreign() {
        let mut scheduler = scheduler();
        let owned = binding_on(STREAM);
        let folded = StreamId {
            value: STREAM.value + super::super::test_backend::MAX_STREAM_COUNT as u64,
        };

        scheduler.register(folded, 1, &[STREAM], core::slice::from_ref(&owned));

        let streams: Vec<_> = scheduler.streams_to_align(&owned).collect();
        assert_eq!(streams, [STREAM]);
    }
}
