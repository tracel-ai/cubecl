use super::{SchedulerPoolMarker, SchedulerRelocation, SchedulerStreamBackend};
use crate::{
    config::streaming::StreamingLogLevel,
    logging::ServerLogger,
    memory_management::{ErrorGraph, ManagedMemoryId},
    server::BufferBinding,
    stream::{FailureStore, Failures, StreamPool},
};
use alloc::{format, sync::Arc, vec, vec::Vec};
use cubecl_environment::stream::StreamId;

/// Represents a multi-stream scheduler that manages task execution across multiple streams.
#[derive(Debug)]
pub struct SchedulerMultiStream<B: SchedulerStreamBackend> {
    /// Pool of streams managed by the scheduler.
    pool: StreamPool<SchedulerPoolMarker<B>>,
    /// Every failure the device is still holding, and the write scope's
    /// scratch — see [`Failures`].
    failures: Failures,
    /// Strategy for scheduling tasks (e.g., Interleave or Sequential).
    strategy: SchedulerStrategy,
    /// Maximum number of tasks allowed per stream before execution is triggered.
    max_tasks: usize,
    /// Queued writes into buffers another stream owns. A binding names only its owner, so
    /// without this a later user would align with the owner and run before the write.
    foreign_writes: Vec<ForeignWrite>,
    /// Server logger.
    pub logger: Arc<ServerLogger>,
}

#[derive(Debug)]
struct ForeignWrite {
    owner: StreamId,
    memory: ManagedMemoryId,
    writer: StreamId,
    writer_index: usize,
}

/// Defines the scheduling strategy for task execution.
#[derive(Debug)]
pub enum SchedulerStrategy {
    /// Tasks from different streams are interleaved during execution.
    Interleave,
    /// Tasks from each stream are executed sequentially.
    Sequential,
}

impl<B: SchedulerStreamBackend> FailureStore for SchedulerMultiStream<B> {
    type Factory = SchedulerPoolMarker<B>;

    fn split(&mut self) -> (&mut StreamPool<Self::Factory>, &mut Failures) {
        (&mut self.pool, &mut self.failures)
    }

    fn parts(&self) -> (&StreamPool<Self::Factory>, &Failures) {
        (&self.pool, &self.failures)
    }
}

/// Options for configuring a `SchedulerMultiStream`.
#[derive(Debug)]
pub struct SchedulerMultiStreamOptions {
    /// Maximum number of streams allowed in the pool.
    pub max_stream_count: u8,
    /// Maximum number of tasks per stream before execution is triggered.
    pub max_tasks: usize,
    /// The scheduling strategy to use.
    pub strategy: SchedulerStrategy,
}

impl<B: SchedulerStreamBackend> SchedulerMultiStream<B> {
    /// Creates a new `SchedulerMultiStream` with the given backend and options.
    pub fn new(
        logger: Arc<ServerLogger>,
        backend: B,
        options: SchedulerMultiStreamOptions,
    ) -> Self {
        Self {
            pool: StreamPool::new(SchedulerPoolMarker { backend }, options.max_stream_count, 0),
            failures: Failures::new(logger.clone()),
            max_tasks: options.max_tasks,
            strategy: options.strategy,
            foreign_writes: Vec::new(),
            logger,
        }
    }

    /// Returns a mutable reference to the backend stream for a given stream ID.
    pub fn stream(&mut self, stream_id: &StreamId) -> &mut B::Stream {
        let stream = self.pool.get_mut(stream_id);
        &mut stream.stream
    }

    /// The stream at `stream_id` and the device's failure store together, for
    /// the paths that hand the store to the stream's memory manager — every
    /// reserve, bind and cleanup, since those are where slices shed the
    /// failures they carry.
    pub fn stream_and_failures(
        &mut self,
        stream_id: &StreamId,
    ) -> (&mut B::Stream, &mut ErrorGraph) {
        let stream = self.pool.get_mut(stream_id);
        (&mut stream.stream, self.failures.graph_mut())
    }

    /// Mutable access to the scheduling backend, e.g. to change the
    /// configuration new streams are created with. Already-created streams are
    /// unaffected.
    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.pool.factory_mut().backend
    }

    /// Read-only iterator over initialized backend streams.
    pub fn streams(&self) -> impl Iterator<Item = &B::Stream> {
        self.pool.streams().map(|s| &s.stream)
    }

    /// Synthetic [`StreamId`]s, one per initialized stream (see [`StreamPool::stream_ids`]).
    pub fn stream_ids(&self) -> impl Iterator<Item = StreamId> + '_ {
        self.pool.stream_ids()
    }

    /// The streams, as relocating `stream_id`'s memory needs them.
    pub fn relocating(&mut self, stream_id: StreamId) -> SchedulerRelocation<'_, B> {
        SchedulerRelocation {
            scheduler: self,
            stream_id,
        }
    }

    /// Run every stream's queued tasks, then flush each stream with the
    /// backend: what a caller about to touch memory any stream may use waits
    /// on first.
    pub fn flush_all(&mut self) {
        let stream_ids: Vec<_> = self.stream_ids().collect();
        self.execute_streams(stream_ids);
        let graph = self.failures.graph_mut();
        for stream in self.pool.streams_mut() {
            B::flush(&mut stream.stream, graph);
        }
    }

    /// The streams a task using `binding` must follow: the one that owns it, and the one with a
    /// queued write into it when that is another.
    pub fn streams_to_align(&self, binding: &BufferBinding) -> impl Iterator<Item = StreamId> {
        let id = binding.memory.descriptor().id();
        let writer = self
            .foreign_writes
            .iter()
            .find(|write| write.owner == binding.stream && write.memory == id)
            .map(|write| write.writer);
        core::iter::once(binding.stream).chain(writer)
    }

    /// Records that a task registered on `writer` writes `binding`, which a later user of the
    /// binding then aligns with until `writer` executes. A write by the owner need not be
    /// recorded: it already aligned with any pending writer, and executing that writer drops it.
    fn record_write(&mut self, writer: StreamId, binding: &BufferBinding) {
        let owner = binding.stream;
        let memory = binding.memory.descriptor().id();
        self.foreign_writes
            .retain(|write| write.owner != owner || write.memory != memory);
        if owner != writer {
            let writer_index = self.pool.stream_index(&writer);
            self.foreign_writes.push(ForeignWrite {
                owner,
                memory,
                writer,
                writer_index,
            });
        }
    }

    /// Registers a task for execution on a specific stream, ensuring stream alignment.
    ///
    /// `written` names the buffers the task writes, so a later user of one aligns with this task.
    pub fn register(
        &mut self,
        stream_id: StreamId,
        task: B::Task,
        args_streams: &[StreamId],
        written: &[BufferBinding],
    ) {
        // Align streams to ensure dependencies are handled correctly.
        self.align_streams(stream_id, args_streams);
        for binding in written {
            self.record_write(stream_id, binding);
        }

        // Get the stream for the given stream ID and add the task to its queue.
        let current = self.pool.get_mut(&stream_id);
        current.tasks.push(task);

        // If the task queue exceeds the maximum, execute the stream.
        if current.tasks.len() >= self.max_tasks {
            self.execute_streams(vec![stream_id]);
        }
    }

    /// Aligns streams by flushing tasks from streams that conflict with the given bindings.
    pub(crate) fn align_streams(&mut self, stream_id: StreamId, args_streams: &[StreamId]) {
        let mut to_flush = Vec::new();
        // Get the index of the target stream.
        let index = self.pool.stream_index(&stream_id);

        // Identify streams that need to be flushed due to conflicting bindings.
        for arg_stream in args_streams {
            let index_stream = self.pool.stream_index(arg_stream);
            if index != index_stream {
                to_flush.push(*arg_stream);

                self.logger.log_streaming(
                    |level| matches!(level, StreamingLogLevel::Full),
                    || format!("Binding on {} is shared on {}", arg_stream, stream_id),
                );
            }
        }

        // If no streams need flushing, return early.
        if to_flush.is_empty() {
            return;
        }

        self.logger.log_streaming(
            |level| !matches!(level, StreamingLogLevel::Disabled),
            || {
                format!(
                    "Flushing streams {to_flush:?} before registering more tasks on {stream_id}"
                )
            },
        );
        // Execute the streams that need to be flushed.
        self.execute_streams(to_flush);
    }

    /// Executes tasks from the specified streams based on the scheduling strategy.
    pub fn execute_streams(&mut self, stream_ids: Vec<StreamId>) {
        let mut indices = Vec::with_capacity(stream_ids.len());

        // Collect unique stream indices to avoid redundant processing.
        for id in stream_ids {
            let index = self.pool.stream_index(&id);
            if !indices.contains(&index) {
                indices.push(index);
            }
        }
        self.foreign_writes
            .retain(|write| !indices.contains(&write.writer_index));

        // Create schedules for each stream to be executed, noting on the way
        // whether any of them refuses to have its tasks interleaved (see
        // [`SchedulerStreamBackend::requires_isolation`]).
        let mut schedules = Vec::new();
        let mut isolation = false;
        for index in indices {
            let stream = unsafe { self.pool.get_mut_index(index) }; // Note: `unsafe` usage assumes valid index.
            isolation |= B::requires_isolation(&stream.stream);
            let tasks = stream.flush();
            let num_tasks = tasks.len();

            schedules.push(Schedule {
                tasks: tasks.into_iter(),
                num_tasks,
                stream_index: index,
            });
        }

        // If no schedules were created, return early.
        if schedules.is_empty() {
            return;
        }

        // Execute schedules based on the configured strategy. Interleaving is
        // suspended while any involved stream requires isolation; the
        // sequential path keeps every task on the stream that owns it.
        match self.strategy {
            SchedulerStrategy::Interleave if !isolation => {
                self.execute_schedules_interleave(schedules)
            }
            _ => self.execute_schedules_sequence(schedules),
        }
    }

    /// Executes schedules sequentially, processing each stream's tasks in order.
    fn execute_schedules_sequence(&mut self, schedules: Vec<Schedule<B>>) {
        for schedule in schedules {
            let stream = unsafe { self.pool.get_mut_index(schedule.stream_index) }; // Note: `unsafe` usage assumes valid index.
            for task in schedule.tasks {
                // Enqueue each task on the stream.
                B::enqueue(task, &mut stream.stream, self.failures.graph_mut());
            }

            // Makes sure the tasks are ordered on the compute queue.
            B::flush(&mut stream.stream, self.failures.graph_mut());
        }
    }

    //// Executes schedules in an interleaved manner, alternating tasks from different streams.
    ///
    /// We chose the first stream as the one executing the tasks, ensuring proper ordering by
    /// flushing all other streams first and flushing the execution stream at the end.
    /// This way, we ensure that most tasks are actually interleaved on the real compute queue
    /// shared across all streams.
    fn execute_schedules_interleave(&mut self, mut schedules: Vec<Schedule<B>>) {
        // Makes sure the tasks are ordered on the compute queue.
        for schedule in schedules.iter_mut().skip(1) {
            let stream = unsafe { self.pool.get_mut_index(schedule.stream_index) };
            B::flush(&mut stream.stream, self.failures.graph_mut());
        }

        let execution_index = schedules.first().expect("At least one stream").stream_index;
        let stream = unsafe { self.pool.get_mut_index(execution_index) };

        // Find the maximum number of tasks across all schedules.
        let num_tasks_max = schedules
            .iter()
            .map(|s| s.num_tasks)
            .max()
            .expect("At least one schedule");

        // Iterate through tasks, interleaving them across streams.
        for _ in 0..num_tasks_max {
            for schedule in schedules.iter_mut() {
                // If there are tasks remaining in the schedule, enqueue the next one.
                if let Some(task) = schedule.tasks.next() {
                    B::enqueue(task, &mut stream.stream, self.failures.graph_mut());
                }
            }
        }

        // Making sure all tasks are registered to the queue.
        B::flush(&mut stream.stream, self.failures.graph_mut());
    }
}

// Represents a schedule for executing tasks on a specific stream.
struct Schedule<B: SchedulerStreamBackend> {
    // Iterator over the tasks to be executed.
    tasks: alloc::vec::IntoIter<B::Task>,
    // Number of tasks in the schedule.
    num_tasks: usize,
    // Index of the stream in the pool.
    stream_index: usize,
}
