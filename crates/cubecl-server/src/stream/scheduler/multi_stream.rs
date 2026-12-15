use super::{ScheduledStreamCreator, Scheduler, SchedulerRelocation, TaskEnqueuer};
use crate::logging::ServerLogger;
use crate::memory_management::{ErrorGraph, ManagedMemoryBinding};
use crate::server::{BufferBinding, ServerError};
use crate::stream::{PoolTainter, StreamPool, TainterLender};
use alloc::sync::Arc;
use cubecl_environment::stream::StreamId;

/// A device's streams, whose tasks a scheduler queues per stream and runs in order across the
/// streams whose buffers they share, and the failures their memory carries.
///
/// Logical streams fold onto a pool of backend streams, `id % max_stream_count`, created on
/// first use.
///
/// # Assumptions
///
/// - `max_stream_count` is nonzero.
/// - A task is registered with the streams of every buffer it binds, as
///   [`streams_to_align`](Self::streams_to_align) names them, and every buffer it writes.
/// - Every allocated binding handed to tainting methods was bound by a stream of this pool, or
///   its slot was never created.
///
/// # Guarantees
///
/// - A task runs after every task registered earlier on the stream of a buffer it binds, and
///   after every task registered earlier on another stream that writes that buffer.
/// - A stream runs its queued tasks once it holds `max_task_count` of them, and runs on itself
///   alone while [`TaskEnqueuer::requires_isolation`] holds.
/// - Slice lookups and taints on an unshared allocated binding whose slot was never created are
///   skipped, and shared peer memory carries settled failures in its write failure record.
///
/// Not guaranteed: a write is not ordered after another stream's earlier read of the same
/// buffer.
#[derive(Debug)]
pub struct SchedulerMultiStream<B: TaskEnqueuer> {
    tainter: PoolTainter<ScheduledStreamCreator<B>>,
    scheduler: Scheduler<B>,
}

/// Defines the scheduling strategy for task execution.
#[derive(Debug)]
pub enum SchedulerStrategy {
    /// Tasks from different streams are interleaved on the first stream's queue.
    Interleave,
    /// Tasks from each stream are executed on that stream, a stream after the other.
    Sequential,
}

/// Options for configuring a [`SchedulerMultiStream`].
#[derive(Debug)]
pub struct SchedulerMultiStreamOptions {
    /// How many backend streams the logical streams fold onto.
    pub max_stream_count: u8,
    /// How many tasks a stream queues before they run.
    pub max_task_count: usize,
    /// The scheduling strategy to use.
    pub strategy: SchedulerStrategy,
}

impl<B: TaskEnqueuer> SchedulerMultiStream<B> {
    /// A multi-stream of `backend`'s streams, as `options` say.
    ///
    /// # Panics
    ///
    /// When `options.max_stream_count` is zero, against the Assumption that it is nonzero.
    pub fn new(
        logger: Arc<ServerLogger>,
        backend: B,
        options: SchedulerMultiStreamOptions,
    ) -> Self {
        let creator = ScheduledStreamCreator::new(backend);
        let pool = StreamPool::new(creator, options.max_stream_count);
        Self {
            tainter: PoolTainter::new(pool, logger),
            scheduler: Scheduler::new(options.strategy, options.max_task_count),
        }
    }

    /// The server's logger.
    pub fn logger(&self) -> &Arc<ServerLogger> {
        self.tainter.parts().logger
    }

    /// The backend stream on `stream_id`'s slot, when it was created.
    ///
    /// # Guarantees
    ///
    /// Side-effect-free: never creates a stream slot.
    pub fn get(&self, stream_id: &StreamId) -> Option<&B::Stream> {
        Some(self.tainter.parts().pool.get(stream_id)?.stream())
    }

    /// Every created backend stream.
    pub fn streams(&self) -> impl Iterator<Item = &B::Stream> {
        self.tainter
            .parts()
            .pool
            .streams()
            .map(|slot| slot.stream())
    }

    /// The backend stream on `stream_id`'s slot, created if it does not exist yet.
    pub fn get_or_insert(&mut self, stream_id: &StreamId) -> &mut B::Stream {
        self.get_or_insert_and_failures(stream_id).0
    }

    /// The backend stream on `stream_id`'s slot, created if it does not exist yet, and the
    /// device's failure graph together, for the paths that hand the graph to the stream's
    /// memory: every reserve, bind and cleanup, where slices shed the failures they carry.
    pub fn get_or_insert_and_failures(
        &mut self,
        stream_id: &StreamId,
    ) -> (&mut B::Stream, &mut ErrorGraph) {
        let (pool, graph, _) = self.tainter.parts_mut();
        let stream = pool.get_or_insert(stream_id);
        (stream.stream_mut(), graph)
    }

    /// One id per created stream, each of which folds back onto its stream.
    pub fn stream_ids(&self) -> impl Iterator<Item = StreamId> + '_ {
        self.tainter.parts().pool.stream_ids()
    }

    /// The streams, as relocating `stream_id`'s memory needs them.
    pub fn relocating(&mut self, stream_id: StreamId) -> SchedulerRelocation<'_, B> {
        SchedulerRelocation::new(&mut self.tainter, &mut self.scheduler, stream_id)
    }

    /// The streams a task using `binding` must follow: the one that owns it, and the one with a
    /// queued write into it when that is another.
    pub fn streams_to_align(&self, binding: &BufferBinding) -> impl Iterator<Item = StreamId> {
        self.scheduler.streams_to_align(binding)
    }

    /// Queue `task` on `stream_id`, after running the queued tasks of every other stream of
    /// `args_streams`, and note that it writes `written`, so a later user of one of those
    /// buffers follows it.
    pub fn register(
        &mut self,
        stream_id: StreamId,
        task: B::Task,
        args_streams: &[StreamId],
        written: &[BufferBinding],
    ) {
        self.scheduler
            .schedule(&mut self.tainter, stream_id, task, args_streams, written);
    }

    /// Run the queued tasks of `stream_ids`.
    pub fn execute_streams(&mut self, stream_ids: &[StreamId]) {
        self.scheduler.execute(&mut self.tainter, stream_ids);
    }

    /// Fails when the bytes `handles` name carry a failure: a read of them would hand back
    /// whatever was in memory before the work that failed to write them.
    ///
    /// # Errors
    ///
    /// [`ServerError::Several`] naming every failure the buffers carry, each once however many
    /// buffers carry it, and every buffer that was never allocated.
    pub fn ensure_written<'a>(
        &self,
        handles: impl Iterator<Item = &'a BufferBinding>,
    ) -> Result<(), ServerError> {
        self.tainter.ensure_written(handles)
    }

    /// Taint the bytes every binding in `written` names with `error`: the work that was going
    /// to write them did not run.
    pub fn taint<'a>(
        &mut self,
        error: ServerError,
        written: impl Iterator<Item = &'a BufferBinding>,
    ) {
        self.tainter.taint(error, written);
    }

    /// Record `error` as the reason `memory` was never allocated, so a read of it reports that
    /// error.
    pub fn fail_unallocated(&mut self, memory: &ManagedMemoryBinding, error: ServerError) {
        self.tainter.fail_unallocated(memory, error);
    }
}

impl<B: TaskEnqueuer> TainterLender for SchedulerMultiStream<B> {
    type Creator = ScheduledStreamCreator<B>;

    fn lend_tainter(&mut self) -> &mut PoolTainter<Self::Creator> {
        &mut self.tainter
    }
}
