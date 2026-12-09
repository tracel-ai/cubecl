use crate::memory_management::ErrorGraph;
use crate::stream::{StreamCreator, Tainter};

/// The streams of a backend whose tasks a [`SchedulerMultiStream`](super::SchedulerMultiStream)
/// queues and then enqueues, in order, on one of them.
///
/// # Assumptions
///
/// - The stream creator never fails: a scheduler creates its streams on first use, where no
///   error can be returned.
///
/// # Guarantees
///
/// - Tasks enqueued on a stream run in the order they were enqueued, and after everything a
///   [`flush`](Self::flush) of another stream submitted before them.
pub trait TaskEnqueuer {
    /// One unit of work, queued until the scheduler runs it.
    type Task: core::fmt::Debug;
    /// A stream of this backend, which exposes the memory its kernels see.
    type Stream: core::fmt::Debug + Tainter;
    /// The creator of the backend's streams.
    type Factory: StreamCreator<Stream = Self::Stream>;

    /// Enqueue `task` on `stream`. Running a task reserves memory, which hands the device's
    /// `failures` to the stream's memory: reserving is where a pool sheds the failures its
    /// slices carry.
    fn enqueue(task: Self::Task, stream: &mut Self::Stream, failures: &mut ErrorGraph);

    /// Submit everything enqueued on `stream`, so work another stream submits later runs after
    /// it.
    fn flush(stream: &mut Self::Stream);

    /// The creator of the backend's streams.
    fn factory(&mut self) -> &mut Self::Factory;

    /// Whether `stream` requires its tasks to run on itself alone: none of its tasks interleaved
    /// onto another stream, and no other stream's onto it. A graph capture requires it for its
    /// whole prepare to record window. Defaults to `false`.
    fn requires_isolation(_stream: &Self::Stream) -> bool {
        false
    }
}
