use super::SchedulerStreamBackend;
use crate::memory_management::{ErrorGraph, FailureId};
use crate::server::{BufferBinding, ServerError};
use crate::stream::{StreamFactory, StreamMemory};
use alloc::vec::Vec;

/// A backend stream and the tasks queued on it that the scheduler has not run yet.
#[derive(Debug)]
pub struct ScheduledStream<B: SchedulerStreamBackend> {
    /// The tasks queued on this stream. Arrival usage: pushed per task, handed off whole when
    /// the stream executes.
    tasks: Vec<B::Task>,
    stream: B::Stream,
}

impl<B: SchedulerStreamBackend> ScheduledStream<B> {
    /// The backend stream.
    pub fn stream(&self) -> &B::Stream {
        &self.stream
    }

    /// The backend stream, mutably.
    pub fn stream_mut(&mut self) -> &mut B::Stream {
        &mut self.stream
    }

    /// Queue `task`, and answer how many tasks are queued now.
    pub fn push(&mut self, task: B::Task) -> usize {
        self.tasks.push(task);
        self.tasks.len()
    }

    /// Every queued task, in order, leaving none queued. A hand-off: the schedule that runs
    /// them owns them from here, and the queue keeps a vector of the same capacity.
    pub fn take_tasks(&mut self) -> Vec<B::Task> {
        let capacity = self.tasks.capacity();
        core::mem::replace(&mut self.tasks, Vec::with_capacity(capacity))
    }
}

impl<B: SchedulerStreamBackend> StreamMemory for ScheduledStream<B> {
    fn failure(&self, binding: &BufferBinding) -> Option<FailureId> {
        self.stream.failure(binding)
    }

    fn taint(&mut self, binding: &BufferBinding, failure: FailureId, failures: &mut ErrorGraph) {
        self.stream.taint(binding, failure, failures)
    }

    fn written(&mut self, binding: &BufferBinding, failures: &mut ErrorGraph) {
        self.stream.written(binding, failures)
    }
}

/// Creates the [`ScheduledStream`]s of a scheduler's pool from its backend.
#[derive(Debug)]
pub struct ScheduledStreamCreator<B: SchedulerStreamBackend> {
    backend: B,
}

impl<B: SchedulerStreamBackend> ScheduledStreamCreator<B> {
    /// The creator of `backend`'s streams.
    pub fn new(backend: B) -> Self {
        Self { backend }
    }
}

impl<B: SchedulerStreamBackend> StreamFactory for ScheduledStreamCreator<B> {
    type Stream = ScheduledStream<B>;

    fn create(&mut self) -> Result<Self::Stream, ServerError> {
        Ok(ScheduledStream {
            tasks: Vec::new(),
            stream: self.backend.factory().create()?,
        })
    }
}
