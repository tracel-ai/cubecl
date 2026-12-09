use super::TaskEnqueuer;
use crate::memory_management::{ErrorGraph, FailureId};
use crate::server::BufferBinding;
use crate::stream::{StreamCreator, Tainter};
use alloc::vec::Vec;
use core::convert::Infallible;

/// A backend stream and the tasks queued on it that the scheduler has not run yet.
#[derive(Debug)]
pub struct ScheduledStream<B: TaskEnqueuer> {
    /// The tasks queued on this stream. Arrival usage: pushed per task, moved out whole when
    /// the stream executes.
    tasks: Vec<B::Task>,
    stream: B::Stream,
}

impl<B: TaskEnqueuer> ScheduledStream<B> {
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

    /// Move every queued task, in order, onto the end of `tasks`, leaving none queued.
    pub fn move_tasks(&mut self, tasks: &mut Vec<B::Task>) {
        tasks.append(&mut self.tasks);
    }
}

impl<B: TaskEnqueuer> Tainter for ScheduledStream<B> {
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
pub struct ScheduledStreamCreator<B: TaskEnqueuer> {
    backend: B,
}

impl<B: TaskEnqueuer> ScheduledStreamCreator<B> {
    /// The creator of `backend`'s streams.
    pub fn new(backend: B) -> Self {
        Self { backend }
    }
}

impl<B: TaskEnqueuer> StreamCreator for ScheduledStreamCreator<B> {
    type Stream = ScheduledStream<B>;
    type Error = Infallible;

    fn create(&mut self) -> Result<Self::Stream, Infallible> {
        Ok(ScheduledStream {
            tasks: Vec::new(),
            stream: self.backend.create_stream(),
        })
    }
}
