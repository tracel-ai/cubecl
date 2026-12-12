use super::TaskEnqueuer;
use crate::memory_management::{ErrorGraph, FailureId};
use crate::server::BufferBinding;
use crate::stream::Tainter;
use alloc::vec::Vec;

/// A backend stream and the tasks queued on it that the scheduler has not run yet.
#[derive(Debug)]
pub struct ScheduledStream<B: TaskEnqueuer> {
    /// The tasks queued on this stream. Arrival usage: pushed per task, moved out whole when
    /// the stream executes.
    tasks: Vec<B::Task>,
    stream: B::Stream,
}

impl<B: TaskEnqueuer> ScheduledStream<B> {
    /// `stream`, with no task queued.
    pub fn new(stream: B::Stream) -> Self {
        Self {
            tasks: Vec::new(),
            stream,
        }
    }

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
