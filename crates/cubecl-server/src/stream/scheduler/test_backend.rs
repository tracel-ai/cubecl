//! A scheduler backend whose streams note what runs on them and manage no memory.

use super::{SchedulerMultiStream, SchedulerMultiStreamOptions, SchedulerStrategy, TaskEnqueuer};
use crate::memory_management::relocation::{
    RelocationNeed, RelocationReason, StreamRelocationState, StreamRelocator, StreamsSubmitted,
};
use crate::memory_management::{ErrorGraph, FailureId, ManagedMemoryBinding};
use crate::server::{BufferBinding, ServerError};
use crate::stream::Tainter;
use alloc::sync::Arc;
use alloc::vec::Vec;

pub const MAX_STREAM_COUNT: u8 = 4;
pub const MAX_TASK_COUNT: usize = 8;

#[derive(Debug)]
pub struct MockStream {
    pub need: RelocationNeed,
    pub flushes: usize,
    pub moved_counts: Vec<usize>,
    /// The tasks enqueued on this stream, in order.
    pub enqueued: Vec<u32>,
    pub isolated: bool,
}

impl Default for MockStream {
    fn default() -> Self {
        Self {
            need: RelocationNeed::Nothing,
            flushes: 0,
            moved_counts: Vec::new(),
            enqueued: Vec::new(),
            isolated: false,
        }
    }
}

impl Tainter for MockStream {
    fn failure(&self, _binding: &BufferBinding) -> Option<FailureId> {
        None
    }

    fn taint(&mut self, _binding: &BufferBinding, _failure: FailureId, _failures: &mut ErrorGraph) {
    }

    fn written(&mut self, _binding: &BufferBinding, _failures: &mut ErrorGraph) {}
}

impl StreamRelocator for MockStream {
    fn relocation_state(&self) -> StreamRelocationState {
        StreamRelocationState {
            need: self.need,
            allocated_bytes: 0,
        }
    }

    fn relocate(
        &mut self,
        _reason: RelocationReason,
        _submitted: &StreamsSubmitted,
        _failures: &mut ErrorGraph,
    ) {
    }

    fn cleanup_memory(&mut self, _failures: &mut ErrorGraph) {}

    fn move_apart(
        &mut self,
        kept: &[ManagedMemoryBinding],
        _submitted: &StreamsSubmitted,
        _failures: &mut ErrorGraph,
    ) -> Result<(), ServerError> {
        self.moved_counts.push(kept.len());
        Ok(())
    }
}

#[derive(Debug, Default)]
pub struct MockTaskEnqueuer;

impl TaskEnqueuer for MockTaskEnqueuer {
    type Task = u32;
    type Stream = MockStream;

    fn enqueue(task: Self::Task, stream: &mut Self::Stream, _failures: &mut ErrorGraph) {
        stream.enqueued.push(task);
    }

    fn flush(stream: &mut Self::Stream) {
        stream.flushes += 1;
    }

    fn create_stream(&mut self) -> Self::Stream {
        MockStream::default()
    }

    fn requires_isolation(stream: &Self::Stream) -> bool {
        stream.isolated
    }
}

/// A sequential scheduler of [`MockTaskEnqueuer`] streams.
pub fn scheduler() -> SchedulerMultiStream<MockTaskEnqueuer> {
    scheduler_with(SchedulerStrategy::Sequential)
}

/// A scheduler of [`MockTaskEnqueuer`] streams running by `strategy`.
pub fn scheduler_with(strategy: SchedulerStrategy) -> SchedulerMultiStream<MockTaskEnqueuer> {
    SchedulerMultiStream::new(
        Arc::default(),
        MockTaskEnqueuer::default(),
        SchedulerMultiStreamOptions {
            max_stream_count: MAX_STREAM_COUNT,
            max_task_count: MAX_TASK_COUNT,
            strategy,
        },
    )
}
