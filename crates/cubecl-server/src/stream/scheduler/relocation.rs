use super::{SchedulerMultiStream, SchedulerStreamBackend};
use crate::memory_management::ManagedMemoryBinding;
use crate::memory_management::relocation::{
    DeviceRelocator, RelocationNeed, RelocationReason, RelocationScope, StreamRelocator,
    StreamsSubmitted,
};
use crate::server::ServerError;
use alloc::vec::Vec;
use cubecl_environment::stream::StreamId;

/// A scheduler's streams, relocating one stream's memory: every stream's
/// queued tasks run and are flushed first, since a queued task holds the
/// addresses its buffers resolved to.
pub struct SchedulerRelocation<'a, B: SchedulerStreamBackend> {
    pub(super) scheduler: &'a mut SchedulerMultiStream<B>,
    pub(super) stream_id: StreamId,
}

impl<B> DeviceRelocator for SchedulerRelocation<'_, B>
where
    B: SchedulerStreamBackend,
    B::Stream: StreamRelocator,
{
    fn relocation_need(&mut self, scope: RelocationScope) -> RelocationNeed {
        match scope {
            RelocationScope::Stream => self.stream_need(),
            RelocationScope::Device => RelocationNeed::of_device(
                self.scheduler
                    .streams()
                    .map(|stream| stream.relocation_state().need),
            ),
        }
    }

    fn relocate_memory(&mut self, scope: RelocationScope, reason: RelocationReason) {
        if self.relocation_need(RelocationScope::Device) == RelocationNeed::Recording {
            return;
        }
        let stream_ids: Vec<_> = match scope {
            RelocationScope::Stream => alloc::vec![self.stream_id],
            RelocationScope::Device => self.scheduler.stream_ids().collect(),
        };
        self.scheduler.flush_all();
        // SAFETY: `flush_all` just ran every stream's queued tasks and flushed
        // each stream with the backend, which submits what it queued (and on
        // the CPU, runs it); nothing is issued until the loop below returns,
        // since the scheduler stays borrowed for the whole call.
        let submitted = unsafe { StreamsSubmitted::new() };
        for stream_id in stream_ids {
            let (stream, failures) = self.scheduler.stream_and_failures(&stream_id);
            stream.relocate(reason, &submitted, failures);
        }
    }

    fn cleanup_memory(&mut self) {
        let (stream, failures) = self.scheduler.stream_and_failures(&self.stream_id);
        stream.cleanup_memory(failures);
    }
}

impl<B> SchedulerRelocation<'_, B>
where
    B: SchedulerStreamBackend,
    B::Stream: StreamRelocator,
{
    /// Move every allocation of `kept` that sits on a graph-guarded page on this stream off the
    /// shared room, after flushing every stream's queued work.
    ///
    /// # Errors
    ///
    /// Refused while any stream records, and returns any failure reported while allocating or
    /// copying a kept allocation.
    pub fn move_apart(&mut self, kept: &[ManagedMemoryBinding]) -> Result<(), ServerError> {
        if kept.is_empty() {
            return Ok(());
        }
        self.refuse_while_recording()?;
        self.scheduler.flush_all();
        // SAFETY: `flush_all` just ran every stream's queued tasks and flushed each stream with
        // the backend; nothing is issued while the scheduler stays borrowed below.
        let submitted = unsafe { StreamsSubmitted::new() };
        let (stream, failures) = self.scheduler.stream_and_failures(&self.stream_id);
        stream.move_apart(kept, &submitted, failures)
    }
}

impl<B> SchedulerRelocation<'_, B>
where
    B: SchedulerStreamBackend,
    B::Stream: StreamRelocator,
{
    /// The relocating stream's need, resolved against the bytes every
    /// stream's memory holds.
    fn stream_need(&mut self) -> RelocationNeed {
        let need = self
            .scheduler
            .stream(&self.stream_id)
            .relocation_state()
            .need;
        need.resolve(|| {
            self.scheduler
                .streams()
                .map(|stream| stream.relocation_state().allocated_bytes)
                .sum()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logging::ServerLogger;
    use crate::memory_management::ManagedMemoryHandle;
    use crate::memory_management::relocation::StreamRelocationState;
    use crate::memory_management::{ErrorGraph, FailureId};
    use crate::server::BufferBinding;
    use crate::stream::{
        SchedulerMultiStreamOptions, SchedulerStrategy, StreamFactory, StreamMemory,
    };
    use alloc::sync::Arc;
    use alloc::vec;

    #[derive(Debug)]
    struct MockStream {
        need: RelocationNeed,
        flushes: usize,
        moved_counts: Vec<usize>,
    }

    impl Default for MockStream {
        fn default() -> Self {
            Self {
                need: RelocationNeed::Nothing,
                flushes: 0,
                moved_counts: Vec::new(),
            }
        }
    }

    impl StreamMemory for MockStream {
        fn failure(&self, _binding: &BufferBinding) -> Option<FailureId> {
            None
        }

        fn taint(
            &mut self,
            _binding: &BufferBinding,
            _failure: FailureId,
            _failures: &mut ErrorGraph,
        ) {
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
    struct MockFactory;

    impl StreamFactory for MockFactory {
        type Stream = MockStream;

        fn create(&mut self) -> Result<Self::Stream, ServerError> {
            Ok(MockStream::default())
        }
    }

    #[derive(Debug, Default)]
    struct MockBackend {
        factory: MockFactory,
    }

    impl SchedulerStreamBackend for MockBackend {
        type Task = ();
        type Stream = MockStream;
        type Factory = MockFactory;

        fn enqueue(_task: Self::Task, _stream: &mut Self::Stream, _failures: &mut ErrorGraph) {}

        fn flush(stream: &mut Self::Stream, _failures: &mut ErrorGraph) {
            stream.flushes += 1;
        }

        fn factory(&mut self) -> &mut Self::Factory {
            &mut self.factory
        }
    }

    fn scheduler() -> SchedulerMultiStream<MockBackend> {
        SchedulerMultiStream::new(
            Arc::new(ServerLogger::default()),
            MockBackend::default(),
            SchedulerMultiStreamOptions {
                max_stream_count: 4,
                max_tasks: 8,
                strategy: SchedulerStrategy::Sequential,
            },
        )
    }

    #[test]
    fn move_apart_skips_flush_when_kept_is_empty() {
        let mut scheduler = scheduler();
        let stream_id = StreamId { value: 1 };
        let _ = scheduler.stream(&stream_id);

        scheduler
            .relocating(stream_id)
            .move_apart(&[])
            .expect("empty move_apart should succeed");

        let stream = scheduler.stream(&stream_id);
        assert_eq!(stream.flushes, 0);
        assert!(stream.moved_counts.is_empty());
    }

    #[test]
    fn move_apart_refuses_while_recording() {
        let mut scheduler = scheduler();
        let stream_id = StreamId { value: 1 };
        scheduler.stream(&stream_id).need = RelocationNeed::Recording;
        let kept = [ManagedMemoryHandle::new().to_binding()];

        let result = scheduler.relocating(stream_id).move_apart(&kept);

        assert!(result.is_err());
        let stream = scheduler.stream(&stream_id);
        assert_eq!(stream.flushes, 0);
        assert!(stream.moved_counts.is_empty());
    }

    #[test]
    fn move_apart_flushes_streams_before_moving_kept() {
        let mut scheduler = scheduler();
        let stream_id = StreamId { value: 1 };
        let other_id = StreamId { value: 2 };
        let _ = scheduler.stream(&stream_id);
        let _ = scheduler.stream(&other_id);
        let kept = [ManagedMemoryHandle::new().to_binding()];

        scheduler
            .relocating(stream_id)
            .move_apart(&kept)
            .expect("move_apart should succeed");

        assert!(scheduler.stream(&other_id).flushes >= 1);
        let stream = scheduler.stream(&stream_id);
        assert!(stream.flushes >= 1);
        assert_eq!(stream.moved_counts, vec![1]);
    }
}
