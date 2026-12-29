use super::{ScheduledStreamCreator, Scheduler, TaskEnqueuer};
use crate::memory_management::ManagedMemoryBinding;
use crate::memory_management::relocation::{
    DeviceRelocator, RelocationNeed, RelocationReason, RelocationScope, StreamRelocator,
    StreamsSubmitted,
};
use crate::server::ServerError;
use crate::stream::{PoolTainter, StreamPool};
use cubecl_environment::stream::StreamId;

/// A scheduler's streams, relocating one stream's memory: every stream's queued tasks run and
/// are flushed first, since a queued task holds the addresses its buffers resolved to.
///
/// # Guarantees
///
/// - Nothing moves while a stream of the device records: the need is `Recording` then, and a
///   relocation does nothing.
/// - Every stream's queued tasks run and every stream is flushed before a byte moves.
/// - Asking what a relocation needs creates no stream.
pub struct SchedulerRelocation<'a, B: TaskEnqueuer> {
    tainter: &'a mut PoolTainter<ScheduledStreamCreator<B>>,
    scheduler: &'a mut Scheduler<B>,
    stream_id: StreamId,
}

impl<B> DeviceRelocator for SchedulerRelocation<'_, B>
where
    B: TaskEnqueuer,
    B::Stream: StreamRelocator,
{
    fn relocation_need(&mut self, scope: RelocationScope) -> RelocationNeed {
        Self::need_of(self.tainter.parts().pool, self.stream_id, scope)
    }

    fn relocate_memory(&mut self, scope: RelocationScope, reason: RelocationReason) {
        if self.relocation_need(RelocationScope::Device) == RelocationNeed::Recording {
            return;
        }
        self.scheduler.flush_all(self.tainter);
        // SAFETY: `flush_all` just ran every stream's queued tasks and flushed each stream with
        // the backend, which submits what it queued (and on the CPU, runs it); nothing is
        // issued until the relocation returns, since the scheduler stays borrowed for the call.
        let submitted = unsafe { StreamsSubmitted::new() };
        Self::relocate(self.tainter, self.stream_id, scope, reason, &submitted);
    }

    fn cleanup_memory(&mut self) {
        let (pool, graph, _) = self.tainter.parts_mut();
        if let Some(stream) = pool.get_mut(&self.stream_id) {
            stream.stream_mut().cleanup_memory(graph);
        }
    }
}

impl<B> SchedulerRelocation<'_, B>
where
    B: TaskEnqueuer,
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
        self.scheduler.flush_all(self.tainter);
        // SAFETY: `flush_all` just ran every stream's queued tasks and flushed each stream with
        // the backend; nothing is issued while the scheduler stays borrowed below.
        let submitted = unsafe { StreamsSubmitted::new() };
        let (pool, graph, _) = self.tainter.parts_mut();
        let stream = pool.get_or_insert(&self.stream_id);
        stream.stream_mut().move_apart(kept, &submitted, graph)
    }
}

impl<'a, B: TaskEnqueuer> SchedulerRelocation<'a, B> {
    /// The streams of `tainter`, run by `scheduler`, relocating `stream_id`'s memory.
    pub(crate) fn new(
        tainter: &'a mut PoolTainter<ScheduledStreamCreator<B>>,
        scheduler: &'a mut Scheduler<B>,
        stream_id: StreamId,
    ) -> Self {
        Self {
            tainter,
            scheduler,
            stream_id,
        }
    }
}

impl<B> SchedulerRelocation<'_, B>
where
    B: TaskEnqueuer,
    B::Stream: StreamRelocator,
{
    /// What relocating `scope` needs: for the stream `stream_id`, its own need resolved against the
    /// bytes every stream's memory holds; for the device, every stream's need joined.
    fn need_of(
        pool: &StreamPool<ScheduledStreamCreator<B>>,
        stream_id: StreamId,
        scope: RelocationScope,
    ) -> RelocationNeed {
        match scope {
            RelocationScope::Stream => Self::stream_need(pool, stream_id),
            RelocationScope::Device => RelocationNeed::of_device(
                pool.streams()
                    .map(|stream| stream.stream().relocation_state().need),
            ),
        }
    }

    /// The need of `stream_id`'s memory, resolved against the bytes every stream's memory holds. A
    /// stream never created holds nothing to move: it needs nothing, unless a stream of the device
    /// records.
    fn stream_need(
        pool: &StreamPool<ScheduledStreamCreator<B>>,
        stream_id: StreamId,
    ) -> RelocationNeed {
        let Some(stream) = pool.get(&stream_id) else {
            return Self::uncreated_need(pool);
        };
        let need = stream.stream().relocation_state().need;
        need.resolve(|| {
            pool.streams()
                .map(|stream| stream.stream().relocation_state().allocated_bytes)
                .sum()
        })
    }

    /// The need of a stream never created: [`Recording`](RelocationNeed::Recording) while a stream of
    /// the device records, since nothing may move then, and nothing otherwise.
    fn uncreated_need(pool: &StreamPool<ScheduledStreamCreator<B>>) -> RelocationNeed {
        let recording = pool
            .streams()
            .any(|stream| stream.stream().relocation_state().need == RelocationNeed::Recording);
        RelocationNeed::Nothing.while_recording(recording)
    }

    /// Move what `scope`'s memory holds on outdated pages, once every stream was flushed.
    fn relocate(
        tainter: &mut PoolTainter<ScheduledStreamCreator<B>>,
        stream_id: StreamId,
        scope: RelocationScope,
        reason: RelocationReason,
        submitted: &StreamsSubmitted,
    ) {
        let (pool, graph, _) = tainter.parts_mut();
        match scope {
            RelocationScope::Stream => {
                if let Some(stream) = pool.get_mut(&stream_id) {
                    stream.stream_mut().relocate(reason, submitted, graph);
                }
            }
            RelocationScope::Device => pool
                .streams_mut()
                .for_each(|stream| stream.stream_mut().relocate(reason, submitted, graph)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_backend::{MockTaskEnqueuer, scheduler};
    use super::*;
    use crate::memory_management::ManagedMemoryHandle;
    use crate::stream::SchedulerMultiStream;

    const STREAM: StreamId = StreamId { value: 1 };
    const OTHER: StreamId = StreamId { value: 2 };

    fn created(stream_ids: &[StreamId]) -> SchedulerMultiStream<MockTaskEnqueuer> {
        let mut scheduler = scheduler();
        for id in stream_ids {
            scheduler.get_or_insert(id);
        }
        scheduler
    }

    #[test]
    fn moving_nothing_apart_flushes_nothing() {
        let mut scheduler = created(&[STREAM]);

        scheduler
            .relocating(STREAM)
            .move_apart(&[])
            .expect("moving nothing apart should succeed");

        let stream = scheduler.get_or_insert(&STREAM);
        assert_eq!(stream.flushes, 0);
        assert!(stream.moved_counts.is_empty());
    }

    #[test]
    fn a_stream_never_created_needs_nothing_and_stays_uncreated() {
        let mut scheduler = created(&[]);

        let need = scheduler
            .relocating(STREAM)
            .relocation_need(RelocationScope::Stream);

        assert_eq!(need, RelocationNeed::Nothing);
        assert_eq!(scheduler.stream_ids().count(), 0);
    }

    #[test]
    fn a_stream_never_created_needs_recording_while_another_records() {
        let mut scheduler = created(&[STREAM]);
        scheduler.get_or_insert(&STREAM).need = RelocationNeed::Recording;

        let need = scheduler
            .relocating(OTHER)
            .relocation_need(RelocationScope::Stream);

        assert_eq!(need, RelocationNeed::Recording);
    }

    #[test]
    fn a_relocation_while_a_stream_records_flushes_and_moves_nothing() {
        let mut scheduler = created(&[STREAM, OTHER]);
        scheduler.get_or_insert(&OTHER).need = RelocationNeed::Recording;

        scheduler
            .relocating(STREAM)
            .relocate_memory(RelocationScope::Device, RelocationReason::Explicit);

        assert_eq!(scheduler.get_or_insert(&STREAM).flushes, 0);
    }

    #[test]
    fn the_device_needs_what_its_streams_need_joined() {
        let mut scheduler = created(&[STREAM, OTHER]);
        let need = |scheduler: &mut SchedulerMultiStream<MockTaskEnqueuer>| {
            scheduler
                .relocating(STREAM)
                .relocation_need(RelocationScope::Device)
        };
        assert_eq!(need(&mut scheduler), RelocationNeed::Nothing);

        scheduler.get_or_insert(&OTHER).need = RelocationNeed::Recording;

        assert_eq!(need(&mut scheduler), RelocationNeed::Recording);
    }

    #[test]
    fn moving_apart_is_refused_while_recording() {
        let mut scheduler = created(&[STREAM]);
        scheduler.get_or_insert(&STREAM).need = RelocationNeed::Recording;
        let kept = [ManagedMemoryHandle::new().to_binding()];

        let result = scheduler.relocating(STREAM).move_apart(&kept);

        assert!(result.is_err());
        let stream = scheduler.get_or_insert(&STREAM);
        assert_eq!(stream.flushes, 0);
        assert!(stream.moved_counts.is_empty());
    }

    #[test]
    fn moving_apart_flushes_every_stream_first() {
        let mut scheduler = created(&[STREAM, OTHER]);
        let kept = [ManagedMemoryHandle::new().to_binding()];

        scheduler
            .relocating(STREAM)
            .move_apart(&kept)
            .expect("moving apart should succeed");

        assert!(scheduler.get_or_insert(&OTHER).flushes >= 1);
        let stream = scheduler.get_or_insert(&STREAM);
        assert!(stream.flushes >= 1);
        assert_eq!(stream.moved_counts, [1]);
    }

    #[test]
    fn relocating_or_cleaning_an_uncreated_stream_creates_nothing() {
        let mut scheduler = created(&[]);

        scheduler
            .relocating(STREAM)
            .relocate_memory(RelocationScope::Stream, RelocationReason::Explicit);
        scheduler.relocating(STREAM).cleanup_memory();

        assert_eq!(scheduler.stream_ids().count(), 0);
    }

    #[test]
    fn relocating_the_device_flushes_all_created_streams() {
        let mut scheduler = created(&[STREAM, OTHER]);
        scheduler.register(STREAM, 1, &[], &[]);
        scheduler.register(OTHER, 2, &[], &[]);

        scheduler
            .relocating(STREAM)
            .relocate_memory(RelocationScope::Device, RelocationReason::Explicit);

        assert_eq!(scheduler.get_or_insert(&STREAM).enqueued, [1]);
        assert_eq!(scheduler.get_or_insert(&OTHER).enqueued, [2]);
        assert!(scheduler.get_or_insert(&STREAM).flushes >= 1);
        assert!(scheduler.get_or_insert(&OTHER).flushes >= 1);
    }
}
