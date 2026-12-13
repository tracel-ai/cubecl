use super::{EventStreamCreator, EventStreamSyncer};
use crate::config::streaming::StreamingLogLevel;
use crate::memory_management::SharedMemoryBindings;
use crate::server::{BufferBinding, ServerError};
use crate::stream::{PoolTainter, StreamPool};
use alloc::collections::BTreeSet;
use cubecl_environment::stream::StreamId;
use std::{format, vec::Vec};

/// Orders a stream after the work of other slots that wrote the buffers it binds.
///
/// # Assumptions
///
/// - Every write to a buffer is enqueued on its owner no later than the resolution its cursor,
///   as the backend reports it, names: the resolution that allocated it.
/// - Every allocated foreign binding's slot was created when that buffer was allocated; an
///   uncreated slot has no prior device work to wait on.
pub struct Aligner<B: EventStreamSyncer> {
    /// Each foreign binding of the task being aligned: its stream, its slot and its cursor.
    /// Scratch usage: filled and read within one alignment.
    shared: Vec<(StreamId, usize, u64)>,
    /// The slots whose work the current alignment follows. Scratch usage: filled during analysis
    /// and read in ascending slot order when flushing origins.
    origins: BTreeSet<usize>,
    /// The event flushed on each origin slot, with that slot's cursor. Scratch usage: filled and
    /// drained within one alignment.
    events: Vec<(usize, u64, B::Event)>,
}

impl<B: EventStreamSyncer> Aligner<B> {
    /// An aligner with no scratch allocated yet.
    pub fn new() -> Self {
        Self {
            shared: Vec::new(),
            origins: BTreeSet::new(),
            events: Vec::new(),
        }
    }

    /// The origin slots recorded by the most recent
    /// [`update_shared_bindings`](Self::update_shared_bindings).
    #[cfg(test)]
    pub fn origins(&self) -> &BTreeSet<usize> {
        &self.origins
    }

    /// Create `stream_id`'s stream, have it wait on every other slot's work its `handles` need,
    /// and count one more resolution of it: what it binds from other slots, pinned, and its
    /// new cursor.
    ///
    /// # Errors
    ///
    /// When a stream has to be created and cannot be, or a wait cannot be honoured.
    pub fn align<'a>(
        &mut self,
        tainter: &mut PoolTainter<EventStreamCreator<B>>,
        stream_id: StreamId,
        handles: impl Iterator<Item = &'a BufferBinding>,
    ) -> Result<(SharedMemoryBindings, u64), ServerError> {
        tainter.pool_mut().get_or_create(&stream_id)?;
        let pinned = self.update_shared_bindings(tainter, stream_id, handles);
        self.apply_origins(tainter, stream_id)?;
        let recording = B::capturing_mut(
            tainter
                .pool_mut()
                .get_mut(&stream_id)
                .expect("the stream should have just been created")
                .stream_mut(),
        )
        .is_recording();
        // The release of pinned memory goes through this stream when the resolved streams are
        // dropped, where a failure could not be returned. A recording stream retains pinned
        // memory on its capture instead and never uses the release stream.
        if !pinned.is_empty() && !recording {
            tainter.pool_mut().get_or_create_special(0)?;
        }
        let cursor = tainter
            .pool_mut()
            .get_mut(&stream_id)
            .expect("the stream should have just been created")
            .advance();
        Ok((pinned, cursor))
    }

    /// Find which other slots `stream_id` must wait on for `handles` (stored in `origins`), and
    /// return the foreign bindings that must stay pinned until the task's work is done.
    pub fn update_shared_bindings<'a>(
        &mut self,
        tainter: &mut PoolTainter<EventStreamCreator<B>>,
        stream_id: StreamId,
        handles: impl Iterator<Item = &'a BufferBinding>,
    ) -> SharedMemoryBindings {
        self.shared.clear();
        self.origins.clear();
        let mut pinned = SharedMemoryBindings::default();
        let (pool, _, logger) = tainter.parts_mut();
        let current = pool.slot_of(&stream_id);
        for handle in handles {
            self.note_foreign(pool, current, handle, &mut pinned);
        }
        let current = pool
            .get_mut(&stream_id)
            .expect("the stream should be created before it is aligned");
        let unsynced = self.shared.iter().filter(|(_, slot, cursor)| {
            current
                .last_synced_slot(*slot)
                .is_none_or(|synced| synced < *cursor)
        });
        for &(stream, slot, cursor) in unsynced {
            let synced = current.last_synced_slot(slot);
            logger.log_streaming(
                |level| matches!(level, StreamingLogLevel::Full),
                || {
                    format!(
                        "Binding on {stream} is shared on {stream_id}: synced up to {synced:?}, \
                         written at {cursor}"
                    )
                },
            );
            self.origins.insert(slot);
        }
        pinned
    }

    /// Flush every origin slot recorded in `origins` and have `stream_id` wait on it.
    ///
    /// # Errors
    ///
    /// When a wait cannot be honoured, because the work its event marks failed.
    pub fn apply_origins(
        &mut self,
        tainter: &mut PoolTainter<EventStreamCreator<B>>,
        stream_id: StreamId,
    ) -> Result<(), ServerError> {
        if self.origins.is_empty() {
            return Ok(());
        }
        let (pool, _, logger) = tainter.parts_mut();
        self.events.clear();
        for &origin in &self.origins {
            let stream = pool
                .get_mut_slot(origin)
                .expect("an origin stream should already exist when analysed");
            let event = B::flush(stream.stream_mut());
            self.events.push((origin, stream.cursor(), event));
        }
        let current = pool
            .get_mut(&stream_id)
            .expect("the stream should be created before it is aligned");
        for (origin, cursor, event) in self.events.drain(..) {
            logger.log_streaming(
                |level| !matches!(level, StreamingLogLevel::Disabled),
                || format!("Waiting on slot {origin} from {stream_id}"),
            );
            B::sync_device(current.stream_mut(), event)?;
            // Only once the wait is in place: a stream that did not wait has not synced.
            current.synced(origin, cursor);
        }
        Ok(())
    }
}

impl<B: EventStreamSyncer> Aligner<B> {
    /// Note `handle` as a binding of another created slot than `current`, with its cursor, and
    /// pin its memory: the origin stream could otherwise free and reuse it under the work in
    /// flight, even when no wait is needed. Logical streams folded onto the current slot are
    /// ordered by that stream already, and an uncreated slot has no prior work.
    fn note_foreign(
        &mut self,
        pool: &StreamPool<EventStreamCreator<B>>,
        current: usize,
        handle: &BufferBinding,
        pinned: &mut SharedMemoryBindings,
    ) {
        let slot = pool.slot_of(&handle.stream);
        if slot == current {
            return;
        }
        let Some(stream) = pool.get(&handle.stream) else {
            return;
        };
        let cursor = B::handle_cursor(stream.stream(), handle);
        self.shared.push((handle.stream, slot, cursor));
        pinned.push(handle.memory.clone());
    }
}

impl<B: EventStreamSyncer> core::fmt::Debug for Aligner<B> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Aligner").finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_backend::{GatedStreamSyncer, MAX_STREAM_COUNT, tainter};
    use super::*;
    use crate::logging::ServerLogger;
    use crate::stream::test_harness::binding_on;
    use core::sync::atomic::AtomicBool;
    use std::sync::Arc;

    const STREAM: StreamId = StreamId { value: 1 };
    const OTHER: StreamId = StreamId { value: 2 };

    fn created(stream_ids: &[StreamId]) -> PoolTainter<EventStreamCreator<GatedStreamSyncer>> {
        let mut tainter = tainter();
        for id in stream_ids {
            tainter.pool_mut().get_or_create(id).unwrap();
        }
        tainter
    }

    #[test_log::test]
    fn a_binding_of_another_slot_is_waited_on_once() {
        let mut tainter = created(&[STREAM, OTHER]);
        let bindings = [binding_on(STREAM), binding_on(OTHER), binding_on(OTHER)];
        let mut aligner = Aligner::new();

        let pinned = aligner.update_shared_bindings(&mut tainter, STREAM, bindings.iter());

        let slot = tainter.parts().pool.slot_of(&OTHER);
        assert_eq!(aligner.origins(), &BTreeSet::from([slot]));
        assert!(!pinned.is_empty(), "the foreign bindings are pinned");
    }

    #[test_log::test]
    fn a_binding_of_a_stream_folded_onto_the_same_slot_is_not_shared() {
        let mut tainter = created(&[STREAM]);
        let folded = StreamId {
            value: STREAM.value + MAX_STREAM_COUNT as u64,
        };
        let mut aligner = Aligner::new();

        let pinned =
            aligner.update_shared_bindings(&mut tainter, STREAM, [binding_on(folded)].iter());

        assert!(aligner.origins().is_empty());
        assert!(pinned.is_empty(), "nothing is pinned for the graph");
    }

    #[test_log::test]
    fn a_binding_of_an_uncreated_slot_creates_no_stream() {
        let mut tainter = created(&[STREAM]);
        let mut aligner = Aligner::new();

        let pinned =
            aligner.update_shared_bindings(&mut tainter, STREAM, [binding_on(OTHER)].iter());

        assert!(aligner.origins().is_empty());
        assert!(pinned.is_empty());
        assert!(tainter.parts().pool.get(&OTHER).is_none());
    }

    #[test_log::test]
    fn an_alignment_records_the_cursor_it_waited_on() {
        let mut tainter = created(&[STREAM, OTHER]);
        let mut aligner = Aligner::new();
        aligner.align(&mut tainter, OTHER, [].into_iter()).unwrap();

        let (_, cursor) = aligner
            .align(&mut tainter, STREAM, [binding_on(OTHER)].iter())
            .unwrap();

        let slot = tainter.parts().pool.slot_of(&OTHER);
        let stream = tainter.parts().pool.get(&STREAM).unwrap();
        assert_eq!(stream.last_synced_slot(slot), Some(1));
        assert_eq!(cursor, 1);
        let other = tainter.parts().pool.get(&OTHER).unwrap();
        assert_eq!(
            other.last_synced_slot(tainter.parts().pool.slot_of(&STREAM)),
            None
        );
    }

    #[test_log::test]
    fn a_failed_device_wait_leaves_last_synced_unchanged() {
        let mut backend = GatedStreamSyncer::new(Arc::new(AtomicBool::new(true)));
        backend.poisoned = true;
        let pool = StreamPool::new(EventStreamCreator::new(backend), MAX_STREAM_COUNT, 1);
        let mut tainter = PoolTainter::new(pool, Arc::new(ServerLogger::default()));
        tainter.pool_mut().get_or_create(&STREAM).unwrap();
        tainter.pool_mut().get_or_create(&OTHER).unwrap();
        let mut aligner = Aligner::new();

        let result = aligner.align(&mut tainter, STREAM, [binding_on(OTHER)].iter());

        assert!(result.is_err());
        let slot = tainter.parts().pool.slot_of(&OTHER);
        assert_eq!(
            tainter
                .parts()
                .pool
                .get(&STREAM)
                .unwrap()
                .last_synced_slot(slot),
            None
        );
    }
}
