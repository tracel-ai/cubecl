use super::{EventStreamCreator, EventStreamSyncer};
use crate::config::streaming::StreamingLogLevel;
use crate::memory_management::SharedMemoryBindings;
use crate::server::{BufferBinding, ServerError};
use crate::stream::{PoolPartsMut, PoolTainter, StreamPool};
use alloc::collections::BTreeSet;
use cubecl_environment::stream::StreamId;
use std::{format, vec::Vec};

/// Which other slots a task must wait on, and the memory of other slots it binds.
#[derive(Default, Debug)]
pub struct SharedBindingAnalysis {
    /// The slots whose work the task follows. Membership usage, then Ordered usage: each is
    /// flushed and waited on in slot order.
    pub origins: BTreeSet<usize>,
    /// Every binding of another slot the task binds, kept alive until the task's work is done.
    /// Arrival usage: pushed per binding, handed off whole.
    ///
    /// The origin stream's pools consider a slice free once no handle references it, but the
    /// task may still run on the device after the bindings were dropped at enqueue time.
    /// Pinning keeps the slice from being reused under it.
    pub pinned: SharedMemoryBindings,
}

/// Equality covers the slots waited on only; what is pinned is a lifetime, not part of the
/// analysis.
impl PartialEq for SharedBindingAnalysis {
    fn eq(&self, other: &Self) -> bool {
        self.origins == other.origins
    }
}

impl Eq for SharedBindingAnalysis {}

/// Orders a stream after the work of other slots that wrote the buffers it binds.
///
/// # Assumptions
///
/// - Every write to a buffer is enqueued on its owner no later than the resolution its cursor,
///   as the backend reports it, names: the resolution that allocated it.
pub struct Aligner<B: EventStreamSyncer> {
    /// Each foreign binding of the task being aligned: its stream, its slot and its cursor.
    /// Scratch usage: filled and read within one alignment.
    shared: Vec<(StreamId, usize, u64)>,
    /// The event flushed on each origin slot, with that slot's cursor. Scratch usage: filled and
    /// drained within one alignment.
    events: Vec<(usize, u64, B::Event)>,
}

impl<B: EventStreamSyncer> Aligner<B> {
    /// An aligner with no scratch allocated yet.
    pub fn new() -> Self {
        Self {
            shared: Vec::new(),
            events: Vec::new(),
        }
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
        let analysis = self.update_shared_bindings(tainter, stream_id, handles)?;
        let pinned = self.apply_analysis(tainter, stream_id, analysis)?;
        // The release of pinned memory goes through this stream when the resolved streams are
        // dropped, where a failure could not be returned.
        if !pinned.is_empty() {
            tainter.pool_mut().get_or_create_special(0)?;
        }
        let cursor = tainter
            .pool_mut()
            .get_mut(&stream_id)
            .expect("the stream should have just been created")
            .advance();
        Ok((pinned, cursor))
    }

    /// Which other slots `stream_id` must wait on for `handles`: those whose binding it bound
    /// was written past what it last waited on.
    ///
    /// # Errors
    ///
    /// When a binding's stream has to be created and cannot be.
    pub fn update_shared_bindings<'a>(
        &mut self,
        tainter: &mut PoolTainter<EventStreamCreator<B>>,
        stream_id: StreamId,
        handles: impl Iterator<Item = &'a BufferBinding>,
    ) -> Result<SharedBindingAnalysis, ServerError> {
        self.shared.clear();
        let mut analysis = SharedBindingAnalysis::default();
        let PoolPartsMut { pool, logger, .. } = tainter.parts_mut();
        let current = pool.slot_of(&stream_id);
        for handle in handles {
            self.note_foreign(pool, current, handle, &mut analysis.pinned)?;
        }
        let current = pool
            .get_mut(&stream_id)
            .expect("the stream should be created before it is aligned");
        let unsynced = self.shared.iter().filter(|(_, slot, cursor)| {
            current
                .last_synced(*slot)
                .is_none_or(|synced| synced < *cursor)
        });
        for &(stream, slot, cursor) in unsynced {
            let synced = current.last_synced(slot);
            logger.log_streaming(
                |level| matches!(level, StreamingLogLevel::Full),
                || {
                    format!(
                        "Binding on {stream} is shared on {stream_id}: synced up to {synced:?}, \
                         written at {cursor}"
                    )
                },
            );
            analysis.origins.insert(slot);
        }
        Ok(analysis)
    }

    /// Flush every origin slot of `analysis` and have `stream_id` wait on it, then answer what
    /// it pins.
    ///
    /// # Errors
    ///
    /// When a wait cannot be honoured, because the work its event marks failed.
    pub fn apply_analysis(
        &mut self,
        tainter: &mut PoolTainter<EventStreamCreator<B>>,
        stream_id: StreamId,
        analysis: SharedBindingAnalysis,
    ) -> Result<SharedMemoryBindings, ServerError> {
        if analysis.origins.is_empty() {
            return Ok(analysis.pinned);
        }
        let PoolPartsMut { pool, logger, .. } = tainter.parts_mut();
        self.events.clear();
        for &origin in &analysis.origins {
            let stream = pool
                .get_mut_slot(origin)
                .expect("an origin stream should be created by the analysis");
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
        Ok(analysis.pinned)
    }
}

impl<B: EventStreamSyncer> Aligner<B> {
    /// Note `handle` as a binding of another slot than `current`, with its cursor, and pin its
    /// memory: the origin stream could otherwise free and reuse it under the work in flight,
    /// even when no wait is needed. Logical streams folded onto the current slot are ordered by
    /// that stream already.
    fn note_foreign(
        &mut self,
        pool: &mut StreamPool<EventStreamCreator<B>>,
        current: usize,
        handle: &BufferBinding,
        pinned: &mut SharedMemoryBindings,
    ) -> Result<(), ServerError> {
        let slot = pool.slot_of(&handle.stream);
        if slot == current {
            return Ok(());
        }
        let stream = pool.get_or_create(&handle.stream)?;
        let cursor = B::handle_cursor(stream.stream(), handle);
        self.shared.push((handle.stream, slot, cursor));
        pinned.push(handle.memory.clone());
        Ok(())
    }
}

impl<B: EventStreamSyncer> core::fmt::Debug for Aligner<B> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Aligner").finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_backend::{GatedStreamSyncer, binding_on, tainter};
    use super::*;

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

        let analysis = Aligner::new()
            .update_shared_bindings(&mut tainter, STREAM, bindings.iter())
            .unwrap();

        let slot = tainter.parts().pool.slot_of(&OTHER);
        assert_eq!(analysis.origins, BTreeSet::from([slot]));
        assert!(
            !analysis.pinned.is_empty(),
            "the foreign bindings are pinned"
        );
    }

    #[test_log::test]
    fn bindings_of_the_stream_itself_are_not_shared() {
        let mut tainter = created(&[STREAM, OTHER]);
        let bindings = [binding_on(STREAM), binding_on(STREAM)];

        let analysis = Aligner::new()
            .update_shared_bindings(&mut tainter, STREAM, bindings.iter())
            .unwrap();

        assert_eq!(analysis, SharedBindingAnalysis::default());
        assert!(analysis.pinned.is_empty());
    }

    #[test_log::test]
    fn a_binding_of_a_stream_folded_onto_the_same_slot_is_not_shared() {
        let mut tainter = created(&[STREAM]);
        let folded = StreamId {
            value: STREAM.value + super::super::test_backend::MAX_STREAM_COUNT as u64,
        };

        let analysis = Aligner::new()
            .update_shared_bindings(&mut tainter, STREAM, [binding_on(folded)].iter())
            .unwrap();

        assert_eq!(analysis, SharedBindingAnalysis::default());
        assert!(
            analysis.pinned.is_empty(),
            "nothing is pinned for the graph"
        );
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
        assert_eq!(stream.last_synced(slot), Some(1));
        assert_eq!(cursor, 1);
        let other = tainter.parts().pool.get(&OTHER).unwrap();
        assert_eq!(
            other.last_synced(tainter.parts().pool.slot_of(&STREAM)),
            None
        );
    }

    #[test_log::test]
    fn a_stream_already_synced_past_a_binding_waits_on_nothing() {
        let mut tainter = created(&[STREAM, OTHER]);
        let mut aligner = Aligner::new();
        aligner
            .align(&mut tainter, STREAM, [binding_on(OTHER)].iter())
            .unwrap();

        let analysis = aligner
            .update_shared_bindings(&mut tainter, STREAM, [binding_on(OTHER)].iter())
            .unwrap();

        assert!(analysis.origins.is_empty());
        assert!(!analysis.pinned.is_empty(), "still pinned");
    }
}
