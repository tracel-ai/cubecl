use super::{Aligner, EventStreamCreator, EventStreamSyncer, GarbageCollector, ResolvedStreams};
use crate::logging::ServerLogger;
use crate::memory_management::ManagedMemoryBinding;
use crate::server::{BufferBinding, ServerError};
use crate::stream::{PoolTainter, StreamPool, TainterLender};
use cubecl_environment::stream::StreamId;
use std::sync::Arc;

/// A device's streams, each ordered after the work of the others through the backend's events,
/// and the failures their memory carries.
///
/// Logical streams fold onto a pool of backend streams, `id % max_stream_count`, created on
/// first use. Resolving a stream for a task orders it after the other streams' work that the
/// task's bindings need.
///
/// # Assumptions
///
/// - `max_stream_count` is nonzero.
/// - Every write to a buffer is enqueued on its owner no later than the resolution its bind
///   cursor names.
/// - Every allocated binding handed to tainting methods was bound by a stream of this pool, or
///   its slot was never created.
///
/// # Guarantees
///
/// - Work resolved with a binding of another stream runs after the work of that stream which
///   the binding's cursor names.
/// - The memory of another stream a task binds stays allocated until the task's work is done.
/// - Slice lookups and taints on an unshared allocated binding whose slot was never created are
///   skipped, and shared peer memory carries settled failures in its write failure record.
///
/// Not guaranteed: work on the owner of a buffer is not ordered after a write into that buffer
/// by another stream (read after a foreign write), nor is a write ordered after another
/// stream's earlier read (write after read). While a stream records, its alignment flushes and
/// waits on other streams' events like any other.
#[derive(Debug)]
pub struct MultiStream<B: EventStreamSyncer> {
    /// Declared first, so it drops first: its thread is joined while the streams whose events
    /// it waits on, and whose pinned memory it releases, still exist.
    gc: GarbageCollector<B>,
    tainter: PoolTainter<EventStreamCreator<B>>,
    aligner: Aligner<B>,
}

impl<B: EventStreamSyncer> MultiStream<B> {
    /// A multi-stream of `max_stream_count` of `backend`'s streams.
    ///
    /// # Panics
    ///
    /// When `max_stream_count` is zero, against the Assumption that it is nonzero.
    pub fn new(logger: Arc<ServerLogger>, backend: B, max_stream_count: u8) -> Self {
        let pool = StreamPool::new(EventStreamCreator::new(backend), max_stream_count);
        Self {
            gc: GarbageCollector::new(),
            tainter: PoolTainter::new(pool, logger),
            aligner: Aligner::new(),
        }
    }

    /// The server's logger.
    pub fn logger(&self) -> &Arc<ServerLogger> {
        self.tainter.parts().logger
    }

    /// One id per created stream, each of which folds back onto its stream.
    pub fn stream_ids(&self) -> impl Iterator<Item = StreamId> + '_ {
        self.tainter.parts().pool.stream_ids()
    }

    /// The backend stream on `stream_id`'s slot, when it was created.
    ///
    /// # Guarantees
    ///
    /// Side-effect-free: never creates a stream slot (on CUDA and HIP creating a stream binds to
    /// whichever context is current).
    pub fn get(&self, stream_id: &StreamId) -> Option<&B::Stream> {
        Some(self.tainter.parts().pool.get(stream_id)?.stream())
    }

    /// The backend stream on `stream_id`'s slot, mutably, when it was created. Never creates one:
    /// on CUDA and HIP a stream binds to whichever context is current.
    pub fn get_mut(&mut self, stream_id: &StreamId) -> Option<&mut B::Stream> {
        Some(self.tainter.pool_mut().get_mut(stream_id)?.stream_mut())
    }

    /// The streams, with `stream_id`'s ordered after the other streams' work its `handles` need.
    ///
    /// # Errors
    ///
    /// When a stream has to be created and cannot be, e.g. on a poisoned device; or when a wait
    /// cannot be honoured, because the work its event marks failed.
    pub fn resolve<'a>(
        &mut self,
        stream_id: StreamId,
        handles: impl Iterator<Item = &'a BufferBinding>,
    ) -> Result<ResolvedStreams<'_, B>, ServerError> {
        let (pinned, cursor) = self.aligner.align(&mut self.tainter, stream_id, handles)?;
        Ok(ResolvedStreams::new(
            &mut self.tainter,
            &self.gc,
            stream_id,
            cursor,
            pinned,
        ))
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

    /// Release every failure on the bytes the bindings in `written` name: work that writes them
    /// has been enqueued.
    pub fn written<'a>(&mut self, written: impl Iterator<Item = &'a BufferBinding>) {
        self.tainter.written(written);
    }

    /// Record `error` as the reason `memory` was never allocated, so a read of it reports that
    /// error.
    pub fn fail_unallocated(&mut self, memory: &ManagedMemoryBinding, error: ServerError) {
        self.tainter.fail_unallocated(memory, error);
    }
}

impl<B: EventStreamSyncer> TainterLender for MultiStream<B> {
    type Creator = EventStreamCreator<B>;

    fn lend_tainter(&mut self) -> &mut PoolTainter<Self::Creator> {
        &mut self.tainter
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_backend::{GatedStreamSyncer, MAX_STREAM_COUNT};
    use super::*;
    use crate::memory_management::ManagedMemoryHandle;
    use crate::server::Handle;
    use crate::stream::test_harness::service;
    use core::sync::atomic::{AtomicBool, Ordering};

    const PRODUCER: StreamId = StreamId { value: 1 };
    const CONSUMER: StreamId = StreamId { value: 2 };

    fn multi_stream(gate: &Arc<AtomicBool>) -> MultiStream<GatedStreamSyncer> {
        let backend = GatedStreamSyncer::new(gate.clone());
        let mut streams = MultiStream::new(Arc::default(), backend, MAX_STREAM_COUNT);
        streams.resolve(PRODUCER, [].into_iter()).unwrap();
        streams.resolve(CONSUMER, [].into_iter()).unwrap();
        streams
    }

    fn wait_until_free(observer: &ManagedMemoryHandle) {
        let start = std::time::Instant::now();
        while !observer.is_free() {
            assert!(
                start.elapsed() < std::time::Duration::from_secs(10),
                "pinned binding was never released"
            );
            std::thread::yield_now();
        }
    }

    #[test_log::test]
    fn a_foreign_binding_stays_pinned_until_the_release_event() {
        let gate = Arc::new(AtomicBool::new(false));
        let mut streams = multi_stream(&gate);
        let handle = Handle::new(service(), PRODUCER, 10);
        let observer = handle.memory.clone();
        let binding = handle.binding();

        drop(streams.resolve(CONSUMER, [&binding].into_iter()).unwrap());
        drop(binding);

        assert!(
            !observer.is_free(),
            "a foreign binding should stay pinned while the consumer's event is pending"
        );
        gate.store(true, Ordering::Release);
        wait_until_free(&observer);
    }

    #[test_log::test]
    fn an_already_synced_foreign_binding_is_still_pinned() {
        let gate = Arc::new(AtomicBool::new(true));
        let mut streams = multi_stream(&gate);
        let first = Handle::new(service(), PRODUCER, 10).binding();
        drop(streams.resolve(CONSUMER, [&first].into_iter()).unwrap());
        drop(first);
        gate.store(false, Ordering::Release);

        let handle = Handle::new(service(), PRODUCER, 10);
        let observer = handle.memory.clone();
        let binding = handle.binding();
        let _pinned = streams.aligner.update_shared_bindings(
            &mut streams.tainter,
            CONSUMER,
            [&binding].into_iter(),
        );
        assert!(
            streams.aligner.origins().is_empty(),
            "the consumer already synced"
        );
        drop(_pinned);
        drop(streams.resolve(CONSUMER, [&binding].into_iter()).unwrap());
        drop(binding);

        assert!(
            !observer.is_free(),
            "an already-synced foreign binding should still be pinned"
        );
        gate.store(true, Ordering::Release);
        wait_until_free(&observer);
    }

    #[test_log::test]
    fn a_recording_stream_hands_a_foreign_binding_to_its_capture() {
        let gate = Arc::new(AtomicBool::new(true));
        let mut streams = multi_stream(&gate);
        let capture = &mut streams.get_mut(&CONSUMER).unwrap().capturing;
        capture.prepare(CONSUMER).unwrap();
        capture.begin(CONSUMER).unwrap();

        let handle = Handle::new(service(), PRODUCER, 10);
        let observer = handle.memory.clone();
        let binding = handle.binding();
        drop(streams.resolve(CONSUMER, [&binding].into_iter()).unwrap());
        drop(binding);

        let capture = &mut streams.get_mut(&CONSUMER).unwrap().capturing;
        capture.end(CONSUMER).unwrap();
        let mut retained = crate::memory_management::SharedMemoryBindings::default();
        capture.move_retained_shared(&mut retained);
        assert!(!retained.is_empty(), "the capture holds the binding");
        drop(retained);
        assert!(observer.is_free(), "the collector held nothing of it");
    }
}
