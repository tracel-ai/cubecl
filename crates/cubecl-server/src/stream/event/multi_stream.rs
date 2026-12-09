use super::{EventStreamBackend, EventStreamBackendWrapper, GcTask, GcThread, ResolvedStreams};
use crate::{
    config::streaming::StreamingLogLevel,
    logging::ServerLogger,
    memory_management::{ManagedMemoryId, SharedMemoryBindings},
    server::{BufferBinding, ServerError},
    stream::{FailureStore, Failures, StreamPool},
};
use cubecl_environment::collections::HashMap;
use cubecl_environment::stream::StreamId;
use std::{format, sync::Arc, vec::Vec};

/// Manages multiple streams with synchronization logic based on shared bindings.
///
/// This struct handles the creation and alignment of streams to ensure proper synchronization
/// when bindings (e.g., buffers) are shared across different streams.
#[derive(Debug)]
pub struct MultiStream<B: EventStreamBackend> {
    /// Declared first, so it drops first: its thread is joined while the streams whose events
    /// it waits on, and whose pinned memory it releases, still exist.
    gc: GcThread<B>,
    /// The map of stream IDs to their corresponding stream wrappers.
    streams: StreamPool<EventStreamBackendWrapper<B>>,
    /// Every failure the device is still holding, and the write scope's
    /// scratch — see [`Failures`].
    failures: Failures,
    /// The logger used by the server.
    pub logger: Arc<ServerLogger>,
    max_stream_count: usize,
    shared_bindings_pool: Vec<(ManagedMemoryId, StreamId, u64)>,
}

fn stream_index(stream_id: &StreamId, max_stream_count: usize) -> usize {
    stream_id.value as usize % max_stream_count
}

impl<B: EventStreamBackend> MultiStream<B> {
    /// Mutable access to the stream-creation backend, e.g. to change the
    /// configuration new streams are created with. Already-created streams are
    /// unaffected.
    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.streams.factory_mut().backend
    }

    /// Creates an empty multi-stream.
    pub fn new(logger: Arc<ServerLogger>, backend: B, max_stream_count: u8) -> Self {
        let wrapper = EventStreamBackendWrapper { backend };
        Self {
            gc: GcThread::new(),
            streams: StreamPool::new(wrapper, max_stream_count, 1),
            failures: Failures::new(logger.clone()),
            logger,
            max_stream_count: max_stream_count as usize,
            shared_bindings_pool: Vec::new(),
        }
    }

    /// Synthetic [`StreamId`]s, one per initialized stream (see [`StreamPool::stream_ids`]).
    pub fn stream_ids(&self) -> impl Iterator<Item = StreamId> + '_ {
        self.streams.stream_ids()
    }

    /// Enqueue a task to be cleaned.
    pub fn gc(&mut self, gc: GcTask<B>) {
        self.gc.register(gc);
    }

    /// The backend stream on `stream_id`'s slot when that slot was ever
    /// initialized, mutably — a lookup that must not create a stream (see
    /// [`StreamPool::try_get_mut`]).
    pub fn try_stream_mut(&mut self, stream_id: &StreamId) -> Option<&mut B::Stream> {
        self.streams
            .try_get_mut(stream_id)
            .map(|wrapper| &mut wrapper.stream)
    }

    /// Resolves and returns a mutable reference to the stream for the given ID, performing any necessary
    /// alignment based on the provided bindings.
    ///
    /// This method ensures that the stream is synchronized with any shared bindings from other streams
    /// before returning the stream reference.
    ///
    /// # Errors
    ///
    /// Returns a [`ServerError`] when the stream, or the stream that releases memory shared
    /// between streams, has to be created and cannot be, e.g. on a poisoned device.
    pub fn resolve<'a>(
        &mut self,
        stream_id: StreamId,
        handles: impl Iterator<Item = &'a BufferBinding>,
    ) -> Result<ResolvedStreams<'_, B>, ServerError> {
        self.streams.get_or_create(&stream_id)?;
        let analysis = self.align_streams(stream_id, handles)?;
        if !analysis.pinned.is_empty() {
            // The release of pinned memory goes through this stream when the resolved
            // streams are dropped, where a failure could not be returned.
            self.streams.get_or_create_special(0)?;
        }

        let stream = self.streams.get_mut(&stream_id);
        stream.cursor += 1;

        Ok(ResolvedStreams {
            cursor: stream.cursor,
            streams: &mut self.streams,
            failures: self.failures.graph_mut(),
            current: stream_id,
            analysis,
            gc: &self.gc,
        })
    }

    /// Aligns the target stream with other streams based on shared bindings.
    ///
    /// This initializes the stream if it doesn't exist, analyzes which originating streams need flushing
    /// for synchronization, flushes them, and waits on the events in the target stream.
    fn align_streams<'a>(
        &mut self,
        stream_id: StreamId,
        handles: impl Iterator<Item = &'a BufferBinding>,
    ) -> Result<SharedBindingAnalysis, ServerError> {
        let analysis = self.update_shared_bindings(stream_id, handles)?;

        self.apply_analysis(stream_id, analysis)
    }

    /// Updates and analyzes the bindings to determine which streams need alignment (flushing and waiting).
    ///
    /// This checks for shared bindings from other streams and determines if synchronization is needed
    /// based on cursor positions.
    pub(crate) fn update_shared_bindings<'a>(
        &mut self,
        stream_id: StreamId,
        handles: impl Iterator<Item = &'a BufferBinding>,
    ) -> Result<SharedBindingAnalysis, ServerError> {
        // We reset the memory pool for the info.
        self.shared_bindings_pool.clear();

        let mut analysis = SharedBindingAnalysis::default();

        // Only handles of another pooled stream: logical streams folded onto the current
        // stream's slot are ordered by that stream already.
        let current = stream_index(&stream_id, self.max_stream_count);
        for handle in handles {
            let index = stream_index(&handle.stream, self.max_stream_count);
            if index == current {
                continue;
            }
            let stream = self.streams.get_or_create_index(index)?;
            let cursor_handle = B::handle_cursor(&stream.stream, handle);

            self.shared_bindings_pool.push((
                handle.memory.descriptor().id(),
                handle.stream,
                cursor_handle,
            ));
            // Pinned unconditionally, even when the cursor check below decides
            // no new wait is needed: the reverse-direction hazard (the origin
            // stream freeing/reusing the memory under the in-flight consumer)
            // exists either way.
            analysis.pinned.push(handle.memory.clone());
        }

        let current = self.streams.get_mut(&stream_id);

        for (handle_id, stream, cursor) in self.shared_bindings_pool.iter() {
            let index = stream_index(stream, self.max_stream_count);

            if let Some(last_synced) = current.last_synced.get(&index) {
                if last_synced < cursor {
                    self.logger.log_streaming(
                        |level| matches!(level, StreamingLogLevel::Full),
                        || {
                            format!(
                                "Binding on {} is shared on {} since it's not sync {} < {}",
                                stream, stream_id, last_synced, cursor
                            )
                        },
                    );
                    analysis.shared(*handle_id, index);
                }
            } else {
                self.logger.log_streaming(
                    |level| matches!(level, StreamingLogLevel::Full),
                    || {
                        format!(
                            "Binding on {} is shared on {} since it was never synced.",
                            stream, stream_id,
                        )
                    },
                );
                analysis.shared(*handle_id, index);
            }
        }

        Ok(analysis)
    }

    pub(crate) fn apply_analysis(
        &mut self,
        stream_id: StreamId,
        analysis: SharedBindingAnalysis,
    ) -> Result<SharedBindingAnalysis, ServerError> {
        if analysis.slices.is_empty() {
            return Ok(analysis);
        }

        let mut events = Vec::with_capacity(analysis.slices.len());

        for origin in analysis.slices.keys() {
            let stream = self.streams.get_mut_index(*origin);
            let event = B::flush(&mut stream.stream, self.failures.graph_mut());

            events.push(((origin, stream.cursor), event));
        }

        let stream = self.streams.get_mut(&stream_id);

        for ((stream_origin, cursor_origin), event) in events {
            self.logger.log_streaming(
                |level| !matches!(level, StreamingLogLevel::Disabled),
                || format!("Waiting on {stream_origin} from {stream_id}",),
            );

            B::wait_event(&mut stream.stream, event)?;
            // Only once the wait is in place: a stream that did not wait has not synced.
            stream.last_synced.insert(*stream_origin, cursor_origin);
        }

        Ok(analysis)
    }
}

impl<B: EventStreamBackend> FailureStore for MultiStream<B> {
    type Factory = EventStreamBackendWrapper<B>;

    fn split(&mut self) -> (&mut StreamPool<Self::Factory>, &mut Failures) {
        (&mut self.streams, &mut self.failures)
    }

    fn parts(&self) -> (&StreamPool<Self::Factory>, &Failures) {
        (&self.streams, &self.failures)
    }
}

#[derive(Default, Debug)]
pub(crate) struct SharedBindingAnalysis {
    pub(super) slices: HashMap<usize, Vec<ManagedMemoryId>>,
    /// Every cross-stream binding of the task, kept alive until the consumer
    /// stream's work completes (released by the GC thread after its event), or, on a
    /// recording stream, for the life of the graph it seals into.
    ///
    /// The origin stream's pools consider a slice free once no handle/binding
    /// references its descriptor, but the consumer's kernel may still be
    /// running on the GPU after the CPU-side bindings were dropped at enqueue
    /// time. Pinning the bindings here is what keeps the slice non-free until
    /// the GC event fires, so `cleanup`/`try_reserve` on the origin stream
    /// cannot dealloc or reuse memory that is still read by another stream.
    pub(super) pinned: SharedMemoryBindings,
}

/// Equality covers the sync analysis only; `pinned` is a lifetime mechanism,
/// not part of the analysis result.
impl PartialEq for SharedBindingAnalysis {
    fn eq(&self, other: &Self) -> bool {
        self.slices == other.slices
    }
}

impl Eq for SharedBindingAnalysis {}

impl SharedBindingAnalysis {
    fn shared(&mut self, id: ManagedMemoryId, index: usize) {
        match self.slices.get_mut(&index) {
            Some(bindings) => bindings.push(id),
            None => {
                self.slices.insert(index, alloc::vec![id]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::server::Handle;
    use core::sync::atomic::{AtomicBool, Ordering};
    use cubecl_runtime::server::DeviceCaptures;

    use super::*;
    use crate::memory_management::{ErrorGraph, FailureId, release_or_leak};
    use crate::stream::{StreamCapture, StreamMemory};

    /// A service for handles that never reach a device.
    fn service() -> cubecl_common::device::ServiceId {
        cubecl_common::device::ServiceId::of::<()>(cubecl_common::device::DeviceId::new(0, 0))
    }

    const MAX_STREAMS: u8 = 4;

    #[test_log::test]
    fn test_analysis_shared_bindings_1() {
        let logger = Arc::new(ServerLogger::default());
        let stream_1 = StreamId { value: 1 };
        let stream_2 = StreamId { value: 2 };

        let binding_1 = handle(stream_1);
        let binding_2 = handle(stream_2);

        let mut ms = MultiStream::new(logger, TestBackend, MAX_STREAMS);
        ms.resolve(stream_1, [].into_iter()).unwrap();
        ms.resolve(stream_2, [].into_iter()).unwrap();

        let analysis = ms
            .update_shared_bindings(stream_1, [&binding_1, &binding_2].into_iter())
            .unwrap();

        let mut expected = SharedBindingAnalysis::default();
        expected.shared(
            binding_2.memory.descriptor().id(),
            ms.streams.stream_index(&binding_2.stream),
        );

        assert_eq!(analysis, expected);
    }

    #[test_log::test]
    fn test_analysis_shared_bindings_2() {
        let logger = Arc::new(ServerLogger::default());
        let stream_1 = StreamId { value: 1 };
        let stream_2 = StreamId { value: 2 };

        let binding_1 = handle(stream_1);
        let binding_2 = handle(stream_2);
        let binding_3 = handle(stream_1);

        let mut ms = MultiStream::new(logger, TestBackend, 4);
        ms.resolve(stream_1, [].into_iter()).unwrap();
        ms.resolve(stream_2, [].into_iter()).unwrap();

        let analysis = ms
            .update_shared_bindings(stream_1, [&binding_1, &binding_2, &binding_3].into_iter())
            .unwrap();

        let mut expected = SharedBindingAnalysis::default();
        expected.shared(
            binding_2.memory.descriptor().id(),
            ms.streams.stream_index(&binding_2.stream),
        );

        assert_eq!(analysis, expected);
    }

    #[test_log::test]
    fn test_analysis_no_shared() {
        let logger = Arc::new(ServerLogger::default());
        let stream_1 = StreamId { value: 1 };
        let stream_2 = StreamId { value: 2 };

        let binding_1 = handle(stream_1);
        let binding_2 = handle(stream_1);
        let binding_3 = handle(stream_1);

        let mut ms = MultiStream::new(logger, TestBackend, MAX_STREAMS);
        ms.resolve(stream_1, [].into_iter()).unwrap();
        ms.resolve(stream_2, [].into_iter()).unwrap();

        let analysis = ms
            .update_shared_bindings(stream_1, [&binding_1, &binding_2, &binding_3].into_iter())
            .unwrap();

        let expected = SharedBindingAnalysis::default();

        assert_eq!(analysis, expected);
    }

    #[test_log::test]
    fn a_binding_of_a_stream_folded_onto_the_same_slot_is_not_shared() {
        let logger = Arc::new(ServerLogger::default());
        let stream = StreamId { value: 1 };
        let folded = StreamId {
            value: 1 + MAX_STREAMS as u64,
        };
        let binding = handle(folded);

        let mut ms = MultiStream::new(logger, TestBackend, MAX_STREAMS);
        ms.resolve(stream, [].into_iter()).unwrap();

        let analysis = ms
            .update_shared_bindings(stream, [&binding].into_iter())
            .unwrap();

        assert_eq!(analysis, SharedBindingAnalysis::default());
        assert!(
            analysis.pinned.is_empty(),
            "nothing is pinned for the graph"
        );
    }

    #[test_log::test]
    fn test_state() {
        let logger = Arc::new(ServerLogger::default());
        let stream_1 = StreamId { value: 1 };
        let stream_2 = StreamId { value: 2 };

        let binding_1 = handle(stream_1);
        let binding_2 = handle(stream_2);
        let binding_3 = handle(stream_1);

        let mut ms = MultiStream::new(logger, TestBackend, MAX_STREAMS);
        ms.resolve(stream_1, [].into_iter()).unwrap();
        ms.resolve(stream_2, [].into_iter()).unwrap();

        ms.resolve(stream_1, [&binding_1, &binding_2, &binding_3].into_iter())
            .unwrap();

        let stream1 = ms.streams.get_mut(&stream_1);
        let index_2 = stream_index(&stream_2, MAX_STREAMS as usize);
        assert_eq!(stream1.last_synced.get(&index_2), Some(&1));
        assert_eq!(stream1.cursor, 2);

        let stream2 = ms.streams.get_mut(&stream_2);
        assert!(stream2.last_synced.is_empty());
        assert_eq!(stream2.cursor, 1);
    }

    #[test_log::test]
    fn test_cross_stream_binding_pinned_until_gc_event() {
        let logger = Arc::new(ServerLogger::default());
        let stream_1 = StreamId { value: 1 };
        let stream_2 = StreamId { value: 2 };

        let gate = Arc::new(AtomicBool::new(false));
        let mut ms = MultiStream::new(logger, GatedBackend { gate: gate.clone() }, MAX_STREAMS);
        ms.resolve(stream_1, [].into_iter()).unwrap();
        ms.resolve(stream_2, [].into_iter()).unwrap();

        let handle = Handle::new(service(), stream_1, 10);
        let observer = handle.memory.clone();
        let binding = handle.binding();

        drop(ms.resolve(stream_2, [&binding].into_iter()).unwrap());
        drop(binding);

        // The GC thread is blocked on the (gated) consumer event, so the pinned
        // binding must keep the memory non-free even though every user-side
        // handle/binding is gone.
        assert!(
            !observer.is_free(),
            "cross-stream binding must stay pinned while the consumer event is pending"
        );

        gate.store(true, Ordering::Release);
        wait_until_free(&observer);
    }

    #[test_log::test]
    fn test_already_synced_cross_stream_binding_still_pinned() {
        let logger = Arc::new(ServerLogger::default());
        let stream_1 = StreamId { value: 1 };
        let stream_2 = StreamId { value: 2 };

        let gate = Arc::new(AtomicBool::new(true));
        let mut ms = MultiStream::new(logger, GatedBackend { gate: gate.clone() }, MAX_STREAMS);
        ms.resolve(stream_1, [].into_iter()).unwrap();
        ms.resolve(stream_2, [].into_iter()).unwrap();

        // First resolve records stream_1 as synced on stream_2.
        let handle_1 = Handle::new(service(), stream_1, 10);
        let binding_1 = handle_1.binding();
        drop(ms.resolve(stream_2, [&binding_1].into_iter()).unwrap());
        drop(binding_1);

        // Close the gate for the second round.
        gate.store(false, Ordering::Release);

        let handle_2 = Handle::new(service(), stream_1, 10);
        let observer = handle_2.memory.clone();
        let binding_2 = handle_2.binding();

        // stream_2 already synced past this binding's cursor, so the sync
        // analysis is empty — but the binding must still be pinned: the origin
        // stream could otherwise free/reuse the memory under the in-flight
        // consumer.
        let resolved = ms.resolve(stream_2, [&binding_2].into_iter()).unwrap();
        assert!(resolved.analysis.slices.is_empty());
        drop(resolved);
        drop(binding_2);

        assert!(
            !observer.is_free(),
            "already-synced cross-stream binding must still be pinned"
        );

        gate.store(true, Ordering::Release);
        wait_until_free(&observer);
    }

    #[test_log::test]
    fn recording_stream_hands_cross_stream_binding_to_its_capture() {
        let logger = Arc::new(ServerLogger::default());
        let stream_1 = StreamId { value: 1 };
        let stream_2 = StreamId { value: 2 };

        let gate = Arc::new(AtomicBool::new(true));
        let mut ms = MultiStream::new(logger, GatedBackend { gate }, MAX_STREAMS);
        ms.resolve(stream_1, [].into_iter()).unwrap();
        ms.resolve(stream_2, [].into_iter()).unwrap();
        let capture = &mut ms.streams.get_mut(&stream_2).stream.capturing;
        capture.prepare(stream_2).unwrap();
        capture.begin().unwrap();

        let handle = Handle::new(service(), stream_1, 10);
        let observer = handle.memory.clone();
        let binding = handle.binding();
        drop(ms.resolve(stream_2, [&binding].into_iter()).unwrap());
        drop(binding);

        let capture = &mut ms.streams.get_mut(&stream_2).stream.capturing;
        capture.end(stream_2).unwrap();
        let retained = capture.take_retained_shared();
        assert!(!retained.is_empty(), "the capture holds the binding");
        drop(retained);
        assert!(observer.is_free(), "the GC thread held nothing of it");
    }

    fn wait_until_free(observer: &crate::memory_management::ManagedMemoryHandle) {
        let start = std::time::Instant::now();
        while !observer.is_free() {
            assert!(
                start.elapsed() < std::time::Duration::from_secs(10),
                "pinned binding was never released"
            );
            std::thread::yield_now();
        }
    }

    fn handle(stream: StreamId) -> BufferBinding {
        Handle::new(service(), stream, 10).binding()
    }

    struct TestBackend;

    #[derive(Debug)]
    struct TestStream {
        capturing: StreamCapture,
    }

    #[derive(Debug)]
    struct TestEvent {}

    /// A backend whose events complete only once the shared `gate` opens,
    /// emulating GPU work still in flight on the consumer stream.
    struct GatedBackend {
        gate: Arc<AtomicBool>,
    }

    #[derive(Debug)]
    struct GatedStream {
        gate: Arc<AtomicBool>,
        capturing: StreamCapture,
    }

    #[derive(Debug)]
    struct GatedEvent {
        gate: Arc<AtomicBool>,
    }

    /// The test streams manage no memory, so nothing carries a failure.
    impl StreamMemory for GatedStream {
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

    impl StreamMemory for TestStream {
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

    impl EventStreamBackend for GatedBackend {
        type Stream = GatedStream;
        type Event = GatedEvent;

        fn create_stream(&self) -> Result<Self::Stream, ServerError> {
            Ok(GatedStream {
                gate: self.gate.clone(),
                capturing: StreamCapture::new(&DeviceCaptures::default()),
            })
        }

        fn flush(stream: &mut Self::Stream, _failures: &mut ErrorGraph) -> Self::Event {
            GatedEvent {
                gate: stream.gate.clone(),
            }
        }

        fn wait_event(_stream: &mut Self::Stream, _event: Self::Event) -> Result<(), ServerError> {
            Ok(())
        }

        fn wait_event_sync(event: Self::Event) -> Result<(), ServerError> {
            while !event.gate.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            Ok(())
        }

        fn capturing(stream: &mut Self::Stream) -> &mut StreamCapture {
            &mut stream.capturing
        }

        fn handle_cursor(_stream: &Self::Stream, _handle: &BufferBinding) -> u64 {
            0
        }
    }

    impl EventStreamBackend for TestBackend {
        type Stream = TestStream;
        type Event = TestEvent;

        fn create_stream(&self) -> Result<Self::Stream, ServerError> {
            Ok(TestStream {
                capturing: StreamCapture::new(&DeviceCaptures::default()),
            })
        }

        fn flush(_stream: &mut Self::Stream, _failures: &mut ErrorGraph) -> Self::Event {
            TestEvent {}
        }

        fn wait_event(_stream: &mut Self::Stream, _event: Self::Event) -> Result<(), ServerError> {
            Ok(())
        }

        fn wait_event_sync(_event: Self::Event) -> Result<(), ServerError> {
            Ok(())
        }

        fn capturing(stream: &mut Self::Stream) -> &mut StreamCapture {
            &mut stream.capturing
        }

        fn handle_cursor(_stream: &Self::Stream, _handle: &BufferBinding) -> u64 {
            0
        }
    }

    #[test]
    fn memory_is_released_only_when_the_device_runs_nothing_anymore() {
        let memory = Arc::new(());

        let other = ServerError::Generic {
            reason: "the wait failed".into(),
            backtrace: Default::default(),
        };
        release_or_leak(memory.clone(), &other);
        assert_eq!(Arc::strong_count(&memory), 2, "leaked, not released");

        let poisoned: ServerError = crate::driver::DevicePoison::new("status 700").into();
        release_or_leak(memory.clone(), &poisoned);
        assert_eq!(Arc::strong_count(&memory), 2, "released, not leaked");
    }
}
