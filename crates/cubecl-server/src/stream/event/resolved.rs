use super::{
    EventStreamBackend, EventStreamBackendWrapper, GcTask, GcThread, SharedBindingAnalysis,
};
use crate::memory_management::{ErrorGraph, release_or_leak};
use crate::server::{BufferBinding, ServerError};
use crate::stream::{StreamPool, pool};
use cubecl_environment::stream::StreamId;
use std::vec::Vec;

/// Streams that are synchronized correctly after a [`MultiStream::resolve`] is called.
pub struct ResolvedStreams<'a, B: EventStreamBackend> {
    /// The cursor on the current stream.
    ///
    /// This cursor should be use for new allocations happening on the current stream.
    pub cursor: u64,
    pub(super) streams: &'a mut StreamPool<EventStreamBackendWrapper<B>>,
    pub(super) failures: &'a mut ErrorGraph,
    pub(super) analysis: SharedBindingAnalysis,
    pub(super) gc: &'a GcThread<B>,
    /// The current stream where new tasks can be sent safely.
    pub current: StreamId,
}

impl<'a, B: EventStreamBackend> ResolvedStreams<'a, B> {
    /// Get the stream associated to the given [`stream_id`](StreamId).
    pub fn get(&mut self, stream_id: &StreamId) -> &mut B::Stream {
        let stream = self.streams.get_mut(stream_id);
        &mut stream.stream
    }

    /// The id of every initialized stream, each of which [`get`](Self::get)
    /// resolves back to it.
    pub fn stream_ids(&self) -> Vec<StreamId> {
        self.streams.stream_ids().collect()
    }

    /// Every initialized stream; unlike [`get`](Self::get), never creates one.
    pub fn all(&mut self) -> impl Iterator<Item = &mut B::Stream> {
        self.streams.streams_mut().map(|stream| &mut stream.stream)
    }

    /// Get the stream associated to the [current `stream_id`](StreamId).
    pub fn current(&mut self) -> &mut B::Stream {
        let stream = self.streams.get_mut(&self.current);
        &mut stream.stream
    }

    /// The current stream and the device's failure store together, for the
    /// paths that hand the store to the stream's memory manager — every
    /// reserve, bind and cleanup, since those are where slices shed the
    /// failures they carry.
    pub fn current_and_failures(&mut self) -> (&mut B::Stream, &mut ErrorGraph) {
        let stream = self.streams.get_mut(&self.current);
        (&mut stream.stream, self.failures)
    }

    /// [`current_and_failures`](Self::current_and_failures) for the stream at
    /// `stream_id`.
    pub fn get_and_failures(&mut self, stream_id: &StreamId) -> (&mut B::Stream, &mut ErrorGraph) {
        let stream = self.streams.get_mut(stream_id);
        (&mut stream.stream, self.failures)
    }

    /// Taint every allocation in `written` with `error` — see
    /// [`base::taint`].
    pub fn taint<'b>(
        &mut self,
        error: ServerError,
        written: impl Iterator<Item = &'b BufferBinding>,
    ) {
        pool::taint(self.streams, error, written, self.failures);
    }

    /// Release the failure on every allocation in `written` — see
    /// [`base::written`].
    pub fn written<'b>(&mut self, written: impl Iterator<Item = &'b BufferBinding>) {
        pool::written(self.streams, written, self.failures);
    }

    /// Enqueue a task to be cleaned.
    pub fn gc(&mut self, gc: GcTask<B>) {
        self.gc.register(gc);
    }
}

impl<'a, B: EventStreamBackend> Drop for ResolvedStreams<'a, B> {
    fn drop(&mut self) {
        if self.analysis.pinned.is_empty() {
            return;
        }

        let stream = self.streams.get_mut(&self.current);
        let capture = B::capturing(&mut stream.stream);
        if capture.is_recording() {
            capture.retain_shared(&mut self.analysis.pinned);
            return;
        }
        let event_origin = B::flush(&mut stream.stream, self.failures);

        let stream_gc = &mut unsafe { self.streams.get_special(0) }.stream;
        let pinned = core::mem::take(&mut self.analysis.pinned);
        // Without the dependency, the release stream's fence could be reached while this
        // stream still reads the pinned memory.
        if let Err(err) = B::wait_event(stream_gc, event_origin) {
            release_or_leak(pinned, &err);
            return;
        }
        let event = B::flush(stream_gc, self.failures);

        self.gc.register(GcTask::new(pinned, event));
    }
}
