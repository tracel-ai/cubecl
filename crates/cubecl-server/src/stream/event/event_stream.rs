use super::EventStreamSyncer;
use crate::memory_management::{ErrorGraph, FailureId};
use crate::server::{BufferBinding, ServerError};
use crate::stream::{StreamCreator, Tainter};
use cubecl_environment::collections::HashMap;

/// A backend stream with the order the multi-stream keeps beside it: how far its own work went,
/// and how far into each other slot's work it has waited.
pub struct EventStream<B: EventStreamSyncer> {
    stream: B::Stream,
    /// The count of resolutions of this stream: the progress a binding's cursor is compared
    /// with.
    cursor: u64,
    /// The cursor of each other slot this stream last waited on. Keyed usage, by slot.
    last_synced: HashMap<usize, u64>,
}

impl<B: EventStreamSyncer> EventStream<B> {
    /// The backend stream.
    pub fn stream(&self) -> &B::Stream {
        &self.stream
    }

    /// The backend stream, mutably.
    pub fn stream_mut(&mut self) -> &mut B::Stream {
        &mut self.stream
    }

    /// How many times this stream was resolved.
    pub fn cursor(&self) -> u64 {
        self.cursor
    }

    /// Count one more resolution, and answer the new cursor.
    pub fn advance(&mut self) -> u64 {
        self.cursor += 1;
        self.cursor
    }

    /// The cursor of `slot` this stream last waited on, if it ever did.
    pub fn last_synced(&self, slot: usize) -> Option<u64> {
        self.last_synced.get(&slot).copied()
    }

    /// Note that this stream waits on `slot`'s work up to `cursor`.
    pub fn synced(&mut self, slot: usize, cursor: u64) {
        self.last_synced.insert(slot, cursor);
    }
}

impl<B: EventStreamSyncer> Tainter for EventStream<B> {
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

impl<B: EventStreamSyncer> core::fmt::Debug for EventStream<B> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("EventStream")
            .field("stream", &self.stream)
            .field("cursor", &self.cursor)
            .field("last_synced", &self.last_synced)
            .finish()
    }
}

/// Creates the [`EventStream`]s of a multi-stream's pool from its backend.
#[derive(Debug)]
pub struct EventStreamCreator<B: EventStreamSyncer> {
    backend: B,
}

impl<B: EventStreamSyncer> EventStreamCreator<B> {
    /// The creator of `backend`'s streams.
    pub fn new(backend: B) -> Self {
        Self { backend }
    }
}

impl<B: EventStreamSyncer> StreamCreator for EventStreamCreator<B> {
    type Stream = EventStream<B>;
    type Error = ServerError;

    fn create(&mut self) -> Result<Self::Stream, ServerError> {
        Ok(EventStream {
            stream: self.backend.create_stream()?,
            cursor: 0,
            last_synced: HashMap::default(),
        })
    }
}
