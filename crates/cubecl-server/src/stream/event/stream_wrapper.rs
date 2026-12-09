use super::EventStreamBackend;
use crate::memory_management::{ErrorGraph, FailureId};
use crate::server::BufferBinding;
use crate::stream::StreamMemory;
use cubecl_environment::collections::HashMap;

/// A wrapper around a backend stream that includes synchronization metadata.
///
/// This includes the stream itself, a map of last synchronized cursors from other streams,
/// and the current cursor position for this stream.
/// A backend stream plus the synchronization metadata the pool keeps beside
/// it. Public only because it is the pool's stream type in
/// [`FailureStore::Factory`]; backends reach the stream itself, not this.
pub struct StreamWrapper<B: EventStreamBackend> {
    /// The underlying backend stream.
    pub(super) stream: B::Stream,
    /// The current cursor position, representing the logical progress or version of operations on this stream.
    pub(super) cursor: u64,
    /// A map tracking the last synchronized cursor positions from other streams.
    pub(super) last_synced: HashMap<usize, u64>,
}

impl<B: EventStreamBackend> StreamMemory for StreamWrapper<B> {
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

impl<B: EventStreamBackend> core::fmt::Debug for StreamWrapper<B> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StreamWrapper")
            .field("stream", &self.stream)
            .field("cursor", &self.cursor)
            .field("last_synced", &self.last_synced)
            .finish()
    }
}
