use super::{EventStreamCreator, EventStreamSyncer, GarbageCollector};
use crate::memory_management::{ErrorGraph, SharedMemoryBindings};
use crate::stream::PoolTainter;
use cubecl_environment::stream::StreamId;

/// A [`MultiStream`](super::MultiStream)'s streams, with the current one ordered after the work
/// of other streams that wrote what it binds.
///
/// # Guarantees
///
/// - No lookup creates a stream: resolving created the current one.
/// - Once dropped, the memory of other streams the current stream's work binds stays alive until
///   that work is done, or, while it records, for the life of the graph it seals into.
/// - Once [`settle_releases`](Self::settle_releases) returns, every release earlier resolutions
///   left to the background is done.
pub struct ResolvedStreams<'a, B: EventStreamSyncer> {
    tainter: &'a mut PoolTainter<EventStreamCreator<B>>,
    gc: &'a GarbageCollector<B>,
    current: StreamId,
    cursor: u64,
    pinned: SharedMemoryBindings,
}

impl<'a, B: EventStreamSyncer> ResolvedStreams<'a, B> {
    /// The logical stream new work is issued on.
    pub fn current_id(&self) -> StreamId {
        self.current
    }

    /// The current stream's cursor, which new allocations on it are tagged with.
    pub fn cursor(&self) -> u64 {
        self.cursor
    }

    /// The current stream.
    pub fn current(&self) -> &B::Stream {
        self.tainter
            .parts()
            .pool
            .get(&self.current)
            .expect("the current stream should be created by resolving it")
            .stream()
    }

    /// The current stream, mutably.
    pub fn current_mut(&mut self) -> &mut B::Stream {
        self.current_and_failures().0
    }

    /// The current stream and the device's failure graph together, for the paths that hand the
    /// graph to the stream's memory: every reserve, bind and cleanup, where slices shed the
    /// failures they carry.
    pub fn current_and_failures(&mut self) -> (&mut B::Stream, &mut ErrorGraph) {
        let current = self.current;
        self.get_and_failures(&current)
            .expect("the current stream should be created by resolving it")
    }

    /// The stream on `stream_id`'s slot, when it was created.
    pub fn get(&self, stream_id: &StreamId) -> Option<&B::Stream> {
        Some(self.tainter.parts().pool.get(stream_id)?.stream())
    }

    /// The stream on `stream_id`'s slot, mutably, when it was created.
    pub fn get_mut(&mut self, stream_id: &StreamId) -> Option<&mut B::Stream> {
        Some(self.get_and_failures(stream_id)?.0)
    }

    /// [`current_and_failures`](Self::current_and_failures) for the stream on `stream_id`'s
    /// slot, when it was created.
    pub fn get_and_failures(
        &mut self,
        stream_id: &StreamId,
    ) -> Option<(&mut B::Stream, &mut ErrorGraph)> {
        let (pool, graph, _) = self.tainter.parts_mut();
        Some((pool.get_mut(stream_id)?.stream_mut(), graph))
    }

    /// One id per created stream, each of which folds back onto its stream.
    pub fn stream_ids(&self) -> impl Iterator<Item = StreamId> + '_ {
        self.tainter.parts().pool.stream_ids()
    }

    /// Block until the memory of other streams that finished resolutions bound is released, so no
    /// event of the current stream is waited on behind its back.
    pub fn settle_releases(&self) {
        self.gc.settle();
    }

    /// Every created stream; never creates one.
    pub fn all(&self) -> impl Iterator<Item = &B::Stream> {
        self.tainter
            .parts()
            .pool
            .streams()
            .map(|stream| stream.stream())
    }
}

impl<'a, B: EventStreamSyncer> ResolvedStreams<'a, B> {
    /// The streams of `tainter` with `current` resolved at `cursor`, pinning `pinned` until its
    /// work is done.
    pub(crate) fn new(
        tainter: &'a mut PoolTainter<EventStreamCreator<B>>,
        gc: &'a GarbageCollector<B>,
        current: StreamId,
        cursor: u64,
        pinned: SharedMemoryBindings,
    ) -> Self {
        Self {
            tainter,
            gc,
            current,
            cursor,
            pinned,
        }
    }
}

impl<B: EventStreamSyncer> Drop for ResolvedStreams<'_, B> {
    fn drop(&mut self) {
        self.gc
            .collect_pinned(self.tainter, &self.current, &mut self.pinned);
    }
}
