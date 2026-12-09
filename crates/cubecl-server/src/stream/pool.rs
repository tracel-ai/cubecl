//! The pool of backend streams, and the primitives that record on their
//! memory what a unit of work did or did not write.
//!
//! The pool answers one question — which stream sits in a slot — and the
//! free functions below answer the other: which stream allocated a binding,
//! so the claim lands on the memory rather than on whoever failed. They are
//! free because the pool and the failure graph are held apart by every
//! caller; the surface a driver actually uses is
//! [`FailureStore`](super::FailureStore).

use super::{StreamFactory, StreamMemory};
use crate::memory_management::{ErrorGraph, FailureId};
use crate::server::{BufferBinding, ServerError};
use alloc::vec::Vec;
use cubecl_environment::stream::StreamId;

/// Represents a pool of streams, managing a collection of streams created by a factory.
#[derive(Debug)]
pub struct StreamPool<F: StreamFactory> {
    /// Vector storing optional streams, where None indicates an uninitialized stream.
    streams: Vec<Option<F::Stream>>,
    /// The factory used to create new streams when needed.
    factory: F,
    /// Maximum number of regular streams (excludes special streams).
    max_stream_count: usize,
}

impl<F: StreamFactory> StreamPool<F> {
    /// Creates a new stream pool with the given backend factory and capacity constraints.
    ///
    /// # Panics
    ///
    /// When `max_stream_count` is zero: a pool folds every logical stream onto one of its
    /// regular streams, so it holds at least one.
    pub fn new(backend: F, max_stream_count: u8, num_special: u8) -> Self {
        assert!(
            max_stream_count > 0,
            "a stream pool should hold at least one regular stream"
        );
        let len = max_stream_count as usize + num_special as usize;
        let mut streams = Vec::with_capacity(len);
        streams.resize_with(len, || None);

        Self {
            streams,
            factory: backend,
            max_stream_count: max_stream_count as usize,
        }
    }

    /// Read-only iterator over initialized streams (unlike [`Self::get_mut`], never creates one).
    pub fn streams(&self) -> impl Iterator<Item = &F::Stream> {
        self.streams.iter().flatten()
    }

    /// [`streams`](Self::streams), mutably.
    pub fn streams_mut(&mut self) -> impl Iterator<Item = &mut F::Stream> {
        self.streams.iter_mut().flatten()
    }

    /// Synthetic [`StreamId`]s, one per initialized regular pool slot.
    ///
    /// Each id round-trips through [`Self::get_mut`] to the same slot it
    /// came from (slot `i` is reachable via `StreamId { value: i }` since
    /// indexing is `value % max_stream_count`), so it's safe to feed these
    /// ids back into per-stream APIs.
    pub fn stream_ids(&self) -> impl Iterator<Item = StreamId> + '_ {
        self.streams[..self.max_stream_count]
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.as_ref().map(|_| StreamId { value: i as u64 }))
    }

    /// Retrieves a mutable reference to a stream for a given stream ID.
    pub fn get_mut(&mut self, stream_id: &StreamId) -> &mut F::Stream {
        let index = self.stream_index(stream_id);
        self.get_mut_index(index)
    }

    /// Retrieves a mutable reference to a stream at the specified index, initializing it if needed.
    ///
    /// # Panics
    ///
    /// When a required stream creation fails, or `index` is past the special streams.
    pub fn get_mut_index(&mut self, index: usize) -> &mut F::Stream {
        self.get_or_create_index(index)
            .unwrap_or_else(|err| panic!("a stream could not be created: {err}"))
    }

    /// The stream for `stream_id`, created if it does not exist yet.
    ///
    /// # Errors
    ///
    /// Returns a [`ServerError`] when a required stream creation fails.
    pub fn get_or_create(&mut self, stream_id: &StreamId) -> Result<&mut F::Stream, ServerError> {
        let index = self.stream_index(stream_id);
        self.get_or_create_index(index)
    }

    /// The special stream at `index`, created if it does not exist yet.
    ///
    /// # Errors
    ///
    /// Same as [`get_or_create`](Self::get_or_create).
    ///
    /// # Panics
    ///
    /// When `index` is not one of the pool's special streams.
    pub fn get_or_create_special(&mut self, index: u8) -> Result<&mut F::Stream, ServerError> {
        self.get_or_create_index(self.max_stream_count + index as usize)
    }

    /// The stream at `index`, created if it does not exist yet.
    ///
    /// # Panics
    ///
    /// When `index` is past the special streams.
    pub(crate) fn get_or_create_index(
        &mut self,
        index: usize,
    ) -> Result<&mut F::Stream, ServerError> {
        let entry = &mut self.streams[index];
        if entry.is_none() {
            *entry = Some(self.factory.create()?);
        }
        Ok(entry
            .as_mut()
            .expect("the stream should have just been created"))
    }

    /// Retrieves a mutable reference to a special stream at the given index.
    ///
    /// # Panics
    ///
    /// When `index` is not one of the pool's special streams, or its creation fails.
    pub fn get_special(&mut self, index: u8) -> &mut F::Stream {
        self.get_mut_index(self.max_stream_count + index as usize)
    }

    /// Calculates the index for a given stream ID, mapping it to the pool's capacity.
    pub fn stream_index(&mut self, id: &StreamId) -> usize {
        stream_index(id, self.max_stream_count)
    }

    /// The stream on `id`'s slot, when that slot was ever initialized.
    ///
    /// Never creates one: resolving a buffer's owning slot must not bring a
    /// backend stream into existence, which on CUDA and HIP would bind it to
    /// whichever context happens to be current. A buffer's slot was
    /// initialized by the allocation itself, so `None` here means the binding
    /// is not this pool's to answer for.
    pub fn try_get(&self, id: &StreamId) -> Option<&F::Stream> {
        self.streams[stream_index(id, self.max_stream_count)].as_ref()
    }

    /// [`try_get`](Self::try_get), mutably.
    pub fn try_get_mut(&mut self, id: &StreamId) -> Option<&mut F::Stream> {
        self.streams[stream_index(id, self.max_stream_count)].as_mut()
    }

    /// Mutable access to the factory, e.g. to change the configuration new
    /// streams are created with. Already-created streams are unaffected.
    pub fn factory_mut(&mut self) -> &mut F {
        &mut self.factory
    }
}

impl<F> StreamPool<F>
where
    F: StreamFactory<Stream: StreamMemory>,
{
    /// Points the bytes `binding` names at `failure` on its slice, when a
    /// stream of the pool allocated it.
    pub fn taint_slice(
        &mut self,
        binding: &BufferBinding,
        failure: FailureId,
        graph: &mut ErrorGraph,
    ) {
        if let Some(stream) = self.try_get_mut(&binding.stream) {
            stream.taint(binding, failure, graph);
        }
    }

    /// Releases every claim on the bytes `binding` names from its slice, when
    /// a stream of the pool allocated it.
    pub fn release_slice(&mut self, binding: &BufferBinding, graph: &mut ErrorGraph) {
        if let Some(stream) = self.try_get_mut(&binding.stream) {
            stream.written(binding, graph);
        }
    }
}

/// Maps a stream ID to an index within the pool's capacity using modulo arithmetic.
pub fn stream_index(stream_id: &StreamId, max_stream_count: usize) -> usize {
    stream_id.value as usize % max_stream_count
}

/// Point the bytes every binding in `written` names at `failure`.
///
/// Each binding is resolved to the stream that allocated it, which may not be
/// the stream that failed — that is the point: the fact lands on the memory,
/// wherever it lives. A binding whose slot no stream ever initialized is
/// skipped; it is not this pool's to answer for.
///
/// Memory shared with peers takes the failure's error in its taint, its
/// [`WriteFailureRecord`](crate::memory_management::WriteFailureRecord),
/// instead: the one record of its failures this device and its peers read.
///
/// Free rather than a method because the pool and the graph are held apart by
/// every caller: a driver owns both, a resolved borrow holds both mutably.
pub fn taint_with<'a, F>(
    pool: &mut StreamPool<F>,
    failure: FailureId,
    written: impl Iterator<Item = &'a BufferBinding>,
    graph: &mut ErrorGraph,
) where
    F: StreamFactory<Stream: StreamMemory>,
{
    for handle in written {
        match handle.write_failures() {
            Some(record) => record.fail(handle.range(), graph.error(failure).clone()),
            None => pool.taint_slice(handle, failure, graph),
        }
    }
}

/// [`taint_with`] under a failure minted for `error`, dropped again when it
/// claimed nothing: a failure no buffer still holds has nothing to wait for.
pub fn taint<'a, F>(
    pool: &mut StreamPool<F>,
    error: ServerError,
    written: impl Iterator<Item = &'a BufferBinding>,
    graph: &mut ErrorGraph,
) where
    F: StreamFactory<Stream: StreamMemory>,
{
    let failure = graph.insert(error);
    taint_with(pool, failure, written, graph);
    graph.prune(failure);
}

/// Release the failure on every allocation in `written`: work that writes
/// them has been enqueued, so a read of one is no longer reading bytes
/// nothing wrote. Memory shared with peers releases it from its record too.
pub fn written<'a, F>(
    pool: &mut StreamPool<F>,
    written: impl Iterator<Item = &'a BufferBinding>,
    graph: &mut ErrorGraph,
) where
    F: StreamFactory<Stream: StreamMemory>,
{
    for handle in written {
        pool.release_slice(handle, graph);
        if let Some(record) = handle.write_failures() {
            record.written(handle.range());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug)]
    struct Counter(usize);

    impl StreamFactory for Counter {
        type Stream = usize;

        fn create(&mut self) -> Result<usize, ServerError> {
            self.0 += 1;
            Ok(self.0)
        }
    }

    #[test]
    fn a_full_pool_reaches_its_special_stream() {
        let mut pool = StreamPool::new(Counter(0), u8::MAX, 1);
        let regular = *pool.get_mut(&StreamId {
            value: u8::MAX as u64 - 1,
        });
        let special = *pool.get_special(0);
        assert_ne!(regular, special, "the special stream has a slot of its own");
        assert_eq!(
            pool.streams().count(),
            2,
            "the special stream is in the pool"
        );
    }

    #[test]
    #[should_panic(expected = "at least one regular stream")]
    fn a_pool_without_streams_is_refused() {
        StreamPool::new(Counter(0), 0, 1);
    }
}
