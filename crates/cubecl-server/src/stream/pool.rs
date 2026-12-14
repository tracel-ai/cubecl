use super::StreamCreator;
use alloc::vec::Vec;
use core::convert::Infallible;
use cubecl_environment::stream::StreamId;

/// The backend streams of a multi-stream, created on first use: a slot per
/// stream, which every logical stream folds onto by `id % max_stream_count`.
///
/// # Assumptions
///
/// - The pool holds at least one stream.
///
/// # Guarantees
///
/// - A lookup never creates a stream; only the `get_or_create` functions do.
#[derive(Debug)]
pub struct StreamPool<F: StreamCreator> {
    /// Each slot's stream, `None` until it is created. Position usage: indexed by slot.
    streams: Vec<Option<F::Stream>>,
    factory: F,
    max_stream_count: usize,
}

impl<F: StreamCreator> StreamPool<F> {
    /// A pool of `max_stream_count` streams, each created by `factory` on first use.
    ///
    /// # Panics
    ///
    /// When `max_stream_count` is zero.
    pub fn new(factory: F, max_stream_count: u8) -> Self {
        assert!(
            max_stream_count > 0,
            "a stream pool should hold at least one stream"
        );
        let len = max_stream_count as usize;
        let mut streams = Vec::with_capacity(len);
        streams.resize_with(len, || None);
        Self {
            streams,
            factory,
            max_stream_count: len,
        }
    }

    /// Every created stream.
    pub fn streams(&self) -> impl Iterator<Item = &F::Stream> {
        self.streams.iter().flatten()
    }

    /// Every created stream, mutably.
    pub fn streams_mut(&mut self) -> impl Iterator<Item = &mut F::Stream> {
        self.streams.iter_mut().flatten()
    }

    /// One id per created slot, `StreamId { value: slot }`, which folds back onto that
    /// slot.
    pub fn stream_ids(&self) -> impl Iterator<Item = StreamId> + '_ {
        created_slot_ids(&self.streams)
    }

    /// The slot `id` folds onto.
    pub fn slot_of(&self, id: &StreamId) -> usize {
        (id.value % self.max_stream_count as u64) as usize
    }

    /// The stream on `id`'s slot, when it was created.
    ///
    /// A lookup must not create one: on CUDA and HIP a stream binds to whichever context is
    /// current, and a buffer's slot was created by its allocation.
    pub fn get(&self, id: &StreamId) -> Option<&F::Stream> {
        self.streams[self.slot_of(id)].as_ref()
    }

    /// The stream on `id`'s slot, mutably, when it was created.
    pub fn get_mut(&mut self, id: &StreamId) -> Option<&mut F::Stream> {
        let index = self.slot_of(id);
        self.streams[index].as_mut()
    }

    /// The stream on `slot`, mutably, when it was created.
    ///
    /// # Panics
    ///
    /// When `slot` is past the pool's streams.
    pub fn get_mut_slot(&mut self, slot: usize) -> Option<&mut F::Stream> {
        self.streams[slot].as_mut()
    }

    /// The stream on `id`'s slot, created if it does not exist yet.
    ///
    /// # Errors
    ///
    /// The factory's error when the stream has to be created and cannot be.
    pub fn get_or_create(&mut self, id: &StreamId) -> Result<&mut F::Stream, F::Error> {
        let index = self.slot_of(id);
        self.get_or_create_index(index)
    }
}

impl<F: StreamCreator<Error = Infallible>> StreamPool<F> {
    /// The stream on `id`'s slot, created if it does not exist yet by a creator that never
    /// fails.
    pub fn get_or_insert(&mut self, id: &StreamId) -> &mut F::Stream {
        let Ok(stream) = self.get_or_create(id);
        stream
    }
}

impl<F: StreamCreator> StreamPool<F> {
    fn get_or_create_index(&mut self, slot: usize) -> Result<&mut F::Stream, F::Error> {
        match &mut self.streams[slot] {
            Some(stream) => Ok(stream),
            empty => Ok(empty.insert(self.factory.create()?)),
        }
    }
}

/// `StreamId { value: slot }` for every slot of `streams` whose stream was created.
fn created_slot_ids<S>(streams: &[Option<S>]) -> impl Iterator<Item = StreamId> + '_ {
    streams
        .iter()
        .enumerate()
        .filter_map(|(slot, stream)| stream.as_ref().map(|_| StreamId { value: slot as u64 }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug)]
    struct Counter(usize);

    impl StreamCreator for Counter {
        type Stream = usize;
        type Error = core::convert::Infallible;

        fn create(&mut self) -> Result<usize, Self::Error> {
            self.0 += 1;
            Ok(self.0)
        }
    }

    #[test]
    #[should_panic(expected = "at least one stream")]
    fn a_pool_without_streams_is_refused() {
        StreamPool::new(Counter(0), 0);
    }

    #[test]
    fn a_lookup_creates_no_stream() {
        let mut pool = StreamPool::new(Counter(0), 4);
        let id = StreamId { value: 5 };

        assert!(pool.get_mut(&id).is_none());
        assert_eq!(pool.streams().count(), 0);
    }

    #[test]
    fn logical_streams_fold_onto_one_slot() {
        let mut pool = StreamPool::new(Counter(0), 4);
        let created = *pool.get_or_create(&StreamId { value: 1 }).unwrap();

        assert_eq!(pool.get(&StreamId { value: 5 }), Some(&created));
        assert_eq!(
            pool.stream_ids().collect::<Vec<_>>(),
            [StreamId { value: 1 }]
        );
    }

    #[test]
    fn a_failed_create_leaves_the_slot_empty() {
        struct Failing;
        impl StreamCreator for Failing {
            type Stream = usize;
            type Error = &'static str;

            fn create(&mut self) -> Result<usize, Self::Error> {
                Err("poisoned")
            }
        }

        let mut pool = StreamPool::new(Failing, 4);
        let id = StreamId { value: 1 };

        assert_eq!(pool.get_or_create(&id), Err("poisoned"));
        assert!(pool.get(&id).is_none());
    }
}
