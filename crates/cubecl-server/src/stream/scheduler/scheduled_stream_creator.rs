use super::{ScheduledStream, TaskEnqueuer};
use crate::stream::StreamCreator;
use core::convert::Infallible;

/// Creates the [`ScheduledStream`]s of a scheduler's pool from its backend.
#[derive(Debug)]
pub struct ScheduledStreamCreator<B: TaskEnqueuer> {
    backend: B,
}

impl<B: TaskEnqueuer> ScheduledStreamCreator<B> {
    /// The creator of `backend`'s streams.
    pub fn new(backend: B) -> Self {
        Self { backend }
    }
}

impl<B: TaskEnqueuer> StreamCreator for ScheduledStreamCreator<B> {
    type Stream = ScheduledStream<B>;
    type Error = Infallible;

    fn create(&mut self) -> Result<Self::Stream, Infallible> {
        Ok(ScheduledStream::new(self.backend.create_stream()))
    }
}
