use super::{EventStream, EventStreamSyncer};
use crate::server::ServerError;
use crate::stream::StreamCreator;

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
        Ok(EventStream::new(self.backend.create_stream()?))
    }
}
