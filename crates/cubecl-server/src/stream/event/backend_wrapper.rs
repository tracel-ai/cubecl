use super::{EventStreamBackend, StreamWrapper};
use crate::server::ServerError;
use crate::stream::StreamFactory;

#[derive(Debug)]
/// The factory a [`MultiStream`]'s pool is built from. Public only because it
/// names the pool in [`FailureStore::Factory`]; it has no surface of its own.
pub struct EventStreamBackendWrapper<B: EventStreamBackend> {
    pub(super) backend: B,
}

impl<B: EventStreamBackend> StreamFactory for EventStreamBackendWrapper<B> {
    type Stream = StreamWrapper<B>;

    fn create(&mut self) -> Result<Self::Stream, ServerError> {
        Ok(StreamWrapper {
            stream: self.backend.create_stream()?,
            cursor: 0,
            last_synced: Default::default(),
        })
    }
}
