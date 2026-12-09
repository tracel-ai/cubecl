use crate::server::ServerError;

/// Creates the streams of a multi-stream's pool, each on its first use.
pub trait StreamCreator {
    /// The stream created.
    type Stream;

    /// A new stream.
    ///
    /// # Errors
    ///
    /// When the backend cannot create a stream, e.g. on a device that is poisoned.
    fn create(&mut self) -> Result<Self::Stream, ServerError>;
}
