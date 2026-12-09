use crate::server::ServerError;

/// Trait for creating streams, used by the stream pool to generate streams as needed.
pub trait StreamFactory {
    /// The type of stream produced by this factory.
    type Stream;
    /// Creates a new stream instance.
    ///
    /// # Errors
    ///
    /// Returns a [`ServerError`] when the backend cannot create a stream, e.g. on a device that
    /// is poisoned.
    fn create(&mut self) -> Result<Self::Stream, ServerError>;
}
