/// Creates the streams of a multi-stream's pool, each on its first use.
pub trait StreamCreator {
    /// The stream created.
    type Stream;
    /// Why a stream could not be created: [`Infallible`](core::convert::Infallible) for a
    /// creator that never fails.
    type Error;

    /// A new stream.
    ///
    /// # Errors
    ///
    /// When the backend cannot create a stream, e.g. on a device that is poisoned.
    fn create(&mut self) -> Result<Self::Stream, Self::Error>;
}
