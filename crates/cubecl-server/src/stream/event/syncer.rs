use crate::server::{BufferBinding, ServerError};
use crate::stream::{StreamCapture, Tainter};

/// The streams of a backend ordered through events, as a
/// [`MultiStream`](super::MultiStream) drives them: created on first use, flushed into an
/// event, and made to wait on another stream's event, on the device or on the host.
///
/// # Guarantees
///
/// - [`flush`](Self::flush) answers an event reached once every operation enqueued on the
///   stream before the flush is done.
/// - Once [`sync_device`](Self::sync_device) returns `Ok`, every operation enqueued on the
///   stream afterwards runs after the event is reached.
/// - Once [`sync_host`](Self::sync_host) returns `Ok`, the event is reached.
pub trait EventStreamSyncer: 'static {
    /// A stream of this backend, which exposes the memory its kernels see.
    type Stream: core::fmt::Debug + Tainter;
    /// A point on a stream that another stream or the host can wait on.
    type Event: Send + 'static;

    /// A new stream.
    ///
    /// # Errors
    ///
    /// When the driver cannot create the stream, e.g. on a device that is poisoned.
    fn create_stream(&self) -> Result<Self::Stream, ServerError>;

    /// The cursor of the resolution of `stream` that allocated the memory `handle` binds, or
    /// `u64::MAX` when `stream` never placed it, which makes a reader always wait.
    fn handle_cursor(stream: &Self::Stream, handle: &BufferBinding) -> u64;

    /// Submit everything enqueued on `stream`, and answer an event reached once it is done.
    fn flush(stream: &mut Self::Stream) -> Self::Event;

    /// Make `stream` wait on `event` before it runs anything enqueued from here.
    ///
    /// # Errors
    ///
    /// When the dependency cannot be honoured, because the work the event marks failed.
    fn sync_device(stream: &mut Self::Stream, event: Self::Event) -> Result<(), ServerError>;

    /// Block until `event` is reached. Work preceding it on that stream has finished reading
    /// its bindings. Other streams may still be reading them.
    ///
    /// # Errors
    ///
    /// When the device cannot say the event was reached, e.g. because it is poisoned.
    fn sync_host(event: Self::Event) -> Result<(), ServerError>;

    /// Where `stream` is in the graph-capture lifecycle, and the memory its recording holds.
    fn capturing_mut(stream: &mut Self::Stream) -> &mut StreamCapture;
}
