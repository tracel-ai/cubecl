use crate::memory_management::ErrorGraph;
use crate::server::{BufferBinding, ServerError};
use crate::stream::{StreamCapture, StreamMemory};

/// Trait defining the backend operations for managing streams and events.
///
/// This trait provides the necessary methods for initializing streams, flushing them to create events,
/// and waiting on events for synchronization purposes.
pub trait EventStreamBackend: 'static {
    /// The type representing a stream in this backend, which exposes the
    /// memory its kernels see through [`StreamMemory`].
    type Stream: core::fmt::Debug + StreamMemory;
    /// The type representing an event in this backend.
    type Event: Send + 'static;

    /// Initializes and returns a new stream associated with the given stream ID.
    ///
    /// # Errors
    ///
    /// Returns a [`ServerError`] when the driver cannot create the stream, e.g. on a device that
    /// is poisoned.
    fn create_stream(&self) -> Result<Self::Stream, ServerError>;
    /// Returns the cursor of the given handle on the given stream.
    fn handle_cursor(stream: &Self::Stream, handle: &BufferBinding) -> u64;
    /// Flushes the given stream, ensuring all pending operations are submitted, and returns an event
    /// that can be used for synchronization.
    ///
    /// `failures` is the device's failure store, handed down because a flush
    /// may drive the stream's periodic memory cleanup, and cleaning up is
    /// where a pool sheds the failures its slices carry.
    fn flush(stream: &mut Self::Stream, failures: &mut ErrorGraph) -> Self::Event;
    /// Makes the stream wait for the specified event to complete before proceeding with further operations.
    ///
    /// # Errors
    ///
    /// Returns a [`ServerError`] when the dependency cannot be honoured, because the work the
    /// event marks failed.
    fn wait_event(stream: &mut Self::Stream, event: Self::Event) -> Result<(), ServerError>;
    /// Wait for the given event synching the CPU.
    fn wait_event_sync(event: Self::Event) -> Result<(), ServerError>;
    /// Where `stream` is in the graph-capture lifecycle, and the memory its recording holds.
    fn capturing(stream: &mut Self::Stream) -> &mut StreamCapture;
}
