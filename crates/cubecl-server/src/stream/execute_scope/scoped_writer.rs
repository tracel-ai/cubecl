use crate::server::{BufferBinding, ServerError};
use crate::stream::{StreamCapture, TainterLender};
use alloc::vec::Vec;
use cubecl_environment::stream::StreamId;

/// A server whose device work runs inside an [`ExecuteScope`](super::ExecuteScope), which writes
/// through the scope.
///
/// A server supplies the three things a scope cannot know: where its multi-stream lives, what a
/// failure means to a measurement in flight, and whether the stream is recording a graph.
///
/// # Assumptions
///
/// - [`write_streams`](Self::write_streams) answers the same multi-stream on every call.
/// - [`capturing`](Self::capturing) answers the capture of the pooled stream `stream` folds
///   onto, or `None` for a server that records no captures.
pub trait ScopedWriter: Sized {
    /// The multi-stream the server keeps: a
    /// [`MultiStream`](crate::stream::MultiStream) or a
    /// [`SchedulerMultiStream`](crate::stream::SchedulerMultiStream).
    type Streams: TainterLender;

    /// The multi-stream, split-borrowed from the server so the scope can claim on the way in
    /// and settle on the way out while its body holds the rest.
    fn write_streams(&mut self) -> &mut Self::Streams;

    /// Told about every failure a scope settles, so a measurement in flight on `stream` is
    /// invalidated: a failed candidate that benchmarked at close to zero would otherwise win a
    /// tune. Defaults to doing nothing, for a server that measures nothing.
    #[allow(unused_variables)]
    fn on_failure(&mut self, stream: StreamId, error: &ServerError) {}

    /// The graph capture of the pooled stream `stream` folds onto. Defaults to `None`.
    ///
    /// The scope is the window's only informant: work that fails or is skipped inside a
    /// recording window dooms it, since the recording is missing an operation and must not
    /// seal, and work that exits clean hands the window its write set. `stream` is the one the
    /// work was issued on, which the server cannot work out for itself: it runs on its own
    /// thread.
    #[allow(unused_variables)]
    fn capturing(&mut self, stream: StreamId) -> Option<&mut StreamCapture> {
        None
    }

    /// An empty write set, lent from the multi-stream's pool, for the caller to fill with what
    /// the work it is about to run writes. A scope hands it back however it ends, and a set left
    /// empty claims nothing, which is what a discarded launch wants.
    fn write_set(&mut self) -> Vec<BufferBinding> {
        self.write_streams().lend_tainter().write_set()
    }
}
