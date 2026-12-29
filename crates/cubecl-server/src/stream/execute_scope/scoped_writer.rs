use super::ExecuteScope;
use crate::kernel::BufferIOAttr;
use crate::memory_management::ManagedMemoryHandle;
use crate::server::{BufferBinding, KernelArguments, ServerError};
use crate::stream::{StreamCapture, TainterLender};
use alloc::vec::Vec;
use cubecl_environment::stream::StreamId;
use cubecl_runtime::execution::LaunchPurpose;

/// A server whose device work runs inside an [`ExecuteScope`](super::ExecuteScope), which writes
/// through the scope.
///
/// A server supplies the three things a scope cannot know: where its multi-stream lives, what a
/// failure means to a measurement in flight, and whether the stream is recording a graph.
///
/// # Guarantees
///
/// - [`write_streams`](Self::write_streams) answers the same multi-stream on every call.
/// - [`capturing_mut`](Self::capturing_mut) answers the capture of the pooled stream `stream` folds
///   onto, or `None` for a server that records no captures.
pub trait ScopedWriter: Sized {
    /// The multi-stream the server keeps: a
    /// `MultiStream` or a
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
    fn capturing_mut(&mut self, stream: StreamId) -> Option<&mut StreamCapture> {
        None
    }

    /// An empty write set, lent from the multi-stream's pool, for the caller to fill with what
    /// the work it is about to run writes. A scope hands it back however it ends, and a set left
    /// empty claims nothing, which is what a discarded launch wants.
    ///
    /// # Guarantees
    ///
    /// - The returned vector is empty.
    fn write_set(&mut self) -> Vec<BufferBinding> {
        self.write_streams().lend_tainter().write_set()
    }

    /// Settle `written` for work on `stream` that never started, failing with `error`: a read
    /// of one of its buffers fails on that error.
    ///
    /// A race's launch refused before it ran — or whose kernel panicked while expanding — claims
    /// nothing: its destinations keep the claims they carried, and the race's next candidate writes
    /// them again. Claiming them would make every later candidate that shares a buffer skip and
    /// report this failure as its own. A measurement in flight and a recording window still hear of
    /// it.
    ///
    /// # Guarantees
    ///
    /// - `written` is returned to the pool.
    fn fail_writing(&mut self, stream: StreamId, written: Vec<BufferBinding>, error: ServerError) {
        if refused_by_race(&error) {
            return ExecuteScope::refuse(self, stream, written, &error);
        }
        let _ = ExecuteScope::over(self, stream, written).execute(|_| Err::<(), _>(error));
    }

    /// Collects the local buffers `bindings` writes into a pooled write set.
    ///
    /// # Guarantees
    ///
    /// Uses `io` when provided and falls back to the caller-declared IO otherwise, returning a
    /// vector lent from [`write_set`](Self::write_set) that contains only those written local
    /// buffers.
    fn written_buffers(
        &mut self,
        bindings: &KernelArguments,
        io: Option<&[BufferIOAttr]>,
    ) -> Vec<BufferBinding> {
        let mut written = self.write_set();
        written.extend(bindings.buffers_written(io).cloned());
        written
    }

    /// [`fail_writing`](Self::fail_writing) the outputs `bindings` declares: a launch on `stream`
    /// whose kernel never loaded, which has no compiled IO, so the caller's declared IO decides.
    /// Only the declared outputs carry the failure, never the buffers the kernel was only going
    /// to read, which would refuse every later launch sharing them, an autotune sweep above all.
    fn fail_outputs(&mut self, stream: StreamId, bindings: &KernelArguments, error: ServerError) {
        let written = self.written_buffers(bindings, None);
        self.fail_writing(stream, written, error);
    }

    /// Record `error` as the reason the memory `handle` names was never allocated, so a read of
    /// it reports that error, and hand it back for the caller to report.
    fn fail_unallocated(
        &mut self,
        handle: &ManagedMemoryHandle,
        error: ServerError,
    ) -> ServerError {
        let (_, failures, _) = self.write_streams().lend_tainter().parts_mut();
        failures.fail_handle_unallocated(handle, error)
    }
}

/// Whether `error` stopped a race's launch before it ran without tainting shared buffers: a
/// refusal or an expansion panic drops only that candidate from its race.
fn refused_by_race(error: &ServerError) -> bool {
    (error.is_refusal() || error.is_expansion_panic()) && LaunchPurpose::running().is_race()
}
