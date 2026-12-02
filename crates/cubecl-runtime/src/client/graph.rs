use super::call::answer_or_closed;
use crate::{
    id::GraphId,
    server::{Server, ServerError},
};
use alloc::sync::Arc;
use cubecl_common::device_handle::DeviceHandle;
use cubecl_environment::stream::StreamId;

/// A captured graph produced by [`Client::stop_capture`](super::Client::stop_capture): a
/// recorded launch sequence that [`replay`](Graph::replay) re-runs against its original buffers,
/// skipping the launch path it was recorded from. Cheap to clone: every clone replays the same
/// graph.
///
/// # Assumptions
///
/// Input writes and output reads go on the stream the graph was captured on: the client that
/// issues them is pinned to it with [`set_stream`](super::Client::set_stream), or every write,
/// replay and read comes from the same unpinned client. [`replay`](Graph::replay) dispatches on
/// the capture stream, and a write on another stream races it.
///
/// # Guarantees
///
/// - The last clone dropped releases the graph on the device, after the replays in flight.
/// - The graphs captured on one stream share the pages their captures pinned: a capture's
///   temporaries reuse the room earlier graphs' temporaries left free, so the stream holds about
///   the largest graph's working set, and a smaller graph captured after the largest fits in
///   what it pinned.
/// - What the captured work leaves allocated, its outputs, sits on room of its own:
///   [`Client::capture`](super::Client::capture) plans the work first and the recorded run
///   places each output it found apart, so no other graph's replay writes over it.
#[derive(Clone)]
pub struct Graph {
    replayer: Arc<GraphReplayer>,
}

impl Graph {
    /// Replay the captured launch sequence — every recorded kernel re-run
    /// against the buffers it was captured with, on the stream it was captured
    /// on. Self-contained: no client needed.
    ///
    /// How much of the launch path this skips depends on the backend: a
    /// hardware graph (CUDA, HIP) replays as one dispatch, while a software
    /// graph (wgpu) re-encodes the recorded dispatches from prebuilt state.
    /// Either way pipeline lookup, binding resolution and metadata upload
    /// happened once, at capture.
    ///
    /// # Guarantees
    ///
    /// - It blocks only until the device thread accepts the dispatch, never until the device
    ///   runs it.
    /// - A failure also leaves the graph's write set carrying it, so a read of those buffers
    ///   keeps failing until a replay lands.
    ///
    /// # Errors
    ///
    /// When the server knows no such graph, or it was destroyed, when the device refuses the
    /// dispatch, and the error a closed device answers.
    ///
    /// # Safety
    ///
    /// The dispatch re-runs the recorded kernels against the raw device pointers
    /// captured with them; nothing validates those buffers still exist or are
    /// unshared. The caller must guarantee, until the replay's work completes on
    /// the stream:
    ///
    /// - **Liveness** — every [`Handle`](crate::server::Handle) the captured kernels read or
    ///   wrote is still allocated. Freeing one returns its memory to the pool, and a
    ///   later replay reads or corrupts whatever the allocator has since placed
    ///   there.
    /// - **No concurrent use** — no other stream or thread touches buffers the
    ///   graph reads or writes while the replay executes; the replay is ordered
    ///   only against work on its capture stream.
    /// - **Same-stream refreshes** — input writes and output reads are issued on
    ///   the capture stream, as the type's Assumptions say.
    pub unsafe fn replay(&self) -> Result<(), ServerError> {
        self.replayer.replay()
    }
}

impl Graph {
    /// The graph `id` the server captured on `stream_id` of `device`.
    pub(crate) fn new(id: GraphId, device: DeviceHandle<dyn Server>, stream_id: StreamId) -> Self {
        Self {
            replayer: Arc::new(GraphReplayer {
                id,
                device,
                stream_id,
            }),
        }
    }
}

impl core::fmt::Debug for Graph {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Graph")
            .field("id", &self.replayer.id)
            .field("stream_id", &self.replayer.stream_id)
            .finish()
    }
}

/// Replays a backend graph, and releases it once dropped: the last [`Graph`] clone frees the
/// backend graph on the thread that owns it.
struct GraphReplayer {
    id: GraphId,
    device: DeviceHandle<dyn Server>,
    stream_id: StreamId,
}

impl GraphReplayer {
    /// Replays the graph on its capture stream.
    pub fn replay(&self) -> Result<(), ServerError> {
        let id = self.id;
        let stream_id = self.stream_id;
        answer_or_closed(
            self.device
                .submit_blocking(move |server| server.replay(id, stream_id)),
        )
    }

    /// Ships the release to the server actor.
    pub fn release(&self) {
        let id = self.id;
        let stream_id = self.stream_id;
        // Destroying the raw executable must happen on the server actor (the
        // only thread allowed to touch it) and only once in-flight replays have
        // completed — `replay` returns at enqueue time, not completion. The
        // backend syncs the stream before it destroys.
        self.device
            .submit(move |server| server.graph_destroy(id, stream_id));
    }
}

impl Drop for GraphReplayer {
    fn drop(&mut self) {
        self.release();
    }
}
