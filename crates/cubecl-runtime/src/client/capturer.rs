use super::{Client, call::on_stream, graph::Graph};
use crate::server::ServerError;

/// Runs a capture plans before recording whatever it found: a cold fused path settles by its
/// second run. A work whose kept buffers never settle is recorded after this many runs all the
/// same: only what the recording keeps decides whether it seals.
const MAX_PLANNING_RUN_COUNT: usize = 4;
/// Recordings a capture makes before it gives up: a refused one places the planning run of the
/// next, which seals whenever it allocates as that run did.
const MAX_RECORDING_COUNT: usize = 3;

/// Where a stream is in a graph capture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureStage {
    /// No capture is under way on the stream.
    Idle,
    /// The stream plans a capture's work: its launches are discarded.
    Planning,
    /// The stream records its launches into a graph.
    Recording,
}

/// A recorded run of a work: the graph, or why it was refused, and what the run returned.
type Recording<T> = (Result<Graph, ServerError>, T);

/// Captures graphs on a client's stream: plans the work, records it, and retries a recording
/// the server refused.
pub struct GraphCapturer<'a> {
    client: &'a Client,
}

impl<'a> GraphCapturer<'a> {
    pub fn new(client: &'a Client) -> Self {
        Self { client }
    }

    /// Plans `work`, records it, and hands back the graph and what the recorded run returned.
    /// The capture is over on every exit.
    pub fn capture<T>(&self, mut work: impl FnMut() -> T) -> Result<(Graph, T), ServerError> {
        self.prepare()?;
        let closer = CaptureCloser { capturer: self };
        self.plan(&mut work)?;
        let recorded = self.record(&mut work);
        closer.close();
        recorded
    }

    pub fn prepare(&self) -> Result<(), ServerError> {
        on_stream(self.client, move |server, stream_id| {
            server.graph_prepare(stream_id)
        })
    }

    pub fn end_run(&self) -> Result<bool, ServerError> {
        on_stream(self.client, move |server, stream_id| {
            server.graph_end_run(stream_id)
        })
        .map_err(|err| self.abandon(err))
    }

    pub fn start_run(&self) -> Result<(), ServerError> {
        on_stream(self.client, move |server, stream_id| {
            server.graph_start_run(stream_id)
        })
        .map_err(|err| self.abandon(err))
    }

    pub fn start(&self) -> Result<(), ServerError> {
        on_stream(self.client, move |server, stream_id| {
            server.begin_capture(stream_id)
        })
        .map_err(|err| self.abandon(err))
    }

    pub fn stop(&self) -> Result<Graph, ServerError> {
        let stream_id = self.client.stream_id();
        let id = on_stream(self.client, move |server, stream_id| {
            server.end_capture(stream_id)
        })?;
        Ok(Graph::new(id, self.client.device().clone(), stream_id))
    }

    /// Close the recording and update `existing` in place when supported.
    pub fn stop_into(&self, existing: &Graph) -> Result<(), ServerError> {
        let stream_id = self.client.stream_id();
        if existing.stream_id() != stream_id {
            self.discard();
            return Err(ServerError::graph_state(
                "cannot update a captured graph from a different stream than the one that owns it",
            ));
        }
        let id = existing.id();
        on_stream(self.client, move |server, stream_id| {
            server.end_capture_update(id, stream_id)
        })
    }

    /// Where the stream is in a capture, answered without reaching the device thread.
    pub fn phase(&self) -> CaptureStage {
        let captures = &self.client.utilities().captures;
        // The stream id costs more than the check, and no capture under way answers already.
        if !captures.any_active() {
            return CaptureStage::Idle;
        }
        let stream_id = self.client.stream_id();
        if captures.any_planning() && captures.is_planning(stream_id) {
            return CaptureStage::Planning;
        }
        match captures.any_recording() && captures.is_capturing(stream_id) {
            true => CaptureStage::Recording,
            false => CaptureStage::Idle,
        }
    }

    /// Ends the stream's capture and releases the graph it sealed, answering nothing: a device
    /// that can no longer take the call is let go rather than panicked on, as a guard calls this
    /// while its thread may be unwinding.
    pub fn discard(&self) {
        let stream_id = self.client.stream_id();
        let ended = self
            .client
            .device()
            .spawn(move |server| server.end_capture(stream_id))
            .join();
        if let Ok(Ok(id)) = ended {
            core::mem::drop(Graph::new(id, self.client.device().clone(), stream_id));
        }
    }
}

impl GraphCapturer<'_> {
    /// Runs `work` as planning runs until two in a row keep the same buffers, or the most runs
    /// a capture plans. The first run was started by [`prepare`](Self::prepare).
    fn plan<T>(&self, work: &mut impl FnMut() -> T) -> Result<(), ServerError> {
        if self.finish_run(work)? {
            return Ok(());
        }
        for _ in 1..MAX_PLANNING_RUN_COUNT {
            self.start_run()?;
            if self.finish_run(work)? {
                return Ok(());
            }
        }
        Ok(())
    }

    /// Runs `work` in the planning run under way, ends the run with what it returned still
    /// held, and answers whether it kept the buffers the run before it kept.
    fn finish_run<T>(&self, work: &mut impl FnMut() -> T) -> Result<bool, ServerError> {
        let output = work();
        let stable = self.end_run();
        core::mem::drop(output);
        stable
    }

    /// Records `work`, then records it again while the server refuses a recording for keeping a
    /// buffer it placed as a temporary or for finding no page for an allocation, up to the most
    /// recordings a capture makes.
    fn record<T>(&self, work: &mut impl FnMut() -> T) -> Result<(Graph, T), ServerError> {
        let (mut graph, mut output) = self.record_once(work)?;
        for _ in 1..MAX_RECORDING_COUNT {
            let Err(refusal) = graph else {
                break;
            };
            core::mem::drop(output);
            (graph, output) = self.record_again(refusal, work)?;
        }
        Ok((graph?, output))
    }

    /// Opens the window, runs `work` in it, and closes it.
    fn record_once<T>(&self, work: &mut impl FnMut() -> T) -> Result<Recording<T>, ServerError> {
        self.start()?;
        let output = work();
        Ok((self.stop(), output))
    }

    /// Records `work` again after the server refused the last recording with `refusal`. Only a
    /// recording refused for keeping a buffer it placed as a temporary, or for finding no page
    /// for an allocation, is retried, and the reason it failed is what the caller hears
    /// otherwise. The window adds no page: one planning run grows the room the refused recording
    /// lacked, and whether it settled does not matter.
    fn record_again<T>(
        &self,
        refusal: ServerError,
        work: &mut impl FnMut() -> T,
    ) -> Result<Recording<T>, ServerError> {
        if !self.prepare_retry().unwrap_or(false) {
            return Err(refusal);
        }
        let planned = work();
        self.end_run()?;
        core::mem::drop(planned);
        self.record_once(work)
    }

    /// [`prepare`](Self::prepare) a retry of the recording just refused on this stream, and
    /// answer whether there was one (see
    /// [`Server::graph_prepare_retry`](crate::server::Server::graph_prepare_retry)).
    fn prepare_retry(&self) -> Result<bool, ServerError> {
        on_stream(self.client, move |server, stream_id| {
            server.graph_prepare_retry(stream_id)
        })
    }

    /// End this stream's planning after `err`, which is handed back, so the stream may capture
    /// again. A capture this stream is not planning is left alone: a refusal because another
    /// one records must not end it.
    fn abandon(&self, err: ServerError) -> ServerError {
        if let CaptureStage::Planning = self.phase() {
            core::mem::drop(self.stop());
        }
        err
    }
}

/// Closes the capture a [`GraphCapturer::capture`] prepared, should the call leave it under
/// way: a panic in the work, or an early return. A capture its stream no longer holds is left
/// alone. The closing call's own failure is dropped, a panic of `end_capture` included, on an
/// early return as on a panic.
struct CaptureCloser<'c, 'a> {
    capturer: &'c GraphCapturer<'a>,
}

impl CaptureCloser<'_, '_> {
    /// Closes the capture, on the way out of a capture that returned.
    pub fn close(self) {
        core::mem::drop(self);
    }
}

impl CaptureCloser<'_, '_> {
    fn close_capture(&self) {
        if let CaptureStage::Planning | CaptureStage::Recording = self.capturer.phase() {
            self.capturer.discard();
        }
    }
}

impl Drop for CaptureCloser<'_, '_> {
    fn drop(&mut self) {
        self.close_capture();
    }
}
