use super::TouchedPage;
use super::allocation_planner::{AllocationPlanner, Divergence, Placement};
use crate::memory_management::{ManagedMemoryBinding, MemoryLocation, PageUpdate};
use crate::server::{BufferBinding, ServerError, WeakBufferBinding};
use alloc::vec::Vec;
use cubecl_environment::stream::StreamId;
use cubecl_runtime::server::{CaptureEnd, CaptureStatus, DeviceCaptures, StreamCaptureState};

/// Where one pooled stream is in the capture lifecycle, what its recording wrote and touched,
/// and the plan its runs follow: everything [`StreamCapture`](super::StreamCapture) decides
/// with.
///
/// What a launch remembers is kept only while the window records, and only read once it closes.
#[derive(Debug)]
pub struct CaptureRecorder {
    /// Where the stream is in the capture lifecycle, published to the device's captures.
    state: StreamCaptureState,
    /// What the recorded launches write, kept without holding their memory: a held binding keeps
    /// its slice from being reused, and the recording has to reuse memory exactly as the
    /// planning run did. Arrival usage: pushed per recorded launch, drained as the window
    /// closes.
    recorded: Vec<WeakBufferBinding>,
    /// The pages the recorded launches were given memory on. Arrival usage: pushed per touch,
    /// handed off as the window closes.
    touched: Vec<TouchedPage>,
    /// What planning the work found, and the plan the recorded run follows.
    planner: AllocationPlanner,
    /// The memory the recorded run placed as outputs, held for the graph it seals into: every
    /// replay writes it whether or not the work kept it, so a slice the work let go must not go
    /// back to the room other graphs' outputs are carved from. Arrival usage: pushed per output
    /// as the recording allocates it, drained as the window closes.
    retained_outputs: Vec<ManagedMemoryBinding>,
    /// The failure that doomed the window, if one did: the recording is missing an operation.
    failed: Option<ServerError>,
}

impl CaptureRecorder {
    /// The recorder of one more stream of the device whose captures `device` records.
    pub fn new(device: &DeviceCaptures) -> Self {
        Self {
            state: device.stream(),
            recorded: Vec::new(),
            touched: Vec::new(),
            planner: AllocationPlanner::default(),
            retained_outputs: Vec::new(),
            failed: None,
        }
    }

    /// The captures of the whole device.
    pub fn device(&self) -> &CaptureStatus {
        self.state.device()
    }

    /// Whether the stream records.
    pub fn is_recording(&self) -> bool {
        self.state.is_recording()
    }

    /// Whether a capture is prepared and its window not open.
    pub fn is_preparing(&self) -> bool {
        self.state.is_preparing()
    }

    /// Whether a capture is prepared or recording.
    pub fn is_active(&self) -> bool {
        self.state.is_active()
    }

    /// The logical stream that prepared the capture under way.
    pub fn owner(&self) -> Option<StreamId> {
        self.state.owner()
    }

    /// What this stream's reservations may do to the pages held.
    pub fn page_update(&self) -> PageUpdate {
        match (self.is_recording(), self.device().any_recording()) {
            (true, _) => PageUpdate::Forbidden,
            (false, true) => PageUpdate::AddOnly,
            (false, false) => PageUpdate::Allow,
        }
    }

    /// Remember the memory a launch was given, while recording.
    pub fn record(&mut self, buffers: impl IntoIterator<Item = BufferBinding>) {
        if !self.is_recording() {
            return;
        }
        self.recorded
            .extend(buffers.into_iter().map(|binding| binding.downgrade()));
    }

    /// Remember that a launch was given memory at `location`, owned by `stream`, while
    /// recording.
    pub fn touch(&mut self, stream: StreamId, location: MemoryLocation) {
        if !self.is_recording() {
            return;
        }
        self.touched.push(TouchedPage { stream, location });
    }

    /// The pages the recording touched, each once. A hand-off: the graph owns the list.
    pub fn take_touched(&mut self) -> Vec<TouchedPage> {
        let mut touched = core::mem::take(&mut self.touched);
        touched.sort_unstable();
        touched.dedup();
        touched
    }

    /// The buffers the recording wrote, each claim once, those whose memory is gone left out.
    pub fn take_recorded(&mut self) -> Vec<BufferBinding> {
        let mut recorded: Vec<BufferBinding> = self
            .recorded
            .drain(..)
            .filter_map(|binding| binding.upgrade())
            .collect();
        recorded.sort_unstable_by_key(|binding| binding.claim_key());
        recorded.dedup_by_key(|binding| binding.claim_key());
        recorded
    }

    /// Doom the recording with `error`, the first failure winning.
    pub fn fail(&mut self, error: ServerError) {
        if !self.is_recording() {
            return;
        }
        self.failed.get_or_insert(error);
    }

    /// The failure that doomed the window.
    pub fn take_failure(&mut self) -> Option<ServerError> {
        self.failed.take()
    }

    /// Note an allocation the logical `stream` made, while it runs the captured work.
    pub fn allocated(
        &mut self,
        stream: StreamId,
        size_bytes: u64,
        binding: ManagedMemoryBinding,
        placement: Placement,
    ) {
        if !self.runs_work_of(stream) {
            return;
        }
        self.planner.allocated(size_bytes, &binding, placement);
        if placement == Placement::Output && self.is_recording() {
            self.retained_outputs.push(binding);
        }
    }

    /// Where the logical `stream`'s next allocation of `size_bytes` goes.
    pub fn place(&mut self, stream: StreamId, size_bytes: u64) -> Placement {
        match self.runs_work_of(stream) {
            true => self.planner.place_bytes(size_bytes),
            false => Placement::Pools,
        }
    }

    /// Whether the logical `stream` runs the captured work now.
    pub fn runs_work_of(&self, stream: StreamId) -> bool {
        self.owner() == Some(stream) && self.planner.is_running()
    }

    /// Start the next planning run, for the logical `caller`.
    ///
    /// # Errors
    ///
    /// When the stream is not planning, a run is under way, or `caller` did not prepare the
    /// capture.
    pub fn start_run(&mut self, caller: StreamId) -> Result<(), ServerError> {
        if !self.is_preparing() || self.owner() != Some(caller) {
            return Err(ServerError::graph_state(
                "a planning run starts only on the logical stream that prepared the capture, \
                 before its window opens",
            ));
        }
        if self.planner.is_running() {
            return Err(ServerError::graph_state(
                "a planning run starts only once the last one ended with `graph_end_run`",
            ));
        }
        self.planner.start_run();
        Ok(())
    }

    /// End the planning run under way, for the logical `caller`, and answer whether it kept
    /// what the run before it kept.
    ///
    /// # Errors
    ///
    /// As [`ensure_planned_by`](Self::ensure_planned_by), and when no planning run is under way.
    pub fn end_run(&mut self, caller: StreamId) -> Result<bool, ServerError> {
        self.ensure_planned_by(caller)?;
        if !self.planner.is_running() {
            return Err(ServerError::graph_state(
                "a planning run ends only once it was started with `graph_start_run`",
            ));
        }
        Ok(self.planner.finish_run())
    }

    /// Check that the logical `caller` prepared the capture, and that its window is not open.
    ///
    /// # Errors
    ///
    /// When the stream is not planning, or `caller` did not prepare the capture.
    pub fn ensure_planned_by(&self, caller: StreamId) -> Result<(), ServerError> {
        if !self.is_preparing() {
            return Err(ServerError::graph_state(
                "a planning run ends only while a capture is prepared and its window not open",
            ));
        }
        if self.owner() != Some(caller) {
            return Err(ServerError::graph_state(
                "a planning run ends only on the logical stream that prepared the capture",
            ));
        }
        Ok(())
    }

    /// What the planning runs left alive that still is.
    pub fn planned_kept(&self) -> impl Iterator<Item = ManagedMemoryBinding> + '_ {
        self.planner.kept()
    }

    /// Forget what the planning runs left alive.
    pub fn forget_planned_kept(&mut self) {
        self.planner.forget_kept();
    }

    /// The sizes of the plan's outputs, in allocation order.
    pub fn planned_output_sizes(&self) -> impl Iterator<Item = u64> + '_ {
        self.planner.planned_output_sizes()
    }

    /// Whether a planning run of this capture finished.
    pub fn has_plan(&self) -> bool {
        self.planner.has_plan()
    }

    /// End the recorded run: the first buffer it keeps on room the plan left to temporaries.
    pub fn finish_recording(&mut self) -> Option<Divergence> {
        self.planner.finish_recording()
    }

    /// The memory the recorded run placed as outputs.
    pub fn drain_retained_outputs(&mut self) -> impl Iterator<Item = ManagedMemoryBinding> + '_ {
        self.retained_outputs.drain(..)
    }

    /// Prepare a capture for the logical `owner`, from an empty recording and no plan, and
    /// start its first planning run.
    ///
    /// # Errors
    ///
    /// When a capture is already prepared or recording, leaving everything untouched.
    pub fn prepare(&mut self, owner: StreamId) -> Result<(), ServerError> {
        self.state.prepare(owner)?;
        self.clear_window();
        self.planner.clear();
        self.planner.start_run();
        Ok(())
    }

    /// Prepare a retry of the recording just refused, when there was one.
    ///
    /// # Errors
    ///
    /// As [`prepare`](Self::prepare).
    pub fn prepare_retry(&mut self, owner: StreamId) -> Result<bool, ServerError> {
        if !self.planner.has_refused_recording() {
            return Ok(false);
        }
        self.state.prepare(owner)?;
        self.clear_window();
        self.planner.retry();
        self.planner.start_run();
        Ok(true)
    }

    /// Open the window.
    ///
    /// # Errors
    ///
    /// When no capture is prepared, or one is already recording.
    pub fn begin(&mut self) -> Result<(), ServerError> {
        self.state.begin()?;
        self.planner.start_recording();
        Ok(())
    }

    /// Close the window, saying whether `caller` owned it.
    ///
    /// # Errors
    ///
    /// When no capture is recording, leaving the state untouched.
    pub fn end(&mut self, caller: StreamId) -> Result<CaptureEnd, ServerError> {
        self.state.end(caller)
    }

    /// Give up the capture, with its recording and plan.
    pub fn abort(&mut self) {
        self.state.abort();
        self.clear_window();
        self.planner.clear();
    }

    /// Forget everything a window recorded, and keep the plan.
    pub fn clear_window(&mut self) {
        self.recorded.clear();
        self.touched.clear();
        self.retained_outputs.clear();
        self.failed = None;
    }
}
