//! A backend stream's graph capture: where it is in the capture lifecycle, and the memory its
//! recorded launches were given. Shared by every backend with graph support (see
//! [`Server::graph_prepare`](crate::server::Server::graph_prepare)).

use super::allocation_planner::{AllocationPlanner, Divergence, Placement, PlanOrigin};
use crate::memory_management::{
    AllocationKind, ManagedMemoryBinding, ManagedMemoryId, MemoryLocation, PageUpdate,
    SharedMemoryBindings,
};
use crate::metadata_cache::CacheMode;
use crate::server::{BufferBinding, IoError, ServerError, WeakBufferBinding};
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;
use cubecl_common::bytes::Bytes;
use cubecl_environment::stream::StreamId;
use cubecl_runtime::server::{CaptureEnd, CaptureStatus, DeviceCaptures, StreamCaptureState};

/// The graph capture of one pooled backend stream: where it sits in the lifecycle, the memory
/// its recorded launches were given, and what the graph it seals into must keep alive.
///
/// A replay runs every recorded launch or none, so a replay that fails to enqueue leaves all of
/// them exactly as they were, and so does a capture that never seals. Either way a later read
/// of one has to fail rather than copy out bytes nothing wrote, which needs the list the
/// launches themselves no longer hold.
///
/// The lifecycle: [`prepare`](Self::prepare) starts the first planning run, each run ends with
/// [`end_run`](Self::end_run) and the next starts with [`start_run`](Self::start_run);
/// [`begin`](Self::begin) opens the recording window and [`end`](Self::end) closes it, and
/// [`abort`](Self::abort) gives up a capture.
///
/// # Guarantees
///
/// - Launches are remembered only while the stream records, and a new capture starts from an
///   empty recording, so no window inherits what another recorded.
/// - What the stream allocates is placed by the plan only while the logical stream that
///   prepared the capture runs its work: during a planning run, or the recorded run.
/// - The first failure inside a recording window is the one it is doomed with.
#[derive(Debug)]
pub struct StreamCapture {
    /// Where the stream is in the capture lifecycle, published to the device's captures.
    state: StreamCaptureState,
    /// What the recorded launches write, kept without holding their memory: a held binding keeps
    /// its slice from being reused, and the recording has to reuse memory exactly as the
    /// planning run did. Keyed usage, by claim key, so each claim is named once, then Ordered
    /// usage: popped in key order as the window closes.
    recorded: BTreeMap<ClaimKey, WeakBufferBinding>,
    /// The pages the recorded launches were given memory on. Membership usage, so each page is
    /// named once, then Ordered usage: popped in order as the window closes.
    touched: BTreeSet<TouchedPage>,
    /// What planning the work found, and the plan the recorded run follows.
    planner: AllocationPlanner,
    /// The memory the recorded run placed as outputs, held for the graph it seals into: every
    /// replay writes it whether or not the work kept it, so a slice the work let go must not go
    /// back to the room other graphs' outputs are carved from. Arrival usage: pushed per output
    /// as the recording allocates it, drained as the window closes.
    retained_outputs: Vec<ManagedMemoryBinding>,
    /// The failure that doomed the window, if one did: the recording is missing an operation.
    failed: Option<ServerError>,
    /// Whether the recording found no page for an allocation, which a retry's planning run adds.
    page_refused: bool,
    /// The pinned staging the planning run reserved, held until the window opens. A recorded
    /// copy keeps its staging for the graph's life, so the recorded run needs one slice per
    /// copy where the planning run could reuse one; holding them makes the pool that big before
    /// the window opens, where nothing may be allocated. Arrival usage: pushed per staging,
    /// cleared as the window opens.
    primed: Vec<ManagedMemoryBinding>,
    /// The host memory the recorded copies read from, for the graph it seals into: a recorded
    /// memcpy node keeps the raw host pointer. Arrival usage: pushed per copy, drained as the
    /// window closes.
    retained_host: Vec<Bytes>,
    /// The memory of other devices the recorded launches bind, for the graph it seals into: a
    /// replay dereferences the same addresses. Arrival usage: pushed per binding, drained as
    /// the window closes.
    retained_peers: Vec<BufferBinding>,
    /// The memory of this device's other streams the recorded launches bind, for the graph it
    /// seals into: every replay reads it again, and an event recorded inside the window cannot
    /// tell its owner when the reads are done. Arrival usage: appended per launch, moved out
    /// whole as the window closes.
    retained_shared: SharedMemoryBindings,
}

impl StreamCapture {
    /// The capture of one more stream of the device whose captures `device` records.
    pub fn new(device: &DeviceCaptures) -> Self {
        Self {
            state: device.stream(),
            recorded: BTreeMap::new(),
            touched: BTreeSet::new(),
            planner: AllocationPlanner::default(),
            retained_outputs: Vec::new(),
            failed: None,
            page_refused: false,
            primed: Vec::new(),
            retained_host: Vec::new(),
            retained_peers: Vec::new(),
            retained_shared: SharedMemoryBindings::default(),
        }
    }

    /// The captures of the whole device this stream belongs to, this one included.
    pub fn device(&self) -> &CaptureStatus {
        self.state.device()
    }

    /// Remember the memory a launch was given, when the stream is recording: outside a window,
    /// a launch that fails taints its own buffers on the spot.
    pub fn record(&mut self, buffers: impl IntoIterator<Item = BufferBinding>) {
        if !self.state.is_recording() {
            return;
        }
        record_claims(&mut self.recorded, buffers);
    }

    /// Remember that a launch was given the memory at `location`, owned by `stream`, when the
    /// stream is recording: the graph replays against that page, so it has to stay where it is
    /// for the graph's life.
    pub fn touch(&mut self, stream: StreamId, location: MemoryLocation) {
        if !self.state.is_recording() {
            return;
        }
        self.touched.insert(TouchedPage { stream, location });
    }

    /// The pages the recording touched, each named once, drained as the window closes.
    pub fn drain_touched(&mut self) -> impl Iterator<Item = TouchedPage> + '_ {
        core::iter::from_fn(|| self.touched.pop_first())
    }

    /// What this stream's reservations may do to the pages held.
    ///
    /// A recording stream allocates nothing: an allocation would become part of the
    /// recording. While any stream of the device records, no page is released or renumbered,
    /// so the pages a recording touched are still the ones it guards when it seals.
    pub fn page_update(&self) -> PageUpdate {
        page_update_of(self.state.is_recording(), self.device().any_recording())
    }

    /// What the logical `stream`'s reservations are, which decides whether they may carve the
    /// free room on the pages its graphs pinned.
    ///
    /// The captured work's may, from its planning run on: the room is what earlier graphs'
    /// temporaries used, every graph of the stream replays in stream order, and a slice a
    /// handle still holds is never free. Work outside a capture never may: it outlives the next
    /// replay, which would write over it. Nor may another logical stream folded onto the same
    /// backend stream: it runs its work for real.
    pub fn allocation_kind(&self, stream: StreamId) -> AllocationKind {
        match self.runs_work_of(stream) {
            true => AllocationKind::GraphIntermediate,
            false => AllocationKind::Eager,
        }
    }

    /// Note an allocation of `size_bytes` given to the memory `binding` names by the logical
    /// `stream`, placed as `placement` says. The planning runs list theirs to learn which are
    /// outputs, and the recorded run lists its own to check it kept no buffer it placed as a
    /// temporary, and holds what it placed as an output for the graph.
    ///
    /// # Assumptions
    ///
    /// - Every allocation of a run is reported in order, placed as [`place`](Self::place)
    ///   answered.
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
        let recording = self.state.is_recording();
        if placement == Placement::Output && recording {
            self.retained_outputs.push(binding);
        }
    }

    /// Where the logical `stream`'s next allocation of `size_bytes` goes: one the plan matches
    /// to an output is placed off the shared room, in the planning runs as in the recording, so
    /// the recording lands where the last planning did.
    pub fn place(&mut self, stream: StreamId, size_bytes: u64) -> Placement {
        match self.runs_work_of(stream) {
            true => self.planner.place_bytes(size_bytes),
            false => Placement::Pools,
        }
    }

    /// Whether the logical `stream` is the one that prepared the capture under way.
    pub fn is_owned_by(&self, stream: StreamId) -> bool {
        self.state.owner() == Some(stream)
    }

    /// Start the next planning run, after the last one ended. The first run starts as the
    /// capture is prepared.
    ///
    /// # Errors
    ///
    /// When the stream is not planning, a run is already under way, or the logical `caller` is
    /// not the one that prepared the capture.
    pub fn start_run(&mut self, caller: StreamId) -> Result<(), ServerError> {
        if !self.state.is_preparing() || !self.is_owned_by(caller) {
            return Err(ServerError::graph_state(
                "a planning run starts only on the logical stream that prepared the capture, \
                 before its window opens",
            ));
        }
        if self.planner.plan().running {
            return Err(ServerError::graph_state(
                "a planning run starts only once the last one ended with `graph_end_run`",
            ));
        }
        self.planner.start_run();
        Ok(())
    }

    /// End a planning run, once its deferred frees are reclaimed, and answer whether it kept
    /// the buffers the run before it kept, the same sizes in the same order: what the
    /// recording's seal depends on has settled.
    ///
    /// # Assumptions
    ///
    /// - The run's deferred frees have been reclaimed before this call.
    ///
    /// # Errors
    ///
    /// As [`ensure_run_ends_by`](Self::ensure_run_ends_by): with no planning run under way, the
    /// plan the last one settled would be replaced by an empty run.
    pub fn end_run(&mut self, caller: StreamId) -> Result<bool, ServerError> {
        self.ensure_run_ends_by(caller)?;
        Ok(self.planner.finish_run())
    }

    /// Check that the logical `caller` may end the planning run under way, before anything is
    /// done to end it: a refused end reclaims nothing.
    ///
    /// # Errors
    ///
    /// As [`ensure_planned_by`](Self::ensure_planned_by), and when no planning run is under
    /// way.
    pub fn ensure_run_ends_by(&self, caller: StreamId) -> Result<(), ServerError> {
        self.ensure_planned_by(caller)?;
        if !self.planner.plan().running {
            return Err(ServerError::graph_state(
                "a planning run ends only while one is under way: `graph_prepare` starts the \
                 first, `graph_start_run` each next one",
            ));
        }
        Ok(())
    }

    /// Check that the logical `caller` prepared the capture, and that its window is not open,
    /// before anything is done to advance or open it: a backend reclaims a planning run's deferred
    /// frees or prepares capture room first, and those side effects would abort a live recording or
    /// mutate an idle stream.
    ///
    /// # Errors
    ///
    /// When the stream is not planning: no capture is prepared, or its window is open. And when
    /// `caller` is not the one that prepared it: another logical stream folded onto the same
    /// backend stream must not cut the owner's run short or open its window.
    pub fn ensure_planned_by(&self, caller: StreamId) -> Result<(), ServerError> {
        if !self.state.is_preparing() {
            return Err(ServerError::graph_state(
                "only while a capture is prepared and its window is not open",
            ));
        }
        if !self.is_owned_by(caller) {
            return Err(ServerError::graph_state(
                "only on the logical stream that prepared the capture",
            ));
        }
        Ok(())
    }

    /// What the planning runs left alive that still is, until
    /// [`forget_planned_kept`](Self::forget_planned_kept): a buffer the work kept from a
    /// planning run may sit on room another graph's replay writes, since planning carves that
    /// room as the recording does.
    pub fn planned_kept(&self) -> impl Iterator<Item = ManagedMemoryBinding> + '_ {
        self.planner.plan().kept_alive()
    }

    /// Forget what the planning runs left alive, once it moved apart: a window refused before
    /// then still finds it.
    pub fn forget_planned_kept(&mut self) {
        self.planner.forget_kept();
    }

    /// The sizes of the plan's outputs, in allocation order: what a recording that follows it
    /// places apart.
    pub fn planned_output_sizes(&self) -> impl Iterator<Item = u64> + '_ {
        self.planner.plan().output_sizes()
    }

    /// Whether the window may open: a recording with no plan could put an output on room
    /// another graph's replay writes.
    pub fn has_plan(&self) -> bool {
        self.planner.plan().origin == PlanOrigin::PlanningRun
    }

    /// End the recorded run, once its deferred frees are reclaimed: the first buffer it keeps
    /// on room the plan left to temporaries, if it does, which means the graph must not seal.
    ///
    /// # Assumptions
    ///
    /// - The recorded run's deferred frees have been reclaimed before this call.
    pub fn finish_recording(&mut self) -> Option<Divergence> {
        let divergence = self.planner.finish_recording();
        if core::mem::take(&mut self.page_refused) {
            self.planner.refuse_recording();
        }
        divergence
    }

    /// Hold `staging` until the window opens, when the stream is preparing a capture: a
    /// recorded copy keeps its staging for the graph's life, so the recorded run needs a slice
    /// per copy where the planning run could reuse one.
    pub fn prime(&mut self, staging: &ManagedMemoryBinding) {
        if !self.state.is_preparing() {
            return;
        }
        self.primed.push(staging.clone());
    }

    /// The memory the recorded launches wrote, each claim named once, taken as the window
    /// closes.
    ///
    /// Deduplicated by [`claim_key`](BufferBinding::claim_key), because the taint bookkeeping
    /// is range-exact: two tensors carved from one batched allocation are two claims. A buffer
    /// whose memory is gone by then is left out: nothing will read it again.
    pub fn take_recorded(&mut self) -> Vec<BufferBinding> {
        live_claims(&mut self.recorded)
    }

    /// Doom the recording: work inside the window failed or was skipped. The first failure
    /// wins, and a stream that is not recording has no window to doom.
    pub fn fail(&mut self, error: ServerError) {
        if !self.state.is_recording() {
            return;
        }
        self.failed.get_or_insert(error);
    }

    /// [`fail`](Self::fail) the recording with `error`, the page an allocation of its work was
    /// refused: one [`prepare_retry`](Self::prepare_retry) may plan again.
    pub fn refuse_page(&mut self, error: IoError) {
        self.page_refused |= self.state.is_recording();
        self.fail(error.into());
    }

    /// Keep `bytes` alive for the graph this recording seals into: a recorded copy holds their
    /// raw pointer and re-reads them on every replay.
    ///
    /// # Assumptions
    ///
    /// - The stream is recording.
    ///
    /// # Panics
    ///
    /// In debug builds when the stream is not recording, against the Assumption above.
    pub fn retain_host(&mut self, bytes: Bytes) {
        debug_assert!(
            self.state.is_recording(),
            "host bytes should be retained only while the window records"
        );
        self.retained_host.push(bytes);
    }

    /// The host memory the window's recorded copies read from, drained as it closes: onto the
    /// graph when it seals, or dropped when it does not.
    pub fn drain_retained_host(&mut self) -> impl Iterator<Item = Bytes> + '_ {
        self.retained_host.drain(..)
    }

    /// Hold `binding`, memory of another device a recorded launch binds, for as long as the
    /// graph the window seals into lives.
    ///
    /// # Assumptions
    ///
    /// - The stream is recording.
    ///
    /// # Panics
    ///
    /// In debug builds when the stream is not recording, against the Assumption above.
    pub fn retain_peer(&mut self, binding: BufferBinding) {
        debug_assert!(
            self.state.is_recording(),
            "peer memory should be retained only while the window records"
        );
        self.retained_peers.push(binding);
    }

    /// The memory of other devices the recorded launches bind, drained as the window closes.
    pub fn drain_retained_peers(&mut self) -> impl Iterator<Item = BufferBinding> + '_ {
        self.retained_peers.drain(..)
    }

    /// Hold `bindings`, memory of the device's other streams a recorded launch binds, for as
    /// long as the graph the window seals into lives, leaving `bindings` empty.
    ///
    /// # Assumptions
    ///
    /// - The stream is recording.
    ///
    /// # Panics
    ///
    /// In debug builds when the stream is not recording, against the Assumption above.
    pub fn retain_shared(&mut self, bindings: &mut SharedMemoryBindings) {
        debug_assert!(
            self.state.is_recording(),
            "shared memory should be retained only while the window records"
        );
        self.retained_shared.append(bindings);
    }

    /// Move the memory of the device's other streams the recorded launches bind into
    /// `bindings`, as the window closes.
    pub fn move_retained_shared(&mut self, bindings: &mut SharedMemoryBindings) {
        bindings.append(&mut self.retained_shared);
    }

    /// The memory the recorded run placed as outputs, drained as the window closes, onto the
    /// graph when it seals, or dropped when it does not.
    pub fn drain_retained_outputs(&mut self) -> impl Iterator<Item = ManagedMemoryBinding> + '_ {
        self.retained_outputs.drain(..)
    }

    /// The failure that doomed this window, taken as it closes. `Some` means the recording is
    /// missing at least one operation and must not seal.
    pub fn take_failure(&mut self) -> Option<ServerError> {
        self.failed.take()
    }

    /// Whether launches on the stream are being recorded into a graph right now: the window
    /// during which a host sync would abort the capture, and a neighbour sharing the pooled
    /// stream is refused.
    pub fn is_recording(&self) -> bool {
        self.state.is_recording()
    }

    /// Whether a capture is prepared or recording: the span over which the pooled stream is
    /// committed to one logical stream's window.
    pub fn is_active(&self) -> bool {
        self.state.is_active()
    }

    /// The logical stream that prepared the capture, while one is prepared or recording.
    pub fn owner(&self) -> Option<StreamId> {
        self.state.owner()
    }

    /// The [`CacheMode`] the metadata info cache runs in: [`CacheMode::Capture`] while a
    /// capture is prepared or recording, so the recorded launches find every info buffer the
    /// planning run built and none is dropped from under them.
    pub fn cache_mode(&self) -> CacheMode {
        match self.state.is_active() {
            true => CacheMode::Capture,
            false => CacheMode::Normal,
        }
    }

    /// Prepare a capture for the logical `owner` and start its first planning run;
    /// [`begin`](Self::begin) may open the window afterwards. A capture starts from an empty
    /// recording and no plan.
    ///
    /// # Errors
    ///
    /// When a capture is already prepared or recording, leaving both the state and the
    /// recording untouched.
    pub fn prepare(&mut self, owner: StreamId) -> Result<(), ServerError> {
        self.state.prepare(owner)?;
        self.clear_window();
        self.planner.clear();
        self.planner.start_run();
        Ok(())
    }

    /// [`prepare`](Self::prepare) a retry of the recording just refused, for keeping a buffer it
    /// placed as a temporary or for a page it could not add, and answer whether there was one.
    /// The plan it left places the first planning run, which grows the room the recording
    /// lacked. Nothing is prepared when there was none.
    ///
    /// # Errors
    ///
    /// As [`prepare`](Self::prepare).
    pub fn prepare_retry(&mut self, owner: StreamId) -> Result<bool, ServerError> {
        if self.state.is_active() {
            return self.state.prepare(owner).map(|()| false);
        }
        if self.planner.plan().origin != PlanOrigin::RefusedRecording {
            return Ok(false);
        }
        self.state.prepare(owner)?;
        self.clear_window();
        self.planner.retry();
        self.planner.start_run();
        Ok(true)
    }

    /// Open the window for the logical `caller`: launches from here until [`end`](Self::end) are
    /// recorded rather than executed, and allocations follow the plan. The staging the planning
    /// run primed goes back to the pool, for the recorded run to reuse.
    ///
    /// # Errors
    ///
    /// When no capture is prepared, one is already recording, or `caller` is not the logical
    /// stream that prepared it.
    pub fn begin(&mut self, caller: StreamId) -> Result<(), ServerError> {
        self.ensure_planned_by(caller)?;
        self.state.begin()?;
        self.primed.clear();
        self.planner.start_recording();
        Ok(())
    }

    /// Close the window, saying whether `caller` owned it (see [`CaptureEnd`]). The recording
    /// survives the transition for [`take_recorded`](Self::take_recorded) to collect.
    ///
    /// # Errors
    ///
    /// When no capture is recording, leaving the state untouched.
    pub fn end(&mut self, caller: StreamId) -> Result<CaptureEnd, ServerError> {
        self.state.end(caller)
    }

    /// Give up a capture, restoring the stream to no capture. Whatever it had recorded or
    /// retained goes with it.
    pub fn abort(&mut self) {
        self.state.abort();
        self.clear_window();
        self.planner.clear();
    }
}

impl StreamCapture {
    /// Whether what the logical `stream` allocates now is the captured work's: it owns the
    /// capture, and a run of the work is under way. Between two planning runs, what the owner
    /// allocates, a fresh input say, is not the work's, and outlives every replay.
    fn runs_work_of(&self, stream: StreamId) -> bool {
        let owned = self.is_owned_by(stream);
        owned && self.planner.plan().running
    }

    /// Forget everything a window recorded or holds alive, and keep the plan.
    fn clear_window(&mut self) {
        self.recorded.clear();
        self.touched.clear();
        self.retained_outputs.clear();
        self.failed = None;
        self.page_refused = false;
        self.primed.clear();
        self.retained_host.clear();
        self.retained_peers.clear();
        self.retained_shared.clear();
    }
}

/// What a stream's reservations may do to the pages held, while it is `recording` and while
/// any stream of its device is.
fn page_update_of(recording: bool, device_recording: bool) -> PageUpdate {
    match (recording, device_recording) {
        (true, _) => PageUpdate::Forbidden,
        (false, true) => PageUpdate::AddOnly,
        (false, false) => PageUpdate::Allow,
    }
}

/// Note each binding of `buffers` in `recorded` unheld, each claim once.
fn record_claims(
    recorded: &mut BTreeMap<ClaimKey, WeakBufferBinding>,
    buffers: impl IntoIterator<Item = BufferBinding>,
) {
    for binding in buffers {
        recorded
            .entry(binding.claim_key())
            .or_insert_with(|| binding.downgrade());
    }
}

/// The bindings of `recorded` whose memory is still alive, in claim-key order, leaving it
/// empty.
fn live_claims(recorded: &mut BTreeMap<ClaimKey, WeakBufferBinding>) -> Vec<BufferBinding> {
    core::iter::from_fn(|| recorded.pop_first())
        .filter_map(|(_, binding)| binding.upgrade())
        .collect()
}

/// What tells two claims of a recording apart: a binding's memory and byte range.
type ClaimKey = (ManagedMemoryId, u64, u64);

/// A page a recorded launch was given memory on.
///
/// Ordered by stream, then the whole location: a pool whose slices are their
/// own allocations tells its pages apart by slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct TouchedPage {
    /// The stream whose memory holds the page.
    pub stream: StreamId,
    /// Where the memory sat when the launch was recorded. Nothing moves or
    /// renumbers pages while a stream records, so it still names the page
    /// when the window closes.
    pub location: MemoryLocation,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory_management::{ManagedMemoryHandle, ManagedMemoryId};
    use crate::server::Handle;
    use crate::stream::test_harness::service;
    use alloc::vec;

    const OWNER: StreamId = StreamId { value: 7 };
    const NEIGHBOUR: StreamId = StreamId { value: 8 };

    /// A distinct buffer per call, on the owner's stream.
    fn buffer() -> BufferBinding {
        let binding = Handle::new(service(), OWNER, 8).binding();
        // The reference the pool's slice keeps on a real allocation, which
        // no test here has: a recording only answers for allocations
        // something other than their pool still holds.
        core::mem::forget(binding.memory.clone());
        binding
    }

    fn ids(bindings: &[BufferBinding]) -> Vec<ManagedMemoryId> {
        bindings.iter().map(|binding| binding.memory.id()).collect()
    }

    fn recording() -> StreamCapture {
        let mut capture = StreamCapture::new(&DeviceCaptures::default());
        capture.prepare(OWNER).unwrap();
        capture.begin(OWNER).unwrap();
        capture
    }

    /// A capture prepared by [`OWNER`] whose first planning run kept one buffer of `size_bytes`:
    /// the capture, between runs, and the kept buffer with its pool's reference.
    fn planned(size_bytes: u64) -> (StreamCapture, [ManagedMemoryHandle; 2]) {
        let mut capture = StreamCapture::new(&DeviceCaptures::default());
        capture.prepare(OWNER).unwrap();
        let pool = ManagedMemoryHandle::new();
        let held = pool.clone();
        let placement = capture.place(OWNER, size_bytes);
        capture.allocated(OWNER, size_bytes, held.to_binding(), placement);
        capture.end_run(OWNER).unwrap();
        (capture, [pool, held])
    }

    /// A graph answers for every claim its launches were given, each once however many
    /// launches shared it, and the siblings carved from one batched allocation are claims of
    /// their own.
    #[test]
    fn a_capture_names_each_claim_its_launches_were_given_once() {
        let (a, b) = (buffer(), buffer());
        let handle = Handle::new(service(), OWNER, 8);
        let mut front = handle.clone().binding();
        front.offset_end = Some(4);
        let mut back = handle.binding();
        back.offset_start = Some(4);

        let mut capture = recording();
        capture.record([a.clone(), b.clone()]);
        capture.record([b.clone(), front.clone(), back.clone()]);
        capture.record([a.clone(), front.clone()]);
        capture.end(OWNER).unwrap();

        let mut expected: Vec<_> = [&a, &b, &front, &back]
            .iter()
            .map(|binding| binding.claim_key())
            .collect();
        expected.sort_unstable();
        let recorded = capture.take_recorded();
        let keys: Vec<_> = recorded.iter().map(|binding| binding.claim_key()).collect();
        assert_eq!(keys, expected);
        assert!(
            capture.take_recorded().is_empty(),
            "the recording moves onto the graph"
        );
    }

    /// Outside a window a launch answers for its own buffers as it fails, so nothing is
    /// remembered for a graph that will never exist.
    #[test]
    fn a_launch_outside_a_window_is_not_recorded() {
        let (before, warmup, recorded) = (buffer(), buffer(), buffer());
        let mut capture = StreamCapture::new(&DeviceCaptures::default());

        capture.record([before]);
        capture.prepare(OWNER).unwrap();
        capture.record([warmup]);
        capture.begin(OWNER).unwrap();
        capture.record([recorded.clone()]);
        capture.end(OWNER).unwrap();

        assert_eq!(ids(&capture.take_recorded()), ids(&[recorded]));
    }

    /// The host bytes a recorded copy reads from are taken once as the window closes.
    #[test]
    fn a_window_hands_off_the_host_bytes_its_copies_read() {
        let mut capture = recording();
        capture.retain_host(Bytes::from_bytes_vec(vec![7u8; 4]));
        capture.end(OWNER).unwrap();

        assert_eq!(capture.drain_retained_host().count(), 1);
        assert_eq!(
            capture.drain_retained_host().count(),
            0,
            "drained means moved"
        );
    }

    /// An aborted window leaves nothing for the next capture: what it recorded and what it held
    /// alive go with it.
    #[test]
    fn an_aborted_window_keeps_nothing() {
        let mut capture = recording();
        capture.record([buffer()]);
        capture.retain_host(Bytes::from_bytes_vec(vec![7u8; 4]));
        capture.fail(ServerError::TornDown);

        capture.abort();
        capture.prepare(OWNER).unwrap();

        assert!(capture.take_recorded().is_empty());
        assert_eq!(capture.drain_retained_host().count(), 0);
        assert!(capture.take_failure().is_none());
    }

    /// A window closed by another logical stream is abandoned, and the capture after it starts
    /// from an empty recording.
    #[test]
    fn an_abandoned_window_leaves_nothing_to_the_next_capture() {
        let abandoned = buffer();
        let mut capture = recording();
        capture.record([abandoned.clone()]);
        assert!(capture.end(NEIGHBOUR).unwrap().is_abandoned());
        assert_eq!(ids(&capture.take_recorded()), ids(&[abandoned]));

        capture.prepare(NEIGHBOUR).unwrap();
        capture.begin(NEIGHBOUR).unwrap();
        assert!(capture.take_recorded().is_empty());
    }

    /// The cache runs in capture mode for the whole prepare to record window: the planning run
    /// is what makes the recorded launches hit warm info buffers.
    #[test]
    fn the_cache_captures_across_the_whole_window() {
        let mut capture = StreamCapture::new(&DeviceCaptures::default());
        assert_eq!(capture.cache_mode(), CacheMode::Normal);
        capture.prepare(OWNER).unwrap();
        assert_eq!(capture.cache_mode(), CacheMode::Capture);
        capture.begin(OWNER).unwrap();
        assert_eq!(capture.cache_mode(), CacheMode::Capture);
        capture.end(OWNER).unwrap();
        assert_eq!(capture.cache_mode(), CacheMode::Normal);
    }

    /// A recording stream changes no page, and while one records, every other stream of the
    /// device only adds pages.
    #[test]
    fn a_recording_freezes_its_pages_and_the_devices() {
        let device = DeviceCaptures::default();
        let mut capture = StreamCapture::new(&device);
        let other = StreamCapture::new(&device);

        capture.prepare(OWNER).unwrap();
        assert_eq!(
            other.page_update(),
            PageUpdate::Allow,
            "planning records nothing"
        );
        capture.begin(OWNER).unwrap();
        assert_eq!(capture.page_update(), PageUpdate::Forbidden);
        assert_eq!(other.page_update(), PageUpdate::AddOnly);
        capture.end(OWNER).unwrap();
        assert_eq!(other.page_update(), PageUpdate::Allow);
    }

    #[test]
    fn a_planning_run_starts_only_after_the_last_one_ended_on_its_owner() {
        let mut capture = StreamCapture::new(&DeviceCaptures::default());
        assert!(capture.start_run(OWNER).is_err(), "no capture is prepared");
        capture.prepare(OWNER).unwrap();
        assert!(
            capture.start_run(OWNER).is_err(),
            "the first run is under way"
        );
        capture.end_run(OWNER).unwrap();
        assert!(capture.start_run(NEIGHBOUR).is_err(), "a neighbour's");

        capture.start_run(OWNER).unwrap();
    }

    #[test]
    fn a_planning_run_ends_only_while_a_capture_is_prepared() {
        let mut capture = StreamCapture::new(&DeviceCaptures::default());

        assert!(capture.end_run(OWNER).is_err());
    }

    #[test]
    fn only_the_owner_ends_a_planning_run() {
        let mut capture = StreamCapture::new(&DeviceCaptures::default());
        capture.prepare(OWNER).unwrap();

        assert!(capture.end_run(NEIGHBOUR).is_err());
        capture.end_run(OWNER).unwrap();
    }

    #[test]
    fn no_planning_run_ends_once_the_window_is_open() {
        let capture = recording();

        assert!(capture.ensure_planned_by(OWNER).is_err());
    }

    /// What the planning runs kept stays until it is forgotten, which a moved-apart window does.
    #[test]
    fn a_planning_runs_kept_buffer_stays_until_forgotten() {
        let (mut capture, _kept) = planned(8);
        assert_eq!(capture.planned_kept().count(), 1);

        capture.abort();
        assert_eq!(capture.planned_kept().count(), 1, "giving up moves nothing");
        capture.forget_planned_kept();

        assert_eq!(capture.planned_kept().count(), 0);
    }

    /// The staging a planning run reserved is held until the window opens, and only while
    /// preparing.
    #[test]
    fn primed_staging_is_held_until_the_window_opens() {
        let staging = ManagedMemoryHandle::new().to_binding();
        let mut capture = StreamCapture::new(&DeviceCaptures::default());
        capture.prime(&staging);
        assert!(
            capture.primed.is_empty(),
            "nothing is primed outside a capture"
        );

        capture.prepare(OWNER).unwrap();
        capture.prime(&staging);
        assert_eq!(capture.primed.len(), 1);
        capture.begin(OWNER).unwrap();

        assert!(capture.primed.is_empty(), "opening the window releases it");
    }

    #[test]
    fn a_window_hands_off_the_peer_memory_its_launches_bind() {
        let mut capture = recording();
        capture.retain_peer(buffer());
        capture.end(OWNER).unwrap();

        assert_eq!(capture.drain_retained_peers().count(), 1);
        assert_eq!(capture.drain_retained_peers().count(), 0);
    }

    /// What the recorded run places as an output is held for the graph, whether or not the work
    /// keeps it.
    #[test]
    fn a_recorded_output_is_held_for_the_graph() {
        let (mut capture, _kept) = planned(8);
        capture.begin(OWNER).unwrap();
        let placement = capture.place(OWNER, 8);
        assert_eq!(placement, Placement::Output);
        capture.allocated(OWNER, 8, ManagedMemoryHandle::new().to_binding(), placement);
        capture.end(OWNER).unwrap();

        assert_eq!(capture.drain_retained_outputs().count(), 1);
    }

    /// The check a backend makes before it reclaims a run's deferred frees refuses an end with no
    /// run under way, so a refused end reclaims nothing, and allows one during a run.
    #[test]
    fn an_end_of_run_is_checked_before_anything_is_reclaimed() {
        let mut capture = StreamCapture::new(&DeviceCaptures::default());
        capture.prepare(OWNER).unwrap();
        capture.ensure_run_ends_by(OWNER).unwrap();
        capture.end_run(OWNER).unwrap();

        assert!(capture.ensure_run_ends_by(OWNER).is_err());
        capture.ensure_planned_by(OWNER).unwrap();
    }

    /// Only the owner's allocations while a run of the work is under way follow the plan: a
    /// neighbour's, and the owner's between two runs, go to the pools as eager work.
    #[test]
    fn only_the_owner_running_its_work_follows_the_plan() {
        let (mut capture, _kept) = planned(8);
        assert_eq!(capture.place(OWNER, 8), Placement::Pools, "between runs");
        assert_eq!(capture.allocation_kind(OWNER), AllocationKind::Eager);

        capture.start_run(OWNER).unwrap();

        assert_eq!(capture.place(NEIGHBOUR, 8), Placement::Pools);
        assert_eq!(capture.allocation_kind(NEIGHBOUR), AllocationKind::Eager);
        assert_eq!(capture.place(OWNER, 8), Placement::Output);
        assert_eq!(
            capture.allocation_kind(OWNER),
            AllocationKind::GraphIntermediate
        );
    }

    /// A retry is prepared only after a recording was refused for keeping a buffer it placed as
    /// a temporary, and plans before it records.
    #[test]
    fn a_retry_is_prepared_only_after_a_refused_recording() {
        let mut idle = StreamCapture::new(&DeviceCaptures::default());
        assert!(!idle.prepare_retry(OWNER).unwrap(), "nothing was refused");

        let (mut capture, _kept) = planned(8);
        capture.begin(OWNER).unwrap();
        let pool = ManagedMemoryHandle::new();
        let kept = pool.clone();
        let placement = capture.place(OWNER, 16);
        capture.allocated(OWNER, 16, kept.to_binding(), placement);
        assert!(
            capture.finish_recording().is_some(),
            "an unplanned buffer kept"
        );
        capture.end(OWNER).unwrap();

        assert!(capture.prepare_retry(OWNER).unwrap());
        assert!(capture.is_active());
        assert!(!capture.has_plan(), "a retry plans before it records");
    }

    /// The first failure inside a window dooms it; one outside a window dooms nothing.
    #[test]
    fn the_first_failure_inside_a_window_dooms_it() {
        let mut capture = StreamCapture::new(&DeviceCaptures::default());
        capture.fail(ServerError::TornDown);
        capture.prepare(OWNER).unwrap();
        capture.begin(OWNER).unwrap();
        capture.fail(ServerError::Skipped);
        capture.fail(ServerError::TornDown);
        capture.end(OWNER).unwrap();

        assert!(matches!(capture.take_failure(), Some(ServerError::Skipped)));
    }

    /// A window names each page it touched once, and touches outside it are not remembered.
    #[test]
    fn a_window_names_each_page_it_touched_once() {
        let page = |page| MemoryLocation {
            pool: 1,
            page,
            slice: 0,
            init: 1,
        };
        let mut capture = StreamCapture::new(&DeviceCaptures::default());
        capture.touch(OWNER, page(0));
        capture.prepare(OWNER).unwrap();
        capture.begin(OWNER).unwrap();
        capture.touch(OWNER, page(2));
        capture.touch(OWNER, page(1));
        capture.touch(OWNER, page(2));
        capture.end(OWNER).unwrap();

        let touched: Vec<_> = capture
            .drain_touched()
            .map(|page| page.location.page)
            .collect();
        assert_eq!(touched, [1, 2]);
    }

    #[test]
    fn a_neighbour_cannot_open_the_owners_capture() {
        let (mut capture, _kept) = planned(8);

        assert!(capture.begin(NEIGHBOUR).is_err());
        assert!(!capture.is_recording());
    }

    #[test]
    fn begin_is_refused_when_idle_even_with_a_prior_plan() {
        let (mut capture, _kept) = planned(8);
        capture.begin(OWNER).unwrap();
        capture.end(OWNER).unwrap();

        assert!(capture.begin(OWNER).is_err());
    }

    #[test]
    fn prepare_retry_is_refused_while_a_capture_is_active() {
        let (mut capture, _kept) = planned(8);

        assert!(capture.prepare_retry(OWNER).is_err());
    }
}
