//! A backend stream's graph capture: where it is in the capture lifecycle, and the memory its
//! recorded launches were given. Shared by every backend with graph support (see
//! [`Server::graph_prepare`](crate::server::Server::graph_prepare)).

use super::allocation_planner::{Divergence, Placement};
use super::recorder::CaptureRecorder;
use crate::memory_management::{
    AllocationKind, ManagedMemoryBinding, MemoryLocation, PageUpdate, SharedMemoryBindings,
};
use crate::metadata_cache::CacheMode;
use crate::server::{BufferBinding, ServerError};
use alloc::vec::Vec;
use cubecl_common::bytes::Bytes;
use cubecl_environment::stream::StreamId;
use cubecl_runtime::server::{CaptureEnd, CaptureStatus, DeviceCaptures};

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
/// [`abort`](Self::abort) gives up a capture whose window never opened.
///
/// # Assumptions
///
/// - The `retain_*` functions are called only while the stream records.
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
    recorder: CaptureRecorder,
    /// The pinned staging the planning run reserved, held until the window opens. A recorded
    /// copy keeps its staging for the graph's life, so the recorded run needs one slice per
    /// copy where the planning run could reuse one; holding them makes the pool that big before
    /// the window opens, where nothing may be allocated. Arrival usage: pushed per staging,
    /// cleared as the window opens.
    primed: Vec<ManagedMemoryBinding>,
    /// The host memory the recorded copies read from, handed to the graph it seals into: a
    /// recorded memcpy node keeps the raw host pointer. Arrival usage: pushed per copy, handed
    /// off as the window closes.
    retained_host: Vec<Bytes>,
    /// The memory of other devices the recorded launches bind, handed to the graph it seals
    /// into: a replay dereferences the same addresses. Arrival usage: pushed per binding,
    /// handed off as the window closes.
    retained_peers: Vec<BufferBinding>,
    /// The memory of this device's other streams the recorded launches bind, handed to the graph
    /// it seals into: every replay reads it again, and an event recorded inside the window
    /// cannot tell its owner when the reads are done. Arrival usage: appended per launch, handed
    /// off as the window closes.
    retained_shared: SharedMemoryBindings,
}

impl StreamCapture {
    /// The capture of one more stream of the device whose captures `device` records.
    pub fn new(device: &DeviceCaptures) -> Self {
        Self {
            recorder: CaptureRecorder::new(device),
            primed: Vec::new(),
            retained_host: Vec::new(),
            retained_peers: Vec::new(),
            retained_shared: SharedMemoryBindings::default(),
        }
    }

    /// The captures of the whole device this stream belongs to, this one included.
    pub fn device(&self) -> &CaptureStatus {
        self.recorder.device()
    }

    /// Remember the memory a launch was given, when the stream is recording: outside a window,
    /// a launch that fails taints its own buffers on the spot.
    pub fn record(&mut self, buffers: impl IntoIterator<Item = BufferBinding>) {
        self.recorder.record(buffers);
    }

    /// Remember that a launch was given the memory at `location`, owned by `stream`, when the
    /// stream is recording: the graph replays against that page, so it has to stay where it is
    /// for the graph's life.
    pub fn touch(&mut self, stream: StreamId, location: MemoryLocation) {
        self.recorder.touch(stream, location);
    }

    /// The pages the recording touched, each named once, taken as the window closes.
    pub fn take_touched(&mut self) -> Vec<TouchedPage> {
        self.recorder.take_touched()
    }

    /// What this stream's reservations may do to the pages held.
    ///
    /// A recording stream allocates nothing: an allocation would become part of the
    /// recording. While any stream of the device records, no page is released or renumbered,
    /// so the pages a recording touched are still the ones it guards when it seals.
    pub fn page_update(&self) -> PageUpdate {
        self.recorder.page_update()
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
        match self.recorder.runs_work_of(stream) {
            true => AllocationKind::GraphIntermediate,
            false => AllocationKind::Eager,
        }
    }

    /// Note an allocation of `size_bytes` given to the memory `binding` names by the logical
    /// `stream`, placed as `placement` says. The planning runs list theirs to learn which are
    /// outputs, and the recorded run lists its own to check it kept no buffer it placed as a
    /// temporary, and holds what it placed as an output for the graph.
    pub fn allocated(
        &mut self,
        stream: StreamId,
        size_bytes: u64,
        binding: ManagedMemoryBinding,
        placement: Placement,
    ) {
        self.recorder
            .allocated(stream, size_bytes, binding, placement);
    }

    /// Where the logical `stream`'s next allocation of `size_bytes` goes: one the plan matches
    /// to an output is placed off the shared room, in the planning runs as in the recording, so
    /// the recording lands where the last planning did.
    pub fn place(&mut self, stream: StreamId, size_bytes: u64) -> Placement {
        self.recorder.place(stream, size_bytes)
    }

    /// Whether the logical `stream` is the one that prepared the capture under way.
    pub fn is_owned_by(&self, stream: StreamId) -> bool {
        self.recorder.owner() == Some(stream)
    }

    /// Start the next planning run, after the last one ended. The first run starts as the
    /// capture is prepared.
    ///
    /// # Errors
    ///
    /// When the stream is not planning, a run is already under way, or the logical `caller` is
    /// not the one that prepared the capture.
    pub fn start_run(&mut self, caller: StreamId) -> Result<(), ServerError> {
        self.recorder.start_run(caller)
    }

    /// End a planning run, once its deferred frees are reclaimed, and answer whether it kept
    /// the buffers the run before it kept, the same sizes in the same order: what the
    /// recording's seal depends on has settled.
    ///
    /// # Errors
    ///
    /// As [`ensure_planned_by`](Self::ensure_planned_by), and when no planning run is under
    /// way: the plan the last one settled would be replaced by an empty run.
    pub fn end_run(&mut self, caller: StreamId) -> Result<bool, ServerError> {
        self.recorder.end_run(caller)
    }

    /// Check that the logical `caller` may end a planning run, before anything is done to end
    /// it: a backend reclaims the run's deferred frees first, and the fence that takes would
    /// abort a recording.
    ///
    /// # Errors
    ///
    /// When the stream is not planning: no capture is prepared, or its window is open. And when
    /// `caller` is not the one that prepared it: another logical stream folded onto the same
    /// backend stream would cut the owner's run log short.
    pub fn ensure_planned_by(&self, caller: StreamId) -> Result<(), ServerError> {
        self.recorder.ensure_planned_by(caller)
    }

    /// What the planning runs left alive that still is, until
    /// [`forget_planned_kept`](Self::forget_planned_kept): a buffer the work kept from a
    /// planning run may sit on room another graph's replay writes, since planning carves that
    /// room as the recording does.
    pub fn planned_kept(&self) -> impl Iterator<Item = ManagedMemoryBinding> + '_ {
        self.recorder.planned_kept()
    }

    /// Forget what the planning runs left alive, once it moved apart: a window refused before
    /// then still finds it.
    pub fn forget_planned_kept(&mut self) {
        self.recorder.forget_planned_kept();
    }

    /// The sizes of the plan's outputs, in allocation order: what a recording that follows it
    /// places apart.
    pub fn planned_output_sizes(&self) -> impl Iterator<Item = u64> + '_ {
        self.recorder.planned_output_sizes()
    }

    /// Whether the window may open: a recording with no plan could put an output on room
    /// another graph's replay writes.
    pub fn has_plan(&self) -> bool {
        self.recorder.has_plan()
    }

    /// End the recorded run, once its deferred frees are reclaimed: the first buffer it keeps
    /// on room the plan left to temporaries, if it does, which means the graph must not seal.
    pub fn finish_recording(&mut self) -> Option<Divergence> {
        self.recorder.finish_recording()
    }

    /// Hold `staging` until the window opens, when the stream is preparing a capture: a
    /// recorded copy keeps its staging for the graph's life, so the recorded run needs a slice
    /// per copy where the planning run could reuse one.
    pub fn prime(&mut self, staging: &ManagedMemoryBinding) {
        if !self.recorder.is_preparing() {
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
        self.recorder.take_recorded()
    }

    /// Doom the recording: work inside the window failed or was skipped. The first failure
    /// wins, and a stream that is not recording has no window to doom.
    pub fn fail(&mut self, error: ServerError) {
        self.recorder.fail(error);
    }

    /// Keep `bytes` alive for the graph this recording seals into: a recorded copy holds their
    /// raw pointer and re-reads them on every replay.
    pub fn retain_host(&mut self, bytes: Bytes) {
        debug_assert!(
            self.recorder.is_recording(),
            "host bytes should be retained only while the window records"
        );
        self.retained_host.push(bytes);
    }

    /// The host memory the window's recorded copies read from, taken as it closes: onto the
    /// graph when it seals, or dropped when it does not. A hand-off: the graph owns the list.
    pub fn take_retained_host(&mut self) -> Vec<Bytes> {
        core::mem::take(&mut self.retained_host)
    }

    /// Hold `binding`, memory of another device a recorded launch binds, for as long as the
    /// graph the window seals into lives.
    pub fn retain_peer(&mut self, binding: BufferBinding) {
        debug_assert!(
            self.recorder.is_recording(),
            "peer memory should be retained only while the window records"
        );
        self.retained_peers.push(binding);
    }

    /// The memory of other devices the recorded launches bind, taken as the window closes. A
    /// hand-off: the graph owns the list.
    pub fn take_retained_peers(&mut self) -> Vec<BufferBinding> {
        core::mem::take(&mut self.retained_peers)
    }

    /// Hold `bindings`, memory of the device's other streams a recorded launch binds, for as
    /// long as the graph the window seals into lives, leaving `bindings` empty.
    pub fn retain_shared(&mut self, bindings: &mut SharedMemoryBindings) {
        debug_assert!(
            self.recorder.is_recording(),
            "shared memory should be retained only while the window records"
        );
        self.retained_shared.append(bindings);
    }

    /// The memory of the device's other streams the recorded launches bind, taken as the
    /// window closes. A hand-off: the graph owns the list.
    pub fn take_retained_shared(&mut self) -> SharedMemoryBindings {
        core::mem::take(&mut self.retained_shared)
    }

    /// The memory the recorded run placed as outputs, drained as the window closes, onto the
    /// graph when it seals, or dropped when it does not.
    pub fn drain_retained_outputs(&mut self) -> impl Iterator<Item = ManagedMemoryBinding> + '_ {
        self.recorder.drain_retained_outputs()
    }

    /// The failure that doomed this window, taken as it closes. `Some` means the recording is
    /// missing at least one operation and must not seal.
    pub fn take_failure(&mut self) -> Option<ServerError> {
        self.recorder.take_failure()
    }

    /// Whether launches on the stream are being recorded into a graph right now: the window
    /// during which a host sync would abort the capture, and a neighbour sharing the pooled
    /// stream is refused.
    pub fn is_recording(&self) -> bool {
        self.recorder.is_recording()
    }

    /// Whether a capture is prepared or recording: the span over which the pooled stream is
    /// committed to one logical stream's window.
    pub fn is_active(&self) -> bool {
        self.recorder.is_active()
    }

    /// The logical stream that prepared the capture, while one is prepared or recording.
    pub fn owner(&self) -> Option<StreamId> {
        self.recorder.owner()
    }

    /// The [`CacheMode`] the metadata info cache runs in: [`CacheMode::Capture`] while a
    /// capture is prepared or recording, so the recorded launches find every info buffer the
    /// planning run built and none is dropped from under them.
    pub fn cache_mode(&self) -> CacheMode {
        match self.recorder.is_active() {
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
        self.recorder.prepare(owner)?;
        self.clear_retained();
        Ok(())
    }

    /// [`prepare`](Self::prepare) a retry of the recording just refused for keeping a buffer
    /// it placed as a temporary, and answer whether there was one: its allocations place the
    /// first planning run, which grows the room apart for every buffer it kept. Nothing is
    /// prepared when there was none.
    ///
    /// # Errors
    ///
    /// As [`prepare`](Self::prepare).
    pub fn prepare_retry(&mut self, owner: StreamId) -> Result<bool, ServerError> {
        let retried = self.recorder.prepare_retry(owner)?;
        if retried {
            self.clear_retained();
        }
        Ok(retried)
    }

    /// Open the window: launches from here until [`end`](Self::end) are recorded rather than
    /// executed, and allocations follow the plan. The staging the planning run primed goes back
    /// to the pool, for the recorded run to reuse.
    ///
    /// # Errors
    ///
    /// When no capture is prepared, or one is already recording.
    pub fn begin(&mut self) -> Result<(), ServerError> {
        self.recorder.begin()?;
        self.primed.clear();
        Ok(())
    }

    /// Close the window, saying whether `caller` owned it (see [`CaptureEnd`]). The recording
    /// survives the transition for [`take_recorded`](Self::take_recorded) to collect.
    ///
    /// # Errors
    ///
    /// When no capture is recording, leaving the state untouched.
    pub fn end(&mut self, caller: StreamId) -> Result<CaptureEnd, ServerError> {
        self.recorder.end(caller)
    }

    /// Give up a capture, restoring the stream to no capture. Whatever it had recorded or
    /// retained goes with it.
    pub fn abort(&mut self) {
        self.recorder.abort();
        self.clear_retained();
    }
}

impl StreamCapture {
    /// Forget everything a window holds alive for its graph.
    fn clear_retained(&mut self) {
        self.primed.clear();
        self.retained_host.clear();
        self.retained_peers.clear();
        self.retained_shared.clear();
    }
}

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
    use alloc::vec;

    /// A service for handles that never reach a device.
    fn service() -> cubecl_common::device::ServiceId {
        cubecl_common::device::ServiceId::of::<()>(cubecl_common::device::DeviceId::new(0, 0))
    }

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
        capture.begin().unwrap();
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
        capture.begin().unwrap();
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

        assert_eq!(capture.take_retained_host().len(), 1);
        assert!(capture.take_retained_host().is_empty(), "taken means moved");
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
        assert!(capture.take_retained_host().is_empty());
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
        capture.begin().unwrap();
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
        capture.begin().unwrap();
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
        capture.begin().unwrap();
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
    fn only_the_owner_ends_a_planning_run_while_its_capture_is_prepared() {
        let mut capture = StreamCapture::new(&DeviceCaptures::default());
        assert!(capture.end_run(OWNER).is_err(), "no capture is prepared");
        capture.prepare(OWNER).unwrap();
        assert!(capture.end_run(NEIGHBOUR).is_err(), "a neighbour's");

        capture.end_run(OWNER).unwrap();
        capture.begin().unwrap();
        assert!(
            capture.ensure_planned_by(OWNER).is_err(),
            "the window is open"
        );
    }

    /// A planning run ends once: ending it again would replace the plan it settled with an
    /// empty run.
    #[test]
    fn a_planning_run_ends_once() {
        let mut capture = StreamCapture::new(&DeviceCaptures::default());
        capture.prepare(OWNER).unwrap();
        capture.end_run(OWNER).unwrap();

        assert!(capture.end_run(OWNER).is_err());
        assert!(capture.has_plan(), "the settled plan is kept");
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
        let (mut capture, _kept) = planned(8);
        assert!(
            !capture.prepare_retry(OWNER).unwrap(),
            "nothing was refused"
        );

        capture.begin().unwrap();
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
        capture.begin().unwrap();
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
        capture.begin().unwrap();
        capture.touch(OWNER, page(2));
        capture.touch(OWNER, page(1));
        capture.touch(OWNER, page(2));
        capture.end(OWNER).unwrap();

        let touched: Vec<_> = capture
            .take_touched()
            .iter()
            .map(|page| page.location.page)
            .collect();
        assert_eq!(touched, [1, 2]);
    }
}
