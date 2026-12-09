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
    /// cannot tell its owner when the reads are done.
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
    /// As [`ensure_planned_by`](Self::ensure_planned_by).
    pub fn end_run(&mut self, caller: StreamId) -> Result<bool, ServerError> {
        self.recorder.end_run(caller)
    }

    /// Check that the logical `caller` may end a planning run, before anything is done to end
    /// it: a backend reclaims the run's deferred frees first, and the fence that takes would
    /// abort a recording.
    ///
    /// # Errors
    ///
    /// When the stream is not planning: no capture is prepared, or its window is open. When
    /// `caller` is not the one that prepared it: another logical stream folded onto the same
    /// backend stream would cut the owner's run log short. And when no planning run is under
    /// way: the plan the last one settled would be replaced by an empty run.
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
    use crate::memory_management::ManagedMemoryId;
    use crate::server::Handle;

    /// A service for handles that never reach a device.
    fn service() -> cubecl_common::device::ServiceId {
        cubecl_common::device::ServiceId::of::<()>(cubecl_common::device::DeviceId::new(0, 0))
    }

    const OWNER: StreamId = StreamId { value: 7 };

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

    /// A graph answers for every buffer its launches were given, and names each
    /// one once however many launches shared it.
    ///
    /// A failed replay runs none of the recorded launches, so the list is what
    /// a later read of any of those buffers fails on. Repeats would make that
    /// list grow with the length of the capture rather than with the working
    /// set — a chat step records hundreds of launches over the same handful of
    /// weights.
    #[test]
    fn a_capture_names_each_buffer_its_launches_were_given_once() {
        let (a, b, c) = (buffer(), buffer(), buffer());

        let mut capture = StreamCapture::new(&DeviceCaptures::default());
        capture.prepare(OWNER).unwrap();
        capture.begin().unwrap();
        capture.record([a.clone(), b.clone()]);
        capture.record([b.clone(), c.clone()]);
        capture.record([a.clone()]);

        assert_eq!(
            capture.end(OWNER).unwrap(),
            CaptureEnd::Owned { owner: OWNER }
        );
        assert_eq!(ids(&capture.take_recorded()), ids(&[a, b, c]));
        assert!(
            capture.take_recorded().is_empty(),
            "the recording moves onto the graph, it is not left on the stream"
        );
    }

    /// Outside a window a launch answers for its own buffers as it fails, so
    /// nothing is remembered for a graph that will never exist.
    ///
    /// A stream that accumulated ids while not recording would grow one entry
    /// per launch for the life of the process, and hand the next capture a list
    /// of buffers it never touched.
    #[test]
    fn a_launch_outside_a_window_is_not_recorded() {
        let (before, warmup, recorded) = (buffer(), buffer(), buffer());
        let mut capture = StreamCapture::new(&DeviceCaptures::default());

        capture.record([before]);
        capture.prepare(OWNER).unwrap();
        // Prepared is the planning run: it executes rather than records.
        capture.record([warmup]);

        capture.begin().unwrap();
        capture.record([recorded.clone()]);
        capture.end(OWNER).unwrap();

        assert_eq!(ids(&capture.take_recorded()), ids(&[recorded]));
    }

    /// A batched allocation is carved into sibling tensors sharing one memory
    /// id and nothing else, and the taint bookkeeping is range-exact — so the
    /// write set keeps every range. Collapsed to the id, a refusal would
    /// claim (and a replay release) only whichever sibling survived the
    /// dedup, leaving the others readable with stale bytes or unreadable with
    /// clean ones.
    #[test]
    fn a_capture_names_every_range_of_a_batched_allocation() {
        let handle = Handle::new(service(), OWNER, 8);
        let mut front = handle.clone().binding();
        front.offset_end = Some(4);
        let mut back = handle.clone().binding();
        back.offset_start = Some(4);
        assert_eq!(
            front.memory.id(),
            back.memory.id(),
            "one allocation carved in two is the case under test"
        );

        let mut capture = StreamCapture::new(&DeviceCaptures::default());
        capture.prepare(OWNER).unwrap();
        capture.begin().unwrap();
        capture.record([front.clone(), back.clone()]);
        // The same range again, from a second launch given the same tensor:
        // still one claim.
        capture.record([front.clone()]);
        capture.end(OWNER).unwrap();

        let recorded = capture.take_recorded();
        let keys: Vec<_> = recorded.iter().map(|binding| binding.claim_key()).collect();
        assert_eq!(
            keys,
            alloc::vec![front.claim_key(), back.claim_key()],
            "both siblings survive, each named once"
        );
    }

    /// The host bytes a recorded copy reads from live with the window: taken
    /// once as it closes — onto the graph, when one seals — and dropped with
    /// an aborted window, whose copies never ran and now never will.
    #[test]
    fn a_window_owns_the_host_bytes_its_copies_read() {
        let mut capture = StreamCapture::new(&DeviceCaptures::default());
        capture.prepare(OWNER).unwrap();
        capture.begin().unwrap();
        capture.retain_host(Bytes::from_bytes_vec(alloc::vec![7u8; 4]));
        capture.end(OWNER).unwrap();

        assert_eq!(capture.take_retained_host().len(), 1);
        assert!(
            capture.take_retained_host().is_empty(),
            "taken means moved onto the graph, not copied"
        );

        capture.prepare(OWNER).unwrap();
        capture.begin().unwrap();
        capture.retain_host(Bytes::from_bytes_vec(alloc::vec![7u8; 4]));
        capture.abort();
        capture.prepare(OWNER).unwrap();
        assert!(
            capture.take_retained_host().is_empty(),
            "an aborted window keeps nothing alive"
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

    /// A window that never sealed leaves nothing behind for the next one.
    ///
    /// The stream is re-capturable after an abort or an abandoned end, and a
    /// second capture that inherited the first one's buffers would pin memory
    /// its own launches never saw — failing reads that had nothing to do with
    /// it, on a graph that outlives the mistake.
    #[test]
    fn a_new_capture_starts_from_an_empty_recording() {
        let neighbour = StreamId { value: 8 };

        let (aborted, abandoned) = (buffer(), buffer());
        let mut capture = StreamCapture::new(&DeviceCaptures::default());
        capture.prepare(OWNER).unwrap();
        capture.begin().unwrap();
        capture.record([aborted]);
        capture.abort();

        capture.prepare(OWNER).unwrap();
        capture.begin().unwrap();
        capture.record([abandoned.clone()]);
        assert!(capture.end(neighbour).unwrap().is_abandoned());
        assert_eq!(ids(&capture.take_recorded()), ids(&[abandoned]));

        capture.prepare(neighbour).unwrap();
        capture.begin().unwrap();
        assert!(
            capture.take_recorded().is_empty(),
            "the abandoned window's buffers are not this capture's to answer for"
        );
    }

    /// The cache runs in capture mode for the *whole* prepare → record window,
    /// not just while recording: the planning run is what makes the recorded launches hit
    /// warm info buffers, and an entry evicted between the two would be one a
    /// recorded launch dropped out from under itself.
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

    /// A capture is visible to the stream that prepared it, from its planning run
    /// until it ends however it ends, and to no other stream: code that has to
    /// decide the same way in the planning run and the recording reads it, and would
    /// keep paying for it if a finished capture lingered.
    #[test]
    fn a_capture_is_seen_by_its_stream_until_it_ends() {
        const OTHER: StreamId = StreamId { value: 8 };
        let device = DeviceCaptures::default();
        let status = device.status();
        let mut capture = StreamCapture::new(&device);

        assert!(!status.is_capturing(OWNER), "no capture before prepare");
        capture.prepare(OWNER).unwrap();
        assert!(status.is_capturing(OWNER), "the planning run is part of it");
        assert!(
            !status.is_capturing(OTHER),
            "another stream isn't capturing"
        );
        capture.begin().unwrap();
        assert!(status.is_capturing(OWNER), "the recorded run is part of it");
        capture.end(OWNER).unwrap();
        assert!(!status.is_capturing(OWNER), "a sealed capture is over");

        capture.prepare(OWNER).unwrap();
        capture.begin().unwrap();
        capture.end(OTHER).unwrap();
        assert!(
            !status.is_capturing(OWNER),
            "an abandoned capture is over for its owner too"
        );

        capture.prepare(OWNER).unwrap();
        capture.abort();
        assert!(!status.is_capturing(OWNER), "an aborted capture is over");

        let mut other = StreamCapture::new(&device);
        other.prepare(OTHER).unwrap();
        capture.prepare(OWNER).unwrap();
        drop(capture);
        assert!(
            !status.is_capturing(OWNER),
            "a dropped stream's capture is over"
        );
        assert!(
            status.is_capturing(OTHER),
            "another stream's capture is untouched"
        );
    }

    /// Every stream of a device sees a window one of them opens, and the
    /// window leaves the count however it closes: sealed, aborted, or with
    /// its stream dropped.
    #[test]
    fn a_recording_is_seen_device_wide() {
        let device = DeviceCaptures::default();
        let mut recording = StreamCapture::new(&device);
        let neighbour = StreamCapture::new(&device);
        let status = device.status();
        let recording_now =
            |capture: &StreamCapture| (capture.page_update(), status.any_recording());

        recording.prepare(OWNER).unwrap();
        assert!(!status.any_recording(), "a planning run records nothing");
        recording.begin().unwrap();
        assert_eq!(recording_now(&recording), (PageUpdate::Forbidden, true));
        assert_eq!(recording_now(&neighbour), (PageUpdate::AddOnly, true));
        recording.end(OWNER).unwrap();
        assert_eq!(recording_now(&neighbour), (PageUpdate::Allow, false));

        recording.prepare(OWNER).unwrap();
        recording.begin().unwrap();
        recording.abort();
        assert!(
            !status.any_recording(),
            "an aborted window leaves the count"
        );

        recording.prepare(OWNER).unwrap();
        recording.abort();
        assert!(
            !status.any_recording(),
            "aborting a planning run leaves the count alone"
        );

        recording.prepare(OWNER).unwrap();
        recording.begin().unwrap();
        drop(recording);
        assert!(
            !status.any_recording(),
            "a stream dropped while recording leaves the count"
        );
    }
}
