//! A graph capture's planning runs and recording, on a fake driver whose device memory is host
//! bytes: where the work's allocations land, and who may end a planning run.

mod fake;

use cubecl_common::device::{DeviceId, ServiceId};
use cubecl_environment::stream::StreamId;
use cubecl_server::{
    command::{Captures, Command, DeviceStream, Graph, Window},
    id::GraphId,
    logging::ServerLogger,
    memory_management::{
        AllocationFailure, MemoryLocation,
        relocation::{DeviceRelocator, RelocationReason, RelocationScope},
    },
    server::{Handle, IoError, ServerError},
    stream::{MultiStream, Placement},
};
use fake::{Fake, FakeEventStreamSyncer, REFUSALS, UPDATE_IN_PLACE, UPLOADS};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::thread::JoinHandle;
use std::time::Duration;

const MIB: u64 = 1024 * 1024;
/// Backend streams the fake pools.
const STREAM_COUNT: u8 = 4;
const OWNER: StreamId = StreamId { value: 1 };

struct FakeServer {
    ctx: (),
    service: ServiceId,
    streams: MultiStream<FakeEventStreamSyncer>,
}

impl FakeServer {
    fn new() -> Self {
        Self {
            ctx: (),
            service: ServiceId::of::<Self>(DeviceId::new(0, 0)),
            streams: MultiStream::new(
                Arc::new(ServerLogger::default()),
                FakeEventStreamSyncer::default(),
                STREAM_COUNT,
            ),
        }
    }

    fn command(&mut self, stream: StreamId) -> Command<'_, Fake> {
        let streams = self.streams.resolve(stream, [].into_iter()).unwrap();
        Command::new(&mut self.ctx, streams, self.service)
    }

    fn prepare(&mut self, stream: StreamId) {
        Window::on(&mut self.command(stream))
            .prepare(stream)
            .unwrap();
    }

    fn prepare_retry(&mut self, stream: StreamId) -> Result<bool, ServerError> {
        Window::on(&mut self.command(stream)).prepare_retry(stream)
    }

    fn end_run(&mut self, stream: StreamId) -> Result<bool, ServerError> {
        Window::on(&mut self.command(stream)).end_run(stream)
    }

    fn begin(&mut self, stream: StreamId) {
        Window::on(&mut self.command(stream)).begin().unwrap();
    }

    fn seal(&mut self, stream: StreamId) -> Result<Graph<Fake>, ServerError> {
        Window::on(&mut self.command(stream))
            .instantiate(stream, GraphId::new())
            .map_err(|refused| refused.error)
    }

    /// The work every capture here records: one buffer of `MIB` bytes, which is its output.
    fn work(&mut self, stream: StreamId) -> Result<Handle, IoError> {
        self.work_of(stream, MIB)
    }

    /// [`work`](Self::work) after `temporary_count` buffers of its output's size, each let go
    /// before the next allocation.
    fn work_after_temporaries(
        &mut self,
        stream: StreamId,
        temporary_count: usize,
    ) -> Result<Handle, IoError> {
        for _ in 0..temporary_count {
            drop(self.work(stream)?);
        }
        self.work(stream)
    }

    /// [`work`](Self::work) with an output of `size_bytes`.
    fn work_of(&mut self, stream: StreamId, size_bytes: u64) -> Result<Handle, IoError> {
        self.command(stream).empty(size_bytes)
    }

    /// Plan [`work`](Self::work) until two runs in a row allocate alike, each run's output held
    /// until the run ends.
    fn plan(&mut self, stream: StreamId) {
        let output = self.work(stream).unwrap();
        let mut stable = self.end_run(stream).unwrap();
        drop(output);
        while !stable {
            self.start_run(stream).unwrap();
            let output = self.work(stream).unwrap();
            stable = self.end_run(stream).unwrap();
            drop(output);
        }
    }

    fn start_run(&mut self, stream: StreamId) -> Result<(), ServerError> {
        Window::on(&mut self.command(stream)).start_run(stream)
    }
}

impl FakeServer {
    /// Note that a launch on `stream` was given the memory `handle` names, as a recorded launch
    /// does: its page is guarded once the graph seals.
    fn touch(&mut self, stream: StreamId, handle: &Handle) {
        let location = location(handle);
        self.command(stream)
            .stream()
            .capturing_mut()
            .touch(stream, location);
    }

    /// The bytes behind `handle`, as the device holds them.
    fn bytes(&mut self, stream: StreamId, handle: &Handle) -> &'static mut [u8] {
        self.command(stream)
            .stream()
            .device_memory_mut()
            .get_resource(handle.memory.clone().binding(), None, None)
            .unwrap()
            .write()
    }
}

fn location(handle: &Handle) -> MemoryLocation {
    handle.memory.descriptor().location()
}

/// Record [`FakeServer::work`] as a graph on `stream`: the graph, and the output its recorded
/// run allocated.
fn record(server: &mut FakeServer, stream: StreamId) -> (Graph<Fake>, Handle) {
    server.prepare(stream);
    server.plan(stream);
    server.begin(stream);
    let output = server.work(stream).unwrap();
    (server.seal(stream).unwrap(), output)
}

/// A recorded run that lets go of what its planning found to be an output still writes it on
/// every replay: the graph holds that room, so another graph's output is never placed where
/// this graph's replay writes. Once the graph is gone, the room serves the next output again.
#[test]
fn an_output_the_recording_let_go_stays_its_graphs() {
    let mut server = FakeServer::new();
    let (first, let_go) = record(&mut server, OWNER);
    let written = location(&let_go);
    drop(let_go);

    let (second, kept) = record(&mut server, OWNER);
    assert_ne!(
        location(&kept),
        written,
        "the second graph's output sits where the first graph's replay writes"
    );

    drop(first);
    let (_third, next) = record(&mut server, OWNER);
    assert_eq!(
        location(&next),
        written,
        "the room the first graph held serves the next output once it is gone"
    );
    drop((second, kept));
}

/// A planning run's output that the device could not place at once is placed where the plan puts
/// it once memory is reclaimed: on the room apart from the shared one, which the recording then
/// finds.
#[test]
fn an_output_placed_after_a_reclaim_is_where_the_recording_finds_it() {
    let mut server = FakeServer::new();
    server.prepare(OWNER);
    let first = server.work(OWNER).unwrap();
    assert!(!server.end_run(OWNER).unwrap(), "a first run");
    drop(first);

    server.start_run(OWNER).unwrap();
    REFUSALS.set(1);
    let second = server
        .work(OWNER)
        .expect("the output should be placed after a reclaim");
    assert_eq!(
        REFUSALS.get(),
        0,
        "the output took a page of its own, which the device refused"
    );
    let planned = location(&second);
    assert!(server.end_run(OWNER).unwrap(), "two runs allocated alike");
    drop(second);

    server.begin(OWNER);
    let recorded = server.work(OWNER);
    let graph = server.seal(OWNER);
    let recorded =
        recorded.expect("the recorded output should find the room the planning run grew");
    assert_eq!(
        location(&recorded),
        planned,
        "the recorded output lands where the last planning run's did"
    );
    graph.expect("the recording should seal");
}

/// A window opened again on a stream that already records leaves the recording under way to
/// seal. The output fills the page apart it took, so no room is left there.
#[test]
fn a_window_opened_twice_leaves_the_recording_to_seal() {
    const OUTPUT_BYTES: u64 = 16 * MIB;
    let mut server = FakeServer::new();
    server.prepare(OWNER);
    let first = server.work_of(OWNER, OUTPUT_BYTES).unwrap();
    assert!(!server.end_run(OWNER).unwrap(), "a first run");
    drop(first);
    server.start_run(OWNER).unwrap();
    let second = server.work_of(OWNER, OUTPUT_BYTES).unwrap();
    assert!(server.end_run(OWNER).unwrap(), "two runs allocated alike");
    drop(second);

    server.begin(OWNER);
    let output = server.work_of(OWNER, OUTPUT_BYTES).unwrap();

    let _reopened = Window::on(&mut server.command(OWNER)).begin();
    server.seal(OWNER).expect("the recording should seal");
    drop(output);
}

/// A planning run that allocates fewer buffers than the run before it keeps its output where that
/// run's plan placed a temporary, on the shared room, and still settles. The recording follows its
/// plan and places the output apart, in room no planning run grew, which the window makes before
/// it opens.
#[test]
fn an_output_the_last_planning_run_kept_on_the_shared_room_is_recorded_apart() {
    let mut server = FakeServer::new();
    server.prepare(OWNER);
    let first = server.work_after_temporaries(OWNER, 3).unwrap();
    assert!(!server.end_run(OWNER).unwrap(), "a first run");
    drop(first);

    server.start_run(OWNER).unwrap();
    let second = server.work_after_temporaries(OWNER, 1).unwrap();
    assert!(server.end_run(OWNER).unwrap(), "two runs kept alike");
    drop(second);

    server.begin(OWNER);
    let recorded = server.work_after_temporaries(OWNER, 1);
    let graph = server.seal(OWNER);
    recorded.expect("the recorded output should find room apart");
    graph.expect("the recording should seal");
}

/// Seal a graph on `stream` whose replays write a temporary of [`MIB`] bytes: the graph, and
/// where that temporary sits, which its page's guard keeps it on.
fn record_temporary(server: &mut FakeServer, stream: StreamId) -> (Graph<Fake>, MemoryLocation) {
    let temporary = |server: &mut FakeServer| {
        let temporary = server.work(stream).unwrap();
        server.touch(stream, &temporary);
        location(&temporary)
    };
    server.prepare(stream);
    temporary(server);
    while !server.end_run(stream).unwrap() {
        server.start_run(stream).unwrap();
        temporary(server);
    }
    server.begin(stream);
    let replayed = temporary(server);
    (server.seal(stream).unwrap(), replayed)
}

/// What a capture's owner allocates between two planning runs, a fresh input say, is not the
/// work's: it is left out of the plan, and kept off the room other graphs' replays write, which
/// it would outlive.
#[test]
fn an_allocation_between_runs_is_not_the_works() {
    let mut server = FakeServer::new();
    let (_first, replayed) = record_temporary(&mut server, OWNER);

    server.prepare(OWNER);
    let output = server.work(OWNER).unwrap();
    assert!(!server.end_run(OWNER).unwrap(), "a first run");
    drop(output);
    // Of another size than the work's output, so no plan places it by chance.
    let input = server.work_of(OWNER, MIB / 2).unwrap();
    assert_ne!(
        location(&input),
        replayed,
        "an allocation between runs sits where the first graph's replays write"
    );

    server.start_run(OWNER).unwrap();
    let output = server.work(OWNER).unwrap();
    assert!(
        server.end_run(OWNER).unwrap(),
        "the allocation between runs was taken for the work's"
    );
    drop(output);
    let between = server.work_of(OWNER, MIB / 2).unwrap();
    assert_ne!(location(&between), replayed);
    server.begin(OWNER);
    let _output = server.work(OWNER).unwrap();
    server
        .seal(OWNER)
        .expect("the recording should allocate as planned");
    drop((input, between));
}

/// A buffer a planning run kept, as a cache keeps what it builds, leaves the room another
/// graph's replays write once the planning is over, its bytes with it. A planning run carves
/// that room like the recording does, so the buffer can land there, and no later run allocates
/// it again for the plan to place it.
#[test]
fn a_buffer_a_planning_run_kept_leaves_the_room_another_graph_replays_over() {
    let mut server = FakeServer::new();
    let (_first, replayed) = record_temporary(&mut server, OWNER);

    // Graph B: its first planning run keeps a buffer the later runs find already built.
    server.prepare(OWNER);
    let kept = server.work(OWNER).unwrap();
    assert_eq!(
        location(&kept),
        replayed,
        "the first planning run carves the room the first graph's replays write"
    );
    server.bytes(OWNER, &kept).fill(0xAB);
    assert!(!server.end_run(OWNER).unwrap(), "a first run");
    server.start_run(OWNER).unwrap();
    assert!(!server.end_run(OWNER).unwrap(), "it allocated otherwise");
    server.start_run(OWNER).unwrap();
    assert!(server.end_run(OWNER).unwrap(), "two runs allocated alike");
    server.begin(OWNER);

    assert_ne!(
        location(&kept),
        replayed,
        "the kept buffer still sits where the first graph's replays write"
    );
    assert!(
        server.bytes(OWNER, &kept).iter().all(|&byte| byte == 0xAB),
        "the kept buffer moved without its bytes"
    );
    let _second = server.seal(OWNER).unwrap();
}

/// A window refused because another stream records still moves the buffer a planning run kept
/// once it opens: the refusal leaves the buffer for the next window to move.
#[test]
fn a_buffer_a_planning_run_kept_moves_apart_after_a_refused_window() {
    const OTHER: StreamId = StreamId { value: 2 };
    let mut server = FakeServer::new();
    let (_first, replayed) = record_temporary(&mut server, OWNER);

    server.prepare(OWNER);
    let kept = server.work(OWNER).unwrap();
    assert_eq!(location(&kept), replayed);
    assert!(!server.end_run(OWNER).unwrap(), "a first run");
    server.start_run(OWNER).unwrap();
    assert!(!server.end_run(OWNER).unwrap(), "it allocated otherwise");
    server.start_run(OWNER).unwrap();
    assert!(server.end_run(OWNER).unwrap(), "two runs allocated alike");

    let (_other, _output) = {
        server.prepare(OTHER);
        server.plan(OTHER);
        server.begin(OTHER);
        let refused = Window::on(&mut server.command(OWNER)).begin();
        assert!(refused.is_err(), "nothing moves while a stream records");
        let output = server.work(OTHER).unwrap();
        (server.seal(OTHER).unwrap(), output)
    };
    server.begin(OWNER);

    assert_ne!(
        location(&kept),
        replayed,
        "the kept buffer still sits where the first graph's replays write"
    );
    let _second = server.seal(OWNER).unwrap();
}

/// A capture given up after its window was refused, as the client gives it up, still leaves the
/// buffer its planning kept to be moved apart: the next capture finds the cache built, so none
/// of its runs allocates the buffer again, and its window moves it.
#[test]
fn a_buffer_a_planning_run_kept_moves_apart_after_its_capture_was_given_up() {
    const OTHER: StreamId = StreamId { value: 2 };
    let mut server = FakeServer::new();
    let (_first, replayed) = record_temporary(&mut server, OWNER);

    server.prepare(OWNER);
    let kept = server.work(OWNER).unwrap();
    assert_eq!(location(&kept), replayed);
    assert!(!server.end_run(OWNER).unwrap(), "a first run");

    let (_other, _output) = {
        server.prepare(OTHER);
        server.plan(OTHER);
        server.begin(OTHER);
        let refused = Window::on(&mut server.command(OWNER)).begin();
        assert!(refused.is_err(), "nothing moves while a stream records");
        let _given_up = server.seal(OWNER);
        let output = server.work(OTHER).unwrap();
        (server.seal(OTHER).unwrap(), output)
    };

    server.prepare(OWNER);
    assert!(!server.end_run(OWNER).unwrap(), "a first run");
    server.start_run(OWNER).unwrap();
    assert!(server.end_run(OWNER).unwrap(), "two runs allocated alike");
    server.begin(OWNER);

    assert_ne!(
        location(&kept),
        replayed,
        "the kept buffer still sits where the first graph's replays write"
    );
    let _second = server.seal(OWNER).unwrap();
}

/// Seal a graph on [`OWNER`] whose replays write a temporary of `size_bytes`, then plan a work
/// whose one output has that size and record it keeping one more buffer of that size, which it
/// places as a temporary, so its seal is refused: the graph.
fn refuse_an_extra_kept_buffer(server: &mut FakeServer, size_bytes: u64) -> Graph<Fake> {
    server.prepare(OWNER);
    let temporary = |server: &mut FakeServer| {
        let temporary = server.work_of(OWNER, size_bytes).unwrap();
        server.touch(OWNER, &temporary);
    };
    temporary(server);
    while !server.end_run(OWNER).unwrap() {
        server.start_run(OWNER).unwrap();
        temporary(server);
    }
    server.begin(OWNER);
    temporary(server);
    let other = server.seal(OWNER).unwrap();

    server.prepare(OWNER);
    let output = server.work_of(OWNER, size_bytes).unwrap();
    let mut stable = server.end_run(OWNER).unwrap();
    drop(output);
    while !stable {
        server.start_run(OWNER).unwrap();
        let output = server.work_of(OWNER, size_bytes).unwrap();
        stable = server.end_run(OWNER).unwrap();
        drop(output);
    }
    server.begin(OWNER);
    let kept = (
        server.work_of(OWNER, size_bytes),
        server.work_of(OWNER, size_bytes),
    );
    assert!(
        server.seal(OWNER).is_err(),
        "a buffer kept on the shared room"
    );
    drop(kept);
    other
}

/// A retry plans once, placed by the refused recording, before it records: the room apart its
/// kept buffers need is grown, since the window adds no page. Of a size no page holds twice, so
/// only a page the retry grew holds the second one.
#[test]
fn a_retry_grows_the_room_its_refused_recording_kept() {
    const SIZE_BYTES: u64 = 64 * MIB;
    let mut server = FakeServer::new();
    let _other = refuse_an_extra_kept_buffer(&mut server, SIZE_BYTES);

    assert!(
        server.prepare_retry(OWNER).unwrap(),
        "a recording was refused"
    );
    let planned = (
        server.work_of(OWNER, SIZE_BYTES).unwrap(),
        server.work_of(OWNER, SIZE_BYTES).unwrap(),
    );
    server.end_run(OWNER).unwrap();
    drop(planned);
    server.begin(OWNER);
    let kept = (
        server
            .work_of(OWNER, SIZE_BYTES)
            .expect("the first kept buffer should find room"),
        server
            .work_of(OWNER, SIZE_BYTES)
            .expect("the second kept buffer should find room"),
    );
    server.seal(OWNER).expect("the retry should seal");
    drop(kept);
}

/// A retry's window does not open on the refused recording alone: it plans first.
#[test]
fn a_retry_records_only_after_a_planning_run() {
    let mut server = FakeServer::new();
    let _other = refuse_an_extra_kept_buffer(&mut server, MIB);

    assert!(
        server.prepare_retry(OWNER).unwrap(),
        "a recording was refused"
    );
    assert!(Window::on(&mut server.command(OWNER)).begin().is_err());
}

/// A relocation asked for while a stream records moves nothing, though something is outdated:
/// the pages a recording touches keep their addresses until it seals.
#[test]
fn a_relocation_asked_for_while_recording_moves_nothing() {
    let mut server = FakeServer::new();
    let small = server.work_of(OWNER, MIB).unwrap();
    // A larger page size leaves the small allocation's page outdated.
    let _large = server.work_of(OWNER, 64 * MIB).unwrap();
    let before = location(&small);
    // Bound, it stays where it is through the relocation the capture runs first.
    let pinned = small.memory.clone().binding();
    server.prepare(OWNER);
    server.plan(OWNER);
    server.begin(OWNER);
    drop(pinned);

    server
        .command(OWNER)
        .relocate_memory(RelocationScope::Device, RelocationReason::Explicit);

    assert_eq!(location(&small), before);
}

/// An allocation the device refuses while pages may update comes back for its caller to retry
/// once it made room, unbound, rather than retried at once.
#[test]
fn an_allocation_short_of_memory_comes_back_unreserved() {
    let mut server = FakeServer::new();
    let handle = Handle::new(server.service, OWNER, MIB);
    REFUSALS.set(1);

    let refused = server
        .command(OWNER)
        .try_initialize_memory(handle.memory.clone(), MIB);

    let Err(AllocationFailure::Reclaimable(retry)) = refused else {
        panic!("the refusal should be one making room may fix: {refused:?}");
    };
    assert_eq!(retry.size_bytes, MIB);
    assert_eq!(retry.placement, Placement::Pools);
}

/// A planning run's output the device refused is retried where the plan placed it, once room is
/// made, and planned once: the run allocates as the one before it did.
#[test]
fn reclaiming_reserves_at_the_planned_placement() {
    let mut server = FakeServer::new();
    server.prepare(OWNER);
    let first = server.work(OWNER).unwrap();
    assert!(!server.end_run(OWNER).unwrap(), "a first run");
    drop(first);
    server.start_run(OWNER).unwrap();
    let output = Handle::new(server.service, OWNER, MIB);
    REFUSALS.set(1);

    let refused = server
        .command(OWNER)
        .try_initialize_memory(output.memory.clone(), MIB);
    let Err(AllocationFailure::Reclaimable(retry)) = refused else {
        panic!("the refusal should be one making room may fix: {refused:?}");
    };
    assert_eq!(retry.placement, Placement::Output);
    server
        .command(OWNER)
        .reclaim_and_initialize(retry)
        .expect("the retry after making room should succeed");

    assert!(
        server.end_run(OWNER).unwrap(),
        "the retried output should be planned once, as the first run's was"
    );
    drop(output);
}

/// An allocation the recording cannot place without a page it is not allowed to add answers
/// `Ok`, unbound: the recording already failed on it, and refuses to seal.
#[test]
fn an_allocation_a_recording_refused_a_page_for_answers_ok() {
    let mut server = FakeServer::new();
    server.prepare(OWNER);
    server.plan(OWNER);
    server.begin(OWNER);
    let output = server.work(OWNER).unwrap();
    let unplanned = Handle::new(server.service, OWNER, 64 * MIB);

    server
        .command(OWNER)
        .try_initialize_memory(unplanned.memory.clone(), 64 * MIB)
        .expect("a refused page update should answer Ok, the recording carrying the failure");

    let Err(refused) = server.seal(OWNER) else {
        panic!("the recording missing the allocation should not seal");
    };
    assert!(
        refused.to_string().contains("no page may be added"),
        "the recording should fail on the refused page update: {refused}"
    );
    drop((output, unplanned));
}

/// Have `stream`'s work read a buffer of another stream, its release held back behind `gate`:
/// that buffer.
fn pin_behind(server: &mut FakeServer, stream: StreamId, gate: Arc<AtomicBool>) -> Handle {
    const PRODUCER: StreamId = StreamId { value: 2 };
    let input = server.work(PRODUCER).unwrap();
    server.command(stream).stream().release_gate = Some(gate);
    drop(
        server
            .streams
            .resolve(stream, [&input.clone().binding()].into_iter())
            .unwrap(),
    );
    input
}

/// Open `gate` when told to, or after `timeout`, so that a window waiting on it ends.
fn open_on_signal(gate: Arc<AtomicBool>, timeout: Duration) -> (Sender<()>, JoinHandle<()>) {
    let (signal, signalled) = channel();
    let opener = std::thread::spawn(move || {
        let _ = signalled.recv_timeout(timeout);
        gate.store(true, Ordering::Release);
    });
    (signal, opener)
}

#[test]
fn a_window_opens_after_its_streams_pending_release() {
    let mut server = FakeServer::new();
    server.prepare(OWNER);
    server.plan(OWNER);
    let gate = Arc::new(AtomicBool::new(false));
    let input = pin_behind(&mut server, OWNER, gate.clone());
    let (_signal, opener) = open_on_signal(gate, Duration::from_millis(200));

    server.begin(OWNER);

    assert!(!input.memory.is_bound(), "the release should be done");
    opener.join().unwrap();
}

#[test]
fn a_window_does_not_wait_for_another_streams_release() {
    const NEIGHBOUR: StreamId = StreamId { value: 3 };
    let mut server = FakeServer::new();
    server.prepare(OWNER);
    server.plan(OWNER);
    let gate = Arc::new(AtomicBool::new(false));
    let input = pin_behind(&mut server, NEIGHBOUR, gate.clone());
    let (signal, opener) = open_on_signal(gate, Duration::from_secs(10));

    server.begin(OWNER);

    assert!(
        input.memory.is_bound(),
        "the other release should still wait"
    );
    signal.send(()).unwrap();
    opener.join().unwrap();
}

/// An in-place graph update keeps the existing executable handle and does not call `upload` again.
#[test]
fn an_in_place_graph_update_keeps_the_executable_without_reuploading() {
    let mut server = FakeServer::new();
    let mut captures = Captures::<Fake>::default();
    let id = GraphId::new();
    let (graph, first_output) = record(&mut server, OWNER);
    captures.insert(id, graph);
    let initial_exec = *captures
        .executable(id)
        .expect("the inserted graph should have an executable");
    let uploads_before = UPLOADS.with(|u| u.get());

    UPDATE_IN_PLACE.with(|flag| flag.set(true));
    server.prepare(OWNER);
    server.plan(OWNER);
    server.begin(OWNER);
    let second_output = server.work(OWNER).unwrap();
    let update = Window::on(&mut server.command(OWNER))
        .update(OWNER, id, &initial_exec)
        .map_err(|refused| refused.error)
        .expect("the in-place graph update should succeed");
    assert!(
        captures.apply_update(id, update).is_none(),
        "an in-place update should not return a replaced graph"
    );
    assert_eq!(captures.executable(id), Some(&initial_exec));
    assert_eq!(UPLOADS.with(|u| u.get()), uploads_before);
    drop((first_output, second_output));
}

/// When the driver cannot update in place, the fallback executable is uploaded and the replaced
/// graph is returned so the caller can retire it after synchronizing.
#[test]
fn a_fallback_graph_update_replaces_and_returns_the_old_executable() {
    let mut server = FakeServer::new();
    let mut captures = Captures::<Fake>::default();
    let id = GraphId::new();
    let (graph, first_output) = record(&mut server, OWNER);
    captures.insert(id, graph);
    let initial_exec = *captures
        .executable(id)
        .expect("the inserted graph should have an executable");
    let uploads_before = UPLOADS.with(|u| u.get());

    UPDATE_IN_PLACE.with(|flag| flag.set(false));
    server.prepare(OWNER);
    server.plan(OWNER);
    server.begin(OWNER);
    let second_output = server.work(OWNER).unwrap();
    let update = Window::on(&mut server.command(OWNER))
        .update(OWNER, id, &initial_exec)
        .map_err(|refused| refused.error)
        .expect("the fallback graph update should succeed");
    let replaced = captures.apply_update(id, update);
    UPDATE_IN_PLACE.with(|flag| flag.set(true));

    assert!(
        replaced.is_some(),
        "a fallback update should return the replaced executable"
    );
    assert_ne!(captures.executable(id), Some(&initial_exec));
    assert_eq!(UPLOADS.with(|u| u.get()), uploads_before + 1);
    drop((replaced, first_output, second_output));
}

/// A refused update leaves the previously registered executable intact.
#[test]
fn a_refused_graph_update_preserves_the_existing_executable() {
    let mut server = FakeServer::new();
    let mut captures = Captures::<Fake>::default();
    let id = GraphId::new();
    let (graph, first_output) = record(&mut server, OWNER);
    captures.insert(id, graph);
    let initial_exec = *captures
        .executable(id)
        .expect("the inserted graph should have an executable");

    server.prepare(OWNER);
    server.plan(OWNER);
    server.begin(OWNER);
    let second_output = server.work(OWNER).unwrap();
    let unplanned = Handle::new(server.service, OWNER, 64 * MIB);
    server
        .command(OWNER)
        .try_initialize_memory(unplanned.memory.clone(), 64 * MIB)
        .expect("a refused page update should answer Ok, the recording carrying the failure");

    let refused = Window::on(&mut server.command(OWNER)).update(OWNER, id, &initial_exec);
    assert!(refused.is_err(), "the refused update should fail");
    assert_eq!(captures.executable(id), Some(&initial_exec));
    drop((first_output, second_output, unplanned));
}
