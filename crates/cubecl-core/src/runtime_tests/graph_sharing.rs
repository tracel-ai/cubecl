//! Graphs recorded on one stream share the pages their captures pinned: a later capture's
//! temporaries are carved from the room earlier graphs' temporaries left free, so the memory
//! the recordings hold is the largest graph's rather than the sum of all of them, while every
//! buffer a handle still holds keeps its own memory, and every output a captured work leaves
//! allocated sits on room of its own.
//!
//! Not part of `testgen_all`: a capture holds its stream for the whole window, so a runtime calls
//! these from its graph tests, one capture at a time.

use crate::{self as cubecl};
use alloc::vec;
use alloc::vec::Vec;
use cubecl::prelude::*;
use cubecl_common::bytes::Bytes;
use cubecl_environment::stream::StreamId;
use cubecl_runtime::client::Graph;
use cubecl_runtime::memory_management::{MemoryScope, MemoryUsage};
use cubecl_runtime::runtime::Runtime;
use cubecl_runtime::server::Handle;
use std::println;

#[cube(launch)]
fn add_one(input: &[f32], output: &mut [f32]) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS] + 1.0;
    }
}

/// Elements of every buffer: 8 MiB of `f32`, well past what the small-allocation pool serves,
/// so each temporary sits on the pages a capture pins.
const ELEMENTS: usize = 2 * 1024 * 1024;
const BYTES: usize = ELEMENTS * core::mem::size_of::<f32>();
const CUBE: u32 = 256;

/// `output = input + temporaries + 1`, through `temporaries` buffers allocated by the run and
/// all alive until its last launch, then dropped: the graph's working set is that many
/// buffers, and none of them outlives the run.
fn run_chain(client: &Client, input: &Handle, output: &Handle, temporaries: usize) {
    let launch = |from: &Handle, into: &Handle| {
        add_one::launch(
            client,
            CubeCount::Static(ELEMENTS as u32 / CUBE, 1, 1),
            CubeDim::new_1d(CUBE),
            unsafe { BufferArg::from_raw_parts(from.clone(), ELEMENTS) },
            unsafe { BufferArg::from_raw_parts(into.clone(), ELEMENTS) },
        );
    };
    let held: Vec<Handle> = (0..temporaries).map(|_| client.empty(BYTES)).collect();
    let mut from = input;
    for temporary in &held {
        launch(from, temporary);
        from = temporary;
    }
    launch(from, output);
    drop(held);
}

/// Record [`run_chain`] as a graph.
fn record_chain(client: &Client, input: &Handle, output: &Handle, temporaries: usize) -> Graph {
    let (graph, ()) = client
        .capture(|| run_chain(client, input, output, temporaries))
        .expect("capture");
    graph
}

/// Record [`run_chain`] into an output the work itself allocates, as a model's step returns its
/// logits: the graph, and the output its recorded run allocated.
fn record_chain_into_new(client: &Client, input: &Handle, temporaries: usize) -> (Graph, Handle) {
    client
        .capture(|| {
            let output = client.empty(BYTES);
            run_chain(client, input, &output, temporaries);
            output
        })
        .expect("capture")
}

/// The bytes the client's stream holds in device pages, every pool together: the host
/// staging the reads use is left out.
fn reserved(client: &Client) -> u64 {
    client
        .memory_report(MemoryScope::CurrentStream)
        .streams
        .iter()
        .map(|stream| stream.pools.usage().reserved_bytes)
        .sum()
}

fn filled(client: &Client, value: f32) -> Handle {
    client.create_from_slice(f32::as_bytes(&vec![value; ELEMENTS]))
}

fn bytes(value: f32) -> Bytes {
    Bytes::from_bytes_vec(f32::as_bytes(&vec![value; ELEMENTS]).to_vec())
}

fn read(client: &Client, handle: &Handle) -> Vec<f32> {
    f32::from_bytes(&client.read_one(handle.clone()).unwrap()).to_vec()
}

/// A smaller graph recorded after a larger one on the same stream fits in the pages the larger
/// one pinned: the stream holds no more memory after the second recording than after the
/// first, where pinning per graph would have added the second graph's working set.
pub fn a_smaller_graph_fits_in_the_pages_a_larger_one_pinned<R: Runtime>() {
    let client = R::client(&Default::default());
    StreamId { value: 3_100_001 }.executes(|| {
        let (input, wide_out, narrow_out) = (
            filled(&client, 0.0),
            client.empty(BYTES),
            client.empty(BYTES),
        );
        let before = reserved(&client);

        let wide = record_chain(&client, &input, &wide_out, 4);
        let after_wide = reserved(&client);
        let narrow = record_chain(&client, &input, &narrow_out, 2);
        let after_narrow = reserved(&client);

        println!(
            "reserved: before {before} B, after the 4-temporary graph {after_wide} B, \
             after the 2-temporary graph {after_narrow} B"
        );
        assert!(
            after_wide >= before + 4 * BYTES as u64,
            "the wide graph's temporaries took pages of their own"
        );
        assert_eq!(
            after_narrow, after_wide,
            "the narrow graph's temporaries were carved from the room the wide one pinned"
        );

        unsafe { narrow.replay() }.expect("replay enqueues");
        unsafe { wide.replay() }.expect("replay enqueues");
        assert_eq!(read(&client, &wide_out), vec![5.0; ELEMENTS]);
        assert_eq!(read(&client, &narrow_out), vec![3.0; ELEMENTS]);
    });
}

/// Graphs sharing pinned pages replay correctly in any order, each over the inputs written
/// before it: a replay overwrites only the room temporaries use, which no other graph needs
/// between its own replays.
pub fn graphs_sharing_pinned_pages_replay_in_any_order<R: Runtime>() {
    let client = R::client(&Default::default());
    StreamId { value: 3_100_002 }.executes(|| {
        let (wide_in, narrow_in) = (filled(&client, 0.0), filled(&client, 0.0));
        let (wide_out, narrow_out) = (client.empty(BYTES), client.empty(BYTES));
        let wide = record_chain(&client, &wide_in, &wide_out, 3);
        let narrow = record_chain(&client, &narrow_in, &narrow_out, 1);

        for (step, replay_wide_first) in [false, true, true, false].into_iter().enumerate() {
            let base = (step * 10) as f32;
            client.write(&wide_in, bytes(base));
            client.write(&narrow_in, bytes(base + 1.0));
            let order = match replay_wide_first {
                true => [&wide, &narrow],
                false => [&narrow, &wide],
            };
            for graph in order {
                unsafe { graph.replay() }.expect("replay enqueues");
            }
            assert_eq!(
                read(&client, &wide_out),
                vec![base + 4.0; ELEMENTS],
                "step {step}"
            );
            assert_eq!(
                read(&client, &narrow_out),
                vec![base + 3.0; ELEMENTS],
                "step {step}"
            );
        }
    });
}

/// An output the captured work allocated keeps its own memory: a graph recorded after it on the
/// same stream never carves it, so it survives that graph's capture and replays, and the host
/// reads what its own graph wrote.
pub fn a_held_output_survives_another_graphs_replay<R: Runtime>() {
    let client = R::client(&Default::default());
    StreamId { value: 3_100_003 }.executes(|| {
        let input = filled(&client, 0.0);
        let (first, first_out) = record_chain_into_new(&client, &input, 2);

        unsafe { first.replay() }.expect("replay enqueues");
        assert_eq!(read(&client, &first_out), vec![3.0; ELEMENTS]);

        // A second graph whose temporaries need every byte the first one left free, and more.
        let other_in = filled(&client, 100.0);
        let other_out = client.empty(BYTES);
        let second = record_chain(&client, &other_in, &other_out, 4);
        unsafe { second.replay() }.expect("replay enqueues");

        assert_eq!(
            read(&client, &first_out),
            vec![3.0; ELEMENTS],
            "the second graph's capture and replay left the first graph's output alone"
        );
        assert_eq!(read(&client, &other_out), vec![105.0; ELEMENTS]);
    });
}

/// An output a later capture's work allocated never sits on the room an earlier graph's
/// temporaries use: replaying the earlier graph after the later one leaves the later graph's
/// output as its replay wrote it, so the host may read it whenever it likes. Without the
/// planning placing it, the output is carved from the earlier graph's free room, and that
/// graph's replay writes its temporaries over it.
pub fn an_output_survives_an_earlier_graphs_replay<R: Runtime>() {
    let client = R::client(&Default::default());
    StreamId { value: 3_100_004 }.executes(|| {
        let (wide_in, wide_out) = (filled(&client, 0.0), client.empty(BYTES));
        let wide = record_chain(&client, &wide_in, &wide_out, 4);
        let narrow_in = filled(&client, 10.0);
        let (narrow, narrow_out) = record_chain_into_new(&client, &narrow_in, 1);

        unsafe { narrow.replay() }.expect("replay enqueues");
        unsafe { wide.replay() }.expect("replay enqueues");
        assert_eq!(
            read(&client, &narrow_out),
            vec![12.0; ELEMENTS],
            "the wide graph's replay left the narrow graph's output alone"
        );
        assert_eq!(read(&client, &wide_out), vec![5.0; ELEMENTS]);
    });
}

/// Elements of a small output: 1 MiB of `f32`, well under the pages the temporaries grow.
const SMALL_ELEMENTS: usize = ELEMENTS / 8;
const SMALL_BYTES: usize = SMALL_ELEMENTS * core::mem::size_of::<f32>();

/// Record a work that goes through two 8 MiB temporaries and returns a 1 MiB output it allocates
/// itself: the graph, and that output.
fn record_small_output(client: &Client, input: &Handle) -> (Graph, Handle) {
    let launch = |from: &Handle, into: &Handle, elements: usize| {
        add_one::launch(
            client,
            CubeCount::Static(ELEMENTS as u32 / CUBE, 1, 1),
            CubeDim::new_1d(CUBE),
            unsafe { BufferArg::from_raw_parts(from.clone(), ELEMENTS) },
            unsafe { BufferArg::from_raw_parts(into.clone(), elements) },
        );
    };
    client
        .capture(|| {
            let (first, second) = (client.empty(BYTES), client.empty(BYTES));
            launch(input, &first, ELEMENTS);
            launch(&first, &second, ELEMENTS);
            let output = client.empty(SMALL_BYTES);
            launch(&second, &output, SMALL_ELEMENTS);
            output
        })
        .expect("capture")
}

/// The outputs of a stream's graphs pack together, apart from the room their temporaries share:
/// each graph adds about its output, not a page of its own. Placing an output merely off the
/// pinned pages would take a fresh page per graph, since every page a recording touches is
/// pinned, and the memory sharing saves would come back one page per graph.
pub fn outputs_pack_apart_from_the_shared_room<R: Runtime>() {
    const GRAPHS: usize = 6;
    let client = R::client(&Default::default());
    StreamId { value: 3_100_006 }.executes(|| {
        let input = filled(&client, 1.0);
        let first = record_small_output(&client, &input);
        let after_first = reserved(&client);
        let rest: Vec<(Graph, Handle)> = (1..GRAPHS)
            .map(|_| record_small_output(&client, &input))
            .collect();
        let added = reserved(&client) - after_first;

        println!(
            "reserved after the first graph {after_first} B, added by {} more: {added} B",
            GRAPHS - 1
        );
        assert!(
            added <= 2 * ((GRAPHS - 1) * SMALL_BYTES) as u64,
            "{added} B for {} outputs of {SMALL_BYTES} B each",
            GRAPHS - 1
        );

        for (graph, _) in core::iter::once(&first).chain(&rest) {
            unsafe { graph.replay() }.expect("replay enqueues");
        }
        for (_, output) in core::iter::once(&first).chain(&rest) {
            assert_eq!(read(&client, output), vec![4.0; SMALL_ELEMENTS]);
        }
    });
}

/// A recorded run that keeps a buffer its planning run let go does not seal: that buffer was
/// placed as a temporary, on room another graph's replay may write.
pub fn a_recording_that_keeps_a_planned_temporary_does_not_seal<R: Runtime>() {
    let client = R::client(&Default::default());
    StreamId { value: 3_100_005 }.executes(|| {
        let input = filled(&client, 0.0);
        let run = || {
            let output = client.empty(BYTES);
            run_chain(&client, &input, &output, 1);
            output
        };
        client.graph_prepare().expect("graph_prepare");
        // Each planning run lets the buffer go before it ends: a temporary.
        drop(run());
        while !client.graph_end_run().expect("graph_end_run") {
            client.graph_start_run().expect("graph_start_run");
            drop(run());
        }
        client.start_capture().expect("start_capture");
        let kept = run();
        assert!(
            client.stop_capture().is_err(),
            "the recording kept what its planning run found to be a temporary"
        );
        drop(kept);
        assert!(!client.is_capturing(), "a refused capture is over");
    });
}

/// What a capture's owner writes between two planning runs, a fresh input say, is not the
/// work's: it survives another graph's replay, where the room the stream's temporaries share
/// would have it overwritten.
pub fn an_input_written_between_runs_survives_another_graphs_replay<R: Runtime>() {
    let client = R::client(&Default::default());
    StreamId { value: 3_100_007 }.executes(|| {
        let (wide_in, wide_out) = (filled(&client, 0.0), client.empty(BYTES));
        let wide = record_chain(&client, &wide_in, &wide_out, 4);

        let (placeholder, narrow_out) = (filled(&client, 0.0), client.empty(BYTES));
        client.graph_prepare().expect("graph_prepare");
        run_chain(&client, &placeholder, &narrow_out, 1);
        client.graph_end_run().expect("graph_end_run");
        // Written between runs, the size of the wide graph's temporaries.
        let input = filled(&client, 10.0);
        while !{
            client.graph_start_run().expect("graph_start_run");
            run_chain(&client, &input, &narrow_out, 1);
            client.graph_end_run().expect("graph_end_run")
        } {}
        client.start_capture().expect("start_capture");
        run_chain(&client, &input, &narrow_out, 1);
        let narrow = client.stop_capture().expect("stop_capture");

        unsafe { wide.replay() }.expect("replay enqueues");
        let input = read(&client, &input);
        assert!(
            input.iter().all(|&value| value == 10.0),
            "the wide graph's replay wrote over the input: it holds {} first",
            input[0]
        );
        unsafe { narrow.replay() }.expect("replay enqueues");
        assert_eq!(read(&client, &narrow_out), vec![12.0; ELEMENTS]);
    });
}

/// Elements of an input a graph reads: 128 KiB of `f32`, past what the small-allocation pool
/// serves and far below a page the temporaries sized.
const INPUT_ELEMENTS: usize = 32 * 1024;

/// Inputs kept for each graph's life, which that graph reads, take no page of their own: past the
/// first graphs, which settle the pools the inputs pack into, the stream's memory grows by less
/// than one page however many more graphs it records. Each input is allocated outside a capture
/// once the graphs before it guard a page the temporaries use: on a new page of the temporaries'
/// size, the graph reading it would pin it in turn, a page per graph.
pub fn inputs_kept_per_graph_take_no_page_of_their_own<R: Runtime>() {
    const SETTLING: usize = 2;
    const GRAPHS: usize = 6;
    let client = R::client(&Default::default());
    StreamId { value: 3_100_010 }.executes(|| {
        let (input, output) = (filled(&client, 0.0), client.empty(BYTES));
        let _first = record_chain(&client, &input, &output, 2);

        let launch = |from: &Handle, into: &Handle| {
            add_one::launch(
                &client,
                CubeCount::Static(INPUT_ELEMENTS as u32 / CUBE, 1, 1),
                CubeDim::new_1d(CUBE),
                unsafe { BufferArg::from_raw_parts(from.clone(), INPUT_ELEMENTS) },
                unsafe { BufferArg::from_raw_parts(into.clone(), INPUT_ELEMENTS) },
            );
        };
        let record = |graph: usize| {
            let input =
                client.create_from_slice(f32::as_bytes(&vec![graph as f32; INPUT_ELEMENTS]));
            let output = client.empty(INPUT_ELEMENTS * core::mem::size_of::<f32>());
            let (recording, ()) = client
                .capture(|| {
                    let temporary = client.empty(BYTES);
                    launch(&input, &temporary);
                    launch(&temporary, &output);
                })
                .expect("capture");
            (recording, input, output)
        };
        let mut recorded: Vec<_> = (0..SETTLING).map(record).collect();
        let settled = reserved(&client);
        recorded.extend((SETTLING..SETTLING + GRAPHS).map(record));
        let grown = reserved(&client) - settled;

        println!(
            "reserved: {settled} B after {SETTLING} graphs, {grown} B more after {GRAPHS} more"
        );
        assert!(
            grown < BYTES as u64,
            "{GRAPHS} graphs whose inputs are 128 KiB took {grown} B more"
        );
        for (graph, (recording, _input, output)) in recorded.iter().enumerate() {
            unsafe { recording.replay() }.expect("replay enqueues");
            let values = f32::from_bytes(&client.read_one(output.clone()).unwrap()).to_vec();
            assert_eq!(
                values,
                vec![graph as f32 + 2.0; INPUT_ELEMENTS],
                "graph {graph}"
            );
        }
    });
}

/// Elements of a small input a graph reads: 4 KiB of `f32`, what the small-allocation pool serves.
const TINY_INPUT_ELEMENTS: usize = 1024;

/// Small inputs kept for each graph's life, and the metadata each graph's launches keep, take no
/// small-allocation page of their own: past the first graphs, the stream's memory grows by less
/// than one such page however many more graphs it records. Each would otherwise be allocated once
/// the graphs before it pinned every page of the small-allocation pool, on a page of its own that
/// the graph using it pins in turn and that never empties: a page per graph.
pub fn small_buffers_kept_per_graph_take_no_page_of_their_own<R: Runtime>() {
    const SMALL_PAGE: u64 = 8 * 1024 * 1024;
    const SETTLING: usize = 2;
    const GRAPHS: usize = 6;
    let client = R::client(&Default::default());
    StreamId { value: 3_100_011 }.executes(|| {
        let launch = |from: &Handle, into: &Handle| {
            add_one::launch(
                &client,
                CubeCount::Static(TINY_INPUT_ELEMENTS as u32 / CUBE, 1, 1),
                CubeDim::new_1d(CUBE),
                unsafe { BufferArg::from_raw_parts(from.clone(), TINY_INPUT_ELEMENTS) },
                unsafe { BufferArg::from_raw_parts(into.clone(), TINY_INPUT_ELEMENTS) },
            );
        };
        let record = |graph: usize| {
            let input =
                client.create_from_slice(f32::as_bytes(&vec![graph as f32; TINY_INPUT_ELEMENTS]));
            let output = client.empty(TINY_INPUT_ELEMENTS * core::mem::size_of::<f32>());
            let (recording, ()) = client
                .capture(|| {
                    let temporary = client.empty(TINY_INPUT_ELEMENTS * core::mem::size_of::<f32>());
                    launch(&input, &temporary);
                    launch(&temporary, &output);
                })
                .expect("capture");
            (recording, input, output)
        };
        let mut recorded: Vec<_> = (0..SETTLING).map(record).collect();
        let settled = reserved(&client);
        recorded.extend((SETTLING..SETTLING + GRAPHS).map(record));
        let grown = reserved(&client) - settled;

        println!(
            "reserved: {settled} B after {SETTLING} graphs, {grown} B more after {GRAPHS} more"
        );
        assert!(
            grown < SMALL_PAGE,
            "{GRAPHS} graphs whose inputs are 4 KiB took {grown} B more"
        );
        for (graph, (recording, _input, output)) in recorded.iter().enumerate() {
            unsafe { recording.replay() }.expect("replay enqueues");
            let values = f32::from_bytes(&client.read_one(output.clone()).unwrap()).to_vec();
            assert_eq!(
                values,
                vec![graph as f32 + 2.0; TINY_INPUT_ELEMENTS],
                "graph {graph}"
            );
        }
    });
}

/// `input + 2` in a buffer the work allocates and hands back: one to a temporary, and one more in
/// place when nothing else holds that temporary, which is then the output, or into a fresh output
/// otherwise, as a framework's elementwise launch decides by [`Handle::can_mut`]. A run that
/// finds the temporary `held` allocates one buffer more, of the output's size, just before it.
fn add_two_in_place_where_free(client: &Client, input: &Handle, held: bool) -> Handle {
    let launch = |from: &Handle, into: &Handle| {
        add_one::launch(
            client,
            CubeCount::Static(ELEMENTS as u32 / CUBE, 1, 1),
            CubeDim::new_1d(CUBE),
            unsafe { BufferArg::from_raw_parts(from.clone(), ELEMENTS) },
            unsafe { BufferArg::from_raw_parts(into.clone(), ELEMENTS) },
        );
    };
    let temporary = client.empty(BYTES);
    launch(input, &temporary);
    let holder = held.then(|| temporary.clone());
    let output = match temporary.can_mut() {
        true => {
            launch(&temporary, &temporary);
            temporary
        }
        false => {
            let fresh = client.empty(BYTES);
            launch(&temporary, &fresh);
            fresh
        }
    };
    drop(holder);
    output
}

/// Record [`add_two_in_place_where_free`] with its temporary held on the runs `held` names: the
/// planning runs settle by their second run, so the recording allocates otherwise than the plan
/// when `held` changes its answer at run 2. That recording is refused, and the retry plans once
/// and records again. Then check that the graph's output, which its work allocated, survives
/// another graph of the stream replaying over the shared room, and holds what the work computes.
fn record_in_place_where_free<R: Runtime>(stream: u64, held: impl Fn(usize) -> bool) {
    let client = R::client(&Default::default());
    StreamId { value: stream }.executes(|| {
        let input = filled(&client, 0.0);
        let mut runs = 0;
        let (graph, output) = client
            .capture(|| {
                let output = add_two_in_place_where_free(&client, &input, held(runs));
                runs += 1;
                output
            })
            .expect("a recording whose temporaries differ from its plan's seals");
        assert_eq!(
            runs, 5,
            "two planning runs, a refused recording, the retry's planning run and its recording"
        );

        let (wide_in, wide_out) = (filled(&client, 0.0), client.empty(BYTES));
        let wide = record_chain(&client, &wide_in, &wide_out, 4);

        client.write(&input, bytes(10.0));
        unsafe { graph.replay() }.expect("replay enqueues");
        unsafe { wide.replay() }.expect("replay enqueues");
        assert_eq!(read(&client, &output), vec![12.0; ELEMENTS]);
        assert_eq!(read(&client, &wide_out), vec![5.0; ELEMENTS]);
    });
}

/// A recording that allocates a temporary just before an output of its size, where its plan
/// wrote that output in place, seals: the temporary takes the output's room first, so the first
/// recording keeps a buffer on the shared room and is refused, and the retry follows it. Its
/// output then survives another graph's replay, and holds what the work computes.
pub fn a_recording_allocating_a_temporary_its_plan_did_not_seals<R: Runtime>() {
    record_in_place_where_free::<R>(3_100_008, |run| run >= 2);
}

/// A recording that writes in place where its plan allocated a temporary and then an output of
/// its size seals: its output first matches the planned temporary, so the first recording keeps
/// a buffer on the shared room and is refused, and the retry follows it. Its output then
/// survives another graph's replay, and holds what the work computes.
pub fn a_recording_skipping_a_temporary_its_plan_made_seals<R: Runtime>() {
    record_in_place_where_free::<R>(3_100_009, |run| run < 2);
}

#[cube(launch)]
fn add_scalar(input: &[f32], output: &mut [f32], value: f32) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS] + value;
    }
}

/// `output = input + value` over [`TINY_INPUT_ELEMENTS`]: the value is part of the launch's info,
/// so a distinct value is a distinct info buffer.
fn launch_add_scalar(client: &Client, input: &Handle, output: &Handle, value: f32) {
    add_scalar::launch(
        client,
        CubeCount::Static(TINY_INPUT_ELEMENTS as u32 / CUBE, 1, 1),
        CubeDim::new_1d(CUBE),
        unsafe { BufferArg::from_raw_parts(input.clone(), TINY_INPUT_ELEMENTS) },
        unsafe { BufferArg::from_raw_parts(output.clone(), TINY_INPUT_ELEMENTS) },
        value,
    );
}

fn tiny(client: &Client, value: f32) -> Handle {
    client.create_from_slice(f32::as_bytes(&vec![value; TINY_INPUT_ELEMENTS]))
}

fn read_tiny(client: &Client, handle: &Handle) -> Vec<f32> {
    let values = f32::from_bytes(&client.read_one(handle.clone()).unwrap()).to_vec();
    assert_eq!(
        values.len(),
        TINY_INPUT_ELEMENTS,
        "the whole buffer should read back"
    );
    values
}

/// The usage of the memory the client's stream's launches read their info from, apart from
/// its tensors'.
fn info_memory(client: &Client) -> Vec<MemoryUsage> {
    client
        .memory_report(MemoryScope::CurrentStream)
        .streams
        .iter()
        .flat_map(|stream| stream.auxiliary.iter())
        .filter(|memory| memory.name == "Launch Info GPU Memory")
        .map(|memory| memory.pools.usage())
        .collect()
}

/// The bytes the client's stream holds for its launches' info, apart from its tensors.
fn info_reserved(client: &Client) -> u64 {
    info_memory(client)
        .iter()
        .map(|usage| usage.reserved_bytes)
        .sum()
}

/// A launch whose info changes on every run of the work — a step counter passed as a scalar —
/// misses in the recording, which no planning run built it for: the recording takes the room
/// the planning runs left for their own misses, allocates nothing, and seals. The replay
/// computes with the value the recording saw.
pub fn an_info_miss_only_the_recording_makes_seals<R: Runtime>() {
    let client = R::client(&Default::default());
    StreamId { value: 3_100_021 }.executes(|| {
        let input = tiny(&client, 1.0);
        let output = client.empty(TINY_INPUT_ELEMENTS * core::mem::size_of::<f32>());
        let mut runs = 0u32;
        let (graph, recorded) = client
            .capture(|| {
                runs += 1;
                // A value no earlier run launched with.
                let value = 100.0 + runs as f32;
                launch_add_scalar(&client, &input, &output, value);
                value
            })
            .expect("a recording whose info misses where its plan's did seals");

        unsafe { graph.replay() }.expect("replay enqueues");
        assert_eq!(
            read_tiny(&client, &output),
            vec![1.0 + recorded; TINY_INPUT_ELEMENTS]
        );
    });
}

/// An info buffer a graph recorded survives what drops every other one: a flood of distinct
/// infos past the cache's bound, then an explicit cleanup. The graph's launch hit a buffer
/// cached before the capture, and the capture pinned it.
pub fn a_graphs_info_survives_cleanup_and_eviction<R: Runtime>() {
    const FLOOD: usize = 5000;
    let client = R::client(&Default::default());
    StreamId { value: 3_100_022 }.executes(|| {
        let input = tiny(&client, 1.0);
        let output = client.empty(TINY_INPUT_ELEMENTS * core::mem::size_of::<f32>());
        // Cached before the capture: a second launch keeps it.
        launch_add_scalar(&client, &input, &output, 3.0);
        launch_add_scalar(&client, &input, &output, 3.0);
        let (graph, ()) = client
            .capture(|| launch_add_scalar(&client, &input, &output, 3.0))
            .expect("capture");

        let scratch = client.empty(TINY_INPUT_ELEMENTS * core::mem::size_of::<f32>());
        let flood = |values: core::ops::Range<usize>| {
            for value in values {
                // Twice each, so every one is kept and the cache evicts.
                launch_add_scalar(&client, &input, &scratch, -(value as f32));
                launch_add_scalar(&client, &input, &scratch, -(value as f32));
            }
        };
        flood(0..FLOOD);
        client.memory_cleanup().expect("no stream records");
        // Infos staged after the cleanup take the slots it freed: the graph's must not be one.
        flood(FLOOD..FLOOD + 100);
        client.write(
            &output,
            Bytes::from_bytes_vec(vec![0; TINY_INPUT_ELEMENTS * 4]),
        );

        unsafe { graph.replay() }.expect("replay enqueues");
        assert_eq!(read_tiny(&client, &output), vec![4.0; TINY_INPUT_ELEMENTS]);
    });
}

/// Graphs whose launches read distinct infos share the info memory's pages: past the first
/// graph, recording more takes no page of info memory, where a page per graph would grow it
/// by a page each.
pub fn graphs_share_info_pages<R: Runtime>() {
    const GRAPHS: usize = 6;
    let client = R::client(&Default::default());
    StreamId { value: 3_100_023 }.executes(|| {
        let input = tiny(&client, 1.0);
        let record = |graph: usize| {
            let output = client.empty(TINY_INPUT_ELEMENTS * core::mem::size_of::<f32>());
            let (recording, ()) = client
                .capture(|| launch_add_scalar(&client, &input, &output, graph as f32))
                .expect("capture");
            (recording, output)
        };
        let mut recorded = vec![record(0)];
        let settled = info_reserved(&client);
        recorded.extend((1..GRAPHS).map(record));
        let grown = info_reserved(&client) - settled;

        assert_eq!(grown, 0, "{GRAPHS} graphs' infos took {grown} B more");
        for (graph, (recording, output)) in recorded.iter().enumerate() {
            unsafe { recording.replay() }.expect("replay enqueues");
            assert_eq!(
                read_tiny(&client, output),
                vec![1.0 + graph as f32; TINY_INPUT_ELEMENTS],
                "graph {graph}"
            );
        }
    });
}

/// Launches cycling over more distinct shapes than the info cache starts with, as a training
/// loop over variable-length batches does, leave the tensor pools as they found them: their
/// infos take slots of the info memory, whose cache grows until it holds the whole cycle.
pub fn a_cycle_of_distinct_shapes_grows_the_info_cache_not_the_tensor_pools<R: Runtime>() {
    /// Distinct shapes of the cycle: past the cache's start capacity and its probation.
    const CYCLE: usize = 1500;
    const PASSES: usize = 5;
    let client = R::client(&Default::default());
    StreamId { value: 3_100_025 }.executes(|| {
        let input = client.create_from_slice(f32::as_bytes(&vec![1.0f32; CYCLE]));
        let output = client.empty(CYCLE * core::mem::size_of::<f32>());
        let launch = |elements: usize| {
            let arg = |handle: &Handle| unsafe {
                TensorArg::from_raw_parts(handle.clone(), [1].into(), [elements].into())
            };
            add_scalar_ranked::launch(
                &client,
                CubeCount::Static(elements.div_ceil(CUBE as usize) as u32, 1, 1),
                CubeDim::new_1d(CUBE),
                arg(&input),
                arg(&output),
                1.0,
            );
        };
        launch(CYCLE);
        cubecl_environment::future::block_on(client.sync()).expect("the first launch runs");
        let tensor_allocations = || -> u64 {
            client
                .memory_report(MemoryScope::CurrentStream)
                .streams
                .iter()
                .map(|stream| stream.pools.usage().allocation_count)
                .sum()
        };
        let before = tensor_allocations();

        for _ in 0..PASSES {
            for elements in 1..=CYCLE {
                launch(elements);
            }
        }
        cubecl_environment::future::block_on(client.sync()).expect("the cycle runs");

        assert_eq!(
            f32::from_bytes(&client.read_one(output.clone()).unwrap()).to_vec(),
            vec![2.0; CYCLE]
        );
        assert_eq!(
            tensor_allocations(),
            before,
            "the launches allocated in the tensor pools"
        );
        let slots: u64 = info_memory(&client)
            .iter()
            .map(|usage| usage.allocation_count)
            .sum();
        assert!(
            slots >= CYCLE as u64,
            "the info cache should have grown to hold the cycle, holds {slots} slots"
        );
    });
}

#[cube(launch)]
fn add_scalar_ranked(input: &Tensor<f32>, output: &mut Tensor<f32>, value: f32) {
    // Read through the shape at a runtime rank, so the launch's info holds every dimension.
    if ABSOLUTE_POS < output.shape(output.rank() - 1) {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS] + value;
    }
}

/// Dimensions of the tensors [`launch_add_scalar_ranked`] reads: every one but the last is 1.
const RANK: usize = 64;

/// `output = input + value` over [`TINY_INPUT_ELEMENTS`], seen as tensors of rank [`RANK`]: the
/// launch's info is about a KiB, so a page of info memory holds few of them.
fn launch_add_scalar_ranked(client: &Client, input: &Handle, output: &Handle, value: f32) {
    let mut shape = vec![1; RANK];
    shape[RANK - 1] = TINY_INPUT_ELEMENTS;
    let mut strides = vec![TINY_INPUT_ELEMENTS; RANK];
    strides[RANK - 1] = 1;
    let arg = |handle: &Handle| unsafe {
        TensorArg::from_raw_parts(handle.clone(), strides.clone().into(), shape.clone().into())
    };
    add_scalar_ranked::launch(
        client,
        CubeCount::Static(TINY_INPUT_ELEMENTS as u32 / CUBE, 1, 1),
        CubeDim::new_1d(CUBE),
        arg(input),
        arg(output),
        value,
    );
}

/// A recording whose launches build more distinct infos than its last planning run did finds
/// no room for them in a window that allocates nothing, and is refused; the capture retries it
/// once, with room made for every info it missed, and the retry seals.
///
/// The work launches `100 × min(run, 3)` fresh scalars on tensors of rank [`RANK`], whose infos
/// take a 2 KiB slot each, 128 to a page: its plan settles after two runs, the second of which
/// leaves room for 200 misses, and the first recording misses 300.
pub fn a_recording_missing_past_its_headroom_seals_on_a_retry<R: Runtime>() {
    const MISSES_PER_RUN: usize = 100;
    let client = R::client(&Default::default());
    StreamId { value: 3_100_024 }.executes(|| {
        let input = tiny(&client, 1.0);
        let output = client.empty(TINY_INPUT_ELEMENTS * core::mem::size_of::<f32>());
        let mut runs = 0usize;
        let (graph, last) = client
            .capture(|| {
                runs += 1;
                let launches = MISSES_PER_RUN * runs.min(3);
                // Values no other run launched with, exact in f32.
                let value = |launch: usize| (runs * 100_000 + launch) as f32;
                for launch in 0..launches {
                    launch_add_scalar_ranked(&client, &input, &output, value(launch));
                }
                value(launches - 1)
            })
            .expect("the retried recording should seal");

        assert_eq!(
            runs, 5,
            "two planning runs, a refused recording, a planning run and the recording that sealed"
        );
        unsafe { graph.replay() }.expect("replay enqueues");
        assert_eq!(
            read_tiny(&client, &output),
            vec![1.0 + last; TINY_INPUT_ELEMENTS]
        );
    });
}

/// A work whose first run allocates more temporaries of its output's size than the runs after
/// it, as a first run building a fused optimization does, seals: the second run keeps its output
/// where the first run's plan placed a temporary, on the shared room, and the recording places it
/// apart, in room the window made before it opened. Its output holds what the work computes.
pub fn a_first_run_with_more_temporaries_than_the_next_seals<R: Runtime>() {
    let client = R::client(&Default::default());
    StreamId { value: 3_100_026 }.executes(|| {
        let input = tiny(&client, 1.0);
        let bytes = TINY_INPUT_ELEMENTS * core::mem::size_of::<f32>();
        let mut runs = 0usize;
        let (graph, output) = client
            .capture(|| {
                runs += 1;
                let temporary_count = if runs == 1 { 3 } else { 1 };
                let held: Vec<Handle> = (0..temporary_count).map(|_| client.empty(bytes)).collect();
                let mut from = &input;
                for temporary in &held {
                    launch_add_scalar(&client, from, temporary, 1.0);
                    from = temporary;
                }
                let output = client.empty(bytes);
                launch_add_scalar(&client, from, &output, 1.0);
                output
            })
            .expect("the recording should seal");

        unsafe { graph.replay() }.expect("the replay should enqueue");
        assert_eq!(read_tiny(&client, &output), vec![3.0; TINY_INPUT_ELEMENTS]);
    });
}
