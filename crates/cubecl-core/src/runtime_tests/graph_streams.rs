//! A graph recorded on one stream that reads memory another stream of its device made.
//!
//! Not part of `testgen_all`: a capture holds its stream for the whole window, so a runtime calls
//! these from its graph tests, one capture at a time.

use crate::{self as cubecl};
use cubecl::prelude::*;
use cubecl_common::stream::StreamId;
use cubecl_runtime::runtime::Runtime;
use cubecl_runtime::server::Handle;
use std::time::{Duration, Instant};

#[cube(launch)]
fn add_one(input: &[f32], output: &mut [f32]) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS] + 1.0;
    }
}

/// Keeps the device busy for `rounds` dependent steps.
#[cube(launch)]
fn add_slowly(input: &[f32], output: &mut [f32], rounds: u32) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = halve_and_add(input[ABSOLUTE_POS], rounds);
    }
}

#[cube]
fn halve_and_add(input: f32, rounds: u32) -> f32 {
    let mut value = input;
    for _ in 0..rounds {
        value = value * 0.5 + input;
    }
    value
}

const ELEMENTS: usize = 4;
/// Some tenths of a second of [`add_slowly`], far longer than planning one launch.
const SLOW_ROUNDS: u32 = 200_000_000;
const LAUNCHES: usize = 10;

/// A graph keeps the memory of another stream its launches read for as long as it lives, and
/// lets it go when it drops: a replay reads it again, and nothing of it is left bound after.
pub fn a_graph_holds_another_streams_input_until_it_drops<R: Runtime>() {
    let client = R::client(&Default::default());
    // Planned on an input of its own, made after the recorded one, so only the recording binds
    // `input` and the recorded run needs no wait on its stream.
    let (input, planning_input) = StreamId { value: 3_200_001 }.executes(|| {
        (
            client.create_from_slice(f32::as_bytes(&[1.0, 2.0, 3.0, 4.0])),
            client.create_from_slice(f32::as_bytes(&[10.0, 20.0, 30.0, 40.0])),
        )
    });

    StreamId { value: 3_200_002 }.executes(|| {
        let output = client.empty(ELEMENTS * core::mem::size_of::<f32>());
        let run = |from: &Handle| {
            for _ in 0..LAUNCHES {
                add_one::launch(
                    &client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(ELEMENTS as u32),
                    unsafe { BufferArg::from_raw_parts(from.clone(), ELEMENTS) },
                    unsafe { BufferArg::from_raw_parts(output.clone(), ELEMENTS) },
                );
            }
        };
        client.graph_prepare().unwrap();
        run(&planning_input);
        client.graph_end_run().unwrap();
        client.start_capture().unwrap();
        run(&input);
        let graph = client.stop_capture().expect("the recording seals");

        unsafe { graph.replay() }.expect("replay enqueues");
        let read = client.read_one(output.clone()).unwrap();
        assert_eq!(f32::from_bytes(&read), &[2.0, 3.0, 4.0, 5.0]);
        assert!(input.memory.is_bound(), "the graph holds the input");

        drop(graph);
        cubecl_common::future::block_on(client.sync()).unwrap();
    });

    let start = Instant::now();
    while input.memory.is_bound() {
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "the input should be released once the graph is gone"
        );
        std::thread::yield_now();
    }
}

/// A recording seals although memory its planning run bound was still waiting to be released when
/// its window was asked for: the wait on this stream's work is over before the window opens.
///
/// Recorded on two streams: HIP shares its few hardware queues between streams, and on the queue
/// of the slow launch the planning run ends only after it, with nothing left to release.
pub fn a_recording_opens_after_its_streams_releases<R: Runtime>() {
    let client = R::client(&Default::default());
    let (input, slow_input) = StreamId { value: 3_200_003 }.executes(|| {
        (
            client.create_from_slice(f32::as_bytes(&[1.0, 2.0, 3.0, 4.0])),
            client.create_from_slice(f32::as_bytes(&[1.0, 2.0, 3.0, 4.0])),
        )
    });
    let output_bytes = ELEMENTS * core::mem::size_of::<f32>();
    let slow = StreamId { value: 3_200_004 };
    let slow_output = slow.executes(|| client.empty(output_bytes));
    let run_slowly = |rounds: u32| {
        add_slowly::launch(
            &client,
            CubeCount::new_single(),
            CubeDim::new_1d(ELEMENTS as u32),
            unsafe { BufferArg::from_raw_parts(slow_input.clone(), ELEMENTS) },
            unsafe { BufferArg::from_raw_parts(slow_output.clone(), ELEMENTS) },
            rounds,
        )
    };
    let run = |output: &Handle| {
        add_one::launch(
            &client,
            CubeCount::new_single(),
            CubeDim::new_1d(ELEMENTS as u32),
            unsafe { BufferArg::from_raw_parts(input.clone(), ELEMENTS) },
            unsafe { BufferArg::from_raw_parts(output.clone(), ELEMENTS) },
        )
    };
    // Compiled first: a compilation would outlast the slow launch.
    slow.executes(|| {
        run_slowly(1);
        client.read_one(slow_output.clone()).unwrap();
    });

    let queued = [3_200_005, 3_200_006].map(|value| {
        let recording = StreamId { value };
        let output = recording.executes(|| {
            let output = client.empty(output_bytes);
            run(&output);
            client.read_one(output.clone()).unwrap();
            output
        });
        // Releases go in order, so this one holds back those of the planning run below.
        slow.executes(|| {
            run_slowly(SLOW_ROUNDS);
            client.flush().unwrap();
        });
        recording.executes(|| {
            client.graph_prepare().unwrap();
            run(&output);
            client.graph_end_run().unwrap();
            let queued = input.memory.is_bound();
            client.start_capture().unwrap();
            // Holds the window open past a release still waiting, which would void the recording.
            let start = Instant::now();
            while input.memory.is_bound() && start.elapsed() < Duration::from_secs(10) {
                std::thread::yield_now();
            }
            run(&output);
            let graph = client.stop_capture().expect("the recording seals");

            unsafe { graph.replay() }.expect("replay enqueues");
            let read = client.read_one(output).unwrap();
            assert_eq!(f32::from_bytes(&read), &[2.0, 3.0, 4.0, 5.0]);
            queued
        })
    });
    assert!(
        queued.contains(&true),
        "a window should have been asked for with a release pending"
    );
}
