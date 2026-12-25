#![cfg(target_os = "linux")]

use cubecl_core::{self as cubecl, prelude::*};
use cubecl_hip::HipRuntime;
use cubecl_server::runtime::Runtime;

#[cube(launch)]
fn increment(input: &[u32], output: &mut [u32]) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS] + 1;
    }
}

#[test]
fn updating_then_replaying_uses_the_new_input_and_topology() {
    let client = HipRuntime::client(&Default::default());
    let inputs = [3u32, 17].map(|v| client.create_from_slice(u32::as_bytes(&[v; 64])));
    let output = client.empty(256);
    let run = |index: usize| {
        increment::launch(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(64),
            // SAFETY: each binding has exactly 64 u32 elements.
            unsafe { BufferArg::from_raw_parts(inputs[index].clone(), 64) },
            unsafe { BufferArg::from_raw_parts(output.clone(), 64) },
        );
    };
    let record = |index, launches| {
        client.graph_prepare().unwrap();
        for _ in 0..launches {
            run(index);
        }
        client.graph_end_run().unwrap();
        client.start_capture().unwrap();
        for _ in 0..launches {
            run(index);
        }
    };
    run(0);
    client.read_one(output.clone()).unwrap();
    record(0, 1);
    let graph = client.stop_capture().unwrap();
    for (index, launches, expected) in [(1, 1, 18), (0, 2, 4)] {
        // SAFETY: all bindings remain live and exclusive to this stream through readback.
        unsafe { graph.replay().unwrap() };
        record(index, launches);
        client.stop_capture_into(&graph).unwrap();
        // Overwrite the planning result before checking the recorded work.
        run(1 - index);
        // SAFETY: all bindings remain live and exclusive to this stream through readback.
        unsafe { graph.replay().unwrap() };
        assert_eq!(
            u32::from_bytes(&client.read_one(output.clone()).unwrap()),
            &[expected; 64]
        );
    }
}
