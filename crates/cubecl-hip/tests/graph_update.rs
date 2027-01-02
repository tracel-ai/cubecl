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
    let outputs = [client.empty(256), client.empty(256)];
    let run = |input_index: usize, output_index: usize| {
        increment::launch(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(64),
            // SAFETY: each binding has exactly 64 u32 elements.
            unsafe { BufferArg::from_raw_parts(inputs[input_index].clone(), 64) },
            unsafe { BufferArg::from_raw_parts(outputs[output_index].clone(), 64) },
        );
    };
    let record = |input_index, launches| {
        client.graph_prepare().unwrap();
        for output_index in 0..launches {
            run(input_index, output_index);
        }
        client.graph_end_run().unwrap();
        client.start_capture().unwrap();
        for output_index in 0..launches {
            run(input_index, output_index);
        }
    };
    run(0, 0);
    client.read_one(outputs[0].clone()).unwrap();
    record(0, 1);
    let graph = client.stop_capture().unwrap();
    for (input_index, launches, expected, overwritten) in [(1, 1, 18u32, 4u32), (0, 2, 4u32, 18u32)]
    {
        // SAFETY: all bindings remain live and exclusive to this stream through readback.
        unsafe { graph.replay().unwrap() };
        record(input_index, launches);
        client.stop_capture_into(&graph).unwrap();
        // Overwrite every output buffer before checking the recorded work.
        for output_index in 0..outputs.len() {
            run(1 - input_index, output_index);
        }
        // SAFETY: all bindings remain live and exclusive to this stream through readback.
        unsafe { graph.replay().unwrap() };
        for (output_index, output) in outputs.iter().enumerate() {
            let expected_value = if output_index < launches {
                expected
            } else {
                overwritten
            };
            assert_eq!(
                u32::from_bytes(&client.read_one(output.clone()).unwrap()),
                &[expected_value; 64],
                "input={input_index}, launches={launches}, output={output_index}"
            );
        }
    }
}
