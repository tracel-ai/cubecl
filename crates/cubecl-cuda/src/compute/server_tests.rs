//! Medium tests exercising CUDA server error paths against the live device and environment.

use crate::CudaRuntime;
use cubecl_core as cubecl;
use cubecl_core::prelude::*;
use cubecl_server::runtime::Runtime;
use std::sync::Mutex;

static CAPTURE_LOCK: Mutex<()> = Mutex::new(());

#[cube(launch)]
fn add_one(input: &[f32], output: &mut [f32]) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS] + 1.0;
    }
}

/// A refused capture releases any modules retained on the capturing stream so a subsequent
/// environment switch and cleanup can unload them and run cleanly.
#[test]
fn cuda_graph_refused_capture_releases_capturing_modules_and_allows_unload() {
    struct RestoreEnv(std::sync::Arc<str>);
    impl Drop for RestoreEnv {
        fn drop(&mut self) {
            cubecl_environment::environment::activate(&self.0);
        }
    }

    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _restore = RestoreEnv(cubecl_environment::environment::active());
    let client = CudaRuntime::client(&Default::default());

    let n = 4usize;
    let input = client.create_from_slice(f32::as_bytes(&[1.0, 2.0, 3.0, 4.0]));
    let output = client.empty(n * core::mem::size_of::<f32>());

    let launch_add = |client: &Client| {
        add_one::launch(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new(client, n),
            // SAFETY: `input` and `output` hold `n` elements of `f32`.
            unsafe { BufferArg::from_raw_parts(input.clone(), n) },
            // SAFETY: `input` and `output` hold `n` elements of `f32`.
            unsafe { BufferArg::from_raw_parts(output.clone(), n) },
        );
    };

    client.graph_prepare().expect("graph_prepare");
    launch_add(&client);
    client.graph_end_run().expect("graph_end_run");
    client.start_capture().expect("start_capture");
    launch_add(&client);
    // Force pool growth mid-capture so `stop_capture` refuses the graph.
    let grown = client.empty(3_145_741);
    assert!(
        client.stop_capture().is_err(),
        "capture growing the pool should be refused"
    );
    drop(grown);

    // Switch environment and clean up; the refused capture must not keep the device stuck
    // thinking a capture is still active or pin the old module.
    cubecl_environment::environment::activate("cuda-graph-refused-capture-module-test");
    client
        .memory_cleanup()
        .expect("memory_cleanup should succeed after refused capture");

    launch_add(&client);
    let out = client.read_one(output).unwrap();
    assert_eq!(f32::from_bytes(&out), &[2.0, 3.0, 4.0, 5.0]);
}
