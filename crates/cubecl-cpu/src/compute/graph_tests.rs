//! Failure, refusal, and lifecycle-error tests for CPU graph capture.
//!
//! Runs on a dedicated test-only [`GraphTestDevice`] / [`GraphTestRuntime`] so capture windows in
//! `--lib` never share a `CpuServer` or stream pool with parallel `testgen_all!` tests on
//! [`CpuDevice`](crate::CpuDevice). Serialized internally through `CAPTURE_LOCK`.

use std::sync::Mutex;

use cubecl_common::bytes::Bytes;
use cubecl_common::device::{Device, DeviceId};
use cubecl_core as cubecl;
use cubecl_core::ir::TargetProperties;
use cubecl_core::prelude::*;
use cubecl_core::runtime_tests::{capture_status, graph_sharing};
use cubecl_core::server::Handle;
use cubecl_core::zspace::{Shape, Strides};
use cubecl_environment::stream::StreamId;
use cubecl_server::config::{CubeClRuntimeConfig, RuntimeConfig};
use cubecl_server::runtime::Runtime;

use crate::{CpuRuntime, compute::server::CpuServer};

/// Dedicated device id keeping `--lib` graph-capture tests isolated from `CpuDevice` (`0, 0`).
#[derive(Clone, PartialEq, Eq, Default, Hash, Debug)]
struct GraphTestDevice;

impl Device for GraphTestDevice {
    fn from_id(_device_id: DeviceId) -> Self {
        Self
    }

    fn to_id(&self) -> DeviceId {
        DeviceId::new(0x4752, 0)
    }
}

/// Test-only runtime backed by [`CpuServer`] on [`GraphTestDevice`].
#[derive(Debug, Clone)]
struct GraphTestRuntime;

impl Runtime for GraphTestRuntime {
    type Server = CpuServer;
    type Device = GraphTestDevice;

    fn can_read_tensor(shape: &Shape, strides: &Strides) -> bool {
        CpuRuntime::can_read_tensor(shape, strides)
    }

    fn target_properties() -> TargetProperties {
        CpuRuntime::target_properties()
    }

    fn enumerate_devices(_: u16) -> Vec<DeviceId> {
        vec![GraphTestDevice.to_id()]
    }
}

static CAPTURE_LOCK: Mutex<()> = Mutex::new(());

fn graph_client() -> Client {
    GraphTestRuntime::client(&GraphTestDevice)
}

/// Two logical streams that fold onto one pooled stream (`id % max_stream_count`).
fn sharing_one_pooled_stream(seed: u64) -> (StreamId, StreamId) {
    let max_stream_count = CubeClRuntimeConfig::get().streaming.max_stream_count as u64;
    (
        StreamId { value: seed },
        StreamId {
            value: seed + max_stream_count,
        },
    )
}

#[cube(launch)]
fn add_one(input: &[f32], output: &mut [f32]) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS] + 1.0;
    }
}

/// A kernel the compiler refuses, for tainting a buffer or failing mid-capture on demand.
#[cube(launch_unchecked)]
fn poisoned(out: &mut [f32], #[comptime] reason: String) {
    push_validation_error(reason);
    out[0] = 1f32;
}

fn launch_add_one(client: &Client, input: &Handle, output: &Handle) {
    const N: usize = 4;
    add_one::launch(
        client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new(client, N),
        unsafe { BufferArg::from_raw_parts(input.clone(), N) },
        unsafe { BufferArg::from_raw_parts(output.clone(), N) },
    );
}

fn input_and_output(client: &Client) -> (Handle, Handle) {
    (
        client.create_from_slice(f32::as_bytes(&[1.0, 2.0, 3.0, 4.0])),
        client.empty(4 * core::mem::size_of::<f32>()),
    )
}

fn begin_recorded_add_one(client: &Client, input: &Handle, output: &Handle) {
    client
        .graph_prepare()
        .expect("graph_prepare should succeed");
    launch_add_one(client, input, output);
    client
        .graph_end_run()
        .expect("graph_end_run should succeed");
    client
        .start_capture()
        .expect("start_capture should succeed");
    launch_add_one(client, input, output);
}

fn assert_refused_while_recording_without_dooming(
    action: impl FnOnce(&Client, &Handle) -> bool,
    description: &str,
) {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = graph_client();
    let (input, output) = input_and_output(&client);

    begin_recorded_add_one(&client, &input, &output);
    assert!(action(&client, &output), "{description}");

    let graph = client.stop_capture().expect("stop_capture should succeed");
    unsafe { graph.replay() }.expect("replay should enqueue");
    let out = client.read_one(output).unwrap();
    assert_eq!(f32::from_bytes(&out), &[2.0, 3.0, 4.0, 5.0]);
}

#[test]
fn start_capture_without_prepare_is_rejected() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = graph_client();

    assert!(
        client.start_capture().is_err(),
        "start_capture without graph_prepare should be rejected"
    );
}

#[test]
fn stop_capture_without_recording_is_rejected() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = graph_client();

    assert!(
        client.stop_capture().is_err(),
        "stop_capture without a recording capture should be rejected"
    );
}

#[test]
fn second_graph_prepare_while_prepared_is_rejected() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = graph_client();

    client
        .graph_prepare()
        .expect("graph_prepare should succeed");
    assert!(
        client.graph_prepare().is_err(),
        "a second graph_prepare on a prepared stream should be rejected"
    );
    // Clean up the prepared capture so later tests start idle.
    let _ = client.stop_capture();
}

#[test]
fn start_capture_without_end_run_is_rejected_and_leaves_stream_usable() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = graph_client();

    client
        .graph_prepare()
        .expect("graph_prepare should succeed");
    assert!(
        client.start_capture().is_err(),
        "start_capture without graph_end_run should be rejected"
    );

    // The refused start_capture abandoned the prepared capture, leaving the stream usable again.
    let (input, output) = input_and_output(&client);
    begin_recorded_add_one(&client, &input, &output);
    let graph = client.stop_capture().expect("stop_capture should succeed");
    unsafe { graph.replay() }.expect("replay should enqueue");
    let out = client.read_one(output).unwrap();
    assert_eq!(f32::from_bytes(&out), &[2.0, 3.0, 4.0, 5.0]);
}

#[test]
fn start_capture_after_sealed_capture_is_rejected() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = graph_client();
    let (input, output) = input_and_output(&client);

    let (_graph, ()) = client
        .capture(|| launch_add_one(&client, &input, &output))
        .expect("initial capture should succeed");

    // A sealed capture retains its plan for retries, yet `start_capture` without a fresh
    // `graph_prepare` must be refused without touching state.
    assert!(
        client.start_capture().is_err(),
        "start_capture from idle after a sealed capture should be rejected"
    );
}

#[test]
fn neighbour_start_capture_is_rejected_without_hijacking_owner() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = graph_client();
    let (owner, neighbour) = sharing_one_pooled_stream(5_050_001);
    let (input, output) = owner.executes(|| input_and_output(&client));

    owner.executes(|| {
        client
            .graph_prepare()
            .expect("graph_prepare should succeed");
        launch_add_one(&client, &input, &output);
        client
            .graph_end_run()
            .expect("graph_end_run should succeed");
    });

    assert!(
        neighbour.executes(|| client.start_capture()).is_err(),
        "a neighbour stream should not open a capture prepared by the owner"
    );

    // The owner's prepared capture was not hijacked or aborted; it still records and replays.
    let graph = owner.executes(|| {
        client
            .start_capture()
            .expect("owner start_capture should succeed after neighbour refusal");
        launch_add_one(&client, &input, &output);
        client.stop_capture().expect("stop_capture should succeed")
    });
    owner.executes(|| {
        unsafe { graph.replay() }.expect("replay should enqueue");
        let out = client.read_one(output).unwrap();
        assert_eq!(f32::from_bytes(&out), &[2.0, 3.0, 4.0, 5.0]);
    });
}

#[test]
fn mid_capture_allocation_is_rejected() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = graph_client();
    let (input, output) = input_and_output(&client);

    begin_recorded_add_one(&client, &input, &output);

    // An odd size never allocated before forces a page update that is forbidden while recording.
    const UNPOOLED_BYTES: usize = 3_145_733;
    let grown = client.empty(UNPOOLED_BYTES);
    // Binding the unbound handle inside the recording must fail cleanly rather than panicking.
    add_one::launch(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new(&client, 4),
        unsafe { BufferArg::from_raw_parts(input.clone(), 4) },
        unsafe { BufferArg::from_raw_parts(grown.clone(), 4) },
    );

    assert!(
        client.stop_capture().is_err(),
        "a capture that needed a fresh page should not seal"
    );
    drop(grown);
}

#[test]
fn read_is_refused_while_recording() {
    assert_refused_while_recording_without_dooming(
        |client, output| client.read_one(output.clone()).is_err(),
        "read inside a capture window should be refused",
    );
}

#[test]
fn sync_is_refused_while_recording() {
    assert_refused_while_recording_without_dooming(
        |client, _| cubecl_environment::future::block_on(client.sync()).is_err(),
        "sync inside a capture window should be refused",
    );
}

#[test]
fn profile_is_refused_while_recording() {
    assert_refused_while_recording_without_dooming(
        |client, _| client.profile(|| (), "while-recording").is_err(),
        "profile inside a capture window should be refused",
    );
}

#[test]
fn end_profile_is_refused_while_recording() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = graph_client();
    let (input, output) = input_and_output(&client);

    client
        .graph_prepare()
        .expect("graph_prepare should succeed");
    launch_add_one(&client, &input, &output);
    client
        .graph_end_run()
        .expect("graph_end_run should succeed");

    let profiled = client.profile(
        || {
            client
                .start_capture()
                .expect("start_capture should succeed");
            launch_add_one(&client, &input, &output);
        },
        "end-while-recording",
    );
    assert!(
        profiled.is_err(),
        "end_profile inside a capture window should be refused"
    );

    let graph = client.stop_capture().expect("stop_capture should succeed");
    unsafe { graph.replay() }.expect("replay should enqueue");
    let out = client.read_one(output).unwrap();
    assert_eq!(f32::from_bytes(&out), &[2.0, 3.0, 4.0, 5.0]);
}

#[test]
fn memory_cleanup_is_refused_while_recording() {
    assert_refused_while_recording_without_dooming(
        |client, _| client.memory_cleanup().is_err(),
        "memory_cleanup while a stream records should be refused",
    );
}

#[test]
fn tainted_input_dooms_capture() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = graph_client();
    let (input, output) = input_and_output(&client);

    unsafe {
        poisoned::launch_unchecked(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new(&client, 4),
            BufferArg::from_raw_parts(input.clone(), 4),
            "cpu-doomed-window".to_string(),
        )
    };
    let _ = client.flush();

    client
        .graph_prepare()
        .expect("graph_prepare should succeed");
    client
        .graph_end_run()
        .expect("graph_end_run should succeed");
    client
        .start_capture()
        .expect("start_capture should succeed");
    launch_add_one(&client, &input, &output);

    let err = client
        .stop_capture()
        .expect_err("a capture with a skipped launch should not seal")
        .to_string();
    assert!(
        err.contains("missing an operation"),
        "expected refusal to name the missing operation, got: {err}"
    );
}

#[test]
fn launch_failing_compilation_in_window_dooms_capture() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = graph_client();
    let output = client.empty(4 * core::mem::size_of::<f32>());

    client
        .graph_prepare()
        .expect("graph_prepare should succeed");
    client
        .graph_end_run()
        .expect("graph_end_run should succeed");
    client
        .start_capture()
        .expect("start_capture should succeed");
    unsafe {
        poisoned::launch_unchecked(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new(&client, 4),
            BufferArg::from_raw_parts(output.clone(), 4),
            "cpu-failed-in-window".to_string(),
        )
    };

    let err = client
        .stop_capture()
        .expect_err("a capture with a failed launch should not seal")
        .to_string();
    assert!(
        err.contains("missing an operation"),
        "expected refusal to name the missing operation, got: {err}"
    );
    client
        .read_one(output)
        .expect_err("reading an output a failed launch left unwritten should fail");
}

#[test]
fn refused_capture_taints_recorded_outputs() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = graph_client();
    let capturing = StreamId { value: 5_000_001 };
    let reader = StreamId { value: 5_000_002 };

    let (input, output, bad_target) = capturing.executes(|| {
        let (input, output) = input_and_output(&client);
        (input, output, client.empty(4 * core::mem::size_of::<f32>()))
    });

    capturing.executes(|| {
        begin_recorded_add_one(&client, &input, &output);
        // Oversized write fails inside the window, dooming the capture.
        client.write(&bad_target, Bytes::from_bytes_vec(vec![0u8; 64]));
    });

    assert!(
        capturing.executes(|| client.stop_capture()).is_err(),
        "a capture with a failing write should be rejected"
    );

    assert!(
        reader.executes(|| client.read_one(output.clone())).is_err(),
        "recorded outputs of a refused capture should fail reads from other streams"
    );

    let out = capturing.executes(|| {
        launch_add_one(&client, &input, &output);
        client.read_one(output.clone()).unwrap()
    });
    assert_eq!(f32::from_bytes(&out), &[2.0, 3.0, 4.0, 5.0]);
    let out = reader.executes(|| client.read_one(output.clone()).unwrap());
    assert_eq!(f32::from_bytes(&out), &[2.0, 3.0, 4.0, 5.0]);
}

#[test]
fn capture_is_sealed_only_by_owning_logical_stream() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = graph_client();
    let (owner, neighbour) = sharing_one_pooled_stream(5_100_001);
    let (input, output) = owner.executes(|| input_and_output(&client));

    owner.executes(|| begin_recorded_add_one(&client, &input, &output));

    let refused = neighbour
        .executes(|| client.stop_capture())
        .expect_err("a neighbour stream should not seal the owner's window")
        .to_string();
    assert!(
        refused.contains("the capture belongs to logical stream"),
        "expected abandoned-owner message, got: {refused}"
    );

    assert!(
        owner.executes(|| client.stop_capture()).is_err(),
        "the abandoned window should no longer be recording"
    );

    let out = owner.executes(|| {
        launch_add_one(&client, &input, &output);
        client.read_one(output.clone()).unwrap()
    });
    assert_eq!(f32::from_bytes(&out), &[2.0, 3.0, 4.0, 5.0]);
}

#[test]
fn neighbour_write_is_refused_without_dooming_owner() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = graph_client();
    let (owner, neighbour) = sharing_one_pooled_stream(5_200_001);
    let reader = StreamId { value: 5_200_999 };

    let (owner_in, owner_out) = owner.executes(|| input_and_output(&client));
    let (nbr_in, _) = reader.executes(|| input_and_output(&client));

    owner.executes(|| begin_recorded_add_one(&client, &owner_in, &owner_out));

    neighbour.executes(|| {
        client.write(
            &nbr_in,
            Bytes::from_bytes_vec(f32::as_bytes(&[9.0, 9.0, 9.0, 9.0]).to_vec()),
        );
    });

    assert!(
        reader.executes(|| client.read_one(nbr_in.clone())).is_err(),
        "neighbour's refused write should taint its destination"
    );

    let graph = owner
        .executes(|| client.stop_capture())
        .expect("neighbour write refusal should not doom the owner's capture");
    owner.executes(|| {
        unsafe { graph.replay() }.expect("replay should enqueue");
        let out = client.read_one(owner_out.clone()).unwrap();
        assert_eq!(f32::from_bytes(&out), &[2.0, 3.0, 4.0, 5.0]);
    });
}

#[test]
fn neighbour_launch_is_refused_without_dooming_owner() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = graph_client();
    let (owner, neighbour) = sharing_one_pooled_stream(5_250_001);
    let reader = StreamId { value: 5_250_999 };

    let (owner_in, owner_out) = owner.executes(|| input_and_output(&client));
    let (_, nbr_out) = reader.executes(|| input_and_output(&client));

    owner.executes(|| begin_recorded_add_one(&client, &owner_in, &owner_out));

    neighbour.executes(|| launch_add_one(&client, &owner_in, &nbr_out));

    assert!(
        reader
            .executes(|| client.read_one(nbr_out.clone()))
            .is_err(),
        "neighbour's refused launch should taint its output"
    );

    let graph = owner
        .executes(|| client.stop_capture())
        .expect("neighbour launch refusal should not doom the owner's capture");
    owner.executes(|| {
        unsafe { graph.replay() }.expect("replay should enqueue");
        let out = client.read_one(owner_out.clone()).unwrap();
        assert_eq!(f32::from_bytes(&out), &[2.0, 3.0, 4.0, 5.0]);
    });
}

#[test]
fn replay_while_recording_fails_taints_and_recovers() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = graph_client();
    let (input, output) = input_and_output(&client);

    let (graph, ()) = client
        .capture(|| launch_add_one(&client, &input, &output))
        .expect("initial capture should succeed");

    client
        .graph_prepare()
        .expect("graph_prepare should succeed");
    client
        .graph_end_run()
        .expect("graph_end_run should succeed");
    client
        .start_capture()
        .expect("start_capture should succeed");
    unsafe { graph.replay() }.expect_err("replay inside a recording window should fail");
    let _ = client.stop_capture();

    client
        .read_one(output.clone())
        .expect_err("failed replay should leave the graph's outputs tainted");

    unsafe { graph.replay() }.expect("replay outside recording should succeed");
    let out = client
        .read_one(output)
        .expect("succeeding replay should settle the write set");
    assert_eq!(f32::from_bytes(&out), &[2.0, 3.0, 4.0, 5.0]);
}

#[test]
fn recording_keeping_planned_temporary_does_not_seal() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_sharing::a_recording_that_keeps_a_planned_temporary_does_not_seal::<GraphTestRuntime>();
}

#[test]
fn prepared_capture_ends_at_stop_capture() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    capture_status::a_prepared_capture_ends_at_stop_capture::<GraphTestRuntime>();
}

#[test]
fn work_that_panics_leaves_no_capture() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    capture_status::a_work_that_panics_leaves_no_capture::<GraphTestRuntime>();
}
