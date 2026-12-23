#![cfg(any(target_os = "linux", target_os = "windows"))]

//! Validates HIP graph capture/replay on the actual device.

use cubecl_common::bytes::Bytes;
use cubecl_core as cubecl;
use cubecl_core::prelude::*;
use cubecl_core::runtime_tests::{capture_status, graph_sharing, graph_streams};
use cubecl_core::server::Handle;
use cubecl_environment::stream::StreamId;
use cubecl_hip::HipRuntime;
use cubecl_server::client::Graph;
use cubecl_server::runtime::Runtime;
use cubecl_server::storage::{HOST_MEMORY_ALIGNMENT_BYTES, HostRange};
use std::sync::{Arc, Mutex};

/// Graph capture holds the one cached client's stream for its whole window,
/// so two captures must not overlap — exactly one
/// capture at a time per device, as in real use. Serialize the tests instead
/// of relying on `--test-threads 1`.
static CAPTURE_LOCK: Mutex<()> = Mutex::new(());

#[cube(launch)]
fn add_one(input: &[f32], output: &mut [f32]) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS] + 1.0;
    }
}

#[cube(launch)]
fn mul_two(input: &[f32], output: &mut [f32]) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS] * 2.0;
    }
}

/// Capture a single kernel launch into a graph, replay it, and check the
/// output — the end-to-end proof that hardware graph capture works on this GPU.
#[test]
fn hip_graph_capture_replay() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = HipRuntime::client(&Default::default());

    let n = 4usize;
    let input = client.create_from_slice(f32::as_bytes(&[1.0, 2.0, 3.0, 4.0]));
    let output = client.empty(n * core::mem::size_of::<f32>());

    let launch = |client: &Client| {
        add_one::launch(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new(client, n),
            unsafe { BufferArg::from_raw_parts(input.clone(), n) },
            unsafe { BufferArg::from_raw_parts(output.clone(), n) },
        );
    };

    // Plan the launch (compiled, discarded), then record it into a graph
    // instead of executing it.
    let (graph, ()) = client.capture(|| launch(&client)).expect("capture");

    // Replay executes the recorded launch; the output is input + 1.
    unsafe { graph.replay() }.expect("replay enqueues");
    let out = client.read_one(output.clone()).unwrap();
    assert_eq!(f32::from_bytes(&out), &[2.0, 3.0, 4.0, 5.0]);

    // Replaying again re-runs it deterministically.
    unsafe { graph.replay() }.expect("replay enqueues");
    let out = client.read_one(output).unwrap();
    assert_eq!(f32::from_bytes(&out), &[2.0, 3.0, 4.0, 5.0]);
}

/// Capturing a window that enqueues no device work seals and replays as a no-op
/// without querying `hipGraphGetNodes` with an empty buffer or instantiating an
/// empty driver executable.
#[test]
fn hip_graph_empty_capture_replay() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    capture_status::an_empty_capture_seals_and_replays::<HipRuntime>();
}

/// A capture window that has to grow the memory pool must be REJECTED, not handed back.
///
/// A stream-ordered allocation issued while recording is captured as a memory node, and a graph
/// holding an allocation node it never frees cannot be relaunched: the first launch succeeds and
/// every later one fails. Nothing else catches this — instantiation succeeds, and the graph
/// upload does not inspect memory nodes — so a caller that trusted `stop_capture` would only
/// discover it on its second replay, far from the cause. So nothing is allocated while recording:
/// the planning run leaves the pools able to serve the recorded run, and this forces the case where
/// it does not by asking for a size the pools have never seen inside the window.
#[test]
fn hip_graph_capture_growing_the_pool_is_rejected() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = HipRuntime::client(&Default::default());

    let n = 4usize;
    let input = client.create_from_slice(f32::as_bytes(&[1.0, 2.0, 3.0, 4.0]));
    let output = client.empty(n * core::mem::size_of::<f32>());

    let launch = |client: &Client| {
        add_one::launch(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new(client, n),
            unsafe { BufferArg::from_raw_parts(input.clone(), n) },
            unsafe { BufferArg::from_raw_parts(output.clone(), n) },
        );
    };

    client.graph_prepare().expect("graph_prepare");
    launch(&client);
    client.graph_end_run().expect("graph_end_run");
    client.start_capture().expect("start_capture");
    launch(&client);
    // Force the pool to grow mid-capture: this deliberately odd size has never been allocated on
    // this client, so no free slice fits it and the storage must reach the device allocator.
    let grown = client.empty(3_145_733);
    let rejected = client.stop_capture();

    assert!(
        rejected.is_err(),
        "a capture that grew the pool recorded a memory node and is not relaunchable, so \
         stop_capture must reject it rather than return a graph that fails on its second replay"
    );

    drop(grown);
}

/// The input-rewrite path: a captured graph reads its input buffer at replay
/// time, so writing new bytes into that same buffer (same device pointer) and
/// replaying must produce output for the new input. This is how a decode loop
/// feeds the next token into a captured step without re-capturing.
#[test]
fn hip_graph_input_rewrite() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = HipRuntime::client(&Default::default());
    let n = 4usize;
    let input = client.create_from_slice(f32::as_bytes(&[1.0, 2.0, 3.0, 4.0]));
    let output = client.empty(n * core::mem::size_of::<f32>());

    let launch = |client: &Client| {
        add_one::launch(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new(client, n),
            unsafe { BufferArg::from_raw_parts(input.clone(), n) },
            unsafe { BufferArg::from_raw_parts(output.clone(), n) },
        );
    };

    let (graph, ()) = client.capture(|| launch(&client)).expect("capture");

    unsafe { graph.replay() }.expect("replay enqueues");
    let out = client.read_one(output.clone()).unwrap();
    assert_eq!(f32::from_bytes(&out), &[2.0, 3.0, 4.0, 5.0]);

    // Write new inputs into the captured buffer (same pointer), replay: the
    // output must reflect the new input, not the captured-time values.
    client.write(
        &input,
        Bytes::from_bytes_vec(f32::as_bytes(&[10.0, 20.0, 30.0, 40.0]).to_vec()),
    );
    unsafe { graph.replay() }.expect("replay enqueues");
    let out = client.read_one(output).unwrap();
    assert_eq!(f32::from_bytes(&out), &[11.0, 21.0, 31.0, 41.0]);
}

/// The lifecycle risk: a captured graph holds raw device pointers the memory
/// pool cannot see. Its **intermediate** buffer (`tmp`) is allocated during
/// capture; when its handle drops, does the pool reclaim that memory and hand
/// it to a later allocation, corrupting a replay?
///
/// Computes `(input + 1) * 2` as two kernels through `tmp`, drops `tmp`,
/// reallocates sentinel buffers over its freed slice, then replays.
///
/// The graph's own output stays correct (its first kernel rewrites `tmp`
/// before the second reads it — write-before-read), and because `end_capture`
/// guards every page the recording touched, a later allocation can no longer
/// reuse `tmp`'s slice, so replay does **not** clobber the sentinels. This is
/// the acceptance test for that guard.
#[test]
fn hip_graph_intermediate_recycling() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = HipRuntime::client(&Default::default());
    let n = 4usize;
    let bytes = n * core::mem::size_of::<f32>();
    let input = client.create_from_slice(f32::as_bytes(&[1.0, 2.0, 3.0, 4.0]));
    let output = client.empty(bytes);

    let run = |client: &Client, tmp: &Handle| {
        add_one::launch(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new(client, n),
            unsafe { BufferArg::from_raw_parts(input.clone(), n) },
            unsafe { BufferArg::from_raw_parts(tmp.clone(), n) },
        );
        mul_two::launch(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new(client, n),
            unsafe { BufferArg::from_raw_parts(tmp.clone(), n) },
            unsafe { BufferArg::from_raw_parts(output.clone(), n) },
        );
    };

    // Capture the two-kernel computation. `tmp` is its temporary: allocated
    // and dropped by every run, so the recorded run reuses the slice the
    // planning runs left. The graph still references its pointer, but the pool
    // now thinks the slice is free — so reallocate over it with sentinels.
    let (graph, ()) = client
        .capture(|| {
            let tmp = client.empty(bytes);
            run(&client, &tmp);
        })
        .expect("capture");
    let sentinels: Vec<Handle> = (0..8)
        .map(|_| client.create_from_slice(f32::as_bytes(&[999.0; 4])))
        .collect();

    // Replay. The graph's own OUTPUT is correct regardless: its first kernel
    // rewrites `tmp` before the second reads it (write-before-read), so
    // external reuse cannot corrupt the graph's result.
    unsafe { graph.replay() }.expect("replay enqueues");
    let out_bytes = client.read_one(output).unwrap();
    let out = f32::from_bytes(&out_bytes);
    println!("graph output: {out:?} (want [4, 6, 8, 10])");
    assert_eq!(out, &[4.0, 6.0, 8.0, 10.0], "graph output corrupted");

    // The real hazard is the other direction: if a sentinel was placed on the
    // graph's freed `tmp` slice, the replay's first kernel WROTE `input + 1`
    // into it — clobbering the sentinel. If any sentinel now reads `[2,3,4,5]`
    // instead of `[999,999,999,999]`, replay corrupted live external memory.
    let clobbered = sentinels.iter().any(|h| {
        let bytes = client.read_one(h.clone()).unwrap();
        f32::from_bytes(&bytes) == [2.0, 3.0, 4.0, 5.0]
    });
    println!("a sentinel buffer was clobbered by replay: {clobbered}");
    assert!(
        !clobbered,
        "replay wrote into a live external buffer that reused the graph's \
         intermediate slice — buffer retention failed to pin it"
    );
}

#[cube(launch)]
fn add_one_tensor(input: &Tensor<f32>, output: &mut Tensor<f32>) {
    if ABSOLUTE_POS < input.shape(0) {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS] + 1.0;
    }
}

/// Decode-shaped stress: capture a window of many launches (well past the
/// drop-queue flush threshold of 64 pushes, so the deferred-flush/staging-priming
/// path is exercised) of a `Tensor` kernel that reads `shape(0)`, forcing
/// every launch through the dynamic-metadata staging + info-cache path. Then
/// verify the recorded pass did not execute, two replays re-run it exactly,
/// and an in-place input rewrite feeds the next replay.
#[test]
fn hip_graph_many_launches_dynamic_metadata() {
    const N: usize = 64; // elements per tensor; one 64-thread block covers them
    const PASS_LAUNCHES: usize = 150; // > 2x the drop-queue flush threshold

    // One pass: ping-pong `dst = src + 1` between `a` and `b`. The identical
    // sequence is planned (discarded) and then recorded.
    fn run_pass(client: &Client, a: &Handle, b: &Handle) {
        for i in 0..PASS_LAUNCHES {
            let (src, dst) = if i % 2 == 0 { (a, b) } else { (b, a) };
            add_one_tensor::launch(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(N as u32),
                // SAFETY: `src`/`dst` are contiguous rank-1 buffers of exactly
                // `N` f32 elements, matching the declared shape and strides.
                unsafe { TensorArg::from_raw_parts(src.clone(), [1].into(), [N].into()) },
                unsafe { TensorArg::from_raw_parts(dst.clone(), [1].into(), [N].into()) },
            );
        }
    }

    // What `a` and `b` hold after `passes` executed passes from equal starts.
    fn simulate(start: f32, passes: usize) -> (Vec<f32>, Vec<f32>) {
        let (mut a, mut b) = (vec![start; N], vec![start; N]);
        for _ in 0..passes {
            for i in 0..PASS_LAUNCHES {
                if i % 2 == 0 {
                    for j in 0..N {
                        b[j] = a[j] + 1.0;
                    }
                } else {
                    for j in 0..N {
                        a[j] = b[j] + 1.0;
                    }
                }
            }
        }
        (a, b)
    }

    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = HipRuntime::client(&Default::default());

    let a = client.create_from_slice(f32::as_bytes(&vec![0.0f32; N]));
    let b = client.create_from_slice(f32::as_bytes(&vec![0.0f32; N]));

    // Plan and record the pass; neither the planning runs nor the recorded
    // run execute it.
    let (graph, ()) = client
        .capture(|| run_pass(&client, &a, &b))
        .expect("capture");

    // 2 replays = 2 executed passes.
    unsafe { graph.replay() }.expect("replay enqueues");
    unsafe { graph.replay() }.expect("replay enqueues");
    let (exp_a, exp_b) = simulate(0.0, 2);
    assert_eq!(
        f32::from_bytes(&client.read_one(a.clone()).unwrap()),
        &exp_a[..]
    );
    assert_eq!(
        f32::from_bytes(&client.read_one(b.clone()).unwrap()),
        &exp_b[..]
    );

    // In-place input rewrite (the decode-loop pattern), then one more replay:
    // the graph must compute from the new values.
    let fresh = f32::as_bytes(&[100.0f32; N]).to_vec();
    client.write(&a, Bytes::from_bytes_vec(fresh.clone()));
    client.write(&b, Bytes::from_bytes_vec(fresh));
    unsafe { graph.replay() }.expect("replay enqueues");
    let (exp_a, exp_b) = simulate(100.0, 1);
    assert_eq!(
        f32::from_bytes(&client.read_one(a.clone()).unwrap()),
        &exp_a[..]
    );
    assert_eq!(
        f32::from_bytes(&client.read_one(b.clone()).unwrap()),
        &exp_b[..]
    );
}

/// See [`capture_status::a_capture_is_seen_by_every_client_of_its_stream`].
#[test]
fn hip_graph_capture_is_seen_by_every_client_of_its_stream() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    capture_status::a_capture_is_seen_by_every_client_of_its_stream::<HipRuntime>();
}

/// See [`capture_status::a_prepared_capture_ends_at_stop_capture`].
#[test]
fn hip_graph_prepared_capture_ends_at_stop_capture() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    capture_status::a_prepared_capture_ends_at_stop_capture::<HipRuntime>();
}

/// See [`graph_sharing::a_smaller_graph_fits_in_the_pages_a_larger_one_pinned`].
#[test]
fn hip_graph_smaller_graph_fits_in_the_pages_a_larger_one_pinned() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_sharing::a_smaller_graph_fits_in_the_pages_a_larger_one_pinned::<HipRuntime>();
}

/// See [`graph_sharing::graphs_sharing_pinned_pages_replay_in_any_order`].
#[test]
fn hip_graph_graphs_sharing_pinned_pages_replay_in_any_order() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_sharing::graphs_sharing_pinned_pages_replay_in_any_order::<HipRuntime>();
}

/// See [`graph_sharing::a_held_output_survives_another_graphs_replay`].
#[test]
fn hip_graph_held_output_survives_another_graphs_replay() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_sharing::a_held_output_survives_another_graphs_replay::<HipRuntime>();
}

/// See [`graph_sharing::an_output_survives_an_earlier_graphs_replay`].
#[test]
fn hip_graph_output_survives_an_earlier_graphs_replay() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_sharing::an_output_survives_an_earlier_graphs_replay::<HipRuntime>();
}

/// See [`graph_sharing::a_recording_that_keeps_a_planned_temporary_does_not_seal`].
#[test]
fn hip_graph_recording_that_keeps_a_planned_temporary_does_not_seal() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_sharing::a_recording_that_keeps_a_planned_temporary_does_not_seal::<HipRuntime>();
}

/// See [`graph_sharing::outputs_pack_apart_from_the_shared_room`].
#[test]
fn hip_graph_outputs_pack_apart_from_the_shared_room() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_sharing::outputs_pack_apart_from_the_shared_room::<HipRuntime>();
}

/// See [`capture_status::a_work_that_panics_leaves_no_capture`].
#[test]
fn hip_graph_work_that_panics_leaves_no_capture() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    capture_status::a_work_that_panics_leaves_no_capture::<HipRuntime>();
}

/// See [`graph_sharing::an_input_written_between_runs_survives_another_graphs_replay`].
#[test]
fn hip_graph_input_written_between_runs_survives_another_graphs_replay() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_sharing::an_input_written_between_runs_survives_another_graphs_replay::<HipRuntime>();
}

/// See [`graph_sharing::inputs_kept_per_graph_take_no_page_of_their_own`].
#[test]
fn hip_graph_inputs_kept_per_graph_take_no_page_of_their_own() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_sharing::inputs_kept_per_graph_take_no_page_of_their_own::<HipRuntime>();
}

/// See [`graph_sharing::small_buffers_kept_per_graph_take_no_page_of_their_own`].
#[test]
fn hip_graph_small_buffers_kept_per_graph_take_no_page_of_their_own() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_sharing::small_buffers_kept_per_graph_take_no_page_of_their_own::<HipRuntime>();
}

/// See [`graph_sharing::an_info_miss_only_the_recording_makes_seals`].
#[test]
fn hip_graph_info_miss_only_the_recording_makes_seals() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_sharing::an_info_miss_only_the_recording_makes_seals::<HipRuntime>();
}

/// See [`graph_sharing::a_graphs_info_survives_cleanup_and_eviction`].
#[test]
fn hip_graph_info_survives_cleanup_and_eviction() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_sharing::a_graphs_info_survives_cleanup_and_eviction::<HipRuntime>();
}

/// See [`graph_sharing::graphs_share_info_pages`].
#[test]
fn hip_graph_graphs_share_info_pages() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_sharing::graphs_share_info_pages::<HipRuntime>();
}

/// See [`graph_sharing::a_cycle_of_distinct_shapes_grows_the_info_cache_not_the_tensor_pools`].
#[test]
fn hip_cycle_of_distinct_shapes_grows_the_info_cache_not_the_tensor_pools() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_sharing::a_cycle_of_distinct_shapes_grows_the_info_cache_not_the_tensor_pools::<HipRuntime>(
    );
}

/// See [`graph_sharing::a_recording_missing_past_its_headroom_seals_on_a_retry`].
#[test]
fn hip_graph_recording_missing_past_its_headroom_seals_on_a_retry() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_sharing::a_recording_missing_past_its_headroom_seals_on_a_retry::<HipRuntime>();
}

/// See [`graph_sharing::a_recording_allocating_a_temporary_its_plan_did_not_seals`].
#[test]
fn hip_graph_recording_allocating_a_temporary_its_plan_did_not_seals() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_sharing::a_recording_allocating_a_temporary_its_plan_did_not_seals::<HipRuntime>();
}

/// See [`graph_sharing::a_recording_skipping_a_temporary_its_plan_made_seals`].
#[test]
fn hip_graph_recording_skipping_a_temporary_its_plan_made_seals() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_sharing::a_recording_skipping_a_temporary_its_plan_made_seals::<HipRuntime>();
}

/// See [`graph_sharing::a_first_run_with_more_temporaries_than_the_next_seals`].
#[test]
fn hip_graph_first_run_with_more_temporaries_than_the_next_seals() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_sharing::a_first_run_with_more_temporaries_than_the_next_seals::<HipRuntime>();
}

/// See [`graph_streams::a_graph_holds_another_streams_input_until_it_drops`].
#[test]
fn hip_graph_holds_another_streams_input_until_it_drops() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_streams::a_graph_holds_another_streams_input_until_it_drops::<HipRuntime>();
}

/// See [`graph_streams::another_stream_reads_a_recording_streams_memory`].
#[test]
fn hip_another_stream_reads_a_recording_streams_memory() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_streams::another_stream_reads_a_recording_streams_memory::<HipRuntime>();
}

fn host_floats(values: &[f32]) -> Arc<Bytes> {
    let mut memory =
        Bytes::zeroed_aligned(HOST_MEMORY_ALIGNMENT_BYTES, HOST_MEMORY_ALIGNMENT_BYTES).unwrap();
    memory[..values.len() * 4].copy_from_slice(f32::as_bytes(values));
    Arc::new(memory)
}

fn whole(memory: &Arc<Bytes>) -> HostRange {
    HostRange::new(memory.clone(), 0..HOST_MEMORY_ALIGNMENT_BYTES as u64).unwrap()
}

fn add_one_on(client: &Client, input: &Handle, output: &Handle, n: usize) {
    add_one::launch(
        client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new(client, n),
        unsafe { BufferArg::from_raw_parts(input.clone(), n) },
        unsafe { BufferArg::from_raw_parts(output.clone(), n) },
    );
}

/// Records `add_one` from `input` to `output`, after the planning run a recording takes.
fn record_add_one(client: &Client, input: &Handle, output: &Handle, n: usize) {
    client
        .graph_prepare()
        .expect("planning a recording should start");
    add_one_on(client, input, output, n);
    client.graph_end_run().expect("the planning run should end");
    client.start_capture().expect("the recording should start");
    add_one_on(client, input, output, n);
}

/// A graph reads imported host memory on every replay.
#[test]
fn hip_graph_reads_imported_host_memory() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = HipRuntime::client(&Default::default());
    if !client.features().host_memory_import {
        return;
    }
    let n = 4usize;
    let memory = host_floats(&[1.0, 2.0, 3.0, 4.0]);
    let input = client.import_host_memory(whole(&memory)).unwrap();
    let output = client.empty(n * core::mem::size_of::<f32>());

    record_add_one(&client, &input, &output, n);
    let graph = client.stop_capture().expect("the recording should seal");

    for _ in 0..2 {
        unsafe { graph.replay() }.expect("a replay should enqueue");
        let out = client.read_one(output.clone()).unwrap();
        assert_eq!(f32::from_bytes(&out), &[2.0, 3.0, 4.0, 5.0]);
    }
}

/// A graph over memory another stream imported, recorded over more launches than the release
/// queue holds.
struct ImportOfAnotherStream {
    pub client: Client,
    pub importer: Client,
    pub memory: Arc<Bytes>,
    pub input: Handle,
    pub output: Handle,
    pub graph: Graph,
}

/// `None` on a device lacking the Feature.
fn record_over_an_import_of_another_stream() -> Option<ImportOfAnotherStream> {
    let mut client = HipRuntime::client(&Default::default());
    if !client.features().host_memory_import {
        return None;
    }
    let n = 4usize;
    let memory = host_floats(&[1.0, 2.0, 3.0, 4.0]);
    // Two streams named apart, so a single-stream policy cannot fold them into one.
    let mut importer = client.clone();
    // SAFETY: neither stream is used by anything else, and each is driven from this thread alone.
    unsafe {
        importer.set_stream(StreamId { value: 4_000_001 });
        client.set_stream(StreamId { value: 4_000_002 });
    }
    let input = importer.import_host_memory(whole(&memory)).unwrap();
    let output = client.empty(n * core::mem::size_of::<f32>());
    // A planning run over the import would leave its bindings to the GC thread, which no sync joins.
    let planned = client.create_from_slice(f32::as_bytes(&[1.0, 2.0, 3.0, 4.0]));

    let launches = 10;
    client
        .graph_prepare()
        .expect("planning a recording should start");
    (0..launches).for_each(|_| add_one_on(&client, &planned, &output, n));
    client.graph_end_run().expect("the planning run should end");
    client.start_capture().expect("the recording should start");
    (0..launches).for_each(|_| add_one_on(&client, &input, &output, n));
    let graph = client.stop_capture().expect("the recording should seal");
    Some(ImportOfAnotherStream {
        client,
        importer,
        memory,
        input,
        output,
        graph,
    })
}

/// A graph reads memory another stream imported, over more launches than the release queue
/// holds.
#[test]
fn hip_graph_reads_an_import_of_another_stream() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(recorded) = record_over_an_import_of_another_stream() else {
        return;
    };
    unsafe { recorded.graph.replay() }.expect("a replay should enqueue");
    let out = recorded.client.read_one(recorded.output).unwrap();
    assert_eq!(f32::from_bytes(&out), &[2.0, 3.0, 4.0, 5.0]);
}

/// A graph keeps memory another stream imported while only the graph reads it, and lets go of it
/// once the graph drops too.
#[test]
fn hip_graph_holds_an_import_of_another_stream_until_it_drops() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(ImportOfAnotherStream {
        client,
        importer,
        mut memory,
        input,
        output: _,
        graph,
    }) = record_over_an_import_of_another_stream()
    else {
        return;
    };
    // The release waits behind the stream that imported, so only its own cleanup retires it.
    let release = || {
        cubecl_environment::future::block_on(client.sync()).unwrap();
        cubecl_environment::future::block_on(importer.sync()).unwrap();
        importer.memory_cleanup().unwrap();
    };
    drop(input);
    release();
    assert!(Arc::get_mut(&mut memory).is_none());

    drop(graph);
    release();
    assert!(Arc::get_mut(&mut memory).is_some());
}

/// An import released just before a recording, its release likely still pending on the stream,
/// leaves the recording intact.
#[test]
fn hip_graph_records_over_a_pending_import_release() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = HipRuntime::client(&Default::default());
    if !client.features().host_memory_import {
        return;
    }
    let n = 4usize;
    let output = client.empty(n * core::mem::size_of::<f32>());
    let released = host_floats(&[0.0; 4]);
    let imported = client.import_host_memory(whole(&released)).unwrap();
    add_one_on(&client, &imported, &output, n);
    drop((imported, released));
    // A second import's periodic cleanup queues the first's release behind the stream, without
    // waiting on it as an explicit cleanup does.
    let kept = host_floats(&[0.0; 4]);
    let _kept = client.import_host_memory(whole(&kept)).unwrap();

    let input = client.create_from_slice(f32::as_bytes(&[1.0, 2.0, 3.0, 4.0]));
    record_add_one(&client, &input, &output, n);
    let graph = client.stop_capture().expect("the recording should seal");

    unsafe { graph.replay() }.expect("a replay should enqueue");
    let out = client.read_one(output).unwrap();
    assert_eq!(f32::from_bytes(&out), &[2.0, 3.0, 4.0, 5.0]);
}

/// See [`cubecl_core::runtime_tests::host_memory::test_graph_sees_host_store_to_atomic_range`].
#[test]
fn hip_graph_sees_host_store_to_imported_atomic_range() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = HipRuntime::client(&Default::default());
    cubecl_core::runtime_tests::host_memory::test_graph_sees_host_store_to_atomic_range(client);
}
