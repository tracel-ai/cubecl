//! End-to-end tests for CPU software graph capture and replay.

use std::sync::Mutex;

use cubecl_common::bytes::Bytes;
use cubecl_core as cubecl;
use cubecl_core::prelude::*;
use cubecl_core::runtime_tests::{capture_status, graph_sharing, graph_streams};
use cubecl_core::server::Handle;
use cubecl_cpu::CpuRuntime;
use cubecl_server::runtime::Runtime;

/// Serialize graph captures because the cached CPU client shares its stream pool across test
/// threads.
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

#[cube(launch)]
fn add_one_tensor(input: &Tensor<f32>, output: &mut Tensor<f32>) {
    if ABSOLUTE_POS < input.shape(0) {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS] + 1.0;
    }
}

#[cube(launch)]
fn shared_sum_add(input: &[f32], output: &mut [f32]) {
    let mut mem = Shared::new_slice(4usize);
    let idx = UNIT_POS as usize;
    mem[idx] = input[idx];
    sync_cube();
    let mut sum = 0.0f32;
    for i in 0..4 {
        sum += mem[i];
    }
    output[idx] = sum + input[idx];
}

#[cube(launch)]
fn write_dynamic_count(flag: &[u32], count: &mut [u32]) {
    if ABSOLUTE_POS == 0 {
        count[0] = flag[0];
        count[1] = 1u32;
        count[2] = 1u32;
    }
}

/// Per-cube reduction through shared memory, for dynamic-count graph replays:
/// every cube sums its own four elements into its own output slot. One unit
/// per cube keeps the kernel from requiring cube-wide parallelism, so running
/// this test never grows the shared worker pool.
#[cube(launch)]
fn shared_sum_per_cube(input: &[f32], output: &mut [f32]) {
    let mut mem = Shared::new_slice(4usize);
    let base = CUBE_POS * 4;
    for i in 0..4 {
        mem[i] = input[base + i];
    }
    sync_cube();
    let mut sum = 0.0f32;
    for i in 0..4 {
        sum += mem[i];
    }
    output[CUBE_POS] = sum;
}

/// Barrier-only kernel that adapts to any cube dimension: used to grow the
/// worker pool between a graph's capture and its replay.
#[cube(launch)]
fn sync_only(output: &mut [u32]) {
    sync_cube();
    if UNIT_POS == 0 {
        output[CUBE_POS] += 1;
    }
}

#[cube(launch)]
fn add_const(input: &[f32], output: &mut [f32], #[comptime] delta: u32) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS] + f32::cast_from(delta);
    }
}

fn launch_add_one(client: &Client, input: &Handle, output: &Handle, n: usize) {
    add_one::launch(
        client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new(client, n),
        unsafe { BufferArg::from_raw_parts(input.clone(), n) },
        unsafe { BufferArg::from_raw_parts(output.clone(), n) },
    );
}

fn capture_add_then_mul(
    client: &Client,
    input: &Handle,
    output: &Handle,
    n: usize,
) -> cubecl_core::client::Graph {
    let bytes = n * core::mem::size_of::<f32>();
    let (graph, ()) = client
        .capture(|| {
            let tmp = client.empty(bytes);
            launch_add_one(client, input, &tmp, n);
            mul_two::launch(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new(client, n),
                unsafe { BufferArg::from_raw_parts(tmp.clone(), n) },
                unsafe { BufferArg::from_raw_parts(output.clone(), n) },
            );
        })
        .expect("capture should succeed");
    graph
}

#[test]
fn cpu_graph_capture_and_replay() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = CpuRuntime::client(&Default::default());
    let n = 4usize;
    let input = client.create_from_slice(f32::as_bytes(&[1.0, 2.0, 3.0, 4.0]));
    let output = client.empty(n * core::mem::size_of::<f32>());

    let (graph, ()) = client
        .capture(|| launch_add_one(&client, &input, &output, n))
        .expect("capture should succeed");

    unsafe { graph.replay() }.expect("first replay should enqueue");
    let out = client.read_one(output.clone()).unwrap();
    assert_eq!(f32::from_bytes(&out), &[2.0, 3.0, 4.0, 5.0]);

    unsafe { graph.replay() }.expect("second replay should enqueue");
    let out = client.read_one(output).unwrap();
    assert_eq!(f32::from_bytes(&out), &[2.0, 3.0, 4.0, 5.0]);
}

#[test]
fn cpu_graph_input_rewrite_between_replays() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = CpuRuntime::client(&Default::default());
    let n = 4usize;
    let input = client.create_from_slice(f32::as_bytes(&[1.0, 2.0, 3.0, 4.0]));
    let output = client.empty(n * core::mem::size_of::<f32>());

    let (graph, ()) = client
        .capture(|| launch_add_one(&client, &input, &output, n))
        .expect("capture should succeed");

    unsafe { graph.replay() }.expect("replay should enqueue");
    let out = client.read_one(output.clone()).unwrap();
    assert_eq!(f32::from_bytes(&out), &[2.0, 3.0, 4.0, 5.0]);

    client.write(
        &input,
        Bytes::from_bytes_vec(f32::as_bytes(&[10.0, 20.0, 30.0, 40.0]).to_vec()),
    );
    unsafe { graph.replay() }.expect("replay after write should enqueue");
    let out = client.read_one(output).unwrap();
    assert_eq!(f32::from_bytes(&out), &[11.0, 21.0, 31.0, 41.0]);
}

#[test]
fn cpu_graph_intermediate_recycling() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = CpuRuntime::client(&Default::default());
    let n = 4usize;
    let bytes = n * core::mem::size_of::<f32>();
    let input = client.create_from_slice(f32::as_bytes(&[1.0, 2.0, 3.0, 4.0]));
    let output = client.empty(bytes);

    let graph = capture_add_then_mul(&client, &input, &output, n);

    let sentinels: Vec<Handle> = (0..8)
        .map(|_| client.create_from_slice(f32::as_bytes(&[999.0; 4])))
        .collect();

    unsafe { graph.replay() }.expect("replay should enqueue");
    let out = client.read_one(output).unwrap();
    assert_eq!(f32::from_bytes(&out), &[4.0, 6.0, 8.0, 10.0]);

    let clobbered = sentinels.iter().any(|handle| {
        let bytes = client.read_one(handle.clone()).unwrap();
        f32::from_bytes(&bytes) == [2.0, 3.0, 4.0, 5.0]
    });
    assert!(
        !clobbered,
        "replay should not write into a live buffer outside the graph"
    );
}

#[test]
fn cpu_graph_shared_memory_and_sync_cube_replay() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = CpuRuntime::client(&Default::default());
    let n = 4usize;
    let input = client.create_from_slice(f32::as_bytes(&[1.0, 2.0, 3.0, 4.0]));
    let mid = client.empty(n * core::mem::size_of::<f32>());
    let output = client.empty(n * core::mem::size_of::<f32>());

    let (graph, ()) = client
        .capture(|| {
            shared_sum_add::launch(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(n as u32),
                unsafe { BufferArg::from_raw_parts(input.clone(), n) },
                unsafe { BufferArg::from_raw_parts(mid.clone(), n) },
            );
            shared_sum_add::launch(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(n as u32),
                unsafe { BufferArg::from_raw_parts(mid.clone(), n) },
                unsafe { BufferArg::from_raw_parts(output.clone(), n) },
            );
        })
        .expect("capture with shared memory and sync_cube should succeed");

    // First pass: mid = [11, 12, 13, 14] (sum 50), output = [61, 62, 63, 64].
    unsafe { graph.replay() }.expect("first replay should enqueue");
    unsafe { graph.replay() }.expect("back-to-back replay should enqueue");
    let out = client.read_one(output.clone()).unwrap();
    assert_eq!(f32::from_bytes(&out), &[61.0, 62.0, 63.0, 64.0]);

    // Rewrite input: mid = [10, 10, 10, 10] (sum 40), output = [50, 50, 50, 50].
    client.write(
        &input,
        Bytes::from_bytes_vec(f32::as_bytes(&[2.0, 2.0, 2.0, 2.0]).to_vec()),
    );
    unsafe { graph.replay() }.expect("replay after rewrite should enqueue");
    let out = client.read_one(output).unwrap();
    assert_eq!(f32::from_bytes(&out), &[50.0, 50.0, 50.0, 50.0]);
}

/// A static-count graph sealed while the pool is narrow sizes its shared
/// memory for the chunks that pool plans. Once the pool grows, the next
/// replay plans more chunks than the seal sized and must rebuild the chunk
/// state before dispatching.
#[test]
fn cpu_graph_shared_memory_rebuilds_when_the_pool_grows() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = CpuRuntime::client(&Default::default());
    let cubes = 1024u32;
    // Cube c holds [c*10, c*10+1, c*10+2, c*10+3].
    let values: Vec<f32> = (0..cubes * 4)
        .map(|i| (i / 4 * 10 + i % 4) as f32)
        .collect();
    let input = client.create_from_slice(f32::as_bytes(&values));
    let output = client.create_from_slice(f32::as_bytes(&vec![0.0; cubes as usize]));

    let (graph, ()) = client
        .capture(|| {
            shared_sum_per_cube::launch(
                &client,
                CubeCount::Static(1, 1, cubes),
                CubeDim::new_1d(1),
                unsafe { BufferArg::from_raw_parts(input.clone(), (cubes * 4) as usize) },
                unsafe { BufferArg::from_raw_parts(output.clone(), cubes as usize) },
            );
        })
        .expect("capture with static count and shared memory should succeed");

    // Grow the pool past what the seal planned for.
    let workers = cubecl_cpu::compute::threadpool::Threadpool::get()
        .lock()
        .worker_count();
    let grown = client.create_from_slice(u32::as_bytes(&[0]));
    sync_only::launch(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(workers as u32 + 8),
        unsafe { BufferArg::from_raw_parts(grown, 1) },
    );

    unsafe { graph.replay() }.expect("replay should enqueue");
    let out = client.read_one(output).unwrap();
    let got = f32::from_bytes(&out);
    for cube in 0..cubes as usize {
        let expected: f32 = values[cube * 4..cube * 4 + 4].iter().sum();
        assert_eq!(got[cube], expected, "cube={cube}");
    }
}

#[test]
fn cpu_graph_dynamic_cube_count_picks_up_updates() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = CpuRuntime::client(&Default::default());
    let n = 8usize;
    let flag = client.create_from_slice(u32::as_bytes(&[2]));
    let count = client.create_from_slice(u32::as_bytes(&[0, 1, 1]));
    let input = client.create_from_slice(f32::as_bytes(&[1.0; 8]));
    let output = client.create_from_slice(f32::as_bytes(&[0.0; 8]));

    // Kernel 1 writes the dynamic cube count from `flag`; Kernel 2 dispatches with it.
    let (graph, ()) = client
        .capture(|| {
            write_dynamic_count::launch(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(1),
                unsafe { BufferArg::from_raw_parts(flag.clone(), 1) },
                unsafe { BufferArg::from_raw_parts(count.clone(), 3) },
            );
            add_one::launch(
                &client,
                CubeCount::Dynamic(count.clone().binding()),
                CubeDim::new_1d(4),
                unsafe { BufferArg::from_raw_parts(input.clone(), n) },
                unsafe { BufferArg::from_raw_parts(output.clone(), n) },
            );
        })
        .expect("capture with dynamic count should succeed");

    // With flag = 2 (2 cubes * 4 units = 8 elements), all 8 outputs become 2.0.
    unsafe { graph.replay() }.expect("replay with 2 cubes should enqueue");
    let out = client.read_one(output.clone()).unwrap();
    assert_eq!(f32::from_bytes(&out), &[2.0; 8]);

    // Reset output to 0 and set flag = 1 (1 cube * 4 units = 4 elements).
    client.write(
        &output,
        Bytes::from_bytes_vec(f32::as_bytes(&[0.0; 8]).to_vec()),
    );
    client.write(&flag, Bytes::from_bytes_vec(u32::as_bytes(&[1]).to_vec()));
    unsafe { graph.replay() }.expect("replay with 1 cube should enqueue");
    let out = client.read_one(output.clone()).unwrap();
    assert_eq!(
        f32::from_bytes(&out),
        &[2.0, 2.0, 2.0, 2.0, 0.0, 0.0, 0.0, 0.0]
    );

    // Reset output to 0 and set flag = 0 (empty dynamic grid skips dispatch cleanly).
    client.write(
        &output,
        Bytes::from_bytes_vec(f32::as_bytes(&[0.0; 8]).to_vec()),
    );
    client.write(&flag, Bytes::from_bytes_vec(u32::as_bytes(&[0]).to_vec()));
    unsafe { graph.replay() }.expect("replay with 0 cubes should enqueue");
    let out = client.read_one(output).unwrap();
    assert_eq!(f32::from_bytes(&out), &[0.0; 8]);
}

/// A shared-memory kernel dispatched with a dynamic cube count must rebuild its
/// per-cube shared memory and barrier state when the count changes between
/// replays, including growing past what earlier replays used.
#[test]
fn cpu_graph_dynamic_cube_count_rebuilds_shared_memory() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // When this test runs on its own, initialize the pool from this unpinned
    // thread first so replays plan several chunks and a growing cube count
    // rebuilds the chunk state. Inside the full suite the pool already exists;
    // the one-unit kernel then keeps the test from growing it.
    let _ = cubecl_cpu::compute::threadpool::Threadpool::get();
    let client = CpuRuntime::client(&Default::default());
    let flag = client.create_from_slice(u32::as_bytes(&[1]));
    let count = client.create_from_slice(u32::as_bytes(&[0, 1, 1]));
    // Four cubes of one unit; cube c holds [c*10, c*10+1, c*10+2, c*10+3].
    let values: Vec<f32> = (0..16).map(|i| (i / 4 * 10 + i % 4) as f32).collect();
    let input = client.create_from_slice(f32::as_bytes(&values));
    let output = client.create_from_slice(f32::as_bytes(&[0.0; 4]));

    let (graph, ()) = client
        .capture(|| {
            write_dynamic_count::launch(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(1),
                unsafe { BufferArg::from_raw_parts(flag.clone(), 1) },
                unsafe { BufferArg::from_raw_parts(count.clone(), 3) },
            );
            shared_sum_per_cube::launch(
                &client,
                CubeCount::Dynamic(count.clone().binding()),
                CubeDim::new_1d(1),
                unsafe { BufferArg::from_raw_parts(input.clone(), 16) },
                unsafe { BufferArg::from_raw_parts(output.clone(), 4) },
            );
        })
        .expect("capture with dynamic count and shared memory should succeed");

    let replay_with = |flag_value: u32| {
        client.write(
            &output,
            Bytes::from_bytes_vec(f32::as_bytes(&[0.0; 4]).to_vec()),
        );
        client.write(
            &flag,
            Bytes::from_bytes_vec(u32::as_bytes(&[flag_value]).to_vec()),
        );
        unsafe { graph.replay() }.expect("replay should enqueue");
        let out = client.read_one(output.clone()).unwrap();
        f32::from_bytes(&out).to_vec()
    };

    // Cube c sums to 4*c*10 + 6.
    assert_eq!(replay_with(1), &[6.0, 0.0, 0.0, 0.0]);
    // Growing past the first replay's count rebuilds the per-cube state.
    assert_eq!(replay_with(4), &[6.0, 46.0, 86.0, 126.0]);
    // Shrinking rebuilds again.
    assert_eq!(replay_with(2), &[6.0, 46.0, 0.0, 0.0]);
    // An empty grid skips the dispatch cleanly.
    assert_eq!(replay_with(0), &[0.0; 4]);
}

#[test]
fn cpu_graph_recorded_host_write_replays_in_order() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = CpuRuntime::client(&Default::default());
    let n = 4usize;
    let buf = client.create_from_slice(f32::as_bytes(&[0.0; 4]));
    let output = client.empty(n * core::mem::size_of::<f32>());

    let (graph, ()) = client
        .capture(|| {
            client.write(
                &buf,
                Bytes::from_bytes_vec(f32::as_bytes(&[5.0, 6.0, 7.0, 8.0]).to_vec()),
            );
            launch_add_one(&client, &buf, &output, n);
        })
        .expect("capture with host write should succeed");

    // Overwrite `buf` before replay; the recorded write should restore [5, 6, 7, 8] first.
    client.write(
        &buf,
        Bytes::from_bytes_vec(f32::as_bytes(&[99.0; 4]).to_vec()),
    );
    unsafe { graph.replay() }.expect("first replay should enqueue");
    assert_eq!(
        f32::from_bytes(&client.read_one(output.clone()).unwrap()),
        &[6.0, 7.0, 8.0, 9.0]
    );

    client.write(
        &buf,
        Bytes::from_bytes_vec(f32::as_bytes(&[-1.0; 4]).to_vec()),
    );
    unsafe { graph.replay() }.expect("second replay should enqueue");
    assert_eq!(
        f32::from_bytes(&client.read_one(output).unwrap()),
        &[6.0, 7.0, 8.0, 9.0]
    );
}

#[test]
fn cpu_graph_many_launches_dynamic_metadata() {
    const N: usize = 64;
    const PASS_LAUNCHES: usize = 150;

    fn run_pass(client: &Client, a: &Handle, b: &Handle) {
        for i in 0..PASS_LAUNCHES {
            let (src, dst) = if i % 2 == 0 { (a, b) } else { (b, a) };
            add_one_tensor::launch(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(N as u32),
                unsafe { TensorArg::from_raw_parts(src.clone(), [1].into(), [N].into()) },
                unsafe { TensorArg::from_raw_parts(dst.clone(), [1].into(), [N].into()) },
            );
        }
    }

    fn simulate(start: f32, passes: usize) -> (Vec<f32>, Vec<f32>) {
        let launches = (passes * PASS_LAUNCHES) as f32;
        (vec![start + launches; N], vec![start + launches - 1.0; N])
    }

    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = CpuRuntime::client(&Default::default());
    let a = client.create_from_slice(f32::as_bytes(&[0.0f32; N]));
    let b = client.create_from_slice(f32::as_bytes(&[0.0f32; N]));

    let (graph, ()) = client
        .capture(|| run_pass(&client, &a, &b))
        .expect("capture should succeed");

    unsafe { graph.replay() }.expect("first replay should enqueue");
    unsafe { graph.replay() }.expect("second replay should enqueue");
    let (exp_a, exp_b) = simulate(0.0, 2);
    assert_eq!(
        f32::from_bytes(&client.read_one(a.clone()).unwrap()),
        &exp_a[..]
    );
    assert_eq!(
        f32::from_bytes(&client.read_one(b.clone()).unwrap()),
        &exp_b[..]
    );

    let fresh = f32::as_bytes(&[100.0f32; N]).to_vec();
    client.write(&a, Bytes::from_bytes_vec(fresh.clone()));
    client.write(&b, Bytes::from_bytes_vec(fresh));
    unsafe { graph.replay() }.expect("replay after rewrite should enqueue");
    let (exp_a, exp_b) = simulate(100.0, 1);
    assert_eq!(f32::from_bytes(&client.read_one(a).unwrap()), &exp_a[..]);
    assert_eq!(f32::from_bytes(&client.read_one(b).unwrap()), &exp_b[..]);
}

#[test]
fn cpu_graph_recorded_self_write_detaches_zero_copy_bytes() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = CpuRuntime::client(&Default::default());
    let n = 4usize;
    let buf = client.create_from_slice(f32::as_bytes(&[3.0, 4.0, 5.0, 6.0]));
    let output = client.empty(n * core::mem::size_of::<f32>());

    // `read_one` returns zero-copy `Bytes` backed by live CPU storage; recording a write with it
    // must detach the payload so self-write does not alias and later overwrites do not mutate it.
    let snapshot = client.read_one(buf.clone()).unwrap();
    assert!(snapshot.may_alias_mutable_storage());

    client
        .graph_prepare()
        .expect("graph_prepare should succeed");
    launch_add_one(&client, &buf, &output, n);
    client
        .graph_end_run()
        .expect("graph_end_run should succeed");
    client
        .start_capture()
        .expect("start_capture should succeed");
    client.write(&buf, snapshot);
    launch_add_one(&client, &buf, &output, n);
    let graph = client
        .stop_capture()
        .expect("capture with zero-copy self-write should succeed");

    client.write(
        &buf,
        Bytes::from_bytes_vec(f32::as_bytes(&[99.0; 4]).to_vec()),
    );
    unsafe { graph.replay() }.expect("replay should enqueue");
    assert_eq!(
        f32::from_bytes(&client.read_one(output).unwrap()),
        &[4.0, 5.0, 6.0, 7.0]
    );
}

#[test]
fn cpu_graph_replay_resolves_prior_deferred_launch_before_tainting_outputs() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = CpuRuntime::client(&Default::default());
    let n = 4usize;
    let input = client.create_from_slice(f32::as_bytes(&[1.0, 2.0, 3.0, 4.0]));
    let output = client.empty(n * core::mem::size_of::<f32>());
    let observed = client.empty(n * core::mem::size_of::<f32>());

    let (graph, ()) = client
        .capture(|| launch_add_one(&client, &input, &output, n))
        .expect("capture should succeed");

    unsafe { graph.replay() }.expect("first replay should enqueue");
    // Ensure `output` holds `[2, 3, 4, 5]` and update `input` for the second replay.
    let _ = client.read_one(output.clone()).unwrap();
    client.write(
        &input,
        Bytes::from_bytes_vec(f32::as_bytes(&[10.0, 20.0, 30.0, 40.0]).to_vec()),
    );

    // Launch a never-compiled kernel reading `output` so `CpuServer` defers it, then immediately
    // replay the graph that overwrites `output`. The deferred launch must run before replay's
    // write scope provisionally taints `output`.
    add_const::launch(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new(&client, n),
        unsafe { BufferArg::from_raw_parts(output.clone(), n) },
        unsafe { BufferArg::from_raw_parts(observed.clone(), n) },
        10,
    );
    unsafe { graph.replay() }.expect("second replay should enqueue");

    assert_eq!(
        f32::from_bytes(
            &client
                .read_one(observed)
                .expect("deferred launch should succeed")
        ),
        &[12.0, 13.0, 14.0, 15.0]
    );
    assert_eq!(
        f32::from_bytes(&client.read_one(output).unwrap()),
        &[11.0, 21.0, 31.0, 41.0]
    );
}

#[test]
fn cpu_graph_destroy_waits_for_in_flight_replay() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = CpuRuntime::client(&Default::default());
    let n = 4usize;
    let bytes = n * core::mem::size_of::<f32>();
    let input = client.create_from_slice(f32::as_bytes(&[1.0, 2.0, 3.0, 4.0]));
    let output = client.empty(bytes);

    let graph = capture_add_then_mul(&client, &input, &output, n);

    unsafe { graph.replay() }.expect("replay should enqueue");
    drop(graph);

    let _sentinels: Vec<Handle> = (0..8)
        .map(|_| client.create_from_slice(f32::as_bytes(&[999.0; 4])))
        .collect();

    let out = client.read_one(output).unwrap();
    assert_eq!(f32::from_bytes(&out), &[4.0, 6.0, 8.0, 10.0]);
}

#[test]
fn cpu_graph_capture_is_isolated_from_another_stream() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let client = CpuRuntime::client(&Default::default());
    let n = 4usize;
    let input = client.create_from_slice(f32::as_bytes(&[1.0, 2.0, 3.0, 4.0]));
    let output = client.empty(n * core::mem::size_of::<f32>());

    client
        .graph_prepare()
        .expect("graph_prepare should succeed");
    launch_add_one(&client, &input, &output, n);
    client
        .graph_end_run()
        .expect("graph_end_run should succeed");
    client
        .start_capture()
        .expect("start_capture should succeed");
    launch_add_one(&client, &input, &output, n);

    let other = {
        let other_client = client.clone();
        std::thread::spawn(move || {
            let a = other_client.create_from_slice(f32::as_bytes(&[7.0, 7.0, 7.0, 7.0]));
            let b = other_client.empty(n * core::mem::size_of::<f32>());
            mul_two::launch(
                &other_client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new(&other_client, n),
                unsafe { BufferArg::from_raw_parts(a, n) },
                unsafe { BufferArg::from_raw_parts(b.clone(), n) },
            );
            let bytes = other_client.read_one(b).unwrap();
            f32::from_bytes(&bytes).to_vec()
        })
    };
    assert_eq!(other.join().unwrap(), &[14.0, 14.0, 14.0, 14.0]);

    let graph = client.stop_capture().expect("stop_capture should succeed");
    unsafe { graph.replay() }.expect("replay should enqueue");
    let out = client.read_one(output).unwrap();
    assert_eq!(f32::from_bytes(&out), &[2.0, 3.0, 4.0, 5.0]);
}

#[test]
fn cpu_graph_capture_is_seen_by_every_client_of_its_stream() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    capture_status::a_capture_is_seen_by_every_client_of_its_stream::<CpuRuntime>();
}

#[test]
fn cpu_graph_holds_another_streams_input_until_it_drops() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_streams::a_graph_holds_another_streams_input_until_it_drops::<CpuRuntime>();
}

#[test]
fn cpu_graph_smaller_graph_fits_in_the_pages_a_larger_one_pinned() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_sharing::a_smaller_graph_fits_in_the_pages_a_larger_one_pinned::<CpuRuntime>();
}

#[test]
fn cpu_graph_graphs_sharing_pinned_pages_replay_in_any_order() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_sharing::graphs_sharing_pinned_pages_replay_in_any_order::<CpuRuntime>();
}

#[test]
fn cpu_graph_held_output_survives_another_graphs_replay() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_sharing::a_held_output_survives_another_graphs_replay::<CpuRuntime>();
}

#[test]
fn cpu_graph_output_survives_an_earlier_graphs_replay() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_sharing::an_output_survives_an_earlier_graphs_replay::<CpuRuntime>();
}

#[test]
fn cpu_graph_outputs_pack_apart_from_the_shared_room() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_sharing::outputs_pack_apart_from_the_shared_room::<CpuRuntime>();
}

#[test]
fn cpu_graph_input_written_between_runs_survives_another_graphs_replay() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_sharing::an_input_written_between_runs_survives_another_graphs_replay::<CpuRuntime>();
}

#[test]
fn cpu_graph_inputs_kept_per_graph_take_no_page_of_their_own() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_sharing::inputs_kept_per_graph_take_no_page_of_their_own::<CpuRuntime>();
}

#[test]
fn cpu_graph_small_buffers_kept_per_graph_take_no_page_of_their_own() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_sharing::small_buffers_kept_per_graph_take_no_page_of_their_own::<CpuRuntime>();
}

#[test]
fn cpu_graph_recording_allocating_a_temporary_its_plan_did_not_seals() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_sharing::a_recording_allocating_a_temporary_its_plan_did_not_seals::<CpuRuntime>();
}

#[test]
fn cpu_graph_recording_skipping_a_temporary_its_plan_made_seals() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_sharing::a_recording_skipping_a_temporary_its_plan_made_seals::<CpuRuntime>();
}

#[test]
fn cpu_graph_info_miss_only_the_recording_makes_seals() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_sharing::an_info_miss_only_the_recording_makes_seals::<CpuRuntime>();
}

#[test]
fn cpu_graph_info_survives_cleanup_and_eviction() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_sharing::a_graphs_info_survives_cleanup_and_eviction::<CpuRuntime>();
}

#[test]
fn cpu_graph_graphs_share_info_pages() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_sharing::graphs_share_info_pages::<CpuRuntime>();
}

#[test]
fn cpu_graph_first_run_with_more_temporaries_than_the_next_seals() {
    let _guard = CAPTURE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    graph_sharing::a_first_run_with_more_temporaries_than_the_next_seals::<CpuRuntime>();
}
