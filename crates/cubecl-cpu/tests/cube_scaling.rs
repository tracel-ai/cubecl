//! Scaling benchmark and concurrency-correctness tests for issue #2267:
//! the CPU backend must distribute the cube grid across thread-pool tasks
//! instead of looping the whole grid inside every unit task.
//!
//! Run with `cargo test -p cubecl-cpu --test cube_scaling -- --nocapture`.

use std::time::Instant;

use cubecl_core as cubecl;
use cubecl_core::prelude::*;
use cubecl_core::server::Handle;
use cubecl_cpu::CpuRuntime;
use cubecl_server::runtime::Runtime;

const UNITS: u32 = 32;

/// Initializes the worker pool from this thread before the first launch. The
/// device server thread is kept under the issuer's last-level cache once
/// launches flow, and on hosts reporting one cache domain per CPU that leaves
/// it a single CPU; a pool first initialized on that thread would read its
/// restricted affinity mask and grow to one worker only.
fn init_pool() {
    let _ = cubecl_cpu::compute::threadpool::Threadpool::get();
}

/// Pure compute per unit-cube: no shared memory, no barriers, so this
/// isolates dispatch parallelism. `iters` is a runtime scalar so the loop
/// bound is not comptime-unrolled.
#[cube(launch)]
fn busy(input: &[f32], output: &mut [f32], iters: u32) {
    let pos = ABSOLUTE_POS;
    if pos < output.len() {
        let mut acc = input[pos];
        for _ in 0..iters {
            acc = acc * 1.0000001 + 0.25;
        }
        output[pos] = acc;
    }
}

/// Per-cube reduction through shared memory with a cube barrier: exercises
/// per-cube shared memory and barrier state once cubes run concurrently.
#[cube(launch)]
fn cube_sum(input: &[f32], output: &mut [f32]) {
    let mut mem = Shared::new_slice(32usize);
    let unit = UNIT_POS as usize;
    let base = CUBE_POS * 32;
    mem[unit] = input[base + unit];
    sync_cube();
    if unit == 0 {
        let mut sum = 0.0f32;
        for i in 0..32 {
            sum += mem[i];
        }
        output[CUBE_POS] = sum;
    }
}

/// Same reduction as `cube_sum` but with a 256-unit cube (shared slice sized
/// to match), for the oversubscription test.
#[cube(launch)]
fn cube_sum_wide(input: &[f32], output: &mut [f32]) {
    let mut mem = Shared::new_slice(256usize);
    let unit = UNIT_POS as usize;
    let base = CUBE_POS * 256;
    mem[unit] = input[base + unit];
    sync_cube();
    if unit == 0 {
        let mut sum = 0.0f32;
        for i in 0..256 {
            sum += mem[i];
        }
        output[CUBE_POS] = sum;
    }
}

fn launch_busy(
    client: &Client,
    input: &Handle,
    output: &Handle,
    cubes: u32,
    units: u32,
    iters: u32,
) {
    busy::launch(
        client,
        CubeCount::Static(1, 1, cubes),
        CubeDim::new_1d(units),
        unsafe { BufferArg::from_raw_parts(input.clone(), (cubes * units) as usize) },
        unsafe { BufferArg::from_raw_parts(output.clone(), (cubes * units) as usize) },
        iters,
    );
}

/// Timing benchmark: before the grid was distributed, a launch with fewer
/// units than workers kept only `units` workers busy while every task looped
/// all cubes, so runtime grew with the cube count alone. Distributing cubes
/// across tasks should engage the whole pool and scale with total work. The
/// host is shared, so each config is repeated and the minimum is reported.
#[test]
fn cube_count_scaling_benchmark() {
    init_pool();
    let client = CpuRuntime::client(&Default::default());
    let iters = 200_000u32;
    let max_cubes = 256u32;
    let max_units = 32u32;
    let input = client.create_from_slice(f32::as_bytes(&vec![
        1.0f32;
        (max_cubes * max_units) as usize
    ]));
    let output = client.empty((max_cubes * max_units) as usize * size_of::<f32>());

    // Warm up: JIT compilation and pool spin-up must not pollute timings.
    for _ in 0..3 {
        launch_busy(&client, &input, &output, 1, max_units, iters);
        client.read_one(output.clone()).unwrap();
    }

    for units in [4u32, 32] {
        for cubes in [1u32, 8, 32, 128, 256] {
            let mut best = std::time::Duration::MAX;
            for _ in 0..3 {
                let start = Instant::now();
                launch_busy(&client, &input, &output, cubes, units, iters);
                client.read_one(output.clone()).unwrap();
                best = best.min(start.elapsed());
            }
            println!("busy: cubes={cubes:>4} units={units:>2} min_time={best:?}");
        }
    }
}

/// Correctness: every cube must reduce its own slice through its own shared
/// memory and barrier, even when cubes execute concurrently. Odd cube counts
/// exercise grid splits that do not divide evenly into chunks.
#[test]
fn cube_sum_is_correct_per_cube() {
    init_pool();
    let client = CpuRuntime::client(&Default::default());
    for cubes in [1u32, 2, 7, 64, 65] {
        let values: Vec<f32> = (0..cubes * UNITS).map(|i| i as f32).collect();
        let input = client.create_from_slice(f32::as_bytes(&values));
        let output = client.empty(cubes as usize * size_of::<f32>());
        cube_sum::launch(
            &client,
            CubeCount::Static(1, 1, cubes),
            CubeDim::new_1d(UNITS),
            unsafe { BufferArg::from_raw_parts(input, (cubes * UNITS) as usize) },
            unsafe { BufferArg::from_raw_parts(output.clone(), cubes as usize) },
        );
        let bytes = client.read_one(output).unwrap();
        let got = f32::from_bytes(&bytes);
        for (cube, &got) in got.iter().enumerate() {
            let expected: f32 = (0..UNITS as usize)
                .map(|u| (cube * UNITS as usize + u) as f32)
                .sum();
            assert_eq!(got, expected, "cubes={cubes} cube={cube}");
        }
    }
}

/// Correctness under oversubscription: more units than workers, with barriers
/// and several cubes — must not deadlock and must stay correct.
#[test]
fn cube_sum_oversubscribed_units() {
    init_pool();
    let client = CpuRuntime::client(&Default::default());
    let units = 256u32;
    let cubes = 4u32;
    let values: Vec<f32> = (0..cubes * units).map(|i| (i % 7) as f32).collect();
    let input = client.create_from_slice(f32::as_bytes(&values));
    let output = client.empty(cubes as usize * size_of::<f32>());
    cube_sum_wide::launch(
        &client,
        CubeCount::Static(1, 1, cubes),
        CubeDim::new_1d(units),
        unsafe { BufferArg::from_raw_parts(input, (cubes * units) as usize) },
        unsafe { BufferArg::from_raw_parts(output.clone(), cubes as usize) },
    );
    let bytes = client.read_one(output).unwrap();
    let got = f32::from_bytes(&bytes);
    for (cube, &got) in got.iter().enumerate() {
        let expected: f32 = (0..units as usize)
            .map(|u| ((cube * units as usize + u) % 7) as f32)
            .sum();
        assert_eq!(got, expected, "cube={cube}");
    }
}
