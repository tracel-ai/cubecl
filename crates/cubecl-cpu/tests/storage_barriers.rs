//! Storage barriers on the CPU runtime.

use cubecl_core as cubecl;
use cubecl_core::prelude::*;
use cubecl_cpu::CpuRuntime;
use cubecl_server::runtime::Runtime;

#[cube(launch)]
fn storage_publish(output: &mut [u32], #[comptime] system: bool) {
    let base = CUBE_POS * CUBE_DIM as usize;
    output[base + UNIT_POS as usize] = UNIT_POS + 1;
    if system {
        sync_system();
    } else {
        sync_storage();
    }
    if UNIT_POS == 0 {
        output[base] = output[base + 1];
    }
}

#[cube(launch)]
fn storage_uniform_load(input: &[u32], output: &mut [u32]) {
    output[UNIT_POS as usize] = workgroup_uniform_load(&input[0]);
}

#[test]
fn storage_and_system_barriers_publish_global_writes() {
    let client = CpuRuntime::client(&Default::default());
    for system in [false, true] {
        let output = client.create_from_slice(u32::as_bytes(&[0; 4]));
        // No shared memory: the barrier alone must trigger parallel scheduling.
        storage_publish::launch(
            &client,
            CubeCount::new_1d(2),
            CubeDim::new_1d(2),
            unsafe { BufferArg::from_raw_parts(output.clone(), 4) },
            system,
        );
        let bytes = client.read_one(output).unwrap();
        assert_eq!(u32::from_bytes(&bytes), &[2; 4], "system={system}");
    }
}

#[test]
fn a_uniform_load_of_storage_runs_every_unit_at_once() {
    let client = CpuRuntime::client(&Default::default());
    // More units than the pool starts with, so a barrier completes only if the pool grows.
    let units = 256;
    let input = client.create_from_slice(u32::as_bytes(&[7]));
    let output = client.empty(units * size_of::<u32>());
    storage_uniform_load::launch(
        &client,
        CubeCount::new_1d(1),
        CubeDim::new_1d(units as u32),
        unsafe { BufferArg::from_raw_parts(input, 1) },
        unsafe { BufferArg::from_raw_parts(output.clone(), units) },
    );
    let bytes = client.read_one(output).unwrap();
    assert_eq!(u32::from_bytes(&bytes), vec![7; units]);
}
