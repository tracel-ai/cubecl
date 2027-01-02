//! Alone in its binary: the configuration is loaded once per process.

use cubecl_core as cubecl;
use cubecl_core::prelude::*;
use cubecl_cpu::CpuRuntime;
use cubecl_server::config::{
    CubeClRuntimeConfig, RuntimeConfig,
    compilation::{BoundsCheckMode, CompilationConfig},
};
use cubecl_server::runtime::Runtime;

#[cube(launch_unchecked)]
fn read_past_end(input: &[u32], index: u32, output: &mut [u32]) {
    output[0] = input[index as usize];
}

#[test]
fn validate_check_mode_validates_an_unchecked_launch() {
    CubeClRuntimeConfig::set(CubeClRuntimeConfig {
        compilation: CompilationConfig {
            check_mode: BoundsCheckMode::Validate,
            ..Default::default()
        },
        ..Default::default()
    });

    let client = CpuRuntime::client(&Default::default());
    let data = (0..128)
        .map(|index| 1000 + index as u32)
        .collect::<Vec<_>>();
    let buffer = client.create_from_slice(u32::as_bytes(&data));
    let input = buffer.offset_end(64 * size_of::<u32>() as u64);
    let output = client.empty(size_of::<u32>());

    unsafe {
        read_past_end::launch_unchecked(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            BufferArg::from_raw_parts(input, 64),
            70,
            BufferArg::from_raw_parts(output.clone(), 1),
        );
    }

    let bytes = client
        .read_one(output)
        .expect("the output should be written");
    assert_eq!(u32::from_bytes(&bytes), &[data[63]]);
}
