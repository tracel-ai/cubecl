//! A launch that waits for a kernel failing to compile, through the client's device and the
//! process-wide threadpool.

use cubecl_core as cubecl;
use cubecl_core::prelude::*;

use crate::CpuRuntime;
use cubecl_server::runtime::Runtime;

/// Copies `input` to `output`, unless `refuse` makes its expansion panic.
#[cube(launch)]
fn copy_refusing(input: &[u32], output: &mut [u32], #[comptime] refuse: bool) {
    comptime!(assert!(!refuse, "this kernel refuses to expand"));
    output[0] = input[0];
}

#[test]
fn a_pending_launch_that_fails_to_compile_fails_its_outputs() {
    let client = CpuRuntime::client(&Default::default());
    let input = client.create_from_slice(u32::as_bytes(&[3]));
    let output = client.create_from_slice(u32::as_bytes(&[7]));

    copy_refusing::launch(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        unsafe { BufferArg::from_raw_parts(input.clone(), 1) },
        unsafe { BufferArg::from_raw_parts(output.clone(), 1) },
        true,
    );

    assert!(
        client.read_one(output).is_err(),
        "the output of a launch whose kernel failed should carry the failure"
    );
    let input = client
        .read_one(input)
        .expect("an input of a failed launch should read");
    assert_eq!(u32::from_bytes(&input), &[3]);
}
