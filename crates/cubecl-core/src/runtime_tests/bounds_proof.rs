use crate::prelude::*;
use crate::{self as cubecl};
use cubecl_runtime::runtime::Runtime;

const SINGLE: u32 = 1;

#[cube]
fn write_assumed(output: &mut [u32], value: u32) {
    assume(value > 0u32);
    output[0] = value;
}

#[cube]
fn write_asserted(output: &mut [u32], value: u32) {
    cube_assert(value > 0u32, "value should be positive");
    output[0] = value;
}

#[cube(launch)]
pub fn kernel_assume_true(output: &mut [u32], value: u32) {
    if UNIT_POS == 0 {
        write_assumed(output, value);
    }
}

#[cube(launch)]
pub fn kernel_cube_assert_true(output: &mut [u32], value: u32) {
    if UNIT_POS == 0 {
        write_asserted(output, value);
    }
}

pub fn test_assume_true_keeps_kernel_result<R: Runtime>(client: Client) {
    let handle = client.empty(core::mem::size_of::<u32>());
    kernel_assume_true::launch(
        &client,
        CubeCount::Static(SINGLE, SINGLE, SINGLE),
        CubeDim::new_1d(1),
        unsafe { BufferArg::from_raw_parts(handle.clone(), 1) },
        7u32,
    );
    let actual = client.read_one_unchecked(handle);
    assert_eq!(u32::from_bytes(&actual)[0], 7);
}

pub fn test_cube_assert_passes_when_true<R: Runtime>(client: Client) {
    let handle = client.empty(core::mem::size_of::<u32>());
    kernel_cube_assert_true::launch(
        &client,
        CubeCount::Static(SINGLE, SINGLE, SINGLE),
        CubeDim::new_1d(1),
        unsafe { BufferArg::from_raw_parts(handle.clone(), 1) },
        7u32,
    );
    let actual = client.read_one_unchecked(handle);
    assert_eq!(u32::from_bytes(&actual)[0], 7);
}

#[allow(missing_docs)]
#[macro_export]
macro_rules! testgen_bounds_proof {
    () => {
        use super::*;

        #[$crate::runtime_tests::test_log::test]
        fn test_assume_true_keeps_kernel_result() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::bounds_proof::test_assume_true_keeps_kernel_result::<
                TestRuntime,
            >(client);
        }

        #[$crate::runtime_tests::test_log::test]
        fn test_cube_assert_passes_when_true() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::bounds_proof::test_cube_assert_passes_when_true::<
                TestRuntime,
            >(client);
        }
    };
}
