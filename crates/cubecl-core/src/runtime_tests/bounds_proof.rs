use crate::prelude::*;
use crate::{self as cubecl};
use alloc::vec;
use cubecl_runtime::{
    runtime::Runtime,
    server::{LaunchError, ServerError},
};

const SINGLE: u32 = 1;
const COPIED: [u32; 4] = [3, 5, 7, 11];
const INPUT_BINDING: usize = 0;
const OUTPUT_BINDING: usize = 1;
const TOO_MANY_UNITS: u32 = 8;
const SHORT_LEN: usize = 2;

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

#[cube(launch)]
pub fn kernel_copy_by_position(input: &[u32], output: &mut [u32]) {
    output[ABSOLUTE_POS] = input[ABSOLUTE_POS];
}

fn covers_both_buffers() -> LaunchContract {
    LaunchContract::checked(vec![
        ContractFact::BufferCoversGrid {
            binding: INPUT_BINDING,
        },
        ContractFact::BufferCoversGrid {
            binding: OUTPUT_BINDING,
        },
    ])
}

fn launch_copy(client: &Client, units: u32, len: usize) -> cubecl_runtime::server::Handle {
    let copied = &COPIED[..len];
    let input = client.create_from_slice(u32::as_bytes(copied));
    let output = client.empty(core::mem::size_of_val(copied));
    kernel_copy_by_position::launch_with_contract(
        client,
        CubeCount::Static(SINGLE, SINGLE, SINGLE),
        CubeDim::new_1d(units),
        covers_both_buffers(),
        unsafe { BufferArg::from_raw_parts(input, len) },
        unsafe { BufferArg::from_raw_parts(output.clone(), len) },
    );
    output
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

/// A launch whose buffers cover its grid runs under the contract, and one whose grid is larger
/// than a buffer is refused on the contract instead of reading out of bounds, whether the grid
/// grows or the buffers shrink under the same kernel.
pub fn test_host_checked_contract_elides_and_runs<R: Runtime>(client: Client) {
    let units = COPIED.len() as u32;
    let output = launch_copy(&client, units, COPIED.len());
    let actual = client.read_one_unchecked(output);
    assert_eq!(u32::from_bytes(&actual), COPIED);

    let larger_grid = launch_copy(&client, TOO_MANY_UNITS, COPIED.len());
    assert_refused_on_contract(&client, larger_grid);

    let shorter_buffer = launch_copy(&client, units, SHORT_LEN);
    assert_refused_on_contract(&client, shorter_buffer);
}

fn assert_refused_on_contract(client: &Client, output: cubecl_runtime::server::Handle) {
    let err = client
        .read_one(output)
        .expect_err("a launch that breaks its contract never wrote the buffer");
    let ServerError::Several { mut errors, .. } = err else {
        panic!("a read of an unwritten buffer reports its failures, got: {err}");
    };
    match errors.remove(0) {
        ServerError::Unwritten { root, .. } => match *root {
            ServerError::Launch(LaunchError::ContractViolated { message, .. }) => {
                assert!(message.contains("one element per unit"), "{message}");
            }
            other => panic!("should be a contract violation, is {other:?}"),
        },
        other => panic!("should be an unwritten-bytes report, is {other:?}"),
    }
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
        fn test_host_checked_contract_elides_and_runs() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::bounds_proof::test_host_checked_contract_elides_and_runs::<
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
