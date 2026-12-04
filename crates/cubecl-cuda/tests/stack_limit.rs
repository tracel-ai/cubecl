#![cfg(any(target_os = "linux", target_os = "windows"))]

//! An explicit memory cleanup gives back the per-thread stack a launch grew. A binary of its own:
//! the stack is the whole context's, and another test's launches would move it under this one.

use cubecl_core as cubecl;
use cubecl_core::prelude::*;
use cubecl_cuda::{CudaDevice, CudaRuntime};
use cubecl_server::runtime::Runtime;
use cudarc::driver::result::{ctx, device, primary_ctx};
use cudarc::driver::sys::CUlimit;

/// The values each unit keeps in its local array: 16 KiB of `f32`, far past what registers hold,
/// so the array lives in the unit's stack.
const LOCAL_VALUES: usize = 4096;

/// The units of the one cube launched.
const UNITS: u32 = 32;

/// Fills a local array of `n` values, then writes back the one an index the compiler cannot
/// resolve picks: the array has to live in local memory, which sizes the launch's per-thread
/// stack.
///
/// - `output`: one value per unit of the launch, each one of its unit's local array.
#[cube(launch)]
fn through_local_memory(output: &mut [f32], #[comptime] n: usize) {
    let mut local = Array::<f32>::new(n);
    for i in 0..n {
        local[i] = f32::cast_from(i);
    }
    output[ABSOLUTE_POS] = local[(ABSOLUTE_POS * 7) % n];
}

/// The per-thread stack of device 0's primary context, the one its client runs on, read from
/// this thread.
fn stack_bytes() -> usize {
    let device = device::get(0).expect("device 0 should be there to read");
    // SAFETY: the primary context is retained for the read and released after it, and is made
    // current on this thread only, where nothing else runs on it.
    unsafe {
        let context = primary_ctx::retain(device).expect("the primary context should retain");
        ctx::set_current(context).expect("the primary context should become current");
        let bytes = ctx::get_limit(CUlimit::CU_LIMIT_STACK_SIZE)
            .expect("a current context should answer its stack limit");
        primary_ctx::release(device).expect("the primary context should release");
        bytes
    }
}

#[test]
fn a_cleanup_gives_back_the_stack_a_launch_grew() {
    let client = CudaRuntime::client(&CudaDevice::new(0));
    let output = client.empty(UNITS as usize * core::mem::size_of::<f32>());
    client
        .read_one(output.clone())
        .expect("the empty buffer should read back");
    let at_creation = stack_bytes();

    through_local_memory::launch(
        &client,
        CubeCount::new_single(),
        CubeDim::new_1d(UNITS),
        // SAFETY: the handle holds `UNITS` values of `f32`.
        unsafe { BufferArg::from_raw_parts(output.clone(), UNITS as usize) },
        LOCAL_VALUES,
    );
    client.read_one(output).expect("the launch should run");
    let grown = stack_bytes();
    assert!(
        grown > at_creation,
        "the kernel should grow the stack, or this test checks nothing: \
         {at_creation} then {grown} bytes"
    );
    client
        .memory_cleanup()
        .expect("no stream records, so the cleanup should run");

    assert_eq!(stack_bytes(), at_creation);
}
