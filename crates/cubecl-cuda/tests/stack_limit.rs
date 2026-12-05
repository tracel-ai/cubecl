#![cfg(any(target_os = "linux", target_os = "windows"))]

//! An explicit memory cleanup sets the per-thread stack size back. In its own binary: the stack
//! size is the whole context's.

use cubecl_core as cubecl;
use cubecl_core::prelude::*;
use cubecl_core::server::Handle;
use cubecl_cuda::{CudaDevice, CudaRuntime};
use cubecl_server::runtime::Runtime;
use cudarc::driver::result::{ctx, device, primary_ctx};
use cudarc::driver::sys::CUlimit;
use std::sync::{Mutex, MutexGuard};

/// Values in each unit's local array: 16 KiB, too large for registers.
const LOCAL_VALUES: usize = 4096;

/// Units of the one cube launched.
const UNITS: u32 = 32;

/// Stride of the index each unit reads its local array at.
const PICK_STRIDE: usize = 7;

/// Serializes the tests: they share the context's stack size, and a capture must not overlap
/// other work.
static STACK: Mutex<()> = Mutex::new(());

/// Fills a local array of `n` values and writes back one, read at an index the compiler cannot
/// resolve, so the array lives in the stack.
///
/// - `output`: one value per unit, read from its local array.
#[cube(launch)]
fn through_local_memory(output: &mut [f32], #[comptime] n: usize, #[comptime] stride: usize) {
    let mut local = Array::<f32>::new(n);
    for i in 0..n {
        local[i] = f32::cast_from(i);
    }
    output[ABSOLUTE_POS] = local[(ABSOLUTE_POS * stride) % n];
}

fn hold_the_stack() -> MutexGuard<'static, ()> {
    STACK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// One `f32` per unit, read back once so the context is open.
fn output_of(client: &Client) -> Handle {
    let output = client.empty(UNITS as usize * core::mem::size_of::<f32>());
    client
        .read_one(output.clone())
        .expect("the empty buffer should read back");
    output
}

fn launch_through_local_memory(client: &Client, output: &Handle) {
    through_local_memory::launch(
        client,
        CubeCount::new_single(),
        CubeDim::new_1d(UNITS),
        // SAFETY: the handle holds `UNITS` values of `f32`.
        unsafe { BufferArg::from_raw_parts(output.clone(), UNITS as usize) },
        LOCAL_VALUES,
        PICK_STRIDE,
    );
}

/// The per-thread stack size of device 0's primary context, the one its client runs on.
fn stack_bytes() -> usize {
    let device = device::get(0).expect("device 0 should be there to read");
    // SAFETY: the primary context is retained for the read and released after it.
    unsafe {
        let context = primary_ctx::retain(device).expect("the primary context should retain");
        ctx::set_current(context).expect("the primary context should become current");
        let bytes = ctx::get_limit(CUlimit::CU_LIMIT_STACK_SIZE)
            .expect("a current context should answer its stack limit");
        primary_ctx::release(device).expect("the primary context should release");
        bytes
    }
}

/// Runs the kernel to completion, which grows the stack size.
fn grow_the_stack(client: &Client, output: &Handle) {
    let before = stack_bytes();
    launch_through_local_memory(client, output);
    client
        .read_one(output.clone())
        .expect("the launch should run");
    let grown = stack_bytes();
    assert!(
        grown > before,
        "the kernel should grow the stack: {before} then {grown} bytes"
    );
}

#[test]
fn a_cleanup_gives_back_the_stack_a_launch_grew() {
    let _stack = hold_the_stack();
    let client = CudaRuntime::client(&CudaDevice::new(0));
    let output = output_of(&client);
    client
        .memory_cleanup()
        .expect("no stream records, so the cleanup should run");
    let at_creation = stack_bytes();
    grow_the_stack(&client, &output);

    client
        .memory_cleanup()
        .expect("no stream records, so the cleanup should run");

    assert_eq!(stack_bytes(), at_creation);
}

/// A graph captured while the stack was grown replays correctly after a cleanup set it back.
#[test]
fn a_graph_captured_before_a_cleanup_replays_after_it() {
    let _stack = hold_the_stack();
    let client = CudaRuntime::client(&CudaDevice::new(0));
    let output = output_of(&client);
    grow_the_stack(&client, &output);
    let (graph, ()) = client
        .capture(|| launch_through_local_memory(&client, &output))
        .expect("the capture should record");
    client
        .memory_cleanup()
        .expect("no stream records, so the cleanup should run");

    // SAFETY: `output`, the only buffer the graph touches, is alive and read back by the same
    // client.
    unsafe { graph.replay() }.expect("the replay should be queued");
    let replayed = client.read_one(output).expect("the replay should run");

    let expected: Vec<f32> = (0..UNITS)
        .map(|unit| ((unit as usize * PICK_STRIDE) % LOCAL_VALUES) as f32)
        .collect();
    assert_eq!(f32::from_bytes(&replayed), expected.as_slice());
}
