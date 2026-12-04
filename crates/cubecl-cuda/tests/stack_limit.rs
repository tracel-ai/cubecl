#![cfg(any(target_os = "linux", target_os = "windows"))]

//! An explicit memory cleanup gives back the per-thread stack a launch grew. A binary of its own:
//! the stack is the whole context's, and another test's launches would move it under this one.

use cubecl_core as cubecl;
use cubecl_core::prelude::*;
use cubecl_core::server::Handle;
use cubecl_cuda::{CudaDevice, CudaRuntime};
use cubecl_server::runtime::Runtime;
use cudarc::driver::result::{ctx, device, primary_ctx};
use cudarc::driver::sys::CUlimit;
use std::sync::{Mutex, MutexGuard};

/// The values each unit keeps in its local array: 16 KiB of `f32`, far past what registers hold,
/// so the array lives in the unit's stack.
const LOCAL_VALUES: usize = 4096;

/// The units of the one cube launched.
const UNITS: u32 = 32;

/// What each unit's index is multiplied by to pick the value it writes back.
const PICK_STRIDE: usize = 7;

/// The tests read and move one stack, the context's, and a capture must not overlap another
/// thread's work: they run one at a time.
static STACK: Mutex<()> = Mutex::new(());

/// Fills a local array of `n` values, then writes back the one an index the compiler cannot
/// resolve picks: the array has to live in local memory, which sizes the launch's per-thread
/// stack.
///
/// - `output`: one value per unit of the launch, each one of its unit's local array.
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

/// A buffer of one `f32` per unit, read back once so the context is open.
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

/// Launches the kernel and reads its output back, so the stack has grown once it returns.
fn grow_the_stack(client: &Client, output: &Handle) {
    let before = stack_bytes();
    launch_through_local_memory(client, output);
    client
        .read_one(output.clone())
        .expect("the launch should run");
    let grown = stack_bytes();
    assert!(
        grown > before,
        "the kernel should grow the stack, or the test checks nothing: {before} then {grown} bytes"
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

/// A graph recorded while the stack was grown still runs once a cleanup has set the stack back:
/// its replay grows the stack again, as a launch does.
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

    // SAFETY: `output`, the only buffer the graph touches, stays alive and is read back on the
    // capture stream, by the same client, once the replay is queued.
    unsafe { graph.replay() }.expect("the replay should be queued");
    let replayed = client.read_one(output).expect("the replay should run");

    let expected: Vec<f32> = (0..UNITS)
        .map(|unit| ((unit as usize * PICK_STRIDE) % LOCAL_VALUES) as f32)
        .collect();
    assert_eq!(f32::from_bytes(&replayed), expected.as_slice());
}
