//! Validates deferred cross-stream batch JIT compilation on the CPU runtime.

use core::time::Duration;
use std::sync::mpsc;

use cubecl_core as cubecl;
use cubecl_core::prelude::*;
use cubecl_cpu::CpuRuntime;
use cubecl_server::runtime::Runtime;

cubecl_core::testgen_lazy_compile!(cubecl_cpu::CpuRuntime);
cubecl_core::testgen_lazy_compile_dynamic_count!(cubecl_cpu::CpuRuntime);

/// Long enough for any answer of a test to arrive on a loaded machine; reaching it fails the
/// test instead of hanging it.
const WATCHDOG: Duration = Duration::from_secs(60);

#[cube(launch)]
fn add_exclusive(input: &[u32], output: &mut [u32], #[comptime] offset: u32) {
    output[0] = input[0] + offset;
}

/// A read inside `exclusive` runs on the device's own runner thread: it is answered there,
/// after the launch another stream left waiting for its kernel, rather than waiting for a
/// wakeup that runner cannot run while it serves the exclusive call.
#[test]
fn an_exclusive_read_behind_another_streams_launch_reads_its_bytes() {
    let (sender, answered) = mpsc::channel();
    std::thread::spawn(move || {
        let client = CpuRuntime::client(&Default::default());
        let input = client.create_from_slice(u32::as_bytes(&[5]));
        let output = client.empty(size_of::<u32>());
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let client = CpuRuntime::client(&Default::default());
                add_exclusive::launch(
                    &client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(1),
                    unsafe { BufferArg::from_raw_parts(input.clone(), 1) },
                    unsafe { BufferArg::from_raw_parts(output.clone(), 1) },
                    900,
                );
            });
        });
        let read = client
            .exclusive(|| client.read_one(output))
            .expect("the exclusive call should run");
        drop(sender.send(read));
    });

    let bytes = answered
        .recv_timeout(WATCHDOG)
        .expect("the read inside exclusive should be answered")
        .expect("the read should succeed");

    assert_eq!(bytes.len(), size_of::<u32>());
    assert_eq!(u32::from_bytes(&bytes), [905]);
}

/// A lazy async read inside `exclusive` runs on the device's own runner thread: its parked check
/// resolves inline behind the launch another stream left waiting, rather than waiting for a wakeup
/// that runner cannot run while serving `exclusive`.
#[test]
fn an_exclusive_read_lazy_async_behind_another_streams_launch_reads_its_bytes() {
    let (sender, answered) = mpsc::channel();
    std::thread::spawn(move || {
        let client = CpuRuntime::client(&Default::default());
        let input = client.create_from_slice(u32::as_bytes(&[5]));
        let output = client.empty(size_of::<u32>());
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let client = CpuRuntime::client(&Default::default());
                add_exclusive::launch(
                    &client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(1),
                    unsafe { BufferArg::from_raw_parts(input.clone(), 1) },
                    unsafe { BufferArg::from_raw_parts(output.clone(), 1) },
                    901,
                );
            });
        });
        let source = cubecl_core::server::CopyDescriptor::new(
            output,
            [1].into(),
            [1].into(),
            size_of::<u32>(),
        );
        let read = client
            .exclusive(|| cubecl_environment::future::block_on(client.read_lazy_async(source)))
            .expect("the exclusive call should run");
        drop(sender.send(read));
    });

    let bytes = answered
        .recv_timeout(WATCHDOG)
        .expect("the lazy read inside exclusive should be answered")
        .expect("the lazy read should succeed");

    assert_eq!(bytes.len(), size_of::<u32>());
    assert_eq!(u32::from_bytes(&bytes), [906]);
}
