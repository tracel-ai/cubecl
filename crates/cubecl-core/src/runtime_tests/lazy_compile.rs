//! Launches whose kernels compile later, together, keep what each launch does and the order it
//! runs in. Every test launches kernels no other test of this binary launches, through comptime
//! values of its own, so its first launches wait for their kernels.

use crate as cubecl;
use alloc::vec;
use cubecl::prelude::*;
use cubecl_common::bytes::Bytes;
use cubecl_runtime::runtime::Runtime;
use cubecl_runtime::server::{CopyDescriptor, Handle};

#[cube(launch)]
fn add(input: &[u32], output: &mut [u32], #[comptime] offset: u32) {
    output[0] = input[0] + offset;
}

#[cube(launch)]
fn add_in_place(buffer: &mut [u32], #[comptime] offset: u32) {
    buffer[0] += offset;
}

#[cube(launch)]
fn double_in_place(buffer: &mut [u32]) {
    buffer[0] *= 2;
}

#[cube(launch)]
fn fill_count(count: &mut [u32], #[comptime] cubes: u32) {
    count[0] = cubes;
    count[1] = 1;
    count[2] = 1;
}

#[cube(launch)]
fn mark(output: &mut [u32], #[comptime] value: u32) {
    output[0] = value;
}

fn client<R: Runtime>() -> Client {
    R::client(&Default::default())
}

fn launch_add(client: &Client, input: &Handle, output: &Handle, offset: u32) {
    add::launch(
        client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        unsafe { BufferArg::from_raw_parts(input.clone(), 1) },
        unsafe { BufferArg::from_raw_parts(output.clone(), 1) },
        offset,
    );
}

fn read_u32(client: &Client, handle: Handle) -> u32 {
    let bytes = client
        .read_one(handle)
        .expect("the buffer should read back");
    u32::from_bytes(&bytes)[0]
}

pub fn a_later_launch_on_a_stream_runs_after_a_pending_one<R: Runtime>() {
    let client = client::<R>();
    let warm = client.create_from_slice(u32::as_bytes(&[1]));
    double_in_place::launch(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        unsafe { BufferArg::from_raw_parts(warm.clone(), 1) },
    );
    assert_eq!(read_u32(&client, warm), 2);

    let buffer = client.create_from_slice(u32::as_bytes(&[1]));
    add_in_place::launch(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        unsafe { BufferArg::from_raw_parts(buffer.clone(), 1) },
        1000,
    );
    double_in_place::launch(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        unsafe { BufferArg::from_raw_parts(buffer.clone(), 1) },
    );

    assert_eq!(read_u32(&client, buffer), (1 + 1000) * 2);
}

pub fn another_stream_reads_a_pending_launch_output<R: Runtime>() {
    let client = client::<R>();
    let input = client.create_from_slice(u32::as_bytes(&[5]));
    let output = client.empty(size_of::<u32>());
    launch_add(&client, &input, &output, 200);

    let read = std::thread::scope(|scope| {
        scope
            .spawn(|| read_u32(&self::client::<R>(), output.clone()))
            .join()
            .expect("the reading thread should finish")
    });

    assert_eq!(read, 205);
}

pub fn another_stream_launch_reads_a_pending_launch_output<R: Runtime>() {
    let client = client::<R>();
    let input = client.create_from_slice(u32::as_bytes(&[5]));
    let middle = client.empty(size_of::<u32>());
    launch_add(&client, &input, &middle, 300);

    let read = std::thread::scope(|scope| {
        scope
            .spawn(|| {
                let client = self::client::<R>();
                let output = client.empty(size_of::<u32>());
                launch_add(&client, &middle, &output, 301);
                read_u32(&client, output)
            })
            .join()
            .expect("the launching thread should finish")
    });

    assert_eq!(read, 5 + 300 + 301);
}

pub fn a_host_write_lands_after_a_pending_launch<R: Runtime>() {
    let client = client::<R>();
    let input = client.create_from_slice(u32::as_bytes(&[5]));
    let output = client.empty(size_of::<u32>());
    launch_add(&client, &input, &output, 400);

    client.write(&input, Bytes::from_elems(vec![50u32]));

    assert_eq!(read_u32(&client, output), 405);
    assert_eq!(read_u32(&client, input), 50);
}

pub fn a_dynamic_count_written_on_the_stream_is_read_after_it<R: Runtime>() {
    let client = client::<R>();
    let count = client.create_from_slice(u32::as_bytes(&[0, 0, 0]));
    let output = client.create_from_slice(u32::as_bytes(&[7]));

    fill_count::launch(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        unsafe { BufferArg::from_raw_parts(count.clone(), 3) },
        1,
    );
    mark::launch(
        &client,
        CubeCount::Dynamic(count.clone().binding()),
        CubeDim::new_1d(1),
        unsafe { BufferArg::from_raw_parts(output.clone(), 1) },
        9,
    );

    assert_eq!(read_u32(&client, output), 9);
}

pub fn a_host_write_to_a_dynamic_count_lands_after_a_pending_launch<R: Runtime>() {
    let client = client::<R>();
    let count = client.create_from_slice(u32::as_bytes(&[1, 1, 1]));
    let output = client.create_from_slice(u32::as_bytes(&[7]));

    mark::launch(
        &client,
        CubeCount::Dynamic(count.clone().binding()),
        CubeDim::new_1d(1),
        unsafe { BufferArg::from_raw_parts(output.clone(), 1) },
        42,
    );
    client.write(&count, Bytes::from_elems(vec![0u32, 0, 0]));

    assert_eq!(read_u32(&client, output), 42);
}

pub fn two_streams_parked_together_read_their_bytes<R: Runtime>() {
    let together = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        for value in [3u32, 4] {
            let together = &together;
            scope.spawn(move || {
                let client = client::<R>();
                let input = client.create_from_slice(u32::as_bytes(&[value]));
                let output = client.empty(size_of::<u32>());
                together.wait();
                launch_add(&client, &input, &output, 500 + value);
                assert_eq!(read_u32(&client, output), 2 * value + 500);
            });
        }
    });
}

pub fn two_streams_parked_together_read_lazy_async<R: Runtime>() {
    let together = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        for value in [3u32, 4] {
            let together = &together;
            scope.spawn(move || {
                let client = client::<R>();
                let input = client.create_from_slice(u32::as_bytes(&[value]));
                let output = client.empty(size_of::<u32>());
                together.wait();
                launch_add(&client, &input, &output, 1100 + value);
                let source = CopyDescriptor::new(output, [1].into(), [1].into(), size_of::<u32>());
                let bytes = cubecl_environment::future::block_on(client.read_lazy_async(source))
                    .expect("the lazy read should succeed");
                assert_eq!(u32::from_bytes(&bytes)[0], 2 * value + 1100);
            });
        }
    });
}

pub fn a_lone_read_is_answered_after_the_delay<R: Runtime>() {
    let client = client::<R>();
    let input = client.create_from_slice(u32::as_bytes(&[6]));
    let output = client.empty(size_of::<u32>());
    launch_add(&client, &input, &output, 600);

    assert_eq!(read_u32(&client, output), 606);
}

pub fn a_sync_on_a_parked_stream_answers<R: Runtime>() {
    let client = client::<R>();
    let input = client.create_from_slice(u32::as_bytes(&[7]));
    let output = client.empty(size_of::<u32>());
    launch_add(&client, &input, &output, 700);

    cubecl_environment::future::reader::read_sync(client.sync_buffers([&output]))
        .expect("the sync should answer once the launch ran");

    assert_eq!(read_u32(&client, output), 707);
}

pub fn a_profile_window_after_a_pending_launch_completes<R: Runtime>() {
    let client = client::<R>();
    let input = client.create_from_slice(u32::as_bytes(&[8]));
    let output = client.empty(size_of::<u32>());
    launch_add(&client, &input, &output, 800);

    let measured = client
        .profile(
            || {
                launch_add(&client, &input, &output, 801);
            },
            "lazy_compile_profile",
        )
        .expect("profiling after a pending launch should succeed");
    let _ = cubecl_environment::future::block_on(measured.1.resolve());

    assert_eq!(read_u32(&client, output), 809);
}

#[allow(missing_docs)]
#[macro_export]
macro_rules! testgen_lazy_compile {
    ($runtime:ty) => {
        #[test]
        fn a_later_launch_on_a_stream_runs_after_a_pending_one() {
            $crate::runtime_tests::lazy_compile::a_later_launch_on_a_stream_runs_after_a_pending_one::<
                $runtime,
            >();
        }

        #[test]
        fn another_stream_reads_a_pending_launch_output() {
            $crate::runtime_tests::lazy_compile::another_stream_reads_a_pending_launch_output::<
                $runtime,
            >();
        }

        #[test]
        fn another_stream_launch_reads_a_pending_launch_output() {
            $crate::runtime_tests::lazy_compile::another_stream_launch_reads_a_pending_launch_output::<
                $runtime,
            >();
        }

        #[test]
        fn a_host_write_lands_after_a_pending_launch() {
            $crate::runtime_tests::lazy_compile::a_host_write_lands_after_a_pending_launch::<
                $runtime,
            >();
        }

        #[test]
        fn two_streams_parked_together_read_their_bytes() {
            $crate::runtime_tests::lazy_compile::two_streams_parked_together_read_their_bytes::<
                $runtime,
            >();
        }

        #[test]
        fn two_streams_parked_together_read_lazy_async() {
            $crate::runtime_tests::lazy_compile::two_streams_parked_together_read_lazy_async::<
                $runtime,
            >();
        }

        #[test]
        fn a_lone_read_is_answered_after_the_delay() {
            $crate::runtime_tests::lazy_compile::a_lone_read_is_answered_after_the_delay::<$runtime>(
            );
        }

        #[test]
        fn a_sync_on_a_parked_stream_answers() {
            $crate::runtime_tests::lazy_compile::a_sync_on_a_parked_stream_answers::<$runtime>();
        }

        #[test]
        fn a_profile_window_after_a_pending_launch_completes() {
            $crate::runtime_tests::lazy_compile::a_profile_window_after_a_pending_launch_completes::<
                $runtime,
            >();
        }
    };
}

/// Deferred-launch tests for dynamic cube counts on backends whose storage buffers can serve as
/// indirect or host-read cube counts (CPU, CUDA, HIP, Metal; wgpu forbids using one pooled buffer
/// as both `STORAGE_READ_WRITE` and `INDIRECT` in the same dispatch).
#[allow(missing_docs)]
#[macro_export]
macro_rules! testgen_lazy_compile_dynamic_count {
    ($runtime:ty) => {
        #[test]
        fn a_dynamic_count_written_on_the_stream_is_read_after_it() {
            $crate::runtime_tests::lazy_compile::a_dynamic_count_written_on_the_stream_is_read_after_it::<
                $runtime,
            >();
        }

        #[test]
        fn a_host_write_to_a_dynamic_count_lands_after_a_pending_launch() {
            $crate::runtime_tests::lazy_compile::a_host_write_to_a_dynamic_count_lands_after_a_pending_launch::<
                $runtime,
            >();
        }
    };
}
