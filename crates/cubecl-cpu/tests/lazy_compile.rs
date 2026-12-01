//! Launches whose kernels compile later, together, keep what each launch does and the order it
//! runs in. Every test launches kernels no other test of this binary launches, through comptime
//! values of its own, so its first launches wait for their kernels.

use cubecl_common::bytes::Bytes;
use cubecl_core as cubecl;
use cubecl_core::prelude::*;
use cubecl_cpu::CpuRuntime;
use cubecl_server::{runtime::Runtime, server::Handle};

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
fn mark(output: &mut [u32]) {
    output[0] = 9;
}

fn client() -> Client {
    CpuRuntime::client(&Default::default())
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

#[test]
fn two_streams_each_read_their_first_launch() {
    std::thread::scope(|scope| {
        for value in [1u32, 2] {
            scope.spawn(move || {
                let client = client();
                let input = client.create_from_slice(u32::as_bytes(&[value]));
                let output = client.empty(size_of::<u32>());
                launch_add(&client, &input, &output, 100 + value);
                assert_eq!(read_u32(&client, output), 2 * value + 100);
            });
        }
    });
}

#[test]
fn a_later_launch_on_a_stream_runs_after_a_pending_one() {
    let client = client();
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

#[test]
fn another_stream_reads_a_pending_launch_output() {
    let client = client();
    let input = client.create_from_slice(u32::as_bytes(&[5]));
    let output = client.empty(size_of::<u32>());
    launch_add(&client, &input, &output, 200);

    let read = std::thread::scope(|scope| {
        scope
            .spawn(|| read_u32(&self::client(), output.clone()))
            .join()
            .expect("the reading thread should finish")
    });

    assert_eq!(read, 205);
}

#[test]
fn another_stream_launch_reads_a_pending_launch_output() {
    let client = client();
    let input = client.create_from_slice(u32::as_bytes(&[5]));
    let middle = client.empty(size_of::<u32>());
    launch_add(&client, &input, &middle, 300);

    let read = std::thread::scope(|scope| {
        scope
            .spawn(|| {
                let client = self::client();
                let output = client.empty(size_of::<u32>());
                launch_add(&client, &middle, &output, 301);
                read_u32(&client, output)
            })
            .join()
            .expect("the launching thread should finish")
    });

    assert_eq!(read, 5 + 300 + 301);
}

#[test]
fn a_host_write_lands_after_a_pending_launch() {
    let client = client();
    let input = client.create_from_slice(u32::as_bytes(&[5]));
    let output = client.empty(size_of::<u32>());
    launch_add(&client, &input, &output, 400);

    client.write(&input, Bytes::from_elems(vec![50u32]));

    assert_eq!(read_u32(&client, output), 405);
    assert_eq!(read_u32(&client, input), 50);
}

#[test]
fn a_dynamic_count_written_on_the_stream_is_read_after_it() {
    let client = client();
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
        CubeCount::Dynamic(count.binding()),
        CubeDim::new_1d(1),
        unsafe { BufferArg::from_raw_parts(output.clone(), 1) },
    );

    assert_eq!(read_u32(&client, output), 9);
}

#[test]
fn two_streams_parked_together_read_their_bytes() {
    let together = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        for value in [3u32, 4] {
            let together = &together;
            scope.spawn(move || {
                let client = client();
                let input = client.create_from_slice(u32::as_bytes(&[value]));
                let output = client.empty(size_of::<u32>());
                together.wait();
                launch_add(&client, &input, &output, 500 + value);
                assert_eq!(read_u32(&client, output), 2 * value + 500);
            });
        }
    });
}

#[test]
fn a_lone_read_is_answered_after_the_delay() {
    let client = client();
    let input = client.create_from_slice(u32::as_bytes(&[6]));
    let output = client.empty(size_of::<u32>());
    launch_add(&client, &input, &output, 600);

    assert_eq!(read_u32(&client, output), 606);
}

#[test]
fn a_sync_on_a_parked_stream_answers() {
    let client = client();
    let input = client.create_from_slice(u32::as_bytes(&[7]));
    let output = client.empty(size_of::<u32>());
    launch_add(&client, &input, &output, 700);

    cubecl_environment::future::reader::read_sync(client.sync_buffers([&output]))
        .expect("the sync should answer once the launch ran");

    assert_eq!(read_u32(&client, output), 707);
}
