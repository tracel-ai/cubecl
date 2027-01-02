//! Cross-stream correctness tests for the native Metal backend.
//!
//! `StreamId` is derived from the OS thread, so a single [`Client`] drives a
//! different stream per thread, and each stream owns its own `memory_management`. A
//! buffer therefore lives only in its origin stream's manager. These tests allocate a
//! binding on one stream and consume it on another to exercise cross-stream resolution
//! and synchronization.

use cubecl_common::stream::StreamId;
use cubecl_core::{self as cubecl, prelude::*};
use cubecl_server::{memory_management::MemoryScope, runtime::Runtime};

type R = crate::MetalRuntime;

#[cube(launch_unchecked)]
fn add_one_kernel(input: &[u32], output: &mut [u32]) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS] + 1;
    }
}

#[cube(launch_unchecked)]
fn copy_kernel(input: &[u32], output: &mut [u32]) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS];
    }
}

fn client() -> Client {
    let device = Default::default();
    R::client(&device)
}

/// Allocate an input on a spawned thread (a different `StreamId`), then consume it on
/// the main thread, where it must be resolved from the spawned stream's memory manager.
#[test]
fn cross_thread_binding_read_on_other_stream() {
    let client = client();

    // Produce the input on another thread => binding.stream != main stream.
    let input = {
        let client = client.clone();
        std::thread::spawn(move || client.create_from_slice(u32::as_bytes(&[10, 20, 30, 40])))
            .join()
            .unwrap()
    };

    let n = 4usize;
    let output = client.empty(n * core::mem::size_of::<u32>());

    unsafe {
        add_one_kernel::launch_unchecked(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(64),
            BufferArg::from_raw_parts(input.clone(), n),
            BufferArg::from_raw_parts(output.clone(), n),
        );
    }

    let bytes = client.read_one_unchecked(output.clone());
    let actual = u32::from_bytes(&bytes);

    assert_eq!(actual, &[11, 21, 31, 41]);
}

/// Iterated to widen the race window for a missed cross-stream wait: the producer thread
/// writes the data and the consumer must observe those writes.
#[test]
fn cross_thread_producer_consumer_dependency() {
    let client = client();
    let n = 256usize;

    for iter in 0..100u32 {
        let base = iter;
        let expected: Vec<u32> = (0..n as u32).map(|i| i.wrapping_add(base)).collect();

        // Producer thread: allocate + fill the input on its own stream.
        let input = {
            let client = client.clone();
            let data = expected.clone();
            std::thread::spawn(move || client.create_from_slice(u32::as_bytes(&data)))
                .join()
                .unwrap()
        };

        let output = client.empty(n * core::mem::size_of::<u32>());

        unsafe {
            copy_kernel::launch_unchecked(
                &client,
                CubeCount::Static(n.div_ceil(64) as u32, 1, 1),
                CubeDim::new_1d(64),
                BufferArg::from_raw_parts(input.clone(), n),
                BufferArg::from_raw_parts(output.clone(), n),
            );
        }

        let bytes = client.read_one_unchecked(output.clone());
        let actual = u32::from_bytes(&bytes);
        assert_eq!(actual, expected.as_slice(), "mismatch on iteration {iter}");
    }
}

/// Regression test ensuring repeated launches binding a large buffer followed by
/// `read_one_unchecked` complete cleanly when waiting on the backing command buffer.
#[test]
fn large_buffer_repeated_launch_and_read_one_completes() {
    let client = client();
    let big_words = (48 * 1024 * 1024) / core::mem::size_of::<u32>();
    let input = client.create_from_slice(u32::as_bytes(&vec![41; big_words]));
    let out_words = 64usize;
    let output = client.empty(out_words * core::mem::size_of::<u32>());

    for iter in 0..200u32 {
        unsafe {
            add_one_kernel::launch_unchecked(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(64),
                BufferArg::from_raw_parts(input.clone(), out_words),
                BufferArg::from_raw_parts(output.clone(), out_words),
            );
        }
        if iter % 25 == 24 {
            let bytes = client.read_one_unchecked(output.clone());
            assert_eq!(u32::from_bytes(&bytes), &[42; 64]);
        }
    }
    let bytes = client.read_one_unchecked(output);
    assert_eq!(u32::from_bytes(&bytes), &[42; 64]);
}

/// Cross-stream dynamic dispatch: the indirect cube-count buffer is produced on a
/// different stream than the launch. If its origin stream isn't synced before the GPU
/// reads it, the dispatch dims are stale.
#[test]
fn cross_thread_dynamic_cube_count() {
    let client = client();
    let n = 128usize;
    let groups = n.div_ceil(64) as u32;

    for iter in 0..50u32 {
        let data: Vec<u32> = (0..n as u32).map(|i| i.wrapping_add(iter)).collect();

        // Produce BOTH the input and the indirect dispatch buffer on another stream.
        let (input, count) = {
            let client = client.clone();
            let data = data.clone();
            std::thread::spawn(move || {
                let input = client.create_from_slice(u32::as_bytes(&data));
                let count = client.create_from_slice(u32::as_bytes(&[groups, 1, 1]));
                (input, count)
            })
            .join()
            .unwrap()
        };

        let output = client.empty(n * core::mem::size_of::<u32>());

        unsafe {
            copy_kernel::launch_unchecked(
                &client,
                CubeCount::Dynamic(count.binding()),
                CubeDim::new_1d(64),
                BufferArg::from_raw_parts(input.clone(), n),
                BufferArg::from_raw_parts(output.clone(), n),
            );
        }

        let bytes = client.read_one_unchecked(output.clone());
        let actual = u32::from_bytes(&bytes);
        assert_eq!(actual, data.as_slice(), "mismatch on iteration {iter}");
    }
}

/// Staged async GPU-to-host readback must snapshot the buffer in stream order before a
/// subsequent GPU write overwrites the same buffer on the same stream.
#[test]
fn async_readback_snapshots_before_subsequent_gpu_overwrite() {
    let client = client();
    let n = 256usize;

    for iter in 0..64u32 {
        let initial: Vec<u32> = (0..n as u32).map(|i| i.wrapping_add(iter * 10)).collect();
        let after_first: Vec<u32> = initial.iter().map(|v| v.wrapping_add(1)).collect();
        let after_second: Vec<u32> = after_first.iter().map(|v| v.wrapping_add(1)).collect();

        let src = client.create_from_slice(u32::as_bytes(&initial));
        let buf = client.empty(n * core::mem::size_of::<u32>());

        // First GPU write: `buf = src + 1` (makes stream non-idle so `read_async` takes the
        // staged blit readback path).
        unsafe {
            add_one_kernel::launch_unchecked(
                &client,
                CubeCount::Static(n.div_ceil(64) as u32, 1, 1),
                CubeDim::new_1d(64),
                BufferArg::from_raw_parts(src.clone(), n),
                BufferArg::from_raw_parts(buf.clone(), n),
            );
        }

        // Enqueue the async readback without awaiting it yet.
        let snapshot_future = client.read_async(vec![buf.clone()]);

        // Immediately overwrite `buf` in place on the same stream: `buf = buf + 1`.
        unsafe {
            add_one_kernel::launch_unchecked(
                &client,
                CubeCount::Static(n.div_ceil(64) as u32, 1, 1),
                CubeDim::new_1d(64),
                BufferArg::from_raw_parts(buf.clone(), n),
                BufferArg::from_raw_parts(buf.clone(), n),
            );
        }

        let snapshot_bytes = cubecl_common::future::block_on(snapshot_future)
            .expect("staged async readback should succeed");
        let snapshot = u32::from_bytes(&snapshot_bytes[0]);
        assert_eq!(
            snapshot,
            after_first.as_slice(),
            "async readback saw overwritten data on iteration {iter}"
        );

        let final_bytes = client.read_one_unchecked(buf.clone());
        let final_vals = u32::from_bytes(&final_bytes);
        assert_eq!(
            final_vals,
            after_second.as_slice(),
            "subsequent GPU write mismatch on iteration {iter}"
        );
    }
}

/// Staged async host-to-GPU write must execute in stream order after prior GPU reads of the
/// destination buffer so overwriting `src` immediately after launching `copy_kernel(src -> dst)`
/// never corrupts `dst`.
#[test]
fn async_host_write_preserves_prior_gpu_read() {
    let client = client();
    let n = 256usize;
    let poison = vec![0xDEAD_BEEFu32; n];
    let poison_bytes = cubecl_common::bytes::Bytes::from_bytes_vec(u32::as_bytes(&poison).to_vec());

    for iter in 0..64u32 {
        let initial: Vec<u32> = (0..n as u32).map(|i| i.wrapping_add(iter * 17)).collect();
        let src = client.create_from_slice(u32::as_bytes(&initial));
        let dst = client.empty(n * core::mem::size_of::<u32>());

        unsafe {
            copy_kernel::launch_unchecked(
                &client,
                CubeCount::Static(n.div_ceil(64) as u32, 1, 1),
                CubeDim::new_1d(64),
                BufferArg::from_raw_parts(src.clone(), n),
                BufferArg::from_raw_parts(dst.clone(), n),
            );
        }

        // Immediately overwrite `src` from the host while `copy_kernel` is in flight.
        client.write(&src, poison_bytes.clone());

        let dst_bytes = client.read_one_unchecked(dst.clone());
        assert_eq!(
            u32::from_bytes(&dst_bytes),
            initial.as_slice(),
            "async host write clobbered prior GPU read on iteration {iter}"
        );
        let src_bytes = client.read_one_unchecked(src.clone());
        assert_eq!(
            u32::from_bytes(&src_bytes),
            poison.as_slice(),
            "async host write did not land on iteration {iter}"
        );
    }
}

/// A device report counts every stream, not only the one asking.
#[test]
fn device_memory_report_counts_another_stream() {
    let mut holding = client();
    let mut asking = holding.clone();
    // SAFETY: neither stream launches a kernel.
    unsafe {
        holding.set_stream(StreamId { value: 4_000_021 });
        asking.set_stream(StreamId { value: 4_000_022 });
    }
    let size = 64 << 20;

    let held = holding.empty(size);

    let report = asking.memory_report(MemoryScope::Device);
    assert!(report.usage().in_use_bytes >= size as u64);
    drop(held);
}
