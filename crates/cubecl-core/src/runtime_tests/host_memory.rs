//! Kernels reading host memory a device imported, in place.

use crate::MemoryScope;
use crate::{self as cubecl};
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use cubecl::prelude::*;
use cubecl_common::bytes::Bytes;
use cubecl_runtime::runtime::Runtime;
use cubecl_runtime::server::{Handle, IoError, ServerError};
use cubecl_runtime::storage::HOST_MEMORY_ALIGNMENT_BYTES;
use std::println;

const WORD_COUNT: usize = HOST_MEMORY_ALIGNMENT_BYTES / 4;

#[cube(launch_unchecked)]
pub fn kernel_copy_words(input: &[u32], output: &mut [u32]) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS];
    }
}

fn host_words(chunks: usize) -> Arc<Bytes> {
    let size = chunks * HOST_MEMORY_ALIGNMENT_BYTES;
    let mut memory = Bytes::zeroed_aligned(size, HOST_MEMORY_ALIGNMENT_BYTES).unwrap();
    for (index, word) in memory.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        *word = (index as u32 ^ 0x9e37_79b9).to_le_bytes();
    }
    Arc::new(memory)
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_le_bytes(*word))
        .collect()
}

fn copy_out(client: &Client, input: Handle) -> Vec<u32> {
    let output = client.empty(WORD_COUNT * 4);
    copy(client, input, output.clone());
    let read = words(&client.read_one_unchecked(output));
    assert_eq!(read.len(), WORD_COUNT, "the copy kernel should run");
    read
}

fn copy(client: &Client, input: Handle, output: Handle) {
    unsafe {
        kernel_copy_words::launch_unchecked(
            client,
            CubeCount::Static((WORD_COUNT as u32).div_ceil(256), 1, 1),
            CubeDim::new_1d(256),
            BufferArg::from_raw_parts(input, WORD_COUNT),
            BufferArg::from_raw_parts(output, WORD_COUNT),
        )
    };
}

fn skips(client: &Client) -> bool {
    let skips = !client.features().host_memory_import;
    if skips {
        println!("Host memory import not supported, skipping");
    }
    skips
}

fn refused<T>(result: &Result<T, ServerError>) -> bool {
    matches!(
        result,
        Err(ServerError::Io(IoError::HostMemoryRefused { .. }))
    )
}

/// Two ranges of one host memory, each imported on its own, read back what the host wrote there.
pub fn test_kernel_reads_imported_ranges(client: Client) {
    if skips(&client) {
        return;
    }
    let memory = host_words(3);
    let chunk = HOST_MEMORY_ALIGNMENT_BYTES as u64;
    let first = client.import_host_memory(&memory, 0..chunk).unwrap();
    let third = client
        .import_host_memory(&memory, 2 * chunk..3 * chunk)
        .unwrap();

    let expected = words(&memory[..]);
    assert_eq!(copy_out(&client, first), expected[..WORD_COUNT]);
    assert_eq!(copy_out(&client, third), expected[2 * WORD_COUNT..]);
}

/// Lets go of the imports dropped on `client`'s stream.
fn release(client: &Client) {
    cubecl_environment::future::block_on(client.sync()).unwrap();
    client.memory_cleanup().unwrap();
}

/// The clients of `clients` that import host memory, or `None` when fewer than two do.
fn importing(clients: &[Client]) -> Option<Vec<Client>> {
    let clients: Vec<Client> = clients
        .iter()
        .filter(|client| client.features().host_memory_import)
        .cloned()
        .collect();
    if clients.len() < 2 {
        println!("Fewer than two devices import host memory, skipping");
        return None;
    }
    Some(clients)
}

/// An import of `memory` on every client.
fn import_on_each(clients: &[Client], memory: &Arc<Bytes>) -> Vec<Handle> {
    let range = 0..HOST_MEMORY_ALIGNMENT_BYTES as u64;
    clients
        .iter()
        .map(|client| client.import_host_memory(memory, range.clone()).unwrap())
        .collect()
}

/// Every device of `clients` imports one host memory and reads it at once.
pub fn test_devices_read_one_import(clients: &[Client]) {
    let Some(clients) = importing(clients) else {
        return;
    };
    let memory = host_words(1);
    let expected = words(&memory[..]);
    let imports = import_on_each(&clients, &memory);
    let outputs: Vec<Handle> = clients
        .iter()
        .zip(&imports)
        .map(|(client, input)| {
            let output = client.empty(WORD_COUNT * 4);
            copy(client, input.clone(), output.clone());
            output
        })
        .collect();
    for (client, output) in clients.iter().zip(outputs) {
        let read = words(&client.read_one_unchecked(output));
        assert_eq!(read.len(), WORD_COUNT);
        assert_eq!(read, expected);
    }
}

/// One device letting go of its import while another reads leaves the memory pinned for the
/// rest, which go on reading it.
pub fn test_an_import_another_device_reads_stays_pinned(clients: &[Client]) {
    let Some(clients) = importing(clients) else {
        return;
    };
    let mut memory = host_words(1);
    let expected = words(&memory[..]);
    let mut imports = import_on_each(&clients, &memory);

    let reading = clients[1].empty(WORD_COUNT * 4);
    copy(&clients[1], imports[1].clone(), reading.clone());
    drop(imports.remove(0));
    release(&clients[0]);
    assert_eq!(words(&clients[1].read_one_unchecked(reading)), expected);
    assert!(Arc::get_mut(&mut memory).is_none());
    for (client, input) in clients[1..].iter().zip(&imports) {
        assert_eq!(copy_out(client, input.clone()), expected);
    }
}

/// Once the last device lets go of its import, the memory is unpinned: the devices hold it no
/// more, and it pins again.
pub fn test_an_import_every_device_let_go_of_pins_again(clients: &[Client]) {
    let Some(clients) = importing(clients) else {
        return;
    };
    let mut memory = host_words(1);
    let expected = words(&memory[..]);
    drop(import_on_each(&clients, &memory));
    clients.iter().for_each(release);
    assert!(Arc::get_mut(&mut memory).is_some());
    let again = clients[0]
        .import_host_memory(&memory, 0..HOST_MEMORY_ALIGNMENT_BYTES as u64)
        .unwrap();
    assert_eq!(copy_out(&clients[0], again), expected);
}

/// The stream's memory report counts every import and its bytes in the imported pool.
pub fn test_imports_show_in_memory_report(client: Client) {
    if skips(&client) {
        return;
    }
    let memory = host_words(2);
    let chunk = HOST_MEMORY_ALIGNMENT_BYTES as u64;
    let _first = client.import_host_memory(&memory, 0..chunk).unwrap();
    let _second = client
        .import_host_memory(&memory, chunk..2 * chunk)
        .unwrap();

    // Other tests may hold imports on the same stream while this one runs.
    let report = client.memory_report(MemoryScope::CurrentStream);
    let imported = &report.streams[0].pools.imported.usage;
    assert!(imported.allocation_count >= 2);
    assert!(imported.in_use_bytes >= 2 * chunk);
}

/// Once its handle is dropped, one cleanup lets go of the memory.
pub fn test_cleanup_releases_imported_memory(client: Client) {
    if skips(&client) {
        return;
    }
    let mut memory = host_words(1);
    let handle = client
        .import_host_memory(&memory, 0..HOST_MEMORY_ALIGNMENT_BYTES as u64)
        .unwrap();
    copy_out(&client, handle);

    cubecl_environment::future::block_on(client.sync()).unwrap();
    client.memory_cleanup().unwrap();
    assert!(Arc::get_mut(&mut memory).is_some());
}

/// One cleanup waits for the kernels still reading a dropped import, then lets go of the memory.
pub fn test_cleanup_waits_for_work_reading_an_import(client: Client) {
    if skips(&client) {
        return;
    }
    let mut memory = host_words(1);
    let handle = client
        .import_host_memory(&memory, 0..HOST_MEMORY_ALIGNMENT_BYTES as u64)
        .unwrap();
    let output = client.empty(WORD_COUNT * 4);
    for _ in 0..256 {
        copy(&client, handle.clone(), output.clone());
    }
    drop(handle);

    client.memory_cleanup().unwrap();
    assert!(Arc::get_mut(&mut memory).is_some());
}

/// An imported handle is never mutable in place.
pub fn test_imported_handle_is_not_mutable(client: Client) {
    if skips(&client) {
        return;
    }
    let memory = host_words(1);
    let handle = client
        .import_host_memory(&memory, 0..HOST_MEMORY_ALIGNMENT_BYTES as u64)
        .unwrap();
    assert!(!handle.can_mut());
}

/// The raw resource of an import would let its holder write the host memory.
pub fn test_imported_memory_has_no_resource<R: Runtime>(client: Client) {
    if skips(&client) {
        return;
    }
    let memory = host_words(1);
    let handle = client
        .import_host_memory(&memory, 0..HOST_MEMORY_ALIGNMENT_BYTES as u64)
        .unwrap();
    assert!(matches!(
        client.get_resource::<R::Server>(handle),
        Err(ServerError::Io(IoError::HostMemoryRefused { .. }))
    ));
}

/// An imported handle is never shared with peers: each device imports the memory on its own.
pub fn test_imported_memory_is_not_shared(client: Client) {
    if skips(&client) {
        return;
    }
    let memory = host_words(1);
    let handle = client
        .import_host_memory(&memory, 0..HOST_MEMORY_ALIGNMENT_BYTES as u64)
        .unwrap();
    assert!(client.share_with_peers(&handle).is_err());
}

/// A write to imported memory fails its handle without reaching the host.
pub fn test_write_to_imported_memory_fails(client: Client) {
    if skips(&client) {
        return;
    }
    let memory = host_words(1);
    let handle = client
        .import_host_memory(&memory, 0..HOST_MEMORY_ALIGNMENT_BYTES as u64)
        .unwrap();
    client.write(
        &handle,
        Bytes::from_bytes_vec(vec![0xff; HOST_MEMORY_ALIGNMENT_BYTES]),
    );
    assert!(client.read_one(handle).is_err());
    assert_eq!(words(&memory[..])[0], 0x9e37_79b9);
}

/// A copy of imported memory that a refused write failed carries the failure to the copy.
pub fn test_copy_of_failed_imported_memory_fails(client: Client) {
    if skips(&client) {
        return;
    }
    let memory = host_words(1);
    let handle = client
        .import_host_memory(&memory, 0..HOST_MEMORY_ALIGNMENT_BYTES as u64)
        .unwrap();
    client.write(
        &handle,
        Bytes::from_bytes_vec(vec![0xff; HOST_MEMORY_ALIGNMENT_BYTES]),
    );
    let copy = client.clone().to_client(handle, &client);
    assert!(client.read_one(copy).is_err());
}

/// A kernel given imported memory as its output fails the handle without reaching the host.
pub fn test_kernel_output_to_imported_memory_fails(client: Client) {
    if skips(&client) {
        return;
    }
    let memory = host_words(1);
    let output = client
        .import_host_memory(&memory, 0..HOST_MEMORY_ALIGNMENT_BYTES as u64)
        .unwrap();
    copy(&client, client.empty(WORD_COUNT * 4), output.clone());
    assert!(client.read_one(output).is_err());
    assert_eq!(words(&memory[..])[0], 0x9e37_79b9);
}

/// An import outside the memory, unaligned or empty is refused before it reaches the device.
pub fn test_import_refuses_bad_ranges(client: Client) {
    let memory = host_words(1);
    let chunk = HOST_MEMORY_ALIGNMENT_BYTES as u64;
    for range in [0..2 * chunk, 64..chunk, 0..64, chunk..chunk] {
        let result = client.import_host_memory(&memory, range.clone());
        assert!(refused(&result), "{range:?} was not refused: {result:?}");
    }
}

/// A device lacking the Feature refuses every import.
pub fn test_import_without_feature_is_refused(client: Client) {
    if client.features().host_memory_import {
        println!("Host memory import supported, skipping");
        return;
    }
    let memory = host_words(1);
    assert!(refused(&client.import_host_memory(
        &memory,
        0..HOST_MEMORY_ALIGNMENT_BYTES as u64
    )));
}

#[allow(missing_docs)]
#[macro_export]
macro_rules! testgen_host_memory {
    () => {
        mod host_memory {
            use super::*;

            #[$crate::runtime_tests::test_log::test]
            fn test_kernel_reads_imported_ranges() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::host_memory::test_kernel_reads_imported_ranges(client);
            }

            #[$crate::runtime_tests::test_log::test]
            fn test_imports_show_in_memory_report() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::host_memory::test_imports_show_in_memory_report(client);
            }

            #[$crate::runtime_tests::test_log::test]
            fn test_cleanup_releases_imported_memory() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::host_memory::test_cleanup_releases_imported_memory(client);
            }

            #[$crate::runtime_tests::test_log::test]
            fn test_cleanup_waits_for_work_reading_an_import() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::host_memory::test_cleanup_waits_for_work_reading_an_import(client);
            }

            #[$crate::runtime_tests::test_log::test]
            fn test_imported_handle_is_not_mutable() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::host_memory::test_imported_handle_is_not_mutable(client);
            }

            #[$crate::runtime_tests::test_log::test]
            fn test_imported_memory_is_not_shared() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::host_memory::test_imported_memory_is_not_shared(client);
            }

            #[$crate::runtime_tests::test_log::test]
            fn test_write_to_imported_memory_fails() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::host_memory::test_write_to_imported_memory_fails(client);
            }

            #[$crate::runtime_tests::test_log::test]
            fn test_copy_of_failed_imported_memory_fails() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::host_memory::test_copy_of_failed_imported_memory_fails(client);
            }

            #[$crate::runtime_tests::test_log::test]
            fn test_kernel_output_to_imported_memory_fails() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::host_memory::test_kernel_output_to_imported_memory_fails(client);
            }

            #[$crate::runtime_tests::test_log::test]
            fn test_import_refuses_bad_ranges() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::host_memory::test_import_refuses_bad_ranges(client);
            }

            #[$crate::runtime_tests::test_log::test]
            fn test_imported_memory_has_no_resource() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::host_memory::test_imported_memory_has_no_resource::<
                    TestRuntime,
                >(client);
            }

            #[$crate::runtime_tests::test_log::test]
            fn test_import_without_feature_is_refused() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::host_memory::test_import_without_feature_is_refused(client);
            }
        }
    };
}
