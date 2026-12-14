//! Kernels reading host memory a device imported, in place.

use crate::MemoryScope;
use crate::{self as cubecl};
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;
use cubecl::prelude::*;
use cubecl_common::bytes::Bytes;
use cubecl_runtime::runtime::Runtime;
use cubecl_runtime::server::{Handle, IoError, ServerError};
use cubecl_runtime::storage::{HOST_MEMORY_ALIGNMENT_BYTES, HostAtomicRange, HostRange};
use std::println;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;

const WORD_COUNT: usize = HOST_MEMORY_ALIGNMENT_BYTES / 4;

/// Far more spins than the host's delay takes on any card, yet a few seconds when the store is
/// never seen.
const SPIN_CAP: u32 = 1 << 22;
/// Launches a visibility test tries before it fails: a kernel delayed past the store by other
/// work on the device sees it at once and proves nothing.
const SPIN_ATTEMPTS: usize = 3;
const STORE_DELAY: Duration = Duration::from_millis(100);

#[cube(launch_unchecked)]
pub fn kernel_copy_words(input: &[u32], output: &mut [u32]) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS];
    }
}

#[cube(launch_unchecked)]
pub fn kernel_spin_on_word(flag: &[Atomic<u32>], spins: &mut [u32], cap: u32) {
    let mut count = 0u32;
    let mut seen = flag[0].load_at(SyncScope::System);
    while seen == 0u32 && count < cap {
        count += 1u32;
        seen = flag[0].load_at(SyncScope::System);
    }
    spins[0] = count;
}

#[cube(launch_unchecked)]
pub fn kernel_store_to_word(flag: &[Atomic<u32>]) {
    flag[0].store_at(1u32, SyncScope::System);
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

fn host_range(memory: &Arc<Bytes>, range: Range<u64>) -> HostRange {
    HostRange::new(memory.clone(), range).unwrap()
}

fn whole(memory: &Arc<Bytes>) -> HostRange {
    host_range(memory, 0..HOST_MEMORY_ALIGNMENT_BYTES as u64)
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
    let first = client
        .import_host_memory(host_range(&memory, 0..chunk))
        .unwrap();
    let third = client
        .import_host_memory(host_range(&memory, 2 * chunk..3 * chunk))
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
        .map(|client| {
            client
                .import_host_memory(host_range(memory, range.clone()))
                .unwrap()
        })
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
    let again = clients[0].import_host_memory(whole(&memory)).unwrap();
    assert_eq!(copy_out(&clients[0], again), expected);
}

/// The stream's memory report counts every import and its bytes in the imported pool.
pub fn test_imports_show_in_memory_report(client: Client) {
    if skips(&client) {
        return;
    }
    let memory = host_words(2);
    let chunk = HOST_MEMORY_ALIGNMENT_BYTES as u64;
    let _first = client
        .import_host_memory(host_range(&memory, 0..chunk))
        .unwrap();
    let _second = client
        .import_host_memory(host_range(&memory, chunk..2 * chunk))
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
    let handle = client.import_host_memory(whole(&memory)).unwrap();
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
    let handle = client.import_host_memory(whole(&memory)).unwrap();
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
    let handle = client.import_host_memory(whole(&memory)).unwrap();
    assert!(!handle.can_mut());
}

/// The raw resource of an import would let its holder write the host memory.
pub fn test_imported_memory_has_no_resource<R: Runtime>(client: Client) {
    if skips(&client) {
        return;
    }
    let memory = host_words(1);
    let handle = client.import_host_memory(whole(&memory)).unwrap();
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
    let handle = client.import_host_memory(whole(&memory)).unwrap();
    assert!(client.share_with_peers(&handle).is_err());
}

/// A write to imported memory fails its handle without reaching the host.
pub fn test_write_to_imported_memory_fails(client: Client) {
    if skips(&client) {
        return;
    }
    let memory = host_words(1);
    let handle = client.import_host_memory(whole(&memory)).unwrap();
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
    let handle = client.import_host_memory(whole(&memory)).unwrap();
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
    let output = client.import_host_memory(whole(&memory)).unwrap();
    copy(&client, client.empty(WORD_COUNT * 4), output.clone());
    assert!(client.read_one(output).is_err());
    assert_eq!(words(&memory[..])[0], 0x9e37_79b9);
}

/// A range outside the memory, unaligned or empty is refused before it can be imported.
pub fn test_import_refuses_bad_ranges() {
    let memory = host_words(1);
    let chunk = HOST_MEMORY_ALIGNMENT_BYTES as u64;
    for range in [0..2 * chunk, 64..chunk, 0..64, chunk..chunk] {
        let result = HostRange::new(memory.clone(), range.clone());
        assert!(
            matches!(result, Err(IoError::HostMemoryRefused { .. })),
            "{range:?} was not refused: {result:?}"
        );
    }
}

/// A device lacking the Feature refuses every import.
pub fn test_import_without_feature_is_refused(client: Client) {
    if client.features().host_memory_import {
        println!("Host memory import supported, skipping");
        return;
    }
    let memory = host_words(1);
    assert!(refused(&client.import_host_memory(whole(&memory))));
}

fn atomic_words() -> HostAtomicRange {
    HostAtomicRange::zeroed(WORD_COUNT)
}

fn spin(client: &Client, flag: &Handle, spins: &Handle) {
    unsafe {
        kernel_spin_on_word::launch_unchecked(
            client,
            CubeCount::new_single(),
            CubeDim::new_single(),
            BufferArg::from_raw_parts(flag.clone(), WORD_COUNT),
            BufferArg::from_raw_parts(spins.clone(), 1),
            SPIN_CAP,
        )
    };
}

fn spins_output(client: &Client) -> Handle {
    client.create_from_slice(&u32::MAX.to_le_bytes())
}

fn spins_of(client: &Client, spins: Handle) -> u32 {
    words(&client.read_one_unchecked(spins))[0]
}

/// A host thread that stores 1 to the first word once the kernel has had time to start spinning.
fn store_after_delay(range: &HostAtomicRange) -> thread::JoinHandle<()> {
    let range = range.clone();
    thread::spawn(move || {
        thread::sleep(STORE_DELAY);
        range.words()[0].store(1, Ordering::Relaxed);
    })
}

/// A kernel spinning on a word of an imported atomic range sees the host's store while it runs.
pub fn test_kernel_sees_host_store_to_atomic_range(client: Client) {
    if skips(&client) {
        return;
    }
    let range = atomic_words();
    let flag = client.import_host_memory(range.clone()).unwrap();

    // Compiles the kernel first, so that it spins before the store and not behind its compilation.
    range.words()[0].store(1, Ordering::Relaxed);
    let spins = spins_output(&client);
    spin(&client, &flag, &spins);
    assert_eq!(spins_of(&client, spins), 0);

    let counts: Vec<u32> = (0..SPIN_ATTEMPTS)
        .map(|_| {
            range.words()[0].store(0, Ordering::Relaxed);
            let spins = spins_output(&client);
            let storer = store_after_delay(&range);
            spin(&client, &flag, &spins);
            let count = spins_of(&client, spins);
            storer.join().unwrap();
            count
        })
        .collect();
    assert!(
        counts.iter().any(|&count| count > 0 && count < SPIN_CAP),
        "the kernel should spin until it sees the host's store, spun {counts:?}"
    );
}

/// A recorded graph spinning on a word of an imported atomic range sees a store the host makes
/// after each replay starts.
pub fn test_graph_sees_host_store_to_atomic_range(client: Client) {
    if skips(&client) {
        return;
    }
    let range = atomic_words();
    let flag = client.import_host_memory(range.clone()).unwrap();
    let spins = spins_output(&client);

    // A planning run of the capture that executes would end at once.
    range.words()[0].store(1, Ordering::Relaxed);
    let (graph, ()) = client
        .capture(|| spin(&client, &flag, &spins))
        .expect("the spin should record");

    let counts: Vec<u32> = (0..SPIN_ATTEMPTS)
        .map(|_| {
            range.words()[0].store(0, Ordering::Relaxed);
            let storer = store_after_delay(&range);
            unsafe { graph.replay() }.expect("a replay should enqueue");
            let count = spins_of(&client, spins.clone());
            storer.join().unwrap();
            count
        })
        .collect();
    assert!(
        counts.iter().all(|&count| count < SPIN_CAP) && counts.iter().any(|&count| count > 0),
        "every replay should see the host's store, at least one after spinning: {counts:?}"
    );
}

/// An imported atomic range is read-only on the device.
pub fn test_atomic_range_is_not_mutable(client: Client) {
    if skips(&client) {
        return;
    }
    let range = atomic_words();
    let handle = client.import_host_memory(range.clone()).unwrap();
    assert!(!handle.can_mut());
}

/// A write to an imported atomic range fails its handle without reaching the host.
pub fn test_write_to_atomic_range_fails(client: Client) {
    if skips(&client) {
        return;
    }
    let range = atomic_words();
    let handle = client.import_host_memory(range.clone()).unwrap();
    client.write(
        &handle,
        Bytes::from_bytes_vec(vec![0xff; HOST_MEMORY_ALIGNMENT_BYTES]),
    );
    assert!(client.read_one(handle).is_err());
    assert_eq!(range.words()[0].load(Ordering::Relaxed), 0);
}

/// A kernel given an imported atomic range as its output fails the handle without reaching the
/// host.
pub fn test_kernel_output_to_atomic_range_fails(client: Client) {
    if skips(&client) {
        return;
    }
    let range = atomic_words();
    let output = client.import_host_memory(range.clone()).unwrap();
    let ones = client.create_from_slice(&vec![0xff; WORD_COUNT * 4]);
    copy(&client, ones, output.clone());
    assert!(client.read_one(output).is_err());
    assert!(
        range
            .words()
            .iter()
            .all(|word| word.load(Ordering::Relaxed) == 0)
    );
}

/// A kernel that stores to an imported atomic range fails the handle without reaching the host.
pub fn test_kernel_atomic_store_to_atomic_range_fails(client: Client) {
    if skips(&client) {
        return;
    }
    let range = atomic_words();
    let handle = client.import_host_memory(range.clone()).unwrap();
    unsafe {
        kernel_store_to_word::launch_unchecked(
            &client,
            CubeCount::new_single(),
            CubeDim::new_single(),
            BufferArg::from_raw_parts(handle.clone(), WORD_COUNT),
        )
    };
    assert!(client.read_one(handle).is_err());
    assert!(
        range
            .words()
            .iter()
            .all(|word| word.load(Ordering::Relaxed) == 0)
    );
}

/// A device lacking the Feature refuses an import of an atomic range.
pub fn test_atomic_import_without_feature_is_refused(client: Client) {
    if client.features().host_memory_import {
        println!("Host memory import supported, skipping");
        return;
    }
    assert!(refused(&client.import_host_memory(atomic_words())));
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
                cubecl_core::runtime_tests::host_memory::test_import_refuses_bad_ranges();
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

            #[$crate::runtime_tests::test_log::test]
            fn test_atomic_import_without_feature_is_refused() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::host_memory::test_atomic_import_without_feature_is_refused(client);
            }
        }
    };
}

/// The tests of a runtime whose devices import a [`HostAtomicRange`].
#[allow(missing_docs)]
#[macro_export]
macro_rules! testgen_host_atomic_memory {
    () => {
        mod host_atomic_memory {
            use super::*;

            #[$crate::runtime_tests::test_log::test]
            fn test_kernel_sees_host_store_to_atomic_range() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::host_memory::test_kernel_sees_host_store_to_atomic_range(client);
            }

            #[$crate::runtime_tests::test_log::test]
            fn test_atomic_range_is_not_mutable() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::host_memory::test_atomic_range_is_not_mutable(client);
            }

            #[$crate::runtime_tests::test_log::test]
            fn test_write_to_atomic_range_fails() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::host_memory::test_write_to_atomic_range_fails(client);
            }

            #[$crate::runtime_tests::test_log::test]
            fn test_kernel_output_to_atomic_range_fails() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::host_memory::test_kernel_output_to_atomic_range_fails(client);
            }

            #[$crate::runtime_tests::test_log::test]
            fn test_kernel_atomic_store_to_atomic_range_fails() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::host_memory::test_kernel_atomic_store_to_atomic_range_fails(client);
            }
        }
    };
}
