//! Cleanup on the device. One test per binary: it reads what the whole memory holds.
#![cfg(target_vendor = "apple")]

use cubecl_common::stream::StreamId;
use cubecl_core::client::Client;
use cubecl_metal::{MetalDevice, MetalRuntime};
use cubecl_server::{memory_management::MemoryScope, runtime::Runtime};

fn on_stream(client: &Client, value: u64) -> Client {
    let mut client = client.clone();
    // SAFETY: no stream launches a kernel.
    unsafe { client.set_stream(StreamId { value }) };
    client
}

fn reserved_bytes(client: &Client) -> u64 {
    client
        .memory_report(MemoryScope::Device)
        .usage()
        .reserved_bytes
}

#[test]
fn a_cleanup_gives_back_the_pages_of_every_stream() {
    let client = MetalRuntime::client(&MetalDevice::default());
    let (first, second) = (on_stream(&client, 1), on_stream(&client, 2));
    let size = 64 << 20;
    drop(first.empty(size));
    drop(second.empty(size));
    assert!(reserved_bytes(&client) >= 2 * size as u64);

    second
        .memory_cleanup()
        .expect("no stream should record a graph");

    assert_eq!(reserved_bytes(&client), 0);
}
