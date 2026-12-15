#![cfg(target_vendor = "apple")]

use cubecl_common::bytes::Bytes;
use cubecl_metal::MetalRuntime;
use cubecl_metal::compute::server::MetalServer;
use cubecl_server::runtime::Runtime;
use cubecl_server::storage::{HOST_MEMORY_ALIGNMENT_BYTES, HostRange};
use objc2_metal::MTLBuffer;
use std::sync::Arc;

/// Unified memory needs no copy: the import's buffer is the host memory itself.
#[test]
fn an_import_is_the_host_memory() {
    let client = MetalRuntime::client(&Default::default());
    let size = HOST_MEMORY_ALIGNMENT_BYTES;
    let host = Arc::new(Bytes::zeroed_aligned(size, HOST_MEMORY_ALIGNMENT_BYTES).unwrap());
    let range = HostRange::new(host.clone(), 0..size as u64).unwrap();
    let imported = client.import_host_memory(range).unwrap();

    let resource = client.get_resource::<MetalServer>(imported).unwrap();
    let contents = resource.resource().buffer().contents().as_ptr() as usize;
    assert_eq!(contents, host.as_ptr() as usize);
}
