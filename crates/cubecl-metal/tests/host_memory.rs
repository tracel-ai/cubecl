#![cfg(target_vendor = "apple")]

use cubecl_common::bytes::Bytes;
use cubecl_metal::device::default_device;
use cubecl_metal::memory::MetalStorage;
use cubecl_server::storage::{HOST_MEMORY_ALIGNMENT_BYTES, HostRange, StorageAllocator};
use objc2_metal::MTLBuffer;
use std::sync::Arc;

/// The imported Metal buffer starts at the requested offset in the original allocation.
#[test]
fn an_import_is_the_host_memory() {
    let mut storage = MetalStorage::new(default_device().unwrap());
    let chunk = HOST_MEMORY_ALIGNMENT_BYTES;
    let host = Arc::new(Bytes::zeroed_aligned(2 * chunk, chunk).unwrap());
    let range = HostRange::new(host.clone(), chunk as u64..(2 * chunk) as u64).unwrap();
    let imported = storage.import_host_memory(&range.into()).unwrap();

    let resource = storage.get(&imported);
    let contents = resource.buffer().contents().as_ptr() as usize;
    assert_eq!(contents, host.as_ptr() as usize + chunk);
}
