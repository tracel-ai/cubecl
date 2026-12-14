//! A wgpu device imports no atomic range, even one that imports host memory.

use cubecl_core::storage::HostAtomicRange;
use cubecl_server::runtime::Runtime;
use cubecl_server::server::{IoError, ServerError};
use cubecl_wgpu::WgpuRuntime;

#[test]
fn an_atomic_range_is_refused() {
    let client = WgpuRuntime::client(&Default::default());
    if !client.features().host_memory_import {
        return;
    }
    let refused = client.import_host_memory(HostAtomicRange::zeroed(1));
    assert!(matches!(
        refused,
        Err(ServerError::Io(IoError::HostMemoryRefused { .. }))
    ));
}
