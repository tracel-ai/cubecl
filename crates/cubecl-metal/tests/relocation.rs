//! Relocation on the device, see [`cubecl_core::runtime_tests::relocation`].
//! One test per binary: each reads what the whole memory holds.
#![cfg(target_vendor = "apple")]

use cubecl_core::runtime_tests::relocation;
use cubecl_metal::MetalRuntime;

#[test]
fn relocation_moves_live_bytes_off_outdated_pages() {
    relocation::relocation_moves_live_bytes_off_outdated_pages::<MetalRuntime>();
}
