//! In a process of its own, since a device that comes up holds its card's files open.
#![cfg(target_os = "linux")]

use cubecl_server::runtime::Runtime;
use cubecl_wgpu::WgpuRuntime;

/// Closing a card's files wakes the card if it sleeps, which a process that only lists devices
/// would wait for when it ends.
#[test]
fn a_listing_leaves_no_card_open() {
    let _ = <WgpuRuntime>::enumerate_all_devices();

    let open: Vec<_> = std::fs::read_dir("/proc/self/fd")
        .unwrap()
        .filter_map(|entry| std::fs::read_link(entry.unwrap().path()).ok())
        .filter(|file| {
            let file = file.to_string_lossy();
            file.starts_with("/dev/dri/") || file.starts_with("/dev/nvidia")
        })
        .collect();

    assert!(open.is_empty(), "{open:?}");
}
