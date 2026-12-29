use cubecl_common::device::Device;
use cubecl_core::prelude::Client;
use cubecl_core::runtime_tests::host_memory;
use cubecl_server::runtime::Runtime;
use cubecl_wgpu::{WgpuDevice, WgpuRuntime};

fn clients() -> Vec<Client> {
    <WgpuRuntime>::enumerate_all_devices()
        .into_iter()
        .map(|id| <WgpuRuntime>::client(&WgpuDevice::from_id(id)))
        .collect()
}

#[test]
fn devices_read_one_import() {
    host_memory::test_devices_read_one_import(&clients());
}

#[test]
fn an_import_another_device_reads_stays_pinned() {
    host_memory::test_an_import_another_device_reads_stays_pinned(&clients());
}

#[test]
fn an_import_every_device_let_go_of_pins_again() {
    host_memory::test_an_import_every_device_let_go_of_pins_again(&clients());
}
