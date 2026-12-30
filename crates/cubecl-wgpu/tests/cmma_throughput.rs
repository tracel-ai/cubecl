#![cfg(feature = "spirv")]

//! End-to-end hardware verification of [`ThroughputMode::ComputeCmma`] on Vulkan SPIR-V
//! (`KHR_cooperative_matrix`).

use cubecl_core::throughput::ThroughputMode;
use cubecl_server::runtime::Runtime;
use cubecl_std::throughput::{device_peak_keys, measure_peak_throughput};
use cubecl_wgpu::{WgpuDevice, WgpuRuntime};

#[test]
fn every_listed_matrix_peak_measures_on_wgpu_spirv() {
    // SAFETY: sole test in this integration binary, before any client spawns threads.
    unsafe { std::env::set_var("CUBECL_THROUGHPUT_CACHE", "off") };
    let client = <WgpuRuntime>::client(&WgpuDevice::default());
    for key in device_peak_keys(&client)
        .into_iter()
        .filter(|key| matches!(key.mode, ThroughputMode::ComputeCmma { .. }))
    {
        let value = measure_peak_throughput(&client, key).unwrap_or_else(|err| {
            panic!("matrix peak {key:?} should measure on WGPU SPIR-V: {err}")
        });
        eprintln!("{key:?} => {}", value.format(&key));
        assert!(
            value.ops_count > 0 && !value.duration.is_zero(),
            "matrix peak {key:?} should report a positive rate, got {value:?}"
        );
    }
}
