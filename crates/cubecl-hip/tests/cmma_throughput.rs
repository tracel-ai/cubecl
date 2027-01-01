#![cfg(any(target_os = "linux", target_os = "windows"))]

//! End-to-end hardware verification of [`ThroughputMode::ComputeCmma`] on `ROCm` HIP.

use cubecl_core::throughput::ThroughputMode;
use cubecl_hip::HipRuntime;
use cubecl_server::runtime::Runtime;
use cubecl_std::throughput::{device_peak_keys, measure_peak_throughput};

#[test]
fn every_listed_matrix_peak_measures_on_hip() {
    // SAFETY: sole test in this integration binary, before any client spawns threads.
    unsafe { std::env::set_var("CUBECL_THROUGHPUT_CACHE", "off") };
    let client = HipRuntime::client(&Default::default());
    for key in device_peak_keys(&client)
        .into_iter()
        .filter(|key| matches!(key.mode, ThroughputMode::ComputeCmma { .. }))
    {
        let value = measure_peak_throughput(&client, key)
            .unwrap_or_else(|err| panic!("matrix peak {key:?} should measure on HIP: {err}"));
        eprintln!("{key:?} => {}", value.format(&key));
        assert!(
            value.ops_count > 0 && !value.duration.is_zero(),
            "matrix peak {key:?} should report a positive rate, got {value:?}"
        );
    }
}
