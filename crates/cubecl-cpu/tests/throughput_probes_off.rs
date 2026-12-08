//! Alone in its binary: the configuration is loaded once per process.

use cubecl_cpu::CpuRuntime;
use cubecl_server::config::{CubeClRuntimeConfig, RuntimeConfig, throughput::ThroughputConfig};
use cubecl_server::runtime::Runtime;
use cubecl_server::throughput::{ThroughputKey, ThroughputMode, ThroughputValue};
use std::sync::atomic::{AtomicBool, Ordering};

#[test]
fn with_probes_off_no_probe_runs() {
    CubeClRuntimeConfig::set(CubeClRuntimeConfig {
        throughput: ThroughputConfig {
            disable_cache: true,
            disable_probes: true,
        },
        ..Default::default()
    });
    let client = CpuRuntime::client(&Default::default());
    let probed = AtomicBool::new(false);
    let key = ThroughputKey {
        mode: ThroughputMode::SharedRead,
    };

    let _ = client.measure_throughput(key, || {
        probed.store(true, Ordering::Relaxed);
        Ok(ThroughputValue::ZERO)
    });

    assert!(!probed.load(Ordering::Relaxed));
}
