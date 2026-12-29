//! What the runtime reads off the device it opens.

use cubecl_core::{
    ir::{ElemType, FloatKind, IntKind},
    throughput::{ThroughputKey, ThroughputMode},
};
use cubecl_cuda::CudaRuntime;
use cubecl_server::runtime::Runtime;
use cubecl_std::throughput::{measure_device_peaks, measure_peak_throughput};

/// The L2 is reported as the last-level cache: every NVIDIA GPU has one, and a
/// consumer that sizes a read past the cache reads past an assumed size
/// without it, which a large L2 outgrows.
#[test]
fn the_last_level_cache_is_the_l2() {
    let client = CudaRuntime::client(&Default::default());
    let bytes = client
        .properties()
        .hardware
        .last_level_cache_size
        .expect("the driver reports the L2");
    assert!(bytes >= 1 << 20, "an L2 of {bytes} bytes");
}

/// Every peak the device lists — including manual and block-scaled matrix instructions — measures
/// to a positive rate.
#[test]
fn every_device_peak_measures_on_cuda() {
    let client = CudaRuntime::client(&Default::default());
    let peaks = measure_device_peaks(&client);
    assert!(!peaks.is_empty(), "a CUDA device should list peaks");
    for (key, result) in peaks {
        let value = result.unwrap_or_else(|err| panic!("peak {key:?} should measure: {err}"));
        let formatted = value.format(&key);
        eprintln!("{key:?} => {formatted}");
        assert!(
            value.ops_count > 0 && !value.duration.is_zero(),
            "peak {key:?} should report a positive rate, got {value:?}"
        );
    }
}

/// No NVIDIA part issues `i32` multiply-adds faster than `f32` ones, so a rate well past theirs is
/// a probe the compiler folded.
#[test]
fn i32_arithmetic_is_not_folded() {
    let client = CudaRuntime::client(&Default::default());
    let ops_per_s = |dtype| {
        let key = ThroughputKey {
            mode: ThroughputMode::ComputeDirect { dtype },
        };
        measure_peak_throughput(&client, key)
            .expect("plain arithmetic should measure")
            .ops_per_s()
    };
    let float = ops_per_s(ElemType::Float(FloatKind::F32));
    let integer = ops_per_s(ElemType::Int(IntKind::I32));
    assert!(
        integer < 2.0 * float,
        "`i32` at {integer:.3e} ops/s against `f32` at {float:.3e}"
    );
}
