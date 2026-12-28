use cubecl_core::ir::{ElemType, IntKind, features::Features};
use cubecl_runtime::{
    client::Client,
    runtime::Runtime,
    throughput::{
        ComputeCmmaConfig, MemoryAccess, MemoryCurve, MemoryPoint, MemorySpec, ThroughputError,
        ThroughputKey, ThroughputMode, ThroughputValue,
    },
    tune::{AutotuneBound, Bounds, ResourceBound, Thresholds, Work},
};

use crate::throughput::{
    Arithmetic, DevicePeakSet, KernelSampler, LaunchConfig, MatrixInstruction, PooledProbes,
    ShapeSweep, WorkerSweep, cache_read, compute_cmma, compute_direct, compute_mma,
    compute_packed_dot, fastest_of, launch_overhead, memory_direct, memory_probe, memory_read,
    memory_write, shared_read,
};

/// Measure peak throughput on `device` for each of the given `keys`.
pub fn device_throughput<R: Runtime>(
    device: &R::Device,
    keys: &[ThroughputKey],
) -> alloc::vec::Vec<Result<ThroughputValue, ThroughputError>> {
    let client = R::client(device);
    keys.iter()
        .map(|key| measure_peak_throughput(&client, *key))
        .collect()
}

/// Measure every peak an estimate of a kernel on `client`'s device reads, so none is probed
/// while kernels are being gathered or tuned: each key [`device_peak_keys`] lists, with what it
/// measured. Each value is kept in the throughput cache as [`measure_peak_throughput`] keeps it,
/// and a key the cache already holds is answered from it without a probe.
///
/// The probes share the device's pools until the last one is measured, as a memory sweep does.
///
/// # Guarantees
///
/// - Once it returns, [`compute_bound`], [`memory_bound`], [`roofline_bounds`],
///   [`measure_cache_read`] and a [`measure_peak_throughput`] of a key [`device_peak_key`]
///   returns probe nothing for a key that measured.
///
/// # Errors
///
/// Each key's result holds the error [`measure_peak_throughput`] would return for it.
pub fn measure_device_peaks(
    client: &Client,
) -> alloc::vec::Vec<(ThroughputKey, Result<ThroughputValue, ThroughputError>)> {
    let pooled = PooledProbes::enter(client);
    let mut probed = false;
    let measured = device_peak_keys(client)
        .into_iter()
        .map(|key| {
            let (value, ran) = measure(client, key);
            probed |= ran;
            (key, value)
        })
        .collect();
    core::mem::drop(pooled);

    if probed {
        PooledProbes::cleanup_unless_held(client);
    }

    measured
}

/// Every key an estimate on `client`'s device reads: memory traffic in each direction at its
/// plateau, re-reads at each level of cache, shared-memory reads, a launch, plain arithmetic in
/// each float type the device computes in and in `i32`, packed dot products of 8-bit integers, and
/// the matrix instruction of each input and accumulator type the device has one for.
///
/// # Guarantees
///
/// - Every key [`device_peak_key`] returns is listed, or one the device declines without a
///   probe.
pub fn device_peak_keys(client: &Client) -> alloc::vec::Vec<ThroughputKey> {
    DevicePeakSet::of(client).keys().collect()
}

/// The key of [`device_peak_keys`] an estimate asking for `key` reads on `client`'s device: a
/// memory rate at its direction's plateau, a re-read at the level of cache its window falls in,
/// plain arithmetic in the type a kernel computes its type in, and a matrix instruction of its
/// input and accumulator type at the tile the device's rate is measured at.
///
/// # Guarantees
///
/// - The key returned is one [`device_peak_keys`] lists, or one the device declines without a
///   probe.
/// - The key returned runs at least as fast as `key`: a window reads the level of cache at or
///   below it, and a type the device does no arithmetic in reads the one a kernel computes it in.
/// - A key [`device_peak_keys`] lists is returned unchanged.
pub fn device_peak_key(client: &Client, key: ThroughputKey) -> ThroughputKey {
    DevicePeakSet::of(client).measured_key(key)
}

/// The one of `key` and `alternative` that `client`'s device runs the most operations a second at,
/// as [`device_peak_key`] reads each: the ceiling of work the device can do either way.
///
/// # Guarantees
///
/// - `alternative` is returned only where both peaks measured and its own is the higher.
pub fn faster_peak_key(
    client: &Client,
    key: ThroughputKey,
    alternative: ThroughputKey,
) -> ThroughputKey {
    let peaks = DevicePeakSet::of(client);
    faster_key(
        peaks.measured_key(key),
        peaks.measured_key(alternative),
        |key| measure_peak_throughput(client, key).ok(),
    )
}

/// `alternative` where `peak` measures both keys and it the faster, else `key`.
fn faster_key(
    key: ThroughputKey,
    alternative: ThroughputKey,
    peak: impl Fn(ThroughputKey) -> Option<ThroughputValue>,
) -> ThroughputKey {
    match (peak(key), peak(alternative)) {
        (Some(peak), Some(other)) if other.ops_per_s() > peak.ops_per_s() => alternative,
        _ => key,
    }
}

/// Measure the memory ceiling across a range of working sets, from a few
/// kilobytes up to as much as the device will allocate.
///
/// One point per size in [`working_set_sweep`], each measured and cached
/// exactly like the single-size probe, so a curve costs one probe per size on
/// the first run and nothing afterwards.
///
/// Returns an empty curve on WASM.
pub fn measure_memory_curve(client: &Client, access: MemoryAccess) -> MemoryCurve {
    let (points, probed) = {
        // Every point of a sweep asks for the same pool, so the sweep holds one.
        let _pooled = PooledProbes::enter(client);

        sweep(client, access, |bytes| {
            ThroughputMode::Memory(MemorySpec::new(access, bytes))
        })
    };

    if probed {
        PooledProbes::cleanup_unless_held(client);
    }

    MemoryCurve::new(access, points)
}

fn sweep(
    client: &Client,
    access: MemoryAccess,
    mode: impl Fn(u64) -> ThroughputMode,
) -> (alloc::vec::Vec<MemoryPoint>, bool) {
    let mut probed = false;

    let points = MemoryCurve::sweep_up_to_bytes(working_set_cap(client, access))
        .into_iter()
        .filter_map(|bytes| {
            let key = ThroughputKey { mode: mode(bytes) };
            let (value, ran) = measure(client, key);
            probed |= ran;

            Some(MemoryPoint {
                bytes,
                value: value.ok()?,
            })
        })
        .collect();

    (points, probed)
}

/// The largest working set `access` can be probed at on `client`'s device.
fn working_set_cap(client: &Client, access: MemoryAccess) -> u64 {
    memory_probe::working_set_cap(client.properties().memory.max_page_size, access)
}

/// Computes the peak throughput for a given runtime and key.
///
/// Native only: a probe blocks on the device, which the browser can't do.
/// There this reports [`Unsupported`](ThroughputError::Unsupported), so a
/// roofline bound built from it has no peak and no time limit, and the tune
/// runs without one rather than not at all.
///
/// The probe runs a few times and the fastest run is kept, since every
/// source of error reads a peak low and none reads it high.
///
/// # Errors
///
/// [`Unsupported`](ThroughputError::Unsupported) where the device implements
/// no such operation, [`NoTiming`](ThroughputError::NoTiming) where it does
/// and reported no elapsed time, [`Allocation`](ThroughputError::Allocation)
/// where it has no room for the probe's buffers, [`Launch`](ThroughputError::Launch)
/// where a probe's kernel did not run, each the error of its last run where no
/// run of the probe measured, and [`Disabled`](ThroughputError::Disabled) where
/// live probes are disabled by configuration or suppressed on the calling thread
/// (as during candidate planning with `autotune.disable_races`) and nothing is
/// cached for `key`. None of them is cached, so a device that was full is measured
/// the next time it is asked.
pub fn measure_peak_throughput(
    client: &Client,
    key: ThroughputKey,
) -> Result<ThroughputValue, ThroughputError> {
    let (value, probed) = measure(client, key);

    if probed {
        PooledProbes::cleanup_unless_held(client);
    }

    value
}

/// The value for `key`, and whether a probe ran for it rather than the cache
/// answering or the platform declining. Only a probe leaves pools with the
/// allocator.
fn measure(
    client: &Client,
    key: ThroughputKey,
) -> (Result<ThroughputValue, ThroughputError>, bool) {
    #[cfg(target_family = "wasm")]
    {
        let _ = (client, key);
        (Err(ThroughputError::Unsupported), false)
    }

    #[cfg(not(target_family = "wasm"))]
    {
        // Errors are never cached, so a declined key would otherwise take
        // the device on every call.
        if declined(&client.properties().features, key) {
            return (Err(ThroughputError::Unsupported), false);
        }

        let mut probed = false;
        let value = client.measure_throughput(key, || {
            // The probe's stream executes whatever the process mode drops: resolved
            // where its launches are issued, which here is the runner.
            let measuring = cubecl_runtime::execution::StreamModeOverride::new(
                cubecl_runtime::execution::StreamMode::Execute,
                client,
            );

            probed = true;
            let value = fastest_of(|| probe(client, key));
            core::mem::drop(measuring);
            value
        });

        (value, probed)
    }
}

/// Measures `key`, in the fastest shape its probe can be launched in.
fn probe(client: &Client, key: ThroughputKey) -> Result<ThroughputValue, ThroughputError> {
    let launch_config = LaunchConfig::for_device(client, key.dtype());

    match key.mode {
        ThroughputMode::ComputeDirect { dtype } => {
            ShapeSweep::new(compute_direct_shapes(client, dtype, launch_config))
                .fastest(|(dtype, config)| compute_direct::build_kernel(client, dtype, config))
                .map(|(value, _)| value)
        }
        ThroughputMode::ComputeCmma {
            dtype,
            config: cmma_config,
        } => probe_matrix(client, dtype, cmma_config, launch_config),
        ThroughputMode::ComputePackedDot => ShapeSweep::new(alloc::vec![launch_config])
            .fastest(|config| compute_packed_dot::build_kernel(client, config))
            .map(|(value, _)| value),
        ThroughputMode::Memory(spec) => {
            let (value, fastest) = ShapeSweep::new(WorkerSweep::shapes(
                client,
                launch_config,
                spec.access,
            ))
            .fastest(|config| match spec.access {
                MemoryAccess::Copy => memory_direct::build_kernel(client, key, config, spec),
                MemoryAccess::Read => memory_read::build_kernel(client, key, config, spec),
                MemoryAccess::Write => memory_write::build_kernel(client, key, config, spec),
            })?;

            WorkerSweep::remember(client, spec.access, fastest.cube_dim.num_elems());

            Ok(value)
        }
        ThroughputMode::Launch => ShapeSweep::new(alloc::vec![launch_config])
            .fastest(|config| Ok(launch_overhead::build_kernel(client, key, config)))
            .map(|(value, _)| value),
        ThroughputMode::CacheRead { bytes } => ShapeSweep::new(alloc::vec![launch_config])
            .fastest(|_| Ok(cache_read::build_kernel(client, bytes)))
            .map(|(value, _)| value),
        ThroughputMode::SharedRead => ShapeSweep::new(alloc::vec![launch_config])
            .fastest(|_| Ok(shared_read::build_kernel(client)))
            .map(|(value, _)| value),
    }
}

/// Measures a matrix throughput key across cooperative, manual plane, or block-scaled MMA.
fn probe_matrix(
    client: &Client,
    dtype: ElemType,
    cmma_config: ComputeCmmaConfig,
    launch_config: LaunchConfig,
) -> Result<ThroughputValue, ThroughputError> {
    let instruction = MatrixInstruction::resolve(&client.properties().features, dtype, cmma_config)
        .ok_or(ThroughputError::Unsupported)?;
    ShapeSweep::new(alloc::vec![launch_config])
        .fastest(|config| build_matrix_kernel(client, instruction, cmma_config, config))
        .map(|(value, _)| value)
}

/// Builds a verified sampler for the resolved matrix instruction family.
fn build_matrix_kernel(
    client: &Client,
    instruction: MatrixInstruction,
    cmma_config: ComputeCmmaConfig,
    config: LaunchConfig,
) -> Result<KernelSampler, ThroughputError> {
    match instruction {
        MatrixInstruction::Cmma(dtype) => {
            compute_cmma::build_kernel(client, dtype, cmma_config, config)
        }
        MatrixInstruction::Mma(dtype) => {
            compute_mma::build_kernel(client, dtype, cmma_config, config)
        }
        MatrixInstruction::ScaledMma(scaled) => {
            compute_mma::build_scaled_kernel(client, scaled, config)
        }
    }
}

/// Whether the device properties alone refuse `key`. A type the backend
/// cannot lower panics rather than answering, so this runs before any probe.
pub(super) fn declined(features: &Features, key: ThroughputKey) -> bool {
    match key.mode {
        ThroughputMode::ComputeDirect { dtype } => !Arithmetic::computed_in(features, dtype),
        ThroughputMode::ComputeCmma { dtype, config } => {
            MatrixInstruction::resolve(features, dtype, config).is_none()
        }
        ThroughputMode::ComputePackedDot => {
            !Arithmetic::computed_in(features, ElemType::Int(IntKind::I32))
        }
        ThroughputMode::Memory(_)
        | ThroughputMode::Launch
        | ThroughputMode::CacheRead { .. }
        | ThroughputMode::SharedRead => false,
    }
}

/// Every operand type and vector width the arithmetic ceiling for `dtype` is
/// measured over.
fn compute_direct_shapes(
    client: &Client,
    dtype: ElemType,
    launch_config: LaunchConfig,
) -> alloc::vec::Vec<(ElemType, LaunchConfig)> {
    Arithmetic::dtypes(client, dtype)
        .into_iter()
        .flat_map(|dtype| {
            Arithmetic::widths(client, dtype)
                .into_iter()
                .map(move |vector_size| {
                    (
                        dtype,
                        LaunchConfig {
                            vector_size,
                            ..launch_config
                        },
                    )
                })
        })
        .collect()
}

/// Both halves of the roofline for a [`Work`] amount, with the memory ceiling a copy's.
///
/// A copy's traffic runs in both directions, which is the ceiling for a kernel that reads
/// and writes alike. A kernel bound by one resource states that half alone with
/// [`compute_bound`] or [`memory_bound`].
pub fn roofline_bounds(
    client: &Client,
    compute_key: ThroughputKey,
    work: Work,
    thresholds: Thresholds,
) -> Bounds {
    Bounds {
        bounds: alloc::vec![
            compute_bound(client, compute_key, work, thresholds.compute_fraction),
            memory_bound(client, MemoryAccess::Copy, work, thresholds.memory_fraction),
        ],
        launch_overhead: measure_launch_overhead(client),
    }
}

/// The compute half of a roofline: `work`'s operations against the peak of `compute_key`,
/// close enough to it past `threshold_fraction` of it.
///
/// # Guarantees
///
/// - The peak is the one [`device_peak_key`] maps `compute_key` to, so a matrix instruction
///   reads its input and accumulator type's rate whatever its tile.
pub fn compute_bound(
    client: &Client,
    compute_key: ThroughputKey,
    work: Work,
    threshold_fraction: f32,
) -> AutotuneBound {
    let compute_key = device_peak_key(client, compute_key);
    // An unmeasurable ceiling is zero, which `time_at_peak` declines.
    let peak = measure_peak_throughput(client, compute_key).unwrap_or(ThroughputValue::ZERO);
    AutotuneBound {
        resource: ResourceBound {
            amount: work.compute_ops,
            peak_per_s: peak.ops_per_s(),
        },
        threshold_fraction,
    }
}

/// The memory half of a roofline: `work`'s bytes against the plateau of traffic in the
/// direction `access` names. A working set too small to reach the plateau takes longer than the
/// plateau says, which only makes the bound tighter than the kernel can meet.
///
/// The direction is the caller's because a read-dominated kernel exceeds a copy's
/// bandwidth, half of which is a direction it never uses. Bounding one by
/// [`MemoryAccess::Copy`] passes a candidate at a fraction of the bus for close to peak.
pub fn memory_bound(
    client: &Client,
    access: MemoryAccess,
    work: Work,
    threshold_fraction: f32,
) -> AutotuneBound {
    let memory_key = device_peak_key(
        client,
        ThroughputKey {
            mode: ThroughputMode::memory(access),
        },
    );
    let peak = measure_peak_throughput(client, memory_key).unwrap_or(ThroughputValue::ZERO);
    AutotuneBound {
        resource: ResourceBound {
            amount: work.bytes,
            peak_per_s: peak.bytes_per_s(&memory_key),
        },
        threshold_fraction,
    }
}

/// Bytes a second the device reads a working set of `bytes` again at, every unit of a grid that
/// fills it reading what others read: the rate of a kernel's re-reads, at the level of cache that
/// serves that much, or at the read plateau past the last one, as [`device_peak_key`] maps it.
/// `NaN` where the device measured nothing, and on WASM.
pub fn measure_cache_read(client: &Client, bytes: u64) -> f64 {
    let key = device_peak_key(
        client,
        ThroughputKey {
            mode: ThroughputMode::CacheRead { bytes },
        },
    );
    measure_peak_throughput(client, key)
        .map(|value| value.bytes_per_s(&key))
        .unwrap_or(f64::NAN)
}

/// Bytes a second the device reads its shared memory at, every unit of a grid that fills it
/// reading what its cube staged: the rate of a kernel's reads of its stages. `NaN` where the
/// device measured nothing, and on WASM.
pub fn measure_shared_read(client: &Client) -> f64 {
    let key = ThroughputKey {
        mode: ThroughputMode::SharedRead,
    };
    measure_peak_throughput(client, key)
        .map(|value| value.bytes_per_s(&key))
        .unwrap_or(f64::NAN)
}

/// What one launch costs on top of its kernel, which a time limit allows for.
pub fn measure_launch_overhead(client: &Client) -> core::time::Duration {
    let launch_key = ThroughputKey {
        mode: ThroughputMode::Launch,
    };
    measure_peak_throughput(client, launch_key)
        .map(|value| value.duration_per_op())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl_core::ir::{
        FloatKind,
        features::{MmaConfig, TypeUsage},
    };
    use cubecl_runtime::throughput::{CmmaDims, ComputeCmmaConfig};

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    const DIMS: CmmaDims = CmmaDims {
        m: 16,
        n: 16,
        k: 16,
    };

    fn cmma_key(dims: CmmaDims) -> ThroughputKey {
        ThroughputKey {
            mode: ThroughputMode::ComputeCmma {
                dtype: F16,
                config: ComputeCmmaConfig {
                    accumulator_type: F32,
                    cmma_dims: dims,
                },
            },
        }
    }

    fn cmma_features(dims: CmmaDims) -> Features {
        let mut features = Features::default();

        features.matmul.cmma.insert(MmaConfig {
            a_type: F16,
            b_type: F16,
            cd_type: F32,
            m: dims.m as u32,
            n: dims.n as u32,
            k: dims.k as u32,
        });

        features
    }

    #[test]
    fn a_type_the_device_cannot_lower_is_declined() {
        let key = ThroughputKey {
            mode: ThroughputMode::ComputeDirect { dtype: F16 },
        };

        assert!(declined(&Features::default(), key));

        let mut features = Features::default();
        features
            .types
            .elem
            .insert(F16, TypeUsage::Arithmetic.into());

        assert!(!declined(&features, key));
    }

    #[test]
    fn a_type_the_device_only_converts_is_declined() {
        let mut features = Features::default();
        features
            .types
            .elem
            .insert(F16, TypeUsage::Conversion.into());
        let key = ThroughputKey {
            mode: ThroughputMode::ComputeDirect { dtype: F16 },
        };

        assert!(declined(&features, key));
    }

    #[test]
    fn a_cmma_shape_the_device_does_not_have_is_declined() {
        let features = cmma_features(DIMS);

        assert!(!declined(&features, cmma_key(DIMS)));
        assert!(declined(&features, cmma_key(CmmaDims { k: 8, ..DIMS })));
        assert!(declined(&Features::default(), cmma_key(DIMS)));
    }

    #[test]
    fn an_mma_only_key_is_not_declined() {
        let e4m3 = ElemType::Float(FloatKind::E4M3);
        let mut features = Features::default();
        features.matmul.mma.insert(MmaConfig {
            a_type: e4m3,
            b_type: e4m3,
            cd_type: F32,
            m: 16,
            n: 8,
            k: 32,
        });
        let fp8_key = ThroughputKey {
            mode: ThroughputMode::ComputeCmma {
                dtype: e4m3,
                config: ComputeCmmaConfig {
                    accumulator_type: F32,
                    cmma_dims: CmmaDims { m: 16, n: 8, k: 32 },
                },
            },
        };

        assert!(!declined(&features, fp8_key));
    }

    #[test]
    fn a_scaled_mma_only_key_is_not_declined() {
        use cubecl_core::ir::features::ScaledMmaConfig;

        let e4m3 = ElemType::Float(FloatKind::E4M3);
        let e2m1x2 = ElemType::Float(FloatKind::E2M1x2);
        let mut features = Features::default();
        features.matmul.scaled_mma.insert(ScaledMmaConfig {
            a_type: e2m1x2,
            b_type: e2m1x2,
            cd_type: F32,
            scales_type: e4m3,
            m: 16,
            n: 8,
            k: 64,
            scales_factor: 4,
        });
        let fp4_key = ThroughputKey {
            mode: ThroughputMode::ComputeCmma {
                dtype: e2m1x2,
                config: ComputeCmmaConfig {
                    accumulator_type: F32,
                    cmma_dims: CmmaDims { m: 16, n: 8, k: 64 },
                },
            },
        };

        assert!(!declined(&features, fp4_key));
    }

    const DIRECT: ThroughputKey = ThroughputKey {
        mode: ThroughputMode::ComputeDirect { dtype: F32 },
    };

    const PACKED_DOT: ThroughputKey = ThroughputKey {
        mode: ThroughputMode::ComputePackedDot,
    };

    /// The faster of plain arithmetic and packed dot products, at these operations a second.
    fn faster(direct: Option<usize>, packed_dot: Option<usize>) -> ThroughputKey {
        faster_key(DIRECT, PACKED_DOT, |key| {
            let ops_count = match key == PACKED_DOT {
                true => packed_dot,
                false => direct,
            }?;
            Some(ThroughputValue {
                ops_count,
                duration: core::time::Duration::from_secs(1),
                samples: None,
            })
        })
    }

    #[test]
    fn the_alternative_is_kept_only_where_it_is_faster() {
        assert_eq!(faster(Some(2), Some(3)), PACKED_DOT);
        assert_eq!(faster(Some(3), Some(2)), DIRECT);
        assert_eq!(faster(Some(3), Some(3)), DIRECT);
    }

    #[test]
    fn an_unmeasured_peak_keeps_the_key() {
        assert_eq!(faster(Some(2), None), DIRECT);
        assert_eq!(faster(None, Some(3)), DIRECT);
    }

    #[test]
    fn memory_and_launch_are_left_to_the_probe() {
        let features = Features::default();

        for access in [MemoryAccess::Copy, MemoryAccess::Read, MemoryAccess::Write] {
            let key = ThroughputKey {
                mode: ThroughputMode::Memory(MemorySpec::new(access, 1024)),
            };

            assert!(!declined(&features, key));
        }

        assert!(!declined(
            &features,
            ThroughputKey {
                mode: ThroughputMode::Launch
            }
        ));
    }
}
