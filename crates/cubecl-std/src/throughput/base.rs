use cubecl_core::ir::{ElemType, features::Features};
use cubecl_runtime::{
    client::Client,
    runtime::Runtime,
    throughput::{
        CmmaDims, ComputeCmmaConfig, MemoryAccess, MemoryCurve, MemoryPoint, MemorySpec,
        ThroughputError, ThroughputKey, ThroughputMode, ThroughputValue,
    },
    tune::{AutotuneBound, Bounds, ResourceBound, Thresholds, Work},
};

use crate::throughput::{
    Arithmetic, CooperativeMatrix, LaunchConfig, PooledProbes, ShapeSweep, WorkerSweep, cache_read,
    compute_cmma, compute_direct, cube_rate, fastest_of, launch_overhead, memory_direct,
    memory_probe, memory_read, memory_write, shared_read,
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

/// Every key an estimate on `client`'s device reads: memory traffic in each direction at each
/// working set of the sweep, re-reads at each cache window, shared-memory reads, the cube rate,
/// a launch, plain arithmetic on each float type the device computes in, and each matrix
/// instruction it has whose operands share a type.
pub fn device_peak_keys(client: &Client) -> alloc::vec::Vec<ThroughputKey> {
    let features = &client.properties().features;
    let memory = [MemoryAccess::Copy, MemoryAccess::Read, MemoryAccess::Write]
        .into_iter()
        .flat_map(|access| {
            MemoryCurve::sweep_up_to_bytes(working_set_cap(client, access))
                .into_iter()
                .map(move |bytes| ThroughputMode::Memory(MemorySpec::new(access, bytes)))
        });
    let cache = MemoryCurve::sweep_up_to_bytes(cache_read::MAX_WINDOW_BYTES)
        .into_iter()
        .filter(|bytes| *bytes >= cache_read::MIN_WINDOW_BYTES)
        .map(|bytes| ThroughputMode::CacheRead { bytes });
    let arithmetic = features
        .types
        .elem
        .keys()
        .filter(|dtype| matches!(dtype, ElemType::Float(_)))
        .map(|dtype| ThroughputMode::ComputeDirect { dtype: *dtype });
    let matrix = features
        .matmul
        .cmma
        .iter()
        .filter(|config| config.a_type == config.b_type)
        .map(|config| ThroughputMode::ComputeCmma {
            dtype: config.a_type,
            config: ComputeCmmaConfig {
                accumulator_type: config.cd_type,
                cmma_dims: CmmaDims {
                    m: config.m as usize,
                    n: config.n as usize,
                    k: config.k as usize,
                },
            },
        });
    let fixed = [
        ThroughputMode::SharedRead,
        ThroughputMode::CubeRoundTrips,
        ThroughputMode::Launch,
    ];

    memory
        .chain(cache)
        .chain(arithmetic)
        .chain(matrix)
        .chain(fixed)
        .map(|mode| ThroughputKey { mode })
        .collect()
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

/// The largest working set `access` can be probed at: the largest window one
/// buffer holds, times the buffers the access touches.
fn working_set_cap(client: &Client, access: MemoryAccess) -> u64 {
    let max_alloc = client.properties().memory.max_page_size;

    memory_probe::window_cap(max_alloc) * access.buffer_count()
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
/// run of the probe measured. None of them is cached, so a device that was
/// full is measured the next time it is asked.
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
            config: cmma_config,
            ..
        } => ShapeSweep::new(alloc::vec![launch_config])
            .fastest(|config| compute_cmma::build_kernel(client, key, cmma_config, config))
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
        ThroughputMode::CubeRoundTrips => ShapeSweep::new(alloc::vec![launch_config])
            .fastest(|_| Ok(cube_rate::build_kernel(client)))
            .map(|(value, _)| value),
        ThroughputMode::CacheRead { bytes } => ShapeSweep::new(alloc::vec![launch_config])
            .fastest(|_| Ok(cache_read::build_kernel(client, bytes)))
            .map(|(value, _)| value),
        ThroughputMode::SharedRead => ShapeSweep::new(alloc::vec![launch_config])
            .fastest(|_| Ok(shared_read::build_kernel(client)))
            .map(|(value, _)| value),
    }
}

/// Whether the device properties alone refuse `key`. A type the backend
/// cannot lower panics rather than answering, so this runs before any probe.
fn declined(features: &Features, key: ThroughputKey) -> bool {
    match key.mode {
        ThroughputMode::ComputeDirect { dtype } => !features.supports_type(dtype),
        ThroughputMode::ComputeCmma { dtype, config } => {
            !CooperativeMatrix::implemented(features, dtype, config)
        }
        ThroughputMode::Memory(_)
        | ThroughputMode::Launch
        | ThroughputMode::CubeRoundTrips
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
pub fn compute_bound(
    client: &Client,
    compute_key: ThroughputKey,
    work: Work,
    threshold_fraction: f32,
) -> AutotuneBound {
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

/// The memory half of a roofline: `work`'s bytes against the ceiling in the direction
/// `access` names, at the work's own footprint.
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
    // Past what the device will allocate the probe measures the cap regardless,
    // so capping the ask keeps one cache entry rather than one per kernel.
    let footprint = (work.bytes as u64).min(working_set_cap(client, access));
    let memory_key = ThroughputKey {
        mode: ThroughputMode::Memory(MemorySpec::new(
            access,
            MemoryCurve::sweep_point_for_bytes(footprint),
        )),
    };
    let peak = measure_peak_throughput(client, memory_key).unwrap_or(ThroughputValue::ZERO);
    AutotuneBound {
        resource: ResourceBound {
            amount: work.bytes,
            peak_per_s: peak.bytes_per_s(&memory_key),
        },
        threshold_fraction,
    }
}

/// Cubes of one plane a second the device runs, each making one round trip to global memory: the
/// ceiling of a grid of many cubes that each move or compute little. `NaN` where the device
/// measured nothing, and on WASM.
pub fn measure_cube_rate(client: &Client) -> f64 {
    let key = ThroughputKey {
        mode: ThroughputMode::CubeRoundTrips,
    };
    measure_peak_throughput(client, key)
        .map(|value| value.ops_per_s())
        .unwrap_or(f64::NAN)
}

/// Bytes a second the device reads a working set of `bytes` again at, every unit of a grid that
/// fills it reading what others read: the rate of a kernel's re-reads, from whichever level of
/// the cache holds that much. Probed an octave at a time, between
/// [`MIN_WINDOW_BYTES`](cache_read::MIN_WINDOW_BYTES) and
/// [`MAX_WINDOW_BYTES`](cache_read::MAX_WINDOW_BYTES): `bytes` is clamped to them, then rounded
/// down to the octave at or below it, so a working set between two octaves reads at the rate of
/// the smaller one. `NaN` where the device measured nothing, and on WASM.
pub fn measure_cache_read(client: &Client, bytes: u64) -> f64 {
    let window = bytes.clamp(cache_read::MIN_WINDOW_BYTES, cache_read::MAX_WINDOW_BYTES);
    let key = ThroughputKey {
        mode: ThroughputMode::CacheRead {
            bytes: MemoryCurve::sweep_point_for_bytes(window),
        },
    };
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
    fn a_cmma_shape_the_device_does_not_have_is_declined() {
        let features = cmma_features(DIMS);

        assert!(!declined(&features, cmma_key(DIMS)));
        assert!(declined(&features, cmma_key(CmmaDims { k: 8, ..DIMS })));
        assert!(declined(&Features::default(), cmma_key(DIMS)));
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
