use crate::{
    compiler::{HipBackend, HipCompilationOptions},
    compute::{HipComputeServer, HipServer, communication, context::HipContext},
    device::AmdDevice,
};
use core::ffi::c_int;

use cubecl_common::{
    device::{Device, DeviceService},
    profile::TimingMethod,
};
#[cfg(windows)]
use cubecl_core::ir::AdapterLuid;
use cubecl_core::{
    MemoryConfiguration,
    device::{DeviceId, ServerUtilitiesHandle},
    ir::{
        DeviceIdentity, DeviceProperties, FragmentPositions, HardwareProperties,
        MemoryDeviceProperties, MmaProperties, PciVendor, PhysicalDevice, StridedRunRead,
        TargetProperties, VectorSize,
        amd::{AmdMatrixCore, AmdWmma, GfxArch},
        features::{Features, Plane, Types},
    },
    server::ServerUtilities,
    zspace::{Shape, Strides, striding::has_pitched_row_major_strides},
};
#[cfg(feature = "cpp")]
use cubecl_cpp::{
    hip::{self, mma::HipCmmaCompiler},
    shared::{
        Architecture, CompilationOptions, CppSupportedFeatures, register_mma_features,
        register_scaled_mma_features, register_wmma_features,
    },
};
use cubecl_hip_sys::{hipDeviceScheduleSpin, hipGetDeviceCount, hipSetDeviceFlags};
use cubecl_llvm::shared::lowered_features::{GpuTarget, restrict_features};
use cubecl_monitoring::{
    DevicePower, DeviceTemperature, DeviceUtilization, UtilizationUnavailable,
    gpu_utilization::CardCounters,
};
use cubecl_server::{
    allocator::PitchedMemoryLayoutPolicy,
    config::{CubeClRuntimeConfig, RuntimeConfig},
    driver::checked,
    logging::ServerLogger,
    runtime::{DeviceDescription, DeviceKind, Runtime},
    server::DeviceTransport,
};
use std::{
    ffi::CStr,
    mem::MaybeUninit,
    sync::{Arc, OnceLock},
};

static AMD_MATRIX_CORE: OnceLock<Option<AmdMatrixCore>> = OnceLock::new();

/// The values that control how a HIP Runtime will perform its calculations.
#[derive(Default)]
pub struct RuntimeOptions {
    /// Configures the memory management.
    pub memory_config: MemoryConfiguration,
}

#[derive(Debug, Clone)]
pub struct HipRuntime;

impl DeviceService for HipComputeServer {
    fn init(device_id: cubecl_common::device::DeviceId) -> Self {
        assert!(
            cubecl_hip_sys::is_available(),
            "HIP runtime is unavailable; install ROCm or set ROCM_PATH/HIP_PATH"
        );

        let device = AmdDevice::from_id(device_id);
        let probe = DeviceProbe::of(device.index as i32);

        // Parsed once, here, and handed to whichever backend compiles: the target feature
        // suffix (`xnack`, `sramecc`) is not part of the name the tables are keyed by.
        let gfx = GfxArch::parse(&probe.arch_name);
        #[cfg(feature = "cpp")]
        let arch = gfx.family();
        // Each device's kernels read its own target properties, handed to its utilities below.
        // `Runtime::target_properties` is static, so it answers for whichever device came up
        // first, for a caller holding no device.
        let matrix_core = gfx.matrix_core();
        let _ = AMD_MATRIX_CORE.set(matrix_core);
        // The architecture table decides the plane size the compiler emits for, so a driver
        // reporting a different one, or a name the table has never seen, would mean every
        // kernel is generated for the wrong wavefront width.
        assert_eq!(
            Some(probe.warp_size),
            gfx.plane_dim(),
            "the driver reports a wavefront of {} for {:?} (reported as {:?}), but the \
             architecture table generates code for {:?}",
            probe.warp_size,
            gfx.name(),
            probe.arch_name,
            gfx.plane_dim(),
        );

        // SAFETY: Calling HIP FFI to set the active device and configure spin-wait scheduling
        // for the current thread. The device index has been validated above by a successful
        // `hipGetDevicePropertiesR0600` call.
        unsafe {
            let status = cubecl_hip_sys::hipSetDevice(device.index as cubecl_hip_sys::hipDevice_t);
            hipSetDeviceFlags(hipDeviceScheduleSpin);
            checked("hipSetDevice", status)
                .expect("the current thread should have its device set before anything is issued");
        }

        // SAFETY: Calling HIP FFI to query device memory info. `free` and `total` are valid
        // stack variables borrowed mutably; HIP writes the values through them on success
        // (asserted below).
        let max_memory = unsafe {
            let mut free: usize = 0;
            let mut total: usize = 0;
            let status = cubecl_hip_sys::hipMemGetInfo(&mut free, &mut total);
            checked("hipMemGetInfo", status)
                .expect("the device should report its memory, which sizes the pools");
            total
        };
        let mem_properties =
            // Pages are a quarter of the device by policy; `hipMalloc` itself
            // serves a single buffer up to the whole device.
            MemoryDeviceProperties::new(max_memory as u64 / 4, probe.alignment as u64)
                .with_max_memory(max_memory as u64)
                .with_max_allocation_size(max_memory as u64);

        #[cfg(feature = "cpp")]
        let (
            supported_wmma_combinations,
            supported_mma_combinations,
            supported_scaled_mma_combinations,
        ) = (
            HipCmmaCompiler::RocWmma.supported_cmma_combinations(&arch),
            hip::supported_mma_combinations(&arch),
            hip::supported_scaled_mma_combinations(&arch),
        );
        #[cfg(feature = "cpp")]
        let min_tensor_cores_dim = (!supported_wmma_combinations.is_empty()).then_some(16);
        #[cfg(not(feature = "cpp"))]
        let min_tensor_cores_dim = None;

        let topology = HardwareProperties {
            load_width: 128,
            vector_register_count: None,
            max_unit_register_count: Some(256),
            plane_size_min: probe.warp_size,
            plane_size_max: probe.warp_size,
            max_bindings: crate::device::AMD_MAX_BINDINGS,
            max_shared_memory_size: probe.max_shared_memory,
            max_cube_count: probe.max_cube_count,
            max_units_per_cube: probe.max_units_per_cube,
            max_cube_dim: probe.max_cube_dim,
            // Consumers that size a grid against the machine need this: without
            // it cubek's matmul selectors fall back to `CubeCountStrategy::FromProblem`
            // and the cube count bears no relation to the device it runs on.
            num_streaming_multiprocessors: probe.num_sms,
            num_tensor_cores: None,
            min_tensor_cores_dim,
            num_cpu_cores: None,
            num_cpu_physical_cores: None,
            last_level_cache_size: None,
            max_vector_size: VectorSize::MAX,
            cube_mma_reserved_shared_memory: 0,
        };

        // The full `gcnArchName`, target-feature suffix included: HIP RTC
        // compiles for it as its `--offload-arch`, so the code object it emits
        // carries this exact string and a loader rejects it on a device that
        // differs by so much as `xnack`. Built once here and handed to both the
        // identity and the compilation cache, so the two can never disagree
        // about what a kernel was built for.
        let fingerprint = format!("hip-kernel_{}", probe.arch_name);

        let mut device_props = DeviceProperties::new(
            Features {
                types: Types::gpu_baseline(),
                ..Default::default()
            },
            mem_properties.clone(),
            topology,
            TimingMethod::Device,
            DeviceIdentity {
                name: probe.name.clone(),
                fingerprint: fingerprint.clone(),
                physical: Some(probe.physical.clone()),
            },
        );
        // No currently supported AMD architecture (up to RDNA4 gfx120x and CDNA3 gfx94x) has
        // hardware `f32 -> bf16` (`v_cvt_pk_bf16_f32`); both LLVM and HIP C++ lower it in software.
        // Revisit once `gfx950` / `gfx1250` are added to `AMDArchitecture`.
        device_props.register_emulated_conversion(cubecl_core::ir::ElemType::Float(
            cubecl_core::ir::FloatKind::BF16,
        ));
        // No AMD part converts fp4 itself; cubecl-llvm decodes it in software. Emulated, a packed
        // reader decodes the word's bits as `f16` pairs rather than code by code.
        #[cfg(not(feature = "cpp"))]
        {
            use cubecl_core::ir::{ElemType, FloatKind, features::TypeUsage};
            device_props.register_type_usage(
                ElemType::Float(FloatKind::E2M1x2),
                TypeUsage::Conversion | TypeUsage::Buffer,
            );
            device_props.register_emulated_conversion(ElemType::Float(FloatKind::E2M1x2));
        }

        // TODO look into unsafeAtomicAdd (https://github.com/ROCm/HIP/issues/3573120)
        // device_props.register_feature(Feature::Type(Elem::AtomicFloat(FloatKind::F16)));
        // device_props.register_feature(Feature::Type(Elem::AtomicFloat(FloatKind::BF16)));

        device_props.features.memory_reinterpret = true;
        device_props.features.alignment = true;
        // `__threadfence` carries a block's writes to device scope.
        device_props.features.device_memory_scope = true;
        device_props.features.plane.insert(Plane::Ops);
        device_props
            .features
            .plane
            .insert(Plane::NonUniformControlFlow);
        device_props.features.host_memory_import = probe.host_memory_import;

        #[cfg(feature = "cpp")]
        {
            register_wmma_features(supported_wmma_combinations, &mut device_props);
            register_mma_features(supported_mma_combinations, &mut device_props);
            register_scaled_mma_features(supported_scaled_mma_combinations, &mut device_props);
        }

        // Which backend compiles here decides what may be advertised: a feature the selected
        // one cannot honour is a kernel that fails to compile rather than a slower one.
        let backend = HipBackend::default();
        if backend == HipBackend::Llvm {
            let matrix = gfx.matrix_core();
            restrict_features(&mut device_props, GpuTarget::AmdGpu { matrix });
        }

        let comp_opts = HipCompilationOptions {
            #[cfg(feature = "cpp")]
            cpp: CompilationOptions {
                warp_size: arch.warp_size() as usize,
                supports_features: CppSupportedFeatures {
                    fast_math: true,
                    ..Default::default()
                },
                amd_wmma: gfx.wmma(),
            },
            arch: Some(gfx),
            target: probe.arch_name.clone(),
            opt_level: CubeClRuntimeConfig::get().compilation.opt_level,
            keep_ir: false,
        };
        let logger = Arc::new(ServerLogger::default());
        let hip_ctx = HipContext::new(
            comp_opts,
            device_props.clone(),
            fingerprint,
            backend,
            Arc::clone(&logger),
        );
        let policy = PitchedMemoryLayoutPolicy::new(device_props.memory.alignment as usize);
        let (mut utilities, captures) = ServerUtilities::init(
            cubecl_common::device::ServiceId::of::<HipServer>(device_id),
            "hip",
            device_props,
            target_properties_for(matrix_core, backend),
            logger,
            policy,
        );
        // Loading RCCL takes most of a second, and a lone device has no peer to use it with.
        if HipRuntime::enumerate_devices(0).len() > 1 {
            utilities.device_transport = DeviceTransport::configured(|| {
                communication::transport(utilities.properties.features.types.elem.keys().copied())
            });
        }
        let options = RuntimeOptions::default();

        HipComputeServer::new(
            hip_ctx,
            mem_properties,
            options.memory_config,
            probe.integrated,
            utilities,
            captures,
        )
    }

    fn utilities(&self) -> ServerUtilitiesHandle {
        cubecl_core::server::Server::utilities(self) as ServerUtilitiesHandle
    }
}

impl Runtime for HipRuntime {
    type Server = HipServer;
    type Device = AmdDevice;

    fn can_read_tensor(shape: &Shape, strides: &Strides) -> bool {
        if shape.is_empty() {
            return true;
        }
        has_pitched_row_major_strides(shape, strides)
    }

    fn target_properties() -> TargetProperties {
        target_properties(AMD_MATRIX_CORE.get().copied().flatten())
    }

    fn enumerate_devices(_: u16) -> Vec<cubecl_core::device::DeviceId> {
        fn device_count() -> usize {
            if !cubecl_hip_sys::is_available() {
                return 0;
            }

            let mut device_count: c_int = 0;
            let result;
            // SAFETY: Calling HIP FFI to get the number of available devices.
            // `device_count` is a valid mutable pointer to a stack-allocated `c_int`.
            unsafe {
                result = hipGetDeviceCount(&mut device_count);
            }
            // No devices rather than an error: a machine with no HIP runtime
            // installed is answering the question, not failing at it.
            match checked("hipGetDeviceCount", result) {
                Ok(()) => device_count.try_into().unwrap_or(0),
                Err(_) => 0,
            }
        }
        (0..device_count())
            .map(|i| DeviceId::new(0, i as u16))
            .collect()
    }

    fn utilization(device: &Self::Device) -> Result<DeviceUtilization, UtilizationUnavailable> {
        CardCounters::utilization(Self::client(device).properties().identity.physical.as_ref())
    }

    fn temperature(device: &Self::Device) -> Result<DeviceTemperature, UtilizationUnavailable> {
        CardCounters::temperature(Self::client(device).properties().identity.physical.as_ref())
    }

    fn power(device: &Self::Device) -> Result<DevicePower, UtilizationUnavailable> {
        CardCounters::power(Self::client(device).properties().identity.physical.as_ref())
    }

    fn description(device: &Self::Device) -> Option<DeviceDescription> {
        if !cubecl_hip_sys::is_available() {
            return None;
        }
        let index = device.index as i32;
        let props = device_properties(index).ok()?;
        let kind = match props.integrated != 0 {
            true => DeviceKind::Integrated,
            false => DeviceKind::Discrete,
        };
        let mut description = DeviceDescription::new(marketing_name(&props), kind);
        description.max_memory = Some(props.totalGlobalMem as u64);
        description.physical = Some(physical_device(index, &props));
        description.architecture = Some(arch_name(&props));
        description.driver_version = driver_version();
        Some(description)
    }
}

/// The target properties of a device whose matrix core is `core`, for the backend this build
/// compiles with ([`HipBackend::default`]).
fn target_properties(core: Option<AmdMatrixCore>) -> TargetProperties {
    target_properties_for(core, HipBackend::default())
}

/// The target properties of a device whose matrix core is `core`, compiled by `backend`: its
/// manual MMA's register layout, whether the backend's fragment API states which lane holds
/// which cell, and how its fragment load reads a run laid across the rows of its memory. The LLVM
/// lowering lays a fragment out as the manual MMA does, so it states it; rocWMMA keeps it to
/// itself. The LLVM lowering loads a strided run one element at a time and a contiguous one in one
/// access; HIP C++ loads both one element at a time, so neither is slower there. A part without a
/// matrix core is laid out as RDNA3, whose plane width it shares.
fn target_properties_for(core: Option<AmdMatrixCore>, backend: HipBackend) -> TargetProperties {
    let core = core.unwrap_or(AmdMatrixCore::Wmma(AmdWmma::Rdna3));
    let mma = core.mma_properties();
    let (fragment_positions, strided_run_read) = match backend {
        HipBackend::Llvm => (
            FragmentPositions::AsElementPositions,
            StridedRunRead::ElementWise,
        ),
        #[cfg(feature = "cpp")]
        HipBackend::Cpp => (FragmentPositions::Hidden, StridedRunRead::Whole),
    };
    TargetProperties {
        mma: MmaProperties {
            fragment_positions,
            strided_run_read,
            ..mma
        },
    }
}

/// The properties of the device at `index`, without creating a context on it.
fn device_properties(
    index: i32,
) -> Result<cubecl_hip_sys::hipDeviceProp_tR0600, cubecl_server::driver::DriverError> {
    // SAFETY: `hipGetDevicePropertiesR0600` initializes the struct on success,
    // which is checked before it is read.
    unsafe {
        let mut props = MaybeUninit::uninit();
        let status = cubecl_hip_sys::hipGetDevicePropertiesR0600(
            props.as_mut_ptr(),
            index as cubecl_hip_sys::hipDevice_t,
        );
        checked("hipGetDevicePropertiesR0600", status)?;
        Ok(props.assume_init())
    }
}

/// The full `gcnArchName` in `props`, target-feature suffix included.
fn arch_name(props: &cubecl_hip_sys::hipDeviceProp_tR0600) -> String {
    // SAFETY: the array is a null-terminated C string the driver wrote, copied
    // out before `props` is released.
    unsafe { CStr::from_ptr(props.gcnArchName.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

/// The card behind the device at `index`, whose properties are `props`.
#[cfg_attr(not(windows), expect(unused_variables))]
fn physical_device(index: i32, props: &cubecl_hip_sys::hipDeviceProp_tR0600) -> PhysicalDevice {
    let mut bus_id = [0u8; 32];
    // SAFETY: the buffer outlives the call and its length travels with it.
    let status = unsafe {
        cubecl_hip_sys::hipDeviceGetPCIBusId(
            bus_id.as_mut_ptr().cast(),
            bus_id.len() as c_int,
            index,
        )
    };
    let mut physical = PhysicalDevice::default();
    physical.pci_address = checked("hipDeviceGetPCIBusId", status)
        .ok()
        .and_then(|()| CStr::from_bytes_until_nul(&bus_id).ok())
        .and_then(|id| id.to_str().ok()?.parse().ok());
    physical.vendor = Some(PciVendor::Amd);
    #[cfg(windows)]
    {
        let luid = props.luid.map(|byte| byte as u8);
        // A zeroed LUID names no adapter.
        physical.luid = (luid != [0; 8]).then(|| AdapterLuid::new(luid));
    }
    physical
}

/// The HIP driver's version, decoded from `10_000_000 * major + 100_000 * minor + patch`.
fn driver_version() -> Option<String> {
    let mut version: c_int = 0;
    // SAFETY: `version` outlives the call, and is only read after it reported writing it.
    let status = unsafe { cubecl_hip_sys::hipDriverGetVersion(&mut version) };
    checked("hipDriverGetVersion", status).ok()?;
    Some(format!(
        "{}.{}.{}",
        version / 10_000_000,
        (version / 100_000) % 100,
        version % 100_000
    ))
}

/// The marketing name in `props`, lossily decoded: a driver returning
/// something that is not UTF-8 does not take the runtime down.
fn marketing_name(props: &cubecl_hip_sys::hipDeviceProp_tR0600) -> String {
    // SAFETY: the array is a null-terminated C string the driver wrote, copied
    // out before `props` is released.
    unsafe { CStr::from_ptr(props.name.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

/// What the driver says about one AMD device.
///
/// Every field is copied out of the property struct rather than borrowed from
/// it. That struct is a 1.6 KB C type built for the length of one query, and a
/// `&str` into its `gcnArchName` array would outlive it by the whole of
/// `init` — [`CStr::from_ptr`] hands out whatever lifetime is asked of it, so
/// nothing would say so.
struct DeviceProbe {
    /// The full `gcnArchName`, target-feature suffix included. HIP RTC compiles
    /// for it as its `--offload-arch`, so the code object it emits carries this
    /// exact string and a loader rejects it on a device that differs by so much
    /// as `xnack`.
    pub arch_name: String,
    /// The marketing name, lossily decoded: a driver returning something that
    /// is not UTF-8 must not take the runtime down over a display string.
    pub name: String,
    /// The wavefront width, which the architecture table has to agree with.
    pub warp_size: u32,
    /// What the driver counts as a multiprocessor. On RDNA that is the work
    /// group processor rather than the compute unit -- gfx1151 reports 20 for
    /// its 40 CUs -- which is the right figure either way, since the WGP is
    /// what a cube is scheduled onto. `None` when the driver reports zero,
    /// which is a driver that does not know rather than a device with none.
    pub num_sms: Option<u32>,
    pub max_shared_memory: usize,
    pub max_cube_count: (u32, u32, u32),
    pub max_units_per_cube: u32,
    pub max_cube_dim: (u32, u32, u32),
    /// The strictest alignment the device asks for, never below 32.
    pub alignment: usize,
    /// An APU, sharing its memory and IOMMU with the host. The drop queue
    /// flushes more often on one, to keep the GPU off a 0-to-100% transition.
    pub integrated: bool,
    /// The device maps host memory and registers it, which an import takes.
    pub host_memory_import: bool,
    pub physical: PhysicalDevice,
}

impl DeviceProbe {
    /// Ask the driver to describe the device at `index`.
    ///
    /// # Panics
    ///
    /// If the driver cannot describe its own device. [`DeviceService::init`]
    /// returns `Self`, so there is nowhere to report this to and nothing that
    /// follows would be meaningful.
    fn of(index: i32) -> Self {
        // `index` was validated by the `AmdDevice` constructor.
        let props = device_properties(index)
            .unwrap_or_else(|err| panic!("the driver could not describe device {index}: {err}"));

        let arch_name = arch_name(&props);
        let name = marketing_name(&props);
        let physical = physical_device(index, &props);

        Self {
            arch_name,
            name,
            warp_size: props.warpSize as u32,
            num_sms: (props.multiProcessorCount > 0).then_some(props.multiProcessorCount as u32),
            max_shared_memory: props.sharedMemPerBlock,
            max_cube_count: (
                props.maxGridSize[0] as u32,
                props.maxGridSize[1] as u32,
                props.maxGridSize[2] as u32,
            ),
            max_units_per_cube: props.maxThreadsPerBlock as u32,
            max_cube_dim: (
                props.maxThreadsDim[0] as u32,
                props.maxThreadsDim[1] as u32,
                props.maxThreadsDim[2] as u32,
            ),
            // Both are checked: 32 is the floor either way.
            alignment: 32.max(props.textureAlignment).max(props.surfaceAlignment),
            integrated: props.integrated != 0,
            host_memory_import: props.canMapHostMemory != 0 && props.hostRegisterSupported != 0,
            physical,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The LLVM backend states which lane holds which cell of a fragment, on every matrix core;
    /// HIP C++ keeps them hidden, as rocWMMA does.
    #[test]
    fn positions_are_stated_only_by_hip_llvm() {
        let cores = [
            None,
            Some(AmdMatrixCore::Wmma(AmdWmma::Rdna3)),
            Some(AmdMatrixCore::Wmma(AmdWmma::Rdna4)),
            Some(AmdMatrixCore::Mfma(cubecl_core::ir::amd::AmdMfma::Cdna3)),
        ];
        for core in cores {
            let llvm = target_properties_for(core, HipBackend::Llvm).mma;
            assert_eq!(
                llvm.fragment_positions,
                FragmentPositions::AsElementPositions,
                "{core:?}"
            );
            #[cfg(feature = "cpp")]
            {
                let cpp = target_properties_for(core, HipBackend::Cpp).mma;
                assert_eq!(
                    cpp.fragment_positions,
                    FragmentPositions::Hidden,
                    "{core:?}"
                );
            }
        }
    }

    /// The LLVM lowering reads a strided run of a fragment element by element; HIP C++ reads
    /// either run alike.
    #[test]
    fn only_the_llvm_backend_reads_a_strided_run_element_wise() {
        let core = Some(AmdMatrixCore::Wmma(AmdWmma::Rdna3));
        let llvm = target_properties_for(core, HipBackend::Llvm).mma;
        assert_eq!(llvm.strided_run_read, StridedRunRead::ElementWise);
        #[cfg(feature = "cpp")]
        {
            let cpp = target_properties_for(core, HipBackend::Cpp).mma;
            assert_eq!(cpp.strided_run_read, StridedRunRead::Whole);
        }
    }
}
