use crate::{
    compiler::{HipBackend, HipCompilationOptions},
    compute::{HipComputeServer, HipServer, communication, context::HipContext},
    device::AmdDevice,
};
use core::ffi::c_int;

use cubecl_common::device::{Device, DeviceService};
#[cfg(windows)]
use cubecl_core::ir::AdapterLuid;
use cubecl_core::{
    MemoryConfiguration,
    device::{DeviceId, ServerUtilitiesHandle},
    ir::{
        PciVendor, PhysicalDevice, TargetProperties, amd::AmdMatrixCore,
        devices::hip::HipDeviceReport,
    },
    server::ServerUtilities,
    zspace::{Shape, Strides, striding::has_pitched_row_major_strides},
};
#[cfg(feature = "cpp")]
use cubecl_cpp::shared::{Architecture, CompilationOptions, CppSupportedFeatures};
use cubecl_hip_sys::{hipDeviceScheduleSpin, hipGetDeviceCount, hipSetDeviceFlags};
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
        // SAFETY: Calling HIP FFI to set the active device and configure spin-wait scheduling
        // for the current thread. An index naming no device is refused by the call, whose status
        // is checked before the flags are set.
        unsafe {
            let status = cubecl_hip_sys::hipSetDevice(device.index as cubecl_hip_sys::hipDevice_t);
            checked("hipSetDevice", status).unwrap_or_else(|err| {
                panic!(
                    "the current thread could not be given device {}: {err}",
                    device.index
                )
            });
            hipSetDeviceFlags(hipDeviceScheduleSpin);
        }

        let report = read_report(device.index as i32);
        log::debug!("{report:?}");
        let backend = HipBackend::default();
        let device_props = report
            .device_properties(backend.into())
            .unwrap_or_else(|err| panic!("{err}"));
        let mem_properties = device_props.memory.clone();
        let fingerprint = device_props.identity.fingerprint.clone();

        // Each device's kernels read its own target properties, handed to its utilities below.
        // `Runtime::target_properties` is static, so it answers for whichever device came up
        // first, for a caller holding no device.
        let arch = report.arch();
        let target_props = report.target_properties(backend.into());
        let _ = AMD_MATRIX_CORE.set(arch.matrix_core());

        let comp_opts = HipCompilationOptions {
            #[cfg(feature = "cpp")]
            cpp: CompilationOptions {
                warp_size: arch.family().warp_size() as usize,
                supports_features: CppSupportedFeatures {
                    fast_math: true,
                    dp4a: arch.has_dp4a(),
                    ..Default::default()
                },
                amd_wmma: arch.wmma(),
            },
            arch: Some(arch),
            target: report.arch_name.clone(),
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
            target_props,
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
            report.integrated,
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
        HipDeviceReport::matrix_core_target_properties(
            AMD_MATRIX_CORE.get().copied().flatten(),
            HipBackend::default().into(),
        )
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

/// Asks the driver everything a device's properties are decided from.
///
/// # Assumptions
///
/// - The device at `index` is the current one, which the memory query answers for.
///
/// # Panics
///
/// If the driver cannot describe its own device: `DeviceService::init` returns `Self`, so there
/// is nowhere to report this to and nothing that follows would be meaningful.
fn read_report(index: i32) -> HipDeviceReport {
    let props = device_properties(index)
        .unwrap_or_else(|err| panic!("the driver could not describe device {index}: {err}"));

    // SAFETY: `free` and `total` are valid stack variables borrowed mutably; HIP writes the
    // values through them on success, checked before `total` is read.
    let memory_bytes = unsafe {
        let mut free: usize = 0;
        let mut total: usize = 0;
        let status = cubecl_hip_sys::hipMemGetInfo(&mut free, &mut total);
        checked("hipMemGetInfo", status)
            .expect("the device should report its memory, which sizes the pools");
        total as u64
    };
    let dim = |figures: [c_int; 3]| (figures[0] as u32, figures[1] as u32, figures[2] as u32);

    HipDeviceReport {
        arch_name: arch_name(&props),
        name: marketing_name(&props),
        memory_bytes,
        plane_lane_count: props.warpSize as u32,
        multiprocessor_count: (props.multiProcessorCount > 0)
            .then_some(props.multiProcessorCount as u32),
        max_shared_memory_bytes: props.sharedMemPerBlock,
        max_cube_count: dim(props.maxGridSize),
        max_cube_unit_count: props.maxThreadsPerBlock as u32,
        max_cube_dim: dim(props.maxThreadsDim),
        alignment_bytes: props.textureAlignment.max(props.surfaceAlignment),
        integrated: props.integrated != 0,
        host_memory_import: props.canMapHostMemory != 0 && props.hostRegisterSupported != 0,
        physical: Some(physical_device(index, &props)),
    }
}
