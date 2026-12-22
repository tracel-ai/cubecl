use crate::{
    compiler::{CudaBackend, CudaCompilationOptions},
    compute::{
        CudaComputeServer, CudaServer,
        communication::Nccl,
        context::{CudaContext, RetainedContext},
    },
    device::CudaDevice,
};
use cubecl_common::device::{Device, DeviceService};
#[cfg(windows)]
use cubecl_core::ir::AdapterLuid;
use cubecl_core::{
    MemoryConfiguration,
    device::{DeviceId, ServerUtilitiesHandle},
    ir::{
        PciVendor, PhysicalDevice, TargetProperties,
        devices::cuda::CudaDeviceReport,
        nvidia::{CudaToolkitVersion, SmArch},
    },
    server::ServerUtilities,
    zspace::{Shape, Strides, striding::has_pitched_row_major_strides},
};
#[cfg(feature = "cpp")]
use cubecl_cpp::shared::{CompilationOptions, CppSupportedFeatures};
use cubecl_llvm::nvptx::ptx_version::PtxVersion;
use cubecl_monitoring::{
    DevicePower, DeviceTemperature, DeviceUtilization, UtilizationUnavailable,
    gpu_utilization::CardCounters,
};
use cubecl_server::{
    allocator::PitchedMemoryLayoutPolicy,
    config::{CubeClRuntimeConfig, RuntimeConfig},
    logging::ServerLogger,
    runtime::{DeviceDescription, DeviceKind, Runtime},
    server::DeviceTransport,
};
#[cfg(windows)]
use cudarc::driver::sys::cuDeviceGetLuid;
use cudarc::driver::sys::{
    CUDA_VERSION, CUdevice, CUdevice_attribute, cuDeviceGetPCIBusId, cuDeviceTotalMem_v2,
    cuDriverGetVersion,
};
use std::{ffi::CStr, mem::MaybeUninit, sync::Arc};

/// Options configuring the CUDA runtime.
#[derive(Default)]
pub struct RuntimeOptions {
    /// Configures the memory management.
    pub memory_config: MemoryConfiguration,
}

#[derive(Debug, Clone)]
pub struct CudaRuntime;

impl DeviceService for CudaComputeServer {
    fn init(device_id: cubecl_common::device::DeviceId) -> Self {
        let options = RuntimeOptions::default();
        let device = CudaDevice::from_id(device_id);

        // To get the supported WMMA features, and memory properties, we have to initialize the server immediately.
        cudarc::driver::result::init().unwrap();
        let device_index = device.index as i32;
        let device_ptr = cudarc::driver::result::device::get(device_index).unwrap();
        // SAFETY: `cuDriverGetVersion` writes the version into `version`, which outlives the call.
        let driver_version = unsafe {
            let mut version = 0;
            cuDriverGetVersion(&mut version).result().expect(
                "the driver should report its version, which the PTX version is chosen from",
            );
            version
        };

        let report = read_report(device_ptr);
        log::debug!("{report:?}");
        let arch = report.arch();
        let backend = CudaBackend::default();
        let toolkit = CudaToolkitVersion(CUDA_VERSION);
        let device_props = report.device_properties(backend.into(), toolkit);
        let mem_properties = device_props.memory.clone();

        let retained = Arc::new(
            RetainedContext::retain(device_ptr)
                .expect("the device's primary context should retain"),
        );
        // SAFETY: `retained` keeps the context alive for as long as it is current here.
        unsafe { cudarc::driver::result::ctx::set_current(retained.context()) }
            .expect("the primary context should become current");

        let comp_opts = CudaCompilationOptions {
            #[cfg(feature = "cpp")]
            cpp: cpp_options(&report, toolkit),
            info_by_value: true,
            arch: Some(arch),
            ptx_version: PtxVersion::for_driver(driver_version),
            opt_level: CubeClRuntimeConfig::get().compilation.opt_level,
            keep_ir: false,
        };
        // The context is current (set above), so the stream lands on it.
        let comm_stream = crate::compute::stream::create_cuda_stream(
            CubeClRuntimeConfig::get().streaming.priority,
        )
        .expect("the communication stream should be created");
        let transfer_stream = crate::compute::stream::create_cuda_stream(
            CubeClRuntimeConfig::get().streaming.priority,
        )
        .expect("the transfer stream should be created");
        let logger = Arc::new(ServerLogger::default());
        let cuda_ctx = CudaContext::new(
            comp_opts,
            device_props.clone(),
            retained,
            arch,
            backend,
            comm_stream,
            transfer_stream,
            Arc::clone(&logger),
        );
        let policy = PitchedMemoryLayoutPolicy::new(device_props.memory.alignment as usize);
        let (mut utilities, captures) = ServerUtilities::init(
            cubecl_common::device::ServiceId::of::<CudaServer>(device_id),
            "cuda",
            device_props,
            CudaRuntime::target_properties(),
            logger,
            policy,
        );
        utilities.device_transport = DeviceTransport::configured(|| {
            Nccl::new(arch.version()).map(|nccl| {
                nccl.transport(utilities.properties.features.types.elem.keys().copied())
            })
        });

        CudaComputeServer::new(
            cuda_ctx,
            mem_properties,
            options.memory_config,
            device_id,
            utilities,
            captures,
        )
    }

    fn utilities(&self) -> ServerUtilitiesHandle {
        self.utilities() as ServerUtilitiesHandle
    }
}

impl Runtime for CudaRuntime {
    type Server = CudaServer;
    type Device = CudaDevice;

    fn can_read_tensor(shape: &Shape, strides: &Strides) -> bool {
        has_pitched_row_major_strides(shape, strides)
    }

    fn target_properties() -> TargetProperties {
        CudaDeviceReport::target_properties()
    }

    fn enumerate_devices(_: u16) -> Vec<cubecl_core::device::DeviceId> {
        // `device_count` loads `libcuda` on the way in and panics rather than
        // erroring when it is not installed, so ask first. A machine with no
        // NVIDIA driver has no CUDA devices; it is not failing the question.
        //
        // SAFETY: the call only tries to `dlopen` each candidate name.
        if !unsafe { cudarc::driver::sys::is_culib_present() } {
            return Vec::new();
        }

        let count = cudarc::driver::CudaContext::device_count().unwrap_or(0) as usize;
        (0..count)
            .map(|i| DeviceId {
                type_id: 0,
                index_id: i as u16,
            })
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
        // SAFETY: the call only tries to `dlopen` each candidate name; past it,
        // the driver is loaded and initializing it cannot panic.
        if !unsafe { cudarc::driver::sys::is_culib_present() } {
            return None;
        }
        cudarc::driver::result::init().ok()?;
        let handle = cudarc::driver::result::device::get(device.index as i32).ok()?;
        // SAFETY: `handle` is a valid device the driver just handed out.
        let attribute = |attribute| unsafe {
            cudarc::driver::result::device::get_attribute(handle, attribute).ok()
        };

        let kind = match attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_INTEGRATED) {
            Some(1) => DeviceKind::Integrated,
            _ => DeviceKind::Discrete,
        };
        let mut description = DeviceDescription::new(device_name(handle), kind);
        description.physical = Some(physical_device(handle));
        // SAFETY: `handle` is a valid device, and `bytes` is only read after the call
        // reported writing it.
        description.max_memory = unsafe {
            let mut bytes = MaybeUninit::uninit();
            cuDeviceTotalMem_v2(bytes.as_mut_ptr(), handle)
                .result()
                .ok()
                .map(|()| bytes.assume_init() as u64)
        };
        description.architecture = match (
            attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR),
            attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR),
        ) {
            (Some(major), Some(minor)) => {
                Some(SmArch::new((major * 10 + minor) as u32, false).target_cpu())
            }
            _ => None,
        };
        // SAFETY: `version` outlives the call, and is only read after it reported writing it.
        description.driver_version = unsafe {
            let mut version = 0;
            cuDriverGetVersion(&mut version).result().ok().map(|()| {
                // `1000 * major + 10 * minor`, as `CUDA_VERSION`.
                format!("{}.{}", version / 1000, (version % 1000) / 10)
            })
        };
        Some(description)
    }
}

/// The options the C++ backend compiles this device's kernels with.
#[cfg(feature = "cpp")]
fn cpp_options(report: &CudaDeviceReport, toolkit: CudaToolkitVersion) -> CompilationOptions {
    let version = report.compute_capability;
    CompilationOptions {
        warp_size: report.plane_lane_count as usize,
        supports_features: CppSupportedFeatures {
            fast_math: true,
            dp4a: version >= 61,
            grid_constants: version >= 70,
            fast_tanh: version >= 75 && toolkit >= CudaToolkitVersion::V12_8,
            clusters: version >= 90,
            elect_sync: version >= 90,
            byte_pair_conversion: report.arch().converts_fp4(),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// Asks the driver everything a device's properties are decided from.
///
/// # Assumptions
///
/// - `device` is a handle the initialized driver gave.
///
/// # Panics
///
/// If the driver cannot describe its own device: `DeviceService::init` returns `Self`, so there
/// is nowhere to report this to and nothing that follows would be meaningful.
fn read_report(device: CUdevice) -> CudaDeviceReport {
    // SAFETY: `device` is a valid device the driver handed out, and each query is read-only.
    let query =
        |attribute| unsafe { cudarc::driver::result::device::get_attribute(device, attribute) };
    let figure = |attribute| {
        query(attribute).expect("the driver should report every limit of its own device") as u32
    };
    let supports = |attribute| query(attribute).is_ok_and(|on| on != 0);

    // SAFETY: `device` is valid, and `bytes` is only read after the call reported writing it.
    let memory_bytes = unsafe {
        let mut bytes = MaybeUninit::uninit();
        cuDeviceTotalMem_v2(bytes.as_mut_ptr(), device)
            .result()
            .expect("the device should report its total memory, which sizes the pools");
        bytes.assume_init() as u64
    };

    use CUdevice_attribute::*;
    CudaDeviceReport {
        name: device_name(device),
        compute_capability: 10 * figure(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            + figure(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR),
        memory_bytes,
        plane_lane_count: figure(CU_DEVICE_ATTRIBUTE_WARP_SIZE),
        max_shared_memory_bytes: figure(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
            as usize,
        max_cube_unit_count: figure(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK),
        max_cube_dim: (
            figure(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X),
            figure(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y),
            figure(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z),
        ),
        max_cube_count: (
            figure(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X),
            figure(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y),
            figure(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z),
        ),
        multiprocessor_count: Some(figure(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)),
        // `None` rather than `Some(0)` where the driver reports no L2.
        last_level_cache_bytes: query(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)
            .ok()
            .and_then(|bytes| usize::try_from(bytes).ok())
            .filter(|&bytes| bytes > 0),
        host_memory_import: supports(CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY)
            && supports(CU_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED),
        physical: Some(physical_device(device)),
    }
}

/// The marketing name. A refused query names no device rather than failing initialization.
fn device_name(device: CUdevice) -> String {
    cudarc::driver::result::device::get_name(device)
        .unwrap_or_else(|_| "unknown CUDA device".to_string())
}

/// The card behind `device`. A refused query leaves its field empty.
fn physical_device(device: CUdevice) -> PhysicalDevice {
    let mut bus_id = [0u8; 32];
    // SAFETY: the buffer outlives the call and its length travels with it.
    let pci_address = unsafe {
        cuDeviceGetPCIBusId(bus_id.as_mut_ptr().cast(), bus_id.len() as _, device).result()
    }
    .ok()
    .and_then(|()| CStr::from_bytes_until_nul(&bus_id).ok())
    .and_then(|id| id.to_str().ok()?.parse().ok());
    let mut physical = PhysicalDevice::default();
    physical.pci_address = pci_address;
    physical.vendor = Some(PciVendor::Nvidia);
    #[cfg(windows)]
    {
        let mut luid = [0 as core::ffi::c_char; 8];
        let mut node_mask = 0;
        // SAFETY: both out-parameters outlive the call and `luid` has the eight bytes written.
        physical.luid = unsafe { cuDeviceGetLuid(luid.as_mut_ptr(), &mut node_mask, device) }
            .result()
            .ok()
            .map(|()| AdapterLuid::new(luid.map(|byte| byte as u8)));
    }
    physical
}

#[cfg(all(test, feature = "cpp"))]
mod tests {
    use super::*;

    const TOOLKIT: CudaToolkitVersion = CudaToolkitVersion::FIRST_WITH_PTX_ISA_9_1;

    /// An RTX card of `compute_capability`, with limits no test reads.
    fn card(compute_capability: u32) -> CudaDeviceReport {
        CudaDeviceReport {
            name: "NVIDIA RTX".to_string(),
            compute_capability,
            memory_bytes: 16 << 30,
            plane_lane_count: 32,
            max_shared_memory_bytes: 64 << 10,
            max_cube_unit_count: 1024,
            max_cube_dim: (1024, 1024, 64),
            max_cube_count: (65535, 65535, 65535),
            multiprocessor_count: None,
            last_level_cache_bytes: None,
            host_memory_import: true,
            physical: None,
        }
    }

    #[test]
    fn fast_tanh_needs_turing_and_toolkit_12_8() {
        let has_fast_tanh = |capability, toolkit| {
            let options = cpp_options(&card(capability), toolkit);
            options.supports_features.fast_tanh
        };
        assert!(has_fast_tanh(75, CudaToolkitVersion::V12_8));
        assert!(!has_fast_tanh(70, CudaToolkitVersion::V12_8));
        assert!(!has_fast_tanh(75, CudaToolkitVersion(12070)));
    }

    #[test]
    fn cluster_code_starts_at_hopper() {
        let has_clusters = |capability| {
            let options = cpp_options(&card(capability), TOOLKIT);
            options.supports_features.clusters
        };
        assert!(!has_clusters(89));
        assert!(has_clusters(90));
    }
}
