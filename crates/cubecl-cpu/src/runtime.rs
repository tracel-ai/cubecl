use crate::processor_times::ProcessorTimes;
use crate::{
    compute::affinity,
    compute::server::{CpuComputeServer, CpuServer},
    device::CpuDevice,
};
use cubecl_common::{device::DeviceService, profile::TimingMethod};
use cubecl_core::{
    MemoryConfiguration,
    device::{DeviceId, ServerUtilitiesHandle},
    ir::{
        AddressType, DeviceIdentity, DeviceProperties, ElemType, FloatKind, HardwareProperties,
        IntKind, MemoryDeviceProperties, TargetProperties, Type, UIntKind, VectorSize,
        features::{AtomicUsage, EmulatedInstruction, Features, TypeUsage},
    },
    server::ServerUtilities,
    zspace::{Shape, Strides},
};
use cubecl_llvm::PlironCompiler;
use cubecl_server::{
    allocator::ContiguousMemoryLayoutPolicy,
    config::{
        CubeClRuntimeConfig, RuntimeConfig,
        compilation::{F16Evaluation, OptimizationLevel},
    },
    logging::ServerLogger,
    runtime::{DeviceDescription, DeviceKind, DeviceUtilization, Runtime, UtilizationUnavailable},
};
use cubecl_std::tensor::is_contiguous;
use std::sync::Arc;
use sysinfo::{CpuRefreshKind, MemoryRefreshKind, System};

#[derive(Default)]
pub struct RuntimeOptions {
    /// Configures the memory management.
    pub memory_config: MemoryConfiguration,
}

#[derive(Debug, Clone)]
pub struct CpuRuntime;

pub type CpuCompiler = PlironCompiler;

fn register_supported_types(props: &mut DeviceProperties) {
    props.register_address_type(AddressType::U32);
    props.register_address_type(AddressType::U64);

    let supported_types = [
        ElemType::Index,
        ElemType::UInt(UIntKind::U8),
        ElemType::UInt(UIntKind::U16),
        ElemType::UInt(UIntKind::U32),
        ElemType::UInt(UIntKind::U64),
        ElemType::Int(IntKind::I8),
        ElemType::Int(IntKind::I16),
        ElemType::Int(IntKind::I32),
        ElemType::Int(IntKind::I64),
        ElemType::Float(FloatKind::F16),
        ElemType::Float(FloatKind::BF16),
        ElemType::Float(FloatKind::F32),
        ElemType::Float(FloatKind::F64),
        ElemType::Bool,
    ];

    let supported_atomic_types = [
        ElemType::Int(IntKind::I8),
        ElemType::Int(IntKind::I16),
        ElemType::Int(IntKind::I32),
        ElemType::Int(IntKind::I64),
        ElemType::UInt(UIntKind::U8),
        ElemType::UInt(UIntKind::U16),
        ElemType::UInt(UIntKind::U32),
        ElemType::UInt(UIntKind::U64),
        ElemType::Float(FloatKind::F16),
        ElemType::Float(FloatKind::F32),
        ElemType::Float(FloatKind::F64),
        ElemType::Bool,
    ];

    for ty in supported_types {
        props.register_type_usage(ty, TypeUsage::all());
    }

    for ty in [FloatKind::E4M3, FloatKind::E5M2, FloatKind::UE8M0] {
        props.register_type_usage(
            ElemType::Float(ty),
            TypeUsage::Conversion | TypeUsage::Buffer,
        );
    }

    for ty in supported_atomic_types {
        props.register_atomic_type_usage(Type::atomic(ty), AtomicUsage::all());
        props.register_shared_atomic_type_usage(Type::atomic(ty), AtomicUsage::all());
    }
}

/// A feature bit promises the instructions, not their speed, and `compilation.f16_evaluation`
/// overrides the mode chosen from it on a host where the two disagree.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn host_has_f16_arithmetic() -> bool {
    std::arch::is_x86_feature_detected!("avx512fp16")
}

#[cfg(target_arch = "aarch64")]
fn host_has_f16_arithmetic() -> bool {
    std::arch::is_aarch64_feature_detected!("fp16")
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
fn host_has_f16_arithmetic() -> bool {
    false
}

fn host_cpu_name(system: &System) -> String {
    system
        .cpus()
        .first()
        .map(|cpu| cpu.brand().trim())
        // sysinfo reports no brand on Windows for ARM.
        .filter(|brand| !brand.is_empty())
        .map_or_else(|| format!("CPU {}", std::env::consts::ARCH), String::from)
}

/// Derives the device fingerprint for persistent compilation caching on this host.
pub fn host_device_fingerprint(f16_evaluation: F16Evaluation) -> String {
    let (cpu_name, cpu_features) = cubecl_llvm::host_cpu_target();
    let features_hash = cubecl_common::hash::StableHasher::hash_one(&cpu_features);
    format!(
        "{}-{}-{features_hash:032x}-f16_{f16_evaluation}",
        std::env::consts::ARCH,
        cpu_name
    )
}

struct HostVectorRegisters {
    width: u32,
    count: Option<u32>,
}

/// Read at runtime, not from `cfg(target_feature)`: the JIT compiles for the CPU it runs on.
#[cfg(target_arch = "x86_64")]
fn host_vector_registers() -> HostVectorRegisters {
    let (width, count) = if std::arch::is_x86_feature_detected!("avx512f") {
        (512, 32)
    } else if std::arch::is_x86_feature_detected!("avx") {
        (256, 16)
    } else {
        (128, 16)
    };
    HostVectorRegisters {
        width,
        count: Some(count),
    }
}

/// LLVM keeps a fixed-width vector on NEON even where SVE is present.
#[cfg(target_arch = "aarch64")]
fn host_vector_registers() -> HostVectorRegisters {
    HostVectorRegisters {
        width: 128,
        count: Some(32),
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn host_vector_registers() -> HostVectorRegisters {
    HostVectorRegisters {
        width: 128,
        count: None,
    }
}

impl DeviceService for CpuComputeServer {
    fn init(device_id: cubecl_common::device::DeviceId) -> Self {
        let options = RuntimeOptions::default();
        let mut system = System::new();
        system.refresh_memory();
        system.refresh_cpu_list(CpuRefreshKind::nothing());
        // The cgroup limit where one applies, else the host's RAM: the page size
        // and the capacity both, and not a kernel's shared memory.
        let total_memory = system
            .cgroup_limits()
            .map(|g| g.total_memory)
            .unwrap_or(system.total_memory()) as usize;
        let logger = cubecl_environment::sync::Arc::new(ServerLogger::default());

        let available_parallelism = std::thread::available_parallelism()
            .expect("the platform should report its available parallelism")
            .get();
        let available_parallelism = available_parallelism as u32;
        let max_cube_dim = (
            available_parallelism,
            available_parallelism,
            available_parallelism,
        );
        let max_cube_count = (u32::MAX, u32::MAX, u32::MAX);
        // Kernels size their stages against shared memory ("as big as shared
        // memory allows"), so reporting whole RAM lets one matmul launch
        // reserve tens of GB and abort. GPU shared memory is carved from L1,
        // so the L1d size is its honest CPU analogue — reporting the L2
        // measured ~2.5x worse on decode gemv, stages outgrowing what stays
        // resident. GPU-like floor when the topology cannot be read.
        let max_shared_memory_size = affinity::l1d_cache_size().unwrap_or(64 * 1024);
        let native_f16 = host_has_f16_arithmetic();
        let runtime_config = CubeClRuntimeConfig::get();
        let f16_evaluation = runtime_config
            .compilation
            .f16_evaluation
            .unwrap_or_else(|| F16Evaluation::for_native_f16(native_f16));
        let opt_level = runtime_config.compilation.opt_level;
        let vector_registers = host_vector_registers();
        let load_width = vector_registers.width;
        let topology = HardwareProperties {
            load_width,
            vector_register_count: vector_registers.count,
            max_unit_register_count: None,
            plane_size_min: 1,
            plane_size_max: 1,
            max_bindings: u32::MAX,
            max_shared_memory_size,
            max_cube_count,
            num_cpu_cores: Some(available_parallelism as u32),
            num_cpu_physical_cores: affinity::physical_core_count(available_parallelism as usize)
                .map(|count| count as u32),
            last_level_cache_size: affinity::llc_cache_size(),
            max_units_per_cube: available_parallelism,
            max_cube_dim,
            num_streaming_multiprocessors: None,
            num_tensor_cores: None,
            min_tensor_cores_dim: None,
            max_vector_size: VectorSize::MAX,
            cube_mma_reserved_shared_memory: 0,
        };

        const ALIGNMENT: u64 = cubecl_server::storage::BytesStorage::ALIGNMENT as u64;

        let mem_properties = MemoryDeviceProperties::new(total_memory as u64, ALIGNMENT)
            .with_max_memory(total_memory as u64);

        let fingerprint = host_device_fingerprint(f16_evaluation);

        let mut device_props = DeviceProperties::new(
            Features {
                unaligned_io: true,
                ..Default::default()
            },
            mem_properties.clone(),
            topology.clone(),
            TimingMethod::Device,
            // The CPU backend JITs through LLVM for the host CPU microarchitecture.
            // Its fingerprint identifies the target architecture, host CPU model,
            // target feature set, and f16 evaluation mode for persistent compilation caches.
            DeviceIdentity {
                name: host_cpu_name(&system),
                fingerprint: fingerprint.clone(),
                physical: None,
            },
        );
        // Past one register, a wider vector still amortizes each IO iteration's index math.
        device_props.io_width_override = Some(512);
        register_supported_types(&mut device_props);
        // The CPU target lowers a byte permute to shifts and masks.
        device_props.register_emulated_instruction(EmulatedInstruction::BytePermute);
        // f16 runs everywhere, but without native instructions LLVM computes it in f32 and
        // converts around each operation, so f32 is the faster choice for a caller that has one.
        if !native_f16 {
            device_props.register_emulated_arithmetic(ElemType::Float(FloatKind::F16));
        }
        // CPUs have no general scalar or vector bf16 arithmetic instructions, so LLVM emulates
        // bf16 arithmetic via f32 conversions.
        device_props.register_emulated_arithmetic(ElemType::Float(FloatKind::BF16));

        let (utilities, captures) = ServerUtilities::init(
            cubecl_common::device::ServiceId::of::<CpuServer>(device_id),
            "cpu",
            device_props,
            CpuRuntime::target_properties(),
            logger,
            ContiguousMemoryLayoutPolicy::new(ALIGNMENT as usize),
        );
        #[cfg(compilation_cache)]
        let store = cubecl_server::compiler::ArtifactStore::new(
            cubecl_server::compiler::ArtifactRoot::Cpu,
            cache_namespace(&fingerprint, opt_level),
        );

        CpuComputeServer::new(
            mem_properties,
            options.memory_config,
            f16_evaluation,
            opt_level,
            Arc::new(utilities),
            captures,
            #[cfg(compilation_cache)]
            store,
        )
    }

    fn utilities(&self) -> ServerUtilitiesHandle {
        self.utilities() as ServerUtilitiesHandle
    }
}

impl Runtime for CpuRuntime {
    type Server = CpuServer;
    type Device = CpuDevice;

    fn can_read_tensor(shape: &Shape, strides: &Strides) -> bool {
        is_contiguous(shape, strides)
    }

    fn target_properties() -> TargetProperties {
        TargetProperties {
            // Values are irrelevant, since no wgsl backends currently support manual mma
            mma: Default::default(),
        }
    }

    fn enumerate_devices(_: u16) -> Vec<DeviceId> {
        vec![DeviceId {
            type_id: 0,
            index_id: 0,
        }]
    }

    fn utilization(_device: &Self::Device) -> Result<DeviceUtilization, UtilizationUnavailable> {
        ProcessorTimes::read_machine_wide()
    }

    /// The host's processors, as the operating system and LLVM report them.
    fn description(_device: &Self::Device) -> Option<DeviceDescription> {
        let mut system = System::new();
        system.refresh_cpu_list(CpuRefreshKind::nothing());
        system.refresh_memory_specifics(MemoryRefreshKind::nothing().with_ram());
        let mut description = DeviceDescription::new(host_cpu_name(&system), DeviceKind::Cpu);
        description.max_memory = Some(system.total_memory());
        // The CPU LLVM tunes the kernels for, the host's own.
        description.architecture = Some(cubecl_llvm::host_cpu_target().0);
        Some(description)
    }
}

/// The persistent cache namespace for CPU compiled objects. Non-default LLVM optimization levels
/// get their own namespace so lower-optimization binaries never serve default `O3` runs.
#[cfg(compilation_cache)]
fn cache_namespace(fingerprint: &str, opt_level: OptimizationLevel) -> String {
    match opt_level.non_default_tag() {
        Some(tag) => format!("{fingerprint}-{tag}"),
        None => fingerprint.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_f16_arithmetic_is_emulated_without_native_f16() {
        let client = CpuRuntime::client(&CpuDevice);
        let f16 = ElemType::Float(FloatKind::F16);
        assert_eq!(
            client.properties().features.arithmetic_is_emulated(f16),
            !host_has_f16_arithmetic()
        );
        // Emulated or not, f16 keeps every usage: kernels in f16 still run.
        assert_eq!(client.properties().type_usage(f16), TypeUsage::all());
    }

    #[test]
    fn test_bf16_arithmetic_is_emulated() {
        let client = CpuRuntime::client(&CpuDevice);
        let bf16 = ElemType::Float(FloatKind::BF16);
        assert!(client.properties().features.arithmetic_is_emulated(bf16));
        // Emulated or not, bf16 keeps every usage: kernels in bf16 still run.
        assert_eq!(client.properties().type_usage(bf16), TypeUsage::all());
    }

    /// The host is described from what the system and LLVM report, the same name the server
    /// reports once it starts.
    #[test]
    fn the_host_is_described_without_a_server() {
        let description = CpuRuntime::description(&CpuDevice).expect("the host is a device");

        assert_eq!(description.kind, DeviceKind::Cpu);
        assert!(description.max_memory.is_some_and(|bytes| bytes > 0));
        assert!(description.architecture.is_some_and(|cpu| !cpu.is_empty()));
        assert_eq!(description.physical, None, "a CPU is no card");
        assert_eq!(
            description.name,
            CpuRuntime::client(&CpuDevice).properties().identity.name
        );
    }

    #[cfg(compilation_cache)]
    #[test]
    fn cache_namespace_separates_opt_levels() {
        assert_eq!(
            super::cache_namespace("cpu-x86_64", OptimizationLevel::O3),
            "cpu-x86_64"
        );
        assert_ne!(
            super::cache_namespace("cpu-x86_64", OptimizationLevel::O3),
            super::cache_namespace("cpu-x86_64", OptimizationLevel::O1),
        );
    }
}
