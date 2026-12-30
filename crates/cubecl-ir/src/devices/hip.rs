//! What the HIP driver says about a device, and the properties that follow from it.

use crate::{
    DeviceIdentity, DeviceProperties, ElemType, FloatKind, FragmentPositions, HardwareProperties,
    MemoryDeviceProperties, MmaProperties, PhysicalDevice, StridedRunRead, TargetProperties,
    VectorSize,
    amd::{AmdMatrixCore, AmdWmma, GfxArch},
    devices::{Codegen, hip_matrix::HipCppMatrices, llvm::GpuTarget},
    features::{Features, Plane, TypeUsage, Types},
};
use alloc::{format, string::String};
use cubecl_common::profile::TimingMethod;

/// The most buffers a kernel binds.
///
/// It is not clear if AMD has a limit on the number of bindings it can hold at
/// any given time, but it's highly unlikely that it's more than this. We can
/// also assume that we'll never have more than this many bindings in flight,
/// so it's 'safe' to store only this many bindings.
pub const AMD_MAX_BINDINGS: u32 = 1024;

/// The least a buffer is aligned to, whatever the device asks for.
const MIN_MEMORY_ALIGNMENT_BYTES: usize = 32;

/// What the HIP driver says about a device, before anything is decided from it.
///
/// # Assumptions
///
/// - Every figure is in the driver's own units and counts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HipDeviceReport {
    /// The full `gcnArchName`, target-feature suffix included. HIP RTC compiles for it as its
    /// `--offload-arch`, so the code object it emits carries this exact string and a loader
    /// rejects it on a device that differs by so much as `xnack`.
    pub arch_name: String,
    /// The marketing name.
    pub name: String,
    pub memory_bytes: u64,
    /// The wavefront width.
    pub plane_lane_count: u32,
    /// What the driver counts as a multiprocessor. On RDNA that is the work group processor
    /// rather than the compute unit (gfx1151 reports 20 for its 40 CUs), which is what a cube is
    /// scheduled onto. `None` for a driver that does not know.
    pub multiprocessor_count: Option<u32>,
    pub max_shared_memory_bytes: usize,
    pub max_cube_count: (u32, u32, u32),
    pub max_cube_unit_count: u32,
    pub max_cube_dim: (u32, u32, u32),
    /// The strictest alignment the device asks for.
    pub alignment_bytes: usize,
    /// An APU, sharing its memory and IOMMU with the host.
    pub integrated: bool,
    /// The device maps host memory and registers it, which an import takes.
    pub host_memory_import: bool,
    /// `None` for a device that is not in this machine.
    pub physical: Option<PhysicalDevice>,
}

/// Why a report describes no device kernels can be generated for.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum HipDeviceReportError {
    #[error("the architecture table does not know {arch_name:?}")]
    UnknownArchitecture { arch_name: String },
    #[error(
        "the driver reports a wavefront of {reported_lane_count} for {arch_name:?}, but the \
         architecture table generates code for {table_lane_count}"
    )]
    WavefrontMismatch {
        arch_name: String,
        reported_lane_count: u32,
        table_lane_count: u32,
    },
}

impl HipDeviceReport {
    /// The architecture kernels are generated for.
    pub fn arch(&self) -> GfxArch {
        GfxArch::parse(&self.arch_name)
    }

    /// What the device offers to kernels `codegen` compiles.
    ///
    /// # Guarantees
    ///
    /// - Asks no driver and reads no configuration: equal arguments give equal properties, on a
    ///   machine without the device too.
    /// - Offers only what `codegen` lowers.
    ///
    /// # Errors
    ///
    /// [`HipDeviceReportError`], since every kernel would be generated for a wrong or unknown
    /// width.
    pub fn device_properties(
        &self,
        codegen: Codegen,
    ) -> Result<DeviceProperties, HipDeviceReportError> {
        let arch = self.arch();
        self.check_arch(&arch)?;

        let mut props = DeviceProperties::new(
            Features {
                types: Types::gpu_baseline(),
                ..Default::default()
            },
            self.memory_properties(),
            self.hardware_properties(),
            TimingMethod::Device,
            DeviceIdentity {
                name: self.name.clone(),
                fingerprint: format!("hip-kernel_{}", self.arch_name),
                physical: self.physical.clone(),
            },
        );
        props.features.host_memory_import = self.host_memory_import;

        register_common(&mut props);
        match codegen {
            Codegen::Cpp => register_cpp(&arch, &mut props),
            Codegen::Llvm => register_llvm(&arch, &mut props),
        }
        Ok(props)
    }

    /// The target properties of the kernels `codegen` compiles for this device.
    pub fn target_properties(&self, codegen: Codegen) -> TargetProperties {
        Self::matrix_core_target_properties(self.arch().matrix_core(), codegen)
    }

    /// The target properties of a device whose matrix core is `core`: its manual MMA's register
    /// layout, whether the compiler's fragment API states which lane holds which cell, and how its
    /// fragment load reads a run laid across the rows of its memory. The LLVM lowering lays a
    /// fragment out as the manual MMA does, so it states it; rocWMMA keeps it to itself. The LLVM
    /// lowering loads a strided run one element at a time and a contiguous one in one access; HIP
    /// C++ loads both one element at a time, so neither is slower there. A part without a matrix
    /// core is laid out as RDNA3, whose plane width it shares.
    pub fn matrix_core_target_properties(
        core: Option<AmdMatrixCore>,
        codegen: Codegen,
    ) -> TargetProperties {
        let core = core.unwrap_or(AmdMatrixCore::Wmma(AmdWmma::Rdna3));
        let (fragment_positions, strided_run_read) = match codegen {
            Codegen::Llvm => (
                FragmentPositions::AsElementPositions,
                StridedRunRead::ElementWise,
            ),
            Codegen::Cpp => (FragmentPositions::Hidden, StridedRunRead::Whole),
        };
        TargetProperties {
            mma: MmaProperties {
                fragment_positions,
                strided_run_read,
                ..core.mma_properties()
            },
        }
    }
}

impl HipDeviceReport {
    fn check_arch(&self, arch: &GfxArch) -> Result<(), HipDeviceReportError> {
        let arch_name = self.arch_name.clone();
        match arch.plane_dim() {
            None => Err(HipDeviceReportError::UnknownArchitecture { arch_name }),
            Some(lane_count) if lane_count == self.plane_lane_count => Ok(()),
            Some(table_lane_count) => Err(HipDeviceReportError::WavefrontMismatch {
                arch_name,
                reported_lane_count: self.plane_lane_count,
                table_lane_count,
            }),
        }
    }

    fn memory_properties(&self) -> MemoryDeviceProperties {
        let alignment = self.alignment_bytes.max(MIN_MEMORY_ALIGNMENT_BYTES);
        // Pages are a quarter of the device by policy; `hipMalloc` itself
        // serves a single buffer up to the whole device.
        MemoryDeviceProperties::new(self.memory_bytes / 4, alignment as u64)
            .with_max_memory(self.memory_bytes)
            .with_max_allocation_size(self.memory_bytes)
    }

    fn hardware_properties(&self) -> HardwareProperties {
        HardwareProperties {
            load_width: 128,
            vector_register_count: None,
            max_unit_register_count: Some(256),
            plane_size_min: self.plane_lane_count,
            plane_size_max: self.plane_lane_count,
            max_bindings: AMD_MAX_BINDINGS,
            max_shared_memory_size: self.max_shared_memory_bytes,
            max_cube_count: self.max_cube_count,
            max_units_per_cube: self.max_cube_unit_count,
            max_cube_dim: self.max_cube_dim,
            // Consumers that size a grid against the machine need this: without
            // it cubek's matmul selectors fall back to `CubeCountStrategy::FromProblem`
            // and the cube count bears no relation to the device it runs on.
            num_streaming_multiprocessors: self.multiprocessor_count,
            num_tensor_cores: None,
            // Set with the matrix instructions, which depend on the backend.
            min_tensor_cores_dim: None,
            num_cpu_cores: None,
            num_cpu_physical_cores: None,
            last_level_cache_size: None,
            max_vector_size: VectorSize::MAX,
            cube_mma_reserved_shared_memory: 0,
        }
    }
}

/// What every AMD device offers, whichever backend compiles.
fn register_common(props: &mut DeviceProperties) {
    // No currently supported AMD architecture (up to RDNA4 gfx120x and CDNA3 gfx94x) has
    // hardware `f32 -> bf16` (`v_cvt_pk_bf16_f32`); both LLVM and HIP C++ lower it in software.
    // Revisit once `gfx950` / `gfx1250` are added to `AMDArchitecture`.
    props.register_emulated_conversion(ElemType::Float(FloatKind::BF16));

    // TODO: 16-bit float atomics, through unsafeAtomicAdd
    // (https://github.com/ROCm/HIP/issues/3573120).

    props.features.memory_reinterpret = true;
    props.features.alignment = true;
    // `__threadfence` carries a block's writes to device scope.
    props.features.device_memory_scope = true;
    props.features.plane.insert(Plane::Ops);
    props.features.plane.insert(Plane::NonUniformControlFlow);
}

/// Registers `e4m3` and `e5m2` conversions as software-emulated on `props`.
fn register_emulated_fp8(props: &mut DeviceProperties) {
    props.register_emulated_conversion(ElemType::Float(FloatKind::E4M3));
    props.register_emulated_conversion(ElemType::Float(FloatKind::E5M2));
}

/// The matrix instructions HIP C++ writes.
fn register_cpp(arch: &GfxArch, props: &mut DeviceProperties) {
    // HIP C++ lowers fp8 conversions in software on every AMD part.
    register_emulated_fp8(props);

    let family = arch.family();
    let HipCppMatrices { cmma, mma } = HipCppMatrices::of(&family);
    props.hardware.min_tensor_cores_dim = (!cmma.is_empty()).then_some(16);
    props.features.matmul.cmma.extend(cmma);
    props.features.matmul.mma.extend(mma);
}

/// What cubecl-llvm lowers, matrix instructions included.
fn register_llvm(arch: &GfxArch, props: &mut DeviceProperties) {
    // No AMD part converts fp4 itself; cubecl-llvm decodes it in software. Emulated, a packed
    // reader decodes the word's bits as `f16` pairs rather than code by code.
    let fp4 = ElemType::Float(FloatKind::E2M1x2);
    props.register_type_usage(fp4, TypeUsage::Conversion | TypeUsage::Buffer);
    props.register_emulated_conversion(fp4);

    let matrix = arch.matrix_core();
    // Only RDNA4 has native OCP fp8 conversions; earlier AMD parts lower e4m3 and e5m2 in
    // software, so packed readers decode their bits as `f16` pairs and fold the lift into scales.
    if !matches!(matrix, Some(AmdMatrixCore::Wmma(AmdWmma::Rdna4))) {
        register_emulated_fp8(props);
    }
    GpuTarget::AmdGpu { matrix }.declare_support(props);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::amd::AmdMfma;
    use alloc::string::ToString;

    /// A card of `arch_name`, with limits no test reads.
    fn card(arch_name: &str, plane_lane_count: u32) -> HipDeviceReport {
        HipDeviceReport {
            arch_name: arch_name.to_string(),
            name: "AMD Radeon".to_string(),
            memory_bytes: 16 << 30,
            plane_lane_count,
            multiprocessor_count: None,
            max_shared_memory_bytes: 64 << 10,
            max_cube_count: (65535, 65535, 65535),
            max_cube_unit_count: 1024,
            max_cube_dim: (1024, 1024, 1024),
            alignment_bytes: 256,
            integrated: false,
            host_memory_import: true,
            physical: None,
        }
    }

    fn matrix_instruction_count(card: HipDeviceReport) -> usize {
        let props = card.device_properties(Codegen::Llvm).unwrap();
        props.features.matmul.mma.len()
    }

    #[test]
    fn rdna4_offers_matrix_instructions() {
        assert!(matrix_instruction_count(card("gfx1201", 32)) > 0);
    }

    #[test]
    fn cdna3_offers_matrix_instructions() {
        assert!(matrix_instruction_count(card("gfx942", 64)) > 0);
    }

    #[test]
    fn rdna2_offers_no_matrix_instruction() {
        assert_eq!(matrix_instruction_count(card("gfx1030", 32)), 0);
    }

    #[test]
    fn target_properties_follow_the_described_architecture() {
        let lane_count = |card: HipDeviceReport| {
            let target = card.target_properties(Codegen::Llvm);
            target.mma.const_plane_lane_count
        };
        assert_eq!(lane_count(card("gfx1201", 32)), 32);
        assert_eq!(lane_count(card("gfx942", 64)), 64);
    }

    #[test]
    fn an_unknown_architecture_is_refused() {
        let expected = HipDeviceReportError::UnknownArchitecture {
            arch_name: "gfx1337".to_string(),
        };
        assert_eq!(
            card("gfx1337", 32).device_properties(Codegen::Llvm),
            Err(expected)
        );
    }

    #[test]
    fn a_wavefront_the_table_disagrees_with_is_refused() {
        let expected = HipDeviceReportError::WavefrontMismatch {
            arch_name: "gfx1151".to_string(),
            reported_lane_count: 64,
            table_lane_count: 32,
        };
        assert_eq!(
            card("gfx1151", 64).device_properties(Codegen::Llvm),
            Err(expected)
        );
    }

    /// The LLVM backend states which lane holds which cell of a fragment, on every matrix core;
    /// HIP C++ keeps them hidden, as rocWMMA does.
    #[test]
    fn positions_are_stated_only_by_hip_llvm() {
        let cores = [
            None,
            Some(AmdMatrixCore::Wmma(AmdWmma::Rdna3)),
            Some(AmdMatrixCore::Wmma(AmdWmma::Rdna4)),
            Some(AmdMatrixCore::Mfma(AmdMfma::Cdna3)),
        ];
        for core in cores {
            let llvm = HipDeviceReport::matrix_core_target_properties(core, Codegen::Llvm).mma;
            assert_eq!(
                llvm.fragment_positions,
                FragmentPositions::AsElementPositions,
                "{core:?}"
            );
            let cpp = HipDeviceReport::matrix_core_target_properties(core, Codegen::Cpp).mma;
            assert_eq!(
                cpp.fragment_positions,
                FragmentPositions::Hidden,
                "{core:?}"
            );
        }
    }

    /// The LLVM lowering reads a strided run of a fragment element by element; HIP C++ reads
    /// either run alike.
    #[test]
    fn only_the_llvm_backend_reads_a_strided_run_element_wise() {
        let core = Some(AmdMatrixCore::Wmma(AmdWmma::Rdna3));
        let llvm = HipDeviceReport::matrix_core_target_properties(core, Codegen::Llvm).mma;
        assert_eq!(llvm.strided_run_read, StridedRunRead::ElementWise);
        let cpp = HipDeviceReport::matrix_core_target_properties(core, Codegen::Cpp).mma;
        assert_eq!(cpp.strided_run_read, StridedRunRead::Whole);
    }

    #[test]
    fn only_rdna4_converts_fp8_natively_under_llvm() {
        let e4m3 = ElemType::Float(FloatKind::E4M3);
        let e5m2 = ElemType::Float(FloatKind::E5M2);
        for (arch, lanes) in [("gfx1030", 32), ("gfx1151", 32), ("gfx942", 64)] {
            let features = card(arch, lanes)
                .device_properties(Codegen::Llvm)
                .unwrap()
                .features;
            assert!(features.conversion_is_emulated(e4m3), "{arch}");
            assert!(features.conversion_is_emulated(e5m2), "{arch}");
        }
        let rdna4_llvm = card("gfx1201", 32)
            .device_properties(Codegen::Llvm)
            .unwrap()
            .features;
        assert!(!rdna4_llvm.conversion_is_emulated(e4m3));
        assert!(!rdna4_llvm.conversion_is_emulated(e5m2));
        let rdna4_cpp = card("gfx1201", 32)
            .device_properties(Codegen::Cpp)
            .unwrap()
            .features;
        assert!(rdna4_cpp.conversion_is_emulated(e4m3));
        assert!(rdna4_cpp.conversion_is_emulated(e5m2));
    }
}
