//! What the driver says about a device, and the properties that follow from it.

use crate::{compiler::CudaBackend, device::CUDA_MAX_BINDINGS};
use cubecl_common::profile::TimingMethod;
use cubecl_core::{
    cmma::{LdMatrixForm, MatrixLayout, StMatrixForm},
    ir::{
        ComplexKind, DeviceIdentity, DeviceProperties, ElemType, FloatKind, HardwareProperties,
        MemoryDeviceProperties, MmaLanes, MmaProperties, OpaqueType, PhysicalDevice,
        TargetProperties, Type, VectorSize,
        features::{
            AtomicUsage, CmmaAccumulatorCast, ComplexUsage, Features, Plane, Tma, TypeUsage, Types,
        },
        nvidia::{CudaToolkitVersion, SmArch},
    },
};
#[cfg(feature = "cpp")]
use cubecl_cpp::shared::{CompilationOptions, CppSupportedFeatures};
use cubecl_llvm::shared::lowered_features::{GpuTarget, restrict_features};

const F16: ElemType = ElemType::Float(FloatKind::F16);
const BF16: ElemType = ElemType::Float(FloatKind::BF16);
const F32: ElemType = ElemType::Float(FloatKind::F32);
const F64: ElemType = ElemType::Float(FloatKind::F64);
const E2M1X2: ElemType = ElemType::Float(FloatKind::E2M1x2);

/// The row alignment `cuMemAllocPitch` returns, on every part since at least the GTX 700 series.
/// The texture alignment the driver reports is not guaranteed to be the same.
const MEMORY_ALIGNMENT_BYTES: u64 = 512;

const TOOLKIT_12_8: CudaToolkitVersion = CudaToolkitVersion(12080);

/// What the CUDA driver says about a device, before anything is decided from it.
///
/// # Assumptions
///
/// - Every figure is in the driver's own units.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaDeviceReport {
    /// The marketing name, the only signal for tensor cores on Turing.
    pub name: String,
    /// `10 * major + minor`: 8.6 is `86`.
    pub compute_capability: u32,
    pub memory_bytes: u64,
    pub plane_lane_count: u32,
    /// The most a kernel may opt in to, not the default limit.
    pub max_shared_memory_bytes: usize,
    pub max_cube_unit_count: u32,
    pub max_cube_dim: (u32, u32, u32),
    pub max_cube_count: (u32, u32, u32),
    pub multiprocessor_count: Option<u32>,
    pub last_level_cache_bytes: Option<usize>,
    /// The device maps host memory and registers it, which an import takes.
    pub host_memory_import: bool,
    /// `None` for a device that is not in this machine.
    pub physical: Option<PhysicalDevice>,
}

impl CudaDeviceReport {
    /// The architecture kernels are generated for.
    pub fn arch(&self) -> SmArch {
        SmArch::new(
            self.compute_capability,
            SmArch::has_tensor_cores(self.compute_capability, &self.name),
        )
    }

    /// What the device offers to kernels `backend` compiles, built against `toolkit`.
    ///
    /// # Guarantees
    ///
    /// - Asks no driver and reads no configuration: equal arguments give equal properties, on a
    ///   machine without the device too.
    /// - Offers only what `backend` lowers.
    pub fn device_properties(
        &self,
        backend: CudaBackend,
        toolkit: CudaToolkitVersion,
    ) -> DeviceProperties {
        let arch = self.arch();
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
                // PTX is emitted against the compute capability.
                fingerprint: format!("ptx_sm{}", self.compute_capability),
                physical: self.physical.clone(),
            },
        );
        props.features.host_memory_import = self.host_memory_import;

        register_common(&mut props);
        register_pascal(arch, &mut props);
        register_volta(arch, &mut props);
        register_turing(arch, &mut props);
        register_ampere(arch, &mut props);
        register_hopper(arch, &mut props);
        register_vector_f32_atomics(arch, toolkit, &mut props);
        register_blackwell(arch, &mut props);
        register_sm_120_matrix_forms(arch, &mut props);
        register_fp4(arch, toolkit, &mut props);
        register_matrix_instructions(arch, toolkit, &mut props);

        if backend == CudaBackend::Llvm {
            restrict_features(&mut props, GpuTarget::Nvptx { arch })
        }
        props
    }

    /// The target properties of the kernels compiled for any CUDA device: `mma.sync` lays its
    /// operands alike on every architecture.
    pub fn target_properties() -> TargetProperties {
        TargetProperties {
            mma: MmaProperties {
                register_size_bits: 32,
                const_plane_lane_count: 32,
                register_layout_a: MatrixLayout::RowMajor,
                register_layout_b: MatrixLayout::ColMajor,
                register_layout_acc: MatrixLayout::RowMajor,
                lanes: MmaLanes::MmaSync,
                ..MmaProperties::default()
            },
        }
    }
}

impl CudaDeviceReport {
    /// The options the C++ backend compiles this device's kernels with.
    #[cfg(feature = "cpp")]
    pub(crate) fn cpp_options(&self, toolkit: CudaToolkitVersion) -> CompilationOptions {
        let version = self.compute_capability;
        CompilationOptions {
            warp_size: self.plane_lane_count as usize,
            supports_features: CppSupportedFeatures {
                fast_math: true,
                dp4a: version >= 61,
                grid_constants: version >= 70,
                fast_tanh: version >= 75 && toolkit >= TOOLKIT_12_8,
                clusters: version >= 90,
                elect_sync: version >= 90,
                byte_pair_conversion: converts_fp4(self.arch()),
                ..Default::default()
            },
            ..Default::default()
        }
    }

    fn memory_properties(&self) -> MemoryDeviceProperties {
        // Pages are a quarter of the device by policy; `cuMemAlloc` itself
        // serves a single buffer up to the whole device.
        MemoryDeviceProperties::new(self.memory_bytes / 4, MEMORY_ALIGNMENT_BYTES)
            .with_max_memory(self.memory_bytes)
            .with_max_allocation_size(self.memory_bytes)
    }

    fn hardware_properties(&self) -> HardwareProperties {
        let arch = self.arch();
        let has_matrix_forms = !arch.supported_cmma_combinations().is_empty();
        HardwareProperties {
            load_width: 128,
            vector_register_count: None,
            max_unit_register_count: Some(max_unit_register_count(arch)),
            plane_size_min: self.plane_lane_count,
            plane_size_max: self.plane_lane_count,
            max_bindings: CUDA_MAX_BINDINGS,
            max_shared_memory_size: self.max_shared_memory_bytes,
            max_cube_count: self.max_cube_count,
            max_units_per_cube: self.max_cube_unit_count,
            max_cube_dim: self.max_cube_dim,
            num_streaming_multiprocessors: self.multiprocessor_count,
            num_tensor_cores: tensor_cores_per_sm(arch),
            min_tensor_cores_dim: has_matrix_forms.then_some(8),
            num_cpu_cores: None,
            num_cpu_physical_cores: None,
            last_level_cache_size: self.last_level_cache_bytes,
            max_vector_size: VectorSize::MAX,
            cube_mma_reserved_shared_memory: 0,
        }
    }
}

fn max_unit_register_count(arch: SmArch) -> u32 {
    if arch.version() >= 35 { 255 } else { 63 }
}

fn cmma_accumulator_cast(arch: SmArch) -> CmmaAccumulatorCast {
    if arch.version() < 75 {
        CmmaAccumulatorCast::DistinctLayouts
    } else {
        CmmaAccumulatorCast::InPlace
    }
}

fn tensor_cores_per_sm(arch: SmArch) -> Option<u32> {
    if !arch.tensor_cores() {
        return None;
    }
    match arch.version() {
        70 | 75 => Some(8),  // Volta, Turing
        80..=130 => Some(4), // Ampere, Ada, Hopper, Blackwell (B200 sm_100, B300 sm_103, RTX 50 sm_120)
        _ => None,           // Unknown or unsupported architecture
    }
}

/// Whether the part converts FP4 and FP6 itself. They are explicitly not marked as forward
/// compatible, only compatible within a major version, so each new major is added by hand.
fn converts_fp4(arch: SmArch) -> bool {
    matches!(arch.version() / 10, 10..=12)
}

/// What every CUDA device offers.
fn register_common(props: &mut DeviceProperties) {
    props.features.memory_reinterpret = true;
    props.features.alignment = true;
    // `__threadfence` carries a block's writes to device scope.
    props.features.device_memory_scope = true;
    props.features.plane.insert(Plane::Ops);
    props.features.plane.insert(Plane::NonUniformControlFlow);

    for kind in [ComplexKind::C32, ComplexKind::C64] {
        let ty = ElemType::Complex(kind);
        props.register_type_usage(ty, TypeUsage::Conversion | TypeUsage::Buffer);
        props.register_complex_usage(
            ty,
            ComplexUsage::Core | ComplexUsage::Compare | ComplexUsage::Math,
        );
    }
    // A 16-bit float's atomic load and store are plain volatile accesses, which every arch
    // has; its exchange is not, since `atomicExch` has no 16-bit overload.
    for elem in [F16, BF16] {
        let ty = Type::atomic(elem);
        props.register_atomic_type_usage(ty, AtomicUsage::LoadStore);
        props.register_shared_atomic_type_usage(ty, AtomicUsage::LoadStore);
    }
}

fn register_pascal(arch: SmArch, props: &mut DeviceProperties) {
    if arch.version() < 60 {
        return;
    }
    let usage = AtomicUsage::Add | AtomicUsage::LoadStore | AtomicUsage::Exchange;
    props.register_atomic_type_usage(Type::atomic(F64), usage);
    props.register_shared_atomic_type_usage(Type::atomic(F64), usage);
}

fn register_volta(arch: SmArch, props: &mut DeviceProperties) {
    if arch.version() < 70 {
        return;
    }
    props.register_atomic_type_usage(Type::atomic(F16), AtomicUsage::Add);
    props.register_shared_atomic_type_usage(Type::atomic(F16), AtomicUsage::Add);
    // PTX's vector atomics (`.v2`, `.v4`, `.v8`) address global memory only.
    props.register_atomic_type_usage(
        Type::atomic(Type::new(F16).with_vector_size(2)),
        AtomicUsage::Add | AtomicUsage::LoadStore | AtomicUsage::Exchange,
    );
    props.register_opaque_type(OpaqueType::Barrier);
    props.features.plane.insert(Plane::Sync);
}

fn register_turing(arch: SmArch, props: &mut DeviceProperties) {
    if arch.version() < 75 {
        return;
    }
    let matmul = &mut props.features.matmul;
    matmul.ldmatrix.extend([F16, BF16]);
    matmul.ldmatrix_forms.insert(LdMatrixForm::M8N8B16);
}

fn register_ampere(arch: SmArch, props: &mut DeviceProperties) {
    if arch.version() < 80 {
        return;
    }
    props.register_type_usage(ElemType::Float(FloatKind::TF32), TypeUsage::Conversion);
    props.features.copy_async = true;
}

fn register_hopper(arch: SmArch, props: &mut DeviceProperties) {
    if arch.version() < 90 {
        return;
    }
    props.features.tma.insert(Tma::Base);
    props.register_opaque_type(OpaqueType::TensorMap);
    props.features.cube_cluster = true;
    let matmul = &mut props.features.matmul;
    matmul.stmatrix.extend([F16, BF16]);
    matmul.stmatrix_forms.insert(StMatrixForm::M8N8B16);

    // bf16 add is only properly supported in sm_90+, even though most bf16 ops are supported
    // earlier. It's technically supported earlier but is missing the now-required `.noftz`
    // modifier, so the behavior is broken.
    for (elem, vec) in [F16, BF16]
        .into_iter()
        .flat_map(|e| [(e, 2), (e, 4), (e, 8)])
    {
        props.register_atomic_type_usage(
            Type::atomic(Type::new(elem).with_vector_size(vec)),
            AtomicUsage::Add | AtomicUsage::LoadStore | AtomicUsage::Exchange,
        );
    }
    // PTX docs say min/max is only supported for vectorized f16/bf16, not sure why it's
    // not supported for `f16x2` when it's supported for a vector of `f16` and a vector of
    // `f16x2`. Don't add vectorization of 2 to prevent accidents with optimization code.
    for (elem, vec) in [F16, BF16].into_iter().flat_map(|e| [(e, 4), (e, 8)]) {
        props.register_atomic_type_usage(
            Type::atomic(Type::new(elem).with_vector_size(vec)),
            AtomicUsage::MinMax,
        );
    }
}

fn register_vector_f32_atomics(
    arch: SmArch,
    toolkit: CudaToolkitVersion,
    props: &mut DeviceProperties,
) {
    if arch.version() < 90 || toolkit <= TOOLKIT_12_8 {
        return;
    }
    for vec in [2, 4] {
        props.register_atomic_type_usage(
            Type::atomic(Type::new(F32).with_vector_size(vec)),
            AtomicUsage::LoadStore | AtomicUsage::Exchange | AtomicUsage::Add,
        );
    }
}

// Blackwell's 256-bit loads break the swizzle, so `load_width` stays at 128 there too.
fn register_blackwell(arch: SmArch, props: &mut DeviceProperties) {
    if arch.version() < 100 {
        return;
    }
    props.features.tma.insert(Tma::Im2colWide);
}

/// The PTX ISA also gives these forms to the `sm_100f` and `sm_110f` families; only the
/// `sm_120f` family, where they were checked, is offered them.
fn register_sm_120_matrix_forms(arch: SmArch, props: &mut DeviceProperties) {
    if !(120..130).contains(&arch.version()) {
        return;
    }
    let matmul = &mut props.features.matmul;
    matmul.ldmatrix_forms.extend([
        LdMatrixForm::M8N16B4x16P64,
        LdMatrixForm::M8N16B6x16P32,
        LdMatrixForm::M16N16B8,
        LdMatrixForm::M16N16B4x16P64,
        LdMatrixForm::M16N16B6x16P32,
    ]);
    matmul.stmatrix_forms.insert(StMatrixForm::M16N8B8);
}

fn register_fp4(arch: SmArch, toolkit: CudaToolkitVersion, props: &mut DeviceProperties) {
    let stored = TypeUsage::Conversion | TypeUsage::Buffer;
    props.register_type_usage(E2M1X2, stored);
    if !converts_fp4(arch) {
        // Both compilers decode it in software: cuda_fp4.h's own path, cubecl-llvm's codec.
        // Emulated, a packed reader decodes the word's bits as `f16` pairs rather than code by
        // code.
        props.register_emulated_conversion(E2M1X2);
        return;
    }
    props.register_type_usage(ElemType::Float(FloatKind::E2M1), TypeUsage::Conversion);
    props.register_type_usage(ElemType::Float(FloatKind::E2M3), stored);
    props.register_type_usage(ElemType::Float(FloatKind::E3M2), stored);
    if toolkit >= TOOLKIT_12_8 {
        props.features.tma.insert(Tma::SwizzleAtomicity);
    }
}

fn register_matrix_instructions(
    arch: SmArch,
    toolkit: CudaToolkitVersion,
    props: &mut DeviceProperties,
) {
    let matmul = &mut props.features.matmul;
    matmul.cmma_accumulator_cast = cmma_accumulator_cast(arch);
    matmul.cmma.extend(arch.supported_cmma_combinations());
    matmul.mma.extend(arch.supported_mma_combinations());
    matmul
        .scaled_mma
        .extend(arch.supported_scaled_mma_combinations(toolkit));
}

#[cfg(test)]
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

    fn llvm_features(card: &CudaDeviceReport) -> Features {
        card.device_properties(CudaBackend::Llvm, TOOLKIT).features
    }

    #[test]
    fn an_rtx_turing_offers_matrix_instructions() {
        assert!(!llvm_features(&card(75)).matmul.mma.is_empty());
    }

    #[test]
    fn a_gtx_turing_offers_no_matrix_instruction() {
        let gtx = CudaDeviceReport {
            name: "NVIDIA GeForce GTX 1660".to_string(),
            ..card(75)
        };
        assert!(llvm_features(&gtx).matmul.mma.is_empty());
    }

    #[test]
    fn tma_starts_at_hopper() {
        assert!(!llvm_features(&card(89)).tma.contains(Tma::Base));
        assert!(llvm_features(&card(90)).tma.contains(Tma::Base));
    }

    #[test]
    fn only_blackwell_converts_fp4_itself() {
        assert!(llvm_features(&card(90)).conversion_is_emulated(E2M1X2));
        assert!(!llvm_features(&card(100)).conversion_is_emulated(E2M1X2));
        assert!(!llvm_features(&card(120)).conversion_is_emulated(E2M1X2));
        assert!(llvm_features(&card(130)).conversion_is_emulated(E2M1X2));
    }

    #[test]
    fn an_older_toolkit_offers_fewer_scaled_instructions() {
        let older = card(120).device_properties(CudaBackend::Llvm, TOOLKIT_12_8);
        let newer = card(120).device_properties(CudaBackend::Llvm, TOOLKIT);
        let count = |props: DeviceProperties| props.features.matmul.scaled_mma.len();
        assert!(count(older) < count(newer));
    }

    /// What the LLVM backend does not lower shows only through the C++ one.
    #[cfg(feature = "cpp")]
    mod cpp {
        use super::*;

        fn cpp_features(compute_capability: u32) -> Features {
            card(compute_capability)
                .device_properties(CudaBackend::Cpp, TOOLKIT)
                .features
        }

        #[test]
        fn async_copies_start_at_ampere() {
            assert!(!cpp_features(75).copy_async);
            assert!(cpp_features(80).copy_async);
        }

        #[test]
        fn clusters_start_at_hopper() {
            assert!(!cpp_features(89).cube_cluster);
            assert!(cpp_features(90).cube_cluster);
        }

        #[test]
        fn fast_tanh_needs_turing_and_toolkit_12_8() {
            let has_fast_tanh = |capability, toolkit| {
                let options = card(capability).cpp_options(toolkit);
                options.supports_features.fast_tanh
            };
            assert!(has_fast_tanh(75, TOOLKIT_12_8));
            assert!(!has_fast_tanh(70, TOOLKIT_12_8));
            assert!(!has_fast_tanh(75, CudaToolkitVersion(12070)));
        }

        #[test]
        fn cluster_code_starts_at_hopper() {
            let has_clusters = |capability| {
                let options = card(capability).cpp_options(TOOLKIT);
                options.supports_features.clusters
            };
            assert!(!has_clusters(89));
            assert!(has_clusters(90));
        }

        #[test]
        fn only_sm_120_loads_byte_matrices() {
            let loads_bytes = |capability| {
                let forms = cpp_features(capability).matmul.ldmatrix_forms;
                forms.contains(&LdMatrixForm::M16N16B8)
            };
            assert!(!loads_bytes(103));
            assert!(loads_bytes(120));
            assert!(!loads_bytes(130));
        }
    }
}
