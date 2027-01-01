//! What Metal says about a device, and the properties that follow from it.

use crate::{
    AddressType, DeviceIdentity, DeviceProperties, ElemType, FloatKind, FragmentLoadOrder,
    HardwareProperties, IntKind, MemoryDeviceProperties, MmaLanes, MmaProperties, PhysicalDevice,
    TargetProperties, Type, UIntKind,
    features::{AtomicUsage, CubeMmaConfig, EmulatedInstruction, MmaConfig, Plane, TypeUsage},
    types::MatrixLayout,
};
use alloc::{format, string::String, vec, vec::Vec};
use cubecl_common::profile::TimingMethod;

/// Metal allows 31 buffer bindings; one is reserved for the per-kernel info buffer.
const MAX_BINDING_COUNT: u32 = 30;

/// Covers the widest vectorized loads (`vec4<f64>`) while narrow tensor slices stay zero-copy.
/// `Apple7` and later require only 4 bytes.
const APPLE7_ALIGNMENT_BYTES: u64 = 32;

/// The constant-buffer alignment of older families.
const CONSTANT_BUFFER_ALIGNMENT_BYTES: u64 = 256;

/// What Metal says about a device, before anything is decided from it.
///
/// # Assumptions
///
/// - The device supports Metal 3.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetalDeviceReport {
    pub name: String,
    pub supports_apple7: bool,
    pub supports_apple10: bool,
    /// True on macOS 15 / iOS 18 / tvOS 18 / visionOS 2 and later, where MSL 3.2 is available.
    pub supports_msl32: bool,
    pub supports_metal4: bool,
    pub unified_memory: bool,
    pub max_buffer_bytes: u64,
    /// The working set Metal recommends a device stay under before it starts paging, around two
    /// thirds of unified memory on Apple silicon. Metal states no total.
    pub recommended_max_working_set_bytes: u64,
    pub max_shared_memory_bytes: usize,
    pub max_cube_dim: (u32, u32, u32),
    /// `None` where the I/O Registry does not state it.
    pub core_count: Option<u32>,
    /// `None` for a device that is not in this machine.
    pub physical: Option<PhysicalDevice>,
}

impl MetalDeviceReport {
    /// What the device offers to the kernels of the native Metal runtime.
    ///
    /// # Guarantees
    ///
    /// - Asks no driver and reads no configuration: equal reports give equal properties, on any
    ///   platform.
    pub fn device_properties(&self) -> DeviceProperties {
        let mut props = DeviceProperties::new(
            Default::default(),
            self.memory_properties(),
            self.hardware_properties(),
            TimingMethod::Device,
            // Metal is the one backend where the display name *is* the fingerprint: the MSL is
            // emitted from device-derived compilation options, so the device's own name is what
            // keeps sources built for another GPU out. `MetalDeviceLoader` builds the same
            // `msl_{name}` namespace from the same string.
            DeviceIdentity {
                name: self.name.clone(),
                fingerprint: format!("msl_{}", self.name),
                physical: self.physical.clone(),
            },
        );
        register_metal_features(&mut props);
        // MSL 3.2 `coherent(device)` and `atomic_thread_fence(..., thread_scope_device)` are
        // Apple Silicon (Apple7+) features requiring macOS 15 / iOS 18 or later.
        props.features.device_memory_scope = self.supports_apple7 && self.supports_msl32;
        props.features.host_memory_import = true;
        props.features.file_memory_import = self.unified_memory;
        if self.supports_metal4 && self.supports_apple10 {
            register_cube_mma_metal(&mut props)
        }
        props
    }

    /// The target properties of the kernels compiled for any Metal device: a simdgroup matrix
    /// has one layout.
    pub fn target_properties() -> TargetProperties {
        TargetProperties {
            mma: MmaProperties {
                register_size_bits: 32,
                const_plane_lane_count: 32,
                register_layout_a: MatrixLayout::RowMajor,
                register_layout_b: MatrixLayout::RowMajor,
                register_layout_acc: MatrixLayout::RowMajor,
                lanes: MmaLanes::Simdgroup,
                fragment_load_order: FragmentLoadOrder::AsStated,
                ..MmaProperties::default()
            },
        }
    }
}

impl MetalDeviceReport {
    fn memory_properties(&self) -> MemoryDeviceProperties {
        let alignment = match self.supports_apple7 {
            true => APPLE7_ALIGNMENT_BYTES,
            false => CONSTANT_BUFFER_ALIGNMENT_BYTES,
        };
        MemoryDeviceProperties::new(self.max_buffer_bytes, alignment)
            .with_max_memory(self.recommended_max_working_set_bytes)
    }

    fn hardware_properties(&self) -> HardwareProperties {
        HardwareProperties {
            load_width: 128,
            vector_register_count: None,
            max_unit_register_count: self.supports_apple7.then_some(128),
            plane_size_min: 32,
            plane_size_max: 32,
            max_bindings: MAX_BINDING_COUNT,
            max_shared_memory_size: self.max_shared_memory_bytes,
            max_cube_count: (u32::MAX, u32::MAX, u32::MAX),
            max_units_per_cube: self.max_cube_dim.0,
            max_cube_dim: self.max_cube_dim,
            num_streaming_multiprocessors: self.core_count,
            num_tensor_cores: None,
            min_tensor_cores_dim: None,
            num_cpu_cores: None,
            num_cpu_physical_cores: None,
            last_level_cache_size: None,
            max_vector_size: 4,
            cube_mma_reserved_shared_memory: 0,
        }
    }
}

/// What MSL supports, whichever runtime launches it: cubecl's native Metal runtime and wgpu's
/// MSL passthrough compile the same source, so they register the same table.
pub fn register_metal_features(props: &mut DeviceProperties) {
    props.features.alignment = true;
    // MSL 3.2 `coherent(device)` buffers paired with `atomic_thread_fence(..., thread_scope_device)`
    // provide device-scope memory visibility on Apple Silicon (Apple7+). Runtimes gate this flag
    // on hardware and compiler support.
    props.features.device_memory_scope = true;
    props.features.plane.insert(Plane::Ops);
    props.features.plane.insert(Plane::Sync);
    props.features.plane.insert(Plane::NonUniformControlFlow);
    // MSL has no byte permute: the compiler lowers it to shifts and masks.
    props.register_emulated_instruction(EmulatedInstruction::BytePermute);

    props.register_address_type(AddressType::U32);
    props.register_address_type(AddressType::U64);

    let types = [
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
        ElemType::Bool,
    ];

    for ty in types {
        props.register_type_usage(ty, TypeUsage::all());
    }

    // MSL has no fp8 or fp4 type: the emitter stores these as `uint8_t` and converts in software,
    // which is enough to hold them in buffers and cast them, not to compute in them.
    for ty in [
        FloatKind::E4M3,
        FloatKind::E5M2,
        FloatKind::UE8M0,
        FloatKind::E2M1x2,
    ] {
        props.register_type_usage(
            ElemType::Float(ty),
            TypeUsage::Conversion | TypeUsage::Buffer,
        );
        props.register_emulated_conversion(ElemType::Float(ty));
    }

    // MSL's 64-bit atomics exist only on Apple9 and later and only as min and max, so u64
    // is left out: registering it made add, load and store return wrong values.
    for ty in [ElemType::Int(IntKind::I32), ElemType::UInt(UIntKind::U32)] {
        props.register_atomic_type_usage(Type::atomic(ty), AtomicUsage::all());
        props.register_shared_atomic_type_usage(Type::atomic(ty), AtomicUsage::all());
    }
    // MSL's float atomics take `device` pointers only: the compiler rejects one in
    // `threadgroup` memory, so shared memory gets none.
    props.register_atomic_type_usage(
        Type::atomic(ElemType::Float(FloatKind::F32)),
        AtomicUsage::Add | AtomicUsage::LoadStore,
    );

    // The `simdgroup_matrix` as a cooperative matrix, and as a manual MMA over each lane's
    // registers.
    let matmul = &mut props.features.matmul;
    matmul.cmma.extend(simdgroup_matrix_configs());
    matmul.mma.extend(simdgroup_matrix_configs());
}

/// The cube-scoped matrices `matmul2d` runs (`MetalPerformancePrimitives`, Metal 4), for a device
/// whose runtime compiles the Metal 4 language. Only some of the element combinations MPP lists.
fn register_cube_mma_metal(props: &mut DeviceProperties) {
    let f32 = ElemType::Float(FloatKind::F32);
    let f16 = ElemType::Float(FloatKind::F16);
    let bf16 = ElemType::Float(FloatKind::BF16);
    for (a_type, b_type) in [
        (f32, f32),
        (f16, f16),
        (bf16, bf16),
        (f32, bf16),
        (bf16, f32),
        (f32, f16),
        (f16, f32),
    ] {
        props.features.matmul.cube_mma.insert(CubeMmaConfig {
            a_type,
            b_type,
            cd_type: f32,
            m_granularity: 16,
            m_max: 128,
            n_granularity: 16,
            n_max: 128,
            k_granularity: 16,
            k_max: 512,
            units_per_block: None,
        });
    }
    props.features.matmul.cube_mma_in_place = true;
}

/// The shapes and types of the simdgroup matrix, which one instruction runs as a cooperative
/// matrix and as a manual MMA alike.
fn simdgroup_matrix_configs() -> Vec<MmaConfig> {
    let types = vec![
        (
            ElemType::Float(FloatKind::F16),
            ElemType::Float(FloatKind::F16),
            ElemType::Float(FloatKind::F16),
        ),
        (
            ElemType::Float(FloatKind::F16),
            ElemType::Float(FloatKind::F16),
            ElemType::Float(FloatKind::F32),
        ),
        (
            ElemType::Float(FloatKind::BF16),
            ElemType::Float(FloatKind::BF16),
            ElemType::Float(FloatKind::BF16),
        ),
        (
            ElemType::Float(FloatKind::BF16),
            ElemType::Float(FloatKind::BF16),
            ElemType::Float(FloatKind::F32),
        ),
        (
            ElemType::Float(FloatKind::F32),
            ElemType::Float(FloatKind::F32),
            ElemType::Float(FloatKind::F32),
        ),
    ];
    types
        .into_iter()
        .map(|(a_type, b_type, cd_type)| MmaConfig {
            a_type,
            b_type,
            cd_type,
            m: 8,
            n: 8,
            k: 8,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::ToString;

    /// An Apple10 card on Metal 4.
    fn card() -> MetalDeviceReport {
        MetalDeviceReport {
            name: "Apple M5".to_string(),
            supports_apple7: true,
            supports_apple10: true,
            supports_msl32: true,
            supports_metal4: true,
            unified_memory: true,
            max_buffer_bytes: 8 << 30,
            recommended_max_working_set_bytes: 11 << 30,
            max_shared_memory_bytes: 32 << 10,
            max_cube_dim: (1024, 1024, 1024),
            core_count: None,
            physical: None,
        }
    }

    fn offers_cube_matrices(card: MetalDeviceReport) -> bool {
        !card.device_properties().features.matmul.cube_mma.is_empty()
    }

    #[test]
    fn apple10_on_metal4_offers_cube_matrices() {
        assert!(offers_cube_matrices(card()));
    }

    #[test]
    fn cube_matrices_need_apple10() {
        assert!(!offers_cube_matrices(MetalDeviceReport {
            supports_apple10: false,
            ..card()
        }));
    }

    #[test]
    fn cube_matrices_need_metal4() {
        assert!(!offers_cube_matrices(MetalDeviceReport {
            supports_metal4: false,
            ..card()
        }));
    }

    #[test]
    fn apple7_on_msl32_offers_device_memory_scope() {
        assert!(card().device_properties().features.device_memory_scope);
    }

    #[test]
    fn device_memory_scope_needs_apple7() {
        assert!(
            !MetalDeviceReport {
                supports_apple7: false,
                ..card()
            }
            .device_properties()
            .features
            .device_memory_scope
        );
    }

    #[test]
    fn device_memory_scope_needs_msl32() {
        assert!(
            !MetalDeviceReport {
                supports_msl32: false,
                ..card()
            }
            .device_properties()
            .features
            .device_memory_scope
        );
    }
}
