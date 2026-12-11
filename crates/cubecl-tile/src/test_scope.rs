//! The scope the host-side tests of this crate expand into ([`test_scope`]), and the device they
//! describe to it ([`bare_device`]).

use cubecl::ir::features::Features;
use cubecl::ir::{
    AddressType, DeviceIdentity, DeviceProperties, HardwareProperties, MemoryDeviceProperties,
    Scope, VectorSize, settings,
};
use cubecl::profile::TimingMethod;

/// A root scope of one unit, checked, addressed in `u32`.
pub fn test_scope() -> Scope {
    Scope::root(settings::KernelSettings::new(
        settings::Dim3::new_single(),
        settings::ExecutionMode::Checked,
        AddressType::U32,
    ))
}

/// A device of 32-unit planes and 64 KiB of shared memory with no feature at all: no plane
/// operations, no copy engine, no barrier type and no matrix instruction.
pub fn bare_device() -> DeviceProperties {
    let hardware = HardwareProperties {
        load_width: 128,
        vector_register_count: None,
        max_unit_register_count: None,
        plane_size_min: 32,
        plane_size_max: 32,
        max_bindings: 32,
        max_shared_memory_size: 65536,
        max_cube_count: (u32::MAX, u32::from(u16::MAX), u32::from(u16::MAX)),
        max_units_per_cube: 1024,
        max_cube_dim: (1024, 1024, 1024),
        num_streaming_multiprocessors: None,
        num_tensor_cores: None,
        min_tensor_cores_dim: None,
        num_cpu_cores: None,
        num_cpu_physical_cores: None,
        last_level_cache_size: None,
        max_vector_size: VectorSize::MAX,
        cube_mma_reserved_shared_memory: 0,
    };
    DeviceProperties::new(
        Features::default(),
        MemoryDeviceProperties::new(u64::MAX, 256),
        hardware,
        TimingMethod::Device,
        DeviceIdentity {
            name: "test".to_string(),
            fingerprint: "test".to_string(),
            physical: None,
        },
    )
}
