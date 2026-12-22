//! What Metal says about a device, and the properties that follow from it.

use crate::metal::{mma::mma_properties_metal, register_cube_mma_metal, register_metal_features};
use cubecl_common::profile::TimingMethod;
use cubecl_core::ir::{
    DeviceIdentity, DeviceProperties, HardwareProperties, MemoryDeviceProperties, PhysicalDevice,
    TargetProperties,
};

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
            mma: mma_properties_metal(),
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

#[cfg(test)]
mod tests {
    use super::*;

    /// An Apple10 card on Metal 4.
    fn card() -> MetalDeviceReport {
        MetalDeviceReport {
            name: "Apple M5".to_string(),
            supports_apple7: true,
            supports_apple10: true,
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
}
