//! What a device spawns and holds ([`DeviceLimits`]).

use cubecl::ir::HardwareProperties;
use cubecl::prelude::*;

use crate::operand::decline::Decline;

/// The limits a device's Hardware Properties put on one launch: the cubes it spawns and the shared
/// memory a cube holds.
#[derive(Clone, Copy, Debug)]
pub struct DeviceLimits<'a> {
    pub hardware: &'a HardwareProperties,
}

impl DeviceLimits<'_> {
    /// Whether the device spawns `cube_count` cubes of `cube_dim` units, as
    /// [`Launcher::spawnable`](crate::Launcher::spawnable) states it.
    pub fn spawns(&self, cube_dim: CubeDim, cube_count: &CubeCount) -> Result<(), Decline> {
        let hardware = self.hardware;
        let units = cube_dim.num_elems();
        if units > hardware.max_units_per_cube {
            return Err(Decline::CubePastDevice {
                units,
                most: hardware.max_units_per_cube,
            });
        }
        if units == 0 {
            return Err(Decline::NoUnits);
        }
        let (most_x, most_y, most_z) = hardware.max_cube_dim;
        if cube_dim.x > most_x || cube_dim.y > most_y || cube_dim.z > most_z {
            return Err(Decline::CubeShapePastDevice {
                shape: (cube_dim.x, cube_dim.y, cube_dim.z),
                most: hardware.max_cube_dim,
            });
        }
        let CubeCount::Static(x, y, z) = *cube_count else {
            return Ok(());
        };
        if x == 0 || y == 0 || z == 0 {
            return Err(Decline::NoCubes);
        }
        let (most_x, most_y, most_z) = hardware.max_cube_count;
        if x > most_x || y > most_y || z > most_z {
            return Err(Decline::GridPastDevice {
                count: (x, y, z),
                most: hardware.max_cube_count,
            });
        }
        Ok(())
    }

    /// Whether a cube holds `bytes` of shared memory: what the device gives a cube, less what it
    /// reserves for cube-scoped matrices.
    pub fn holds_shared_bytes(&self, bytes: usize) -> Result<(), Decline> {
        let most = self
            .hardware
            .max_shared_memory_size
            .saturating_sub(self.hardware.cube_mma_reserved_shared_memory);
        if bytes > most {
            return Err(Decline::SharedMemoryPastDevice { bytes, most });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as test_cubecl;

    fn hardware() -> HardwareProperties {
        HardwareProperties {
            load_width: 128,
            vector_register_count: None,
            max_unit_register_count: None,
            plane_size_min: 32,
            plane_size_max: 32,
            max_bindings: 30,
            max_shared_memory_size: 32 * 1024,
            max_cube_count: (65_535, 65_535, 65_535),
            max_units_per_cube: 1024,
            max_cube_dim: (1024, 1024, 64),
            num_streaming_multiprocessors: None,
            num_cpu_cores: None,
            num_cpu_physical_cores: None,
            last_level_cache_size: None,
            num_tensor_cores: None,
            min_tensor_cores_dim: None,
            max_vector_size: 4,
            cube_mma_reserved_shared_memory: 1024,
        }
    }

    /// A grid with a zero dimension is refused, not launched: cubecl's CUDA server returns without
    /// dispatching one, so the launch would answer with an uncomputed buffer. Every dimension,
    /// since the count is read off whichever dimension a level put there.
    #[test]
    fn a_grid_with_a_zero_dimension_is_refused() {
        let hardware = hardware();
        let limits = DeviceLimits {
            hardware: &hardware,
        };
        let cube_dim = CubeDim::new_2d(32, 1);
        for count in [
            CubeCount::Static(0, 8, 1),
            CubeCount::Static(64, 0, 1),
            CubeCount::Static(64, 8, 0),
        ] {
            assert_eq!(
                limits.spawns(cube_dim, &count),
                Err(Decline::NoCubes),
                "{count:?}"
            );
        }
    }

    /// A count the device reads at run time is the kernel's to bound: the grid caps skip it.
    #[test]
    fn a_dynamic_count_skips_the_grid_caps() {
        let hardware = hardware();
        let limits = DeviceLimits {
            hardware: &hardware,
        };
        // Zeros a static count would decline, read off a buffer only at run time.
        let client = test_cubecl::test_device().client();
        let zeros = client.create_from_slice(u32::as_bytes(&[0, 0, 0]));
        let count = CubeCount::Dynamic(zeros.binding());
        assert_eq!(limits.spawns(CubeDim::new_2d(32, 1), &count), Ok(()));
    }

    /// A grid inside every cap spawns.
    #[test]
    fn a_grid_inside_every_cap_spawns() {
        let hardware = hardware();
        let limits = DeviceLimits {
            hardware: &hardware,
        };
        let cube_dim = CubeDim::new_2d(32, 1);
        assert_eq!(
            limits.spawns(cube_dim, &CubeCount::Static(64, 8, 1)),
            Ok(())
        );
    }

    /// A cube of more units than the device runs is refused.
    #[test]
    fn a_cube_past_the_unit_cap_is_refused() {
        let hardware = hardware();
        let limits = DeviceLimits {
            hardware: &hardware,
        };
        let declined = limits.spawns(CubeDim::new_2d(64, 32), &CubeCount::Static(1, 1, 1));
        assert!(matches!(declined, Err(Decline::CubePastDevice { .. })));
    }

    /// A cube of no unit is refused.
    #[test]
    fn a_cube_of_no_unit_is_refused() {
        let hardware = hardware();
        let limits = DeviceLimits {
            hardware: &hardware,
        };
        let declined = limits.spawns(CubeDim::new_2d(0, 1), &CubeCount::Static(1, 1, 1));
        assert_eq!(declined, Err(Decline::NoUnits));
    }

    /// A cube legal in size and illegal in shape is refused.
    #[test]
    fn a_cube_past_the_shape_cap_is_refused() {
        let hardware = hardware();
        let limits = DeviceLimits {
            hardware: &hardware,
        };
        let declined = limits.spawns(CubeDim::new_3d(1, 1, 128), &CubeCount::Static(1, 1, 1));
        assert!(matches!(declined, Err(Decline::CubeShapePastDevice { .. })));
    }

    /// A grid longer than the device takes along an axis is refused.
    #[test]
    fn a_grid_past_the_count_cap_is_refused() {
        let hardware = hardware();
        let limits = DeviceLimits {
            hardware: &hardware,
        };
        let declined = limits.spawns(CubeDim::new_2d(32, 1), &CubeCount::Static(65_536, 1, 1));
        assert!(matches!(declined, Err(Decline::GridPastDevice { .. })));
    }

    /// A cube holds what the device gives, less what it reserves for cube-scoped matrices.
    #[test]
    fn a_cube_holds_shared_bytes_up_to_the_unreserved_part() {
        let hardware = hardware();
        let limits = DeviceLimits {
            hardware: &hardware,
        };
        assert_eq!(limits.holds_shared_bytes(31 * 1024), Ok(()));
        assert!(matches!(
            limits.holds_shared_bytes(31 * 1024 + 1),
            Err(Decline::SharedMemoryPastDevice { .. })
        ));
    }
}
