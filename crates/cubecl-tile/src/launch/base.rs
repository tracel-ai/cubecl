//! One kernel launch: the [`Launcher`].

use std::sync::Arc;

use cubecl::ir::{ElemType, HardwareProperties, OpaqueType};
use cubecl::prelude::*;

use crate::{
    Arg, Decline, Dimension, Geometry, Partitioning, PartitioningLaunch, Space, SpaceLaunch,
    Unlabelled,
};

/// How many cubes of how many units the launch runs: stated, or read off the levels.
#[derive(Clone, Debug)]
pub enum Grid {
    Stated {
        cube_count: CubeCount,
        cube_dim: CubeDim,
    },
    FromLevels,
}

/// Whether the device spawns `cube_count` cubes of `cube_dim` ([`Launcher::spawnable`]).
pub fn spawnable(
    hardware: &HardwareProperties,
    cube_dim: CubeDim,
    cube_count: &CubeCount,
) -> Result<(), Decline> {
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

/// The grid `over_concrete`'s levels read off, where its planes are one unit or the device's
/// plane wide.
fn grid_of_levels(
    client: &Client,
    over_concrete: &Partitioning,
) -> Result<(CubeCount, CubeDim), Decline> {
    let plane_size = client.properties().hardware.plane_size_max;
    let plane_units = over_concrete.units();
    if plane_units != 1 && plane_units != plane_size {
        return Err(Decline::GridNotReadOffLevels {
            units: plane_units,
            plane: plane_size,
        });
    }
    Ok((
        over_concrete.cube_count(),
        over_concrete.cube_dim(plane_size),
    ))
}

/// One kernel launch on one device: the partitioning its kernel compiles with, the real extents it
/// runs at, and the grid it runs on, which binds the operands of the launch ([`arg`](Self::arg)).
/// A launch kept and run again clones for the price of a count.
///
/// # Assumptions
///
/// The real extents a launch is built over ([`new`](Self::new)) hold every dimension of its
/// partitioning's space, at each extent that space states.
///
/// # Guarantees
///
/// The grid it runs on is one its device spawns ([`spawnable`](Self::spawnable)), and an operand
/// bound through it ([`arg`](Self::arg)) is checked along the dimensions some tile of the launch
/// reaches past the end of, unless the operand states otherwise.
#[derive(Clone)]
pub struct Launcher {
    client: Client,
    partitioning: Arc<Partitioning>,
    concrete: Arc<Space>,
    cube_count: CubeCount,
    cube_dim: CubeDim,
    /// The dimensions some tile reaches past the end of over the concrete space, worked out once:
    /// every operand the launch binds asks for them.
    overhanging: Arc<[Dimension]>,
    /// The leaf over the concrete space.
    leaf: Arc<Space>,
}

impl Launcher {
    /// Whether a device of `hardware` spawns `cube_count` cubes of `cube_dim` units, or the
    /// [`Decline`] saying why not.
    ///
    /// Three caps, and a launch clears all of them: the cube's unit product, the cube's per-dimension
    /// shape, and the grid's per-dimension extent. Checking only the product passes a cube legal in
    /// size and illegal in shape: a CPU runtime reports its core count on every dimension, and a cube
    /// of many planes overruns `max_cube_dim.1` long before the product notices.
    ///
    /// A zero dimension is no launch rather than a small grid: cubecl's CUDA server returns before
    /// dispatching one, so the outputs keep what they held and the call is timed as though it ran.
    /// A dynamic count lives on the device, and the kernel reading one owns its bound.
    ///
    /// # Errors
    ///
    /// [`Decline::CubePastDevice`], [`Decline::CubeShapePastDevice`] or
    /// [`Decline::GridPastDevice`] for the cap the launch passes, and [`Decline::NoUnits`] or
    /// [`Decline::NoCubes`] for a zero dimension.
    pub fn spawnable(
        hardware: &HardwareProperties,
        cube_dim: CubeDim,
        cube_count: &CubeCount,
    ) -> Result<(), Decline> {
        spawnable(hardware, cube_dim, cube_count)
    }

    /// `partitioning` over `concrete`'s real extents, on `grid`, or the [`Decline`] saying why the
    /// device cannot run it.
    ///
    /// # Errors
    ///
    /// [`Decline::GridNotReadOffLevels`] where `grid` reads the grid off levels whose planes are
    /// neither one unit nor the device's plane wide, a decline of
    /// [`spawnable`](Self::spawnable) for a grid the device cannot spawn, and
    /// [`Decline::FillersWithoutBarriers`] for filler planes on a device with no barrier.
    pub fn new(
        client: &Client,
        partitioning: Partitioning,
        concrete: &Space,
        grid: Grid,
    ) -> Result<Self, Decline> {
        // The kernel-form space may state no extents.
        let over_concrete = Partitioning::new(concrete.clone(), partitioning.levels().to_vec());
        let (cube_count, cube_dim) = match grid {
            Grid::Stated {
                cube_count,
                cube_dim,
            } => (cube_count, cube_dim),
            Grid::FromLevels => grid_of_levels(client, &over_concrete)?,
        };
        spawnable(&client.properties().hardware, cube_dim, &cube_count)?;
        fillers_served(client, partitioning.fillers())?;
        Ok(Launcher {
            client: client.clone(),
            partitioning: Arc::new(partitioning),
            concrete: Arc::new(concrete.clone()),
            cube_count,
            cube_dim,
            overhanging: over_concrete.overhanging().into(),
            leaf: Arc::new(over_concrete.leaf()),
        })
    }

    /// This launch, each cube holding `bytes` of shared memory, or the [`Decline`] saying the
    /// device gives one less: what the device gives a cube, less what it reserves for cube-scoped
    /// matrices.
    ///
    /// # Errors
    ///
    /// [`Decline::SharedMemoryPastDevice`] past what the device gives.
    pub fn holding(self, bytes: usize) -> Result<Self, Decline> {
        shared_memory_held(&self.client.properties().hardware, bytes)?;
        Ok(self)
    }

    /// The client of the device the launch runs on.
    pub fn client(&self) -> &Client {
        &self.client
    }

    /// How many cubes the launch runs.
    pub fn cube_count(&self) -> CubeCount {
        self.cube_count.clone()
    }

    /// How many units each cube of the launch runs.
    pub fn cube_dim(&self) -> CubeDim {
        self.cube_dim
    }

    /// The concrete space: this launch's real extents.
    pub fn space(&self) -> &Space {
        &self.concrete
    }

    /// The partitioning this launch states, its space in kernel form.
    pub fn partitioning(&self) -> &Partitioning {
        &self.partitioning
    }

    /// The kernel's partitioning argument, dynamic extents sized by this launch.
    pub fn partitioning_arg(&self) -> PartitioningLaunch {
        PartitioningLaunch::new(self.space_arg(), self.partitioning.levels().to_vec())
    }

    /// Bind `binding`, whose buffer holds `element`, as an operand of this launch: for a
    /// [`packed`](Arg::packed) one, the words its fields are stored in.
    pub fn arg(&self, binding: TensorBinding, element: ElemType) -> Arg<'_, Unlabelled> {
        Arg::bound(self, binding, element)
    }

    /// [`arg`](Self::arg) over a stated geometry, for an operand with no tensor; end it with
    /// [`build_spec`](Arg::build_spec).
    pub fn unbound(&self, geometry: &Geometry) -> Arg<'_, Unlabelled> {
        Arg::unbound(self, geometry)
    }

    /// The widest line every operand can be served in along `dimension`, which must label each
    /// operand's innermost axis.
    pub fn vector_size(
        &self,
        dimension: Dimension,
        operands: &[(&Geometry, &[Dimension])],
        type_size: usize,
    ) -> usize {
        widest_vector_size(
            &self.client,
            self.overhangs(),
            || self.leaf_edge(dimension),
            dimension,
            operands,
            type_size,
        )
    }
}

impl Launcher {
    /// The kernel-form space as a kernel argument.
    fn space_arg(&self) -> SpaceLaunch {
        let kernel = self.partitioning.space();
        let sizes = if kernel.is_static() {
            SequenceArg::new()
        } else {
            self.dynamic_sizes()
        };
        SpaceLaunch::new(kernel.shape().clone(), sizes)
    }

    /// The concrete extent of every dimension of the kernel-form space, in its order.
    fn dynamic_sizes(&self) -> SequenceArg<usize> {
        let mut sizes = SequenceArg::new();
        for dimension in self.partitioning.space().dimensions() {
            sizes.push(self.concrete.extent(dimension));
        }
        sizes
    }

    /// The dimensions some tile reaches past the end of, whose accesses are masked.
    pub(crate) fn overhangs(&self) -> &[Dimension] {
        &self.overhanging
    }

    /// The dimensions some tile reaches past the end of at some extent: this launch's
    /// [`overhangs`](Self::overhangs), and every dimension the kernel-form space leaves dynamic
    /// that a level cuts in tiles wider than one or launches in an order that can overrun it. A
    /// tile of one divides every extent.
    pub(crate) fn may_overhang(&self) -> Vec<Dimension> {
        let kernel = self.partitioning.space();
        let levels = self.partitioning.levels();
        let mut dimensions = self.overhanging.to_vec();
        for dimension in kernel
            .dimensions()
            .filter(|&dimension| kernel.is_dynamic(dimension))
        {
            let cut_short = levels.iter().any(|level| {
                level
                    .tile(dimension)
                    .is_some_and(|tile| tile > 1 || level.launch_order().is_some())
            });
            if cut_short && !dimensions.contains(&dimension) {
                dimensions.push(dimension);
            }
        }
        dimensions
    }

    /// The leaf edge along `dimension`: the stated tile, or the whole extent where none was.
    fn leaf_edge(&self, dimension: Dimension) -> usize {
        self.leaf
            .extents()
            .iter()
            .find(|&&(a, _)| a == dimension)
            .map(|&(_, edge)| edge)
            .unwrap_or_else(|| self.concrete.extent(dimension))
    }
}

/// Whether the device has the barriers `fillers` filler planes wait on: none is needed where
/// there are none. Checked on the host: a panic at expansion is unseen and the launch returns
/// zeros.
fn fillers_served(client: &Client, fillers: u32) -> Result<(), Decline> {
    let barriers = client
        .properties()
        .features
        .types
        .opaque
        .contains(&OpaqueType::Barrier);
    if fillers > 0 && !barriers {
        return Err(Decline::FillersWithoutBarriers { fillers });
    }
    Ok(())
}

/// Whether a cube of a device of `hardware` holds `bytes` of shared memory: what the device gives
/// a cube, less what it reserves for cube-scoped matrices.
fn shared_memory_held(hardware: &HardwareProperties, bytes: usize) -> Result<(), Decline> {
    let most = hardware
        .max_shared_memory_size
        .saturating_sub(hardware.cube_mma_reserved_shared_memory);
    if bytes > most {
        return Err(Decline::SharedMemoryPastDevice { bytes, most });
    }
    Ok(())
}

/// The widest line `client`'s device moves `type_size`-byte values in that every operand serves
/// along `dimension` and that divides the leaf edge along it; one where an operand spans a
/// dimension of `overhangs`, since a masked access counts in lines and would clip wrongly.
/// `leaf_edge` is called only once every operand is checked and none is masked.
fn widest_vector_size(
    client: &Client,
    overhangs: &[Dimension],
    leaf_edge: impl FnOnce() -> usize,
    dimension: Dimension,
    operands: &[(&Geometry, &[Dimension])],
    type_size: usize,
) -> usize {
    for (_, dimensions) in operands {
        assert_eq!(
            dimensions.last(),
            Some(&dimension),
            "Launcher::vector_size: dimension {dimension:?} must label each operand's innermost axis"
        );
    }
    let masked = operands
        .iter()
        .any(|(_, dimensions)| dimensions.iter().any(|a| overhangs.contains(a)));
    if masked {
        return 1;
    }
    let leaf = leaf_edge();
    client
        .io_optimized_vector_sizes(type_size)
        .filter(|&v| {
            leaf.is_multiple_of(v)
                && operands
                    .iter()
                    .all(|(g, dimensions)| g.serves(&[(dimension, v)], dimensions).is_ok())
        })
        .max()
        .unwrap_or(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A grid with a zero dimension is refused, not launched: cubecl's CUDA server returns without
    /// dispatching one, so the launch would answer with an uncomputed buffer. Every dimension,
    /// since the count is read off whichever dimension a level put there.
    #[test]
    fn a_grid_with_a_zero_dimension_is_refused() {
        let hardware = HardwareProperties {
            load_width: 128,
            vector_register_count: None,
            plane_size_min: 32,
            plane_size_max: 32,
            max_bindings: 30,
            max_shared_memory_size: 32 * 1024,
            max_cube_count: (u32::MAX, u32::MAX, u32::MAX),
            max_units_per_cube: 1024,
            max_cube_dim: (1024, 1024, 1024),
            num_streaming_multiprocessors: None,
            num_cpu_cores: None,
            num_cpu_physical_cores: None,
            last_level_cache_size: None,
            num_tensor_cores: None,
            min_tensor_cores_dim: None,
            max_vector_size: 4,
            cube_mma_reserved_shared_memory: 0,
        };
        let cube_dim = CubeDim::new_2d(32, 1);
        for count in [
            CubeCount::Static(0, 8, 1),
            CubeCount::Static(64, 0, 1),
            CubeCount::Static(64, 8, 0),
        ] {
            assert_eq!(
                spawnable(&hardware, cube_dim, &count),
                Err(Decline::NoCubes),
                "{count:?}"
            );
        }
        assert_eq!(
            spawnable(&hardware, cube_dim, &CubeCount::Static(64, 8, 1)),
            Ok(())
        );
    }
}
