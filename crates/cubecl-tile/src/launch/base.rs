//! One kernel launch: the [`Launcher`].

use std::sync::Arc;

use cubecl::ir::{ElemType, HardwareProperties, OpaqueType};
use cubecl::prelude::*;

use crate::launch::device_limits::DeviceLimits;
use crate::launch::lined_operands::LinedOperands;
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
        DeviceLimits { hardware }.spawns(cube_dim, cube_count)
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
        DeviceLimits {
            hardware: &client.properties().hardware,
        }
        .spawns(cube_dim, &cube_count)?;
        fillers_served(client, partitioning.fillers())?;
        Ok(Launcher::on_grid(
            client.clone(),
            partitioning,
            &over_concrete,
            cube_count,
            cube_dim,
        ))
    }

    /// This launch over its partitioning folded by `factor` along `dimension`
    /// ([`Partitioning::folded`]), at the concrete extent along `dimension` divided by `factor`:
    /// what binds an operand `factor` times narrower along `dimension` beside the kernel's own,
    /// each cube's box of it the cube's region folded
    /// ([`Region::folded_along`](crate::Region::folded_along)).
    ///
    /// # Guarantees
    ///
    /// The same client, [`cube_count`](Self::cube_count) and [`cube_dim`](Self::cube_dim) as this
    /// launch.
    ///
    /// # Errors
    ///
    /// As [`Partitioning::folded`], of the kernel-form partitioning or of the concrete extents.
    pub fn folded(&self, dimension: Dimension, factor: usize) -> Result<Launcher, Decline> {
        let partitioning = self.partitioning.folded(dimension, factor)?;
        let over_concrete = Partitioning::new(
            self.concrete.as_ref().clone(),
            self.partitioning.levels().to_vec(),
        )
        .folded(dimension, factor)?;
        Ok(Launcher::on_grid(
            self.client.clone(),
            partitioning,
            &over_concrete,
            self.cube_count.clone(),
            self.cube_dim,
        ))
    }

    /// This launch, each cube holding `bytes` of shared memory, or the [`Decline`] saying the
    /// device gives one less: what the device gives a cube, less what it reserves for cube-scoped
    /// matrices.
    ///
    /// # Errors
    ///
    /// [`Decline::SharedMemoryPastDevice`] past what the device gives.
    pub fn holding_shared_bytes(self, bytes: usize) -> Result<Self, Decline> {
        DeviceLimits {
            hardware: &self.client.properties().hardware,
        }
        .holds_shared_bytes(bytes)?;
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

    /// The widest line every operand can be served in along `dimension`.
    ///
    /// # Assumptions
    ///
    /// - `dimension` labels each operand's innermost axis.
    /// - Each operand has no more labels than its buffer has axes.
    ///
    /// # Guarantees
    ///
    /// One wherever an operand spans a dimension some tile of the launch reaches past the end of:
    /// a masked access counts in lines and would clip a wider one wrongly.
    ///
    /// # Panics
    ///
    /// Where an operand breaks either Assumption, the second for a width past one.
    pub fn vector_size(
        &self,
        dimension: Dimension,
        operands: &[(&Geometry, &[Dimension])],
        type_size: usize,
    ) -> usize {
        LinedOperands {
            dimension,
            operands,
        }
        .widest_vector_size(
            self.client.io_optimized_vector_sizes(type_size),
            self.overhangs(),
            || self.leaf_edge(dimension),
        )
    }
}

impl Launcher {
    /// `partitioning` launched on `cube_count` cubes of `cube_dim` units, `over_concrete` being its
    /// levels over the real extents.
    fn on_grid(
        client: Client,
        partitioning: Partitioning,
        over_concrete: &Partitioning,
        cube_count: CubeCount,
        cube_dim: CubeDim,
    ) -> Launcher {
        Launcher {
            client,
            partitioning: Arc::new(partitioning),
            concrete: Arc::new(over_concrete.space().clone()),
            cube_count,
            cube_dim,
            overhanging: over_concrete.as_stated().overhanging().into(),
            leaf: Arc::new(over_concrete.leaf()),
        }
    }

    /// The kernel-form space as a kernel argument.
    fn space_arg(&self) -> SpaceLaunch {
        let kernel = self.partitioning.space();
        let sizes = if kernel.shape().is_static() {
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

    /// [`StatedPartitioning::may_overhang`](crate::StatedPartitioning::may_overhang) of the
    /// kernel-form partitioning, over this launch's
    /// [`overhangs`](Self::overhangs).
    pub(crate) fn may_overhang(&self) -> Vec<Dimension> {
        self.partitioning
            .as_stated()
            .may_overhang(&self.overhanging)
            .collect()
    }

    /// The leaf edge along `dimension`: the stated tile, or the whole extent where none was. The
    /// leaf holds every dimension of the concrete space.
    fn leaf_edge(&self, dimension: Dimension) -> usize {
        self.leaf.extent(dimension)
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

#[cfg(test)]
mod tests {
    extern crate cubecl as test_cubecl;

    use cubecl::prelude::*;

    use crate::launch::test_launches::{Form, K, M, N, implied};
    use crate::{Levels, Partitioning, Space};

    /// A launch folded along `N` runs the grid it was folded from, over half the columns.
    #[test]
    fn a_folded_launcher_spawns_the_same_grid() {
        let client = test_cubecl::test_device().client();
        let product = implied(
            &client,
            Partitioning::new(
                Space::new(&[(M, 300), (N, 512), (K, 64)]),
                Levels::leaf(&[(M, 16), (N, 32), (K, 32)])
                    .planes(&[(M, 2), (N, 2)])
                    .walk_every(&[K])
                    .cubes(&[M, N])
                    .build(),
            ),
            Form::Dynamic,
        );
        let half = product.folded(N, 2).unwrap();

        assert!(matches!(product.cube_count(), CubeCount::Static(10, 8, 1)));
        assert!(matches!(half.cube_count(), CubeCount::Static(10, 8, 1)));
        assert_eq!(half.cube_dim(), product.cube_dim());
        assert_eq!(half.space().extent(N), 256);
    }
}
