//! The launches and buffers the binding tests bind operands against, on the test device.

use cubecl::prelude::*;
use cubecl::zspace::Tiling;

use crate::launch::{Bound, Grid};
use crate::layout::{Offset, PhysicalAxisMap, StorageLevels};
use crate::{Boundary, Dimension, Launcher, Level, Levels, Partitioning, Projection, Space};

pub const M: Dimension = Dimension(0);
pub const N: Dimension = Dimension(1);
pub const K: Dimension = Dimension(2);
pub const B0: Dimension = Dimension(3);
pub const B1: Dimension = Dimension(4);

/// Which extents a test's kernel reads at runtime.
#[derive(Clone, Copy, Debug)]
pub enum Form<'a> {
    Static,
    Dynamic,
    DynamicAlong(&'a [Dimension]),
}

/// A launch whose grid the levels imply, over the partitioning's own extents as the concrete ones.
pub fn implied(client: &Client, partitioning: Partitioning, form: Form<'_>) -> Launcher {
    let concrete = partitioning.space().clone();
    let space = concrete.clone();
    let kernel = match form {
        Form::Static => space,
        Form::Dynamic => space.all_dynamic(),
        Form::DynamicAlong(dimensions) => space.with_dynamic(dimensions),
    };
    Launcher::new(
        client,
        Partitioning::new(kernel, partitioning.levels().to_vec()),
        &concrete,
        Grid::FromLevels,
    )
    .unwrap()
}

/// A launch of one cube of one unit over `kernel`, cut by no level, its dynamic dimensions sized
/// off `concrete`.
pub fn uncut(client: &Client, kernel: &Space, concrete: &Space) -> Launcher {
    Launcher::new(
        client,
        Partitioning::new(kernel.clone(), Vec::new()),
        concrete,
        Grid::Stated {
            cube_count: CubeCount::new_single(),
            cube_dim: CubeDim::new_single(),
        },
    )
    .unwrap()
}

/// A row-major `f32` buffer of `shape`.
pub fn binding(client: &Client, shape: &[usize]) -> TensorBinding {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    let len: usize = shape.iter().product();
    TensorBinding {
        handle: client.empty(len * size_of::<f32>()).binding(),
        strides: strides.into(),
        shape: shape.to_vec().into(),
        tiling: Tiling::UNTILED,
    }
}

/// A CPU-matmul-shaped scheme: two batch dimensions riding one-per-cube on Z, 16×32 cube tiles on
/// X/Y, 8×32 plane leaves with `leaf_k = 4`. Two planes a cube, so the cube fits a device
/// whose cube holds as few units as a small CPU runner's cores.
pub fn batched_space(b0: usize, b1: usize, m: usize, n: usize, k: usize) -> (Space, Vec<Level>) {
    (
        Space::new(&[(B0, b0), (B1, b1), (M, m), (N, n), (K, k)]),
        crate::Levels::leaf(&[(M, 8), (N, 32), (K, 4)])
            .walk_every(&[K])
            .planes(&[(M, 2)])
            .cubes(&[M, N])
            .batches(&[B0, B1])
            .build(),
    )
}

/// A launch over [`batched_space`] at `m` = 18, which overhangs the cube's 16 rows, so `M` is
/// checked.
pub fn overhanging_m(client: &Client) -> Launcher {
    let (space, levels) = batched_space(1, 1, 18, 64, 64);
    implied(client, Partitioning::new(space, levels), Form::Dynamic)
}

/// A `[m, k]` buffer of 64 by 64 stored in NVFP4-shaped tiles: a word of 8 along `K`, then 2
/// words along `K` by 2 rows, then 4 of those along `K` by 4 rows, the tiles down `K`.
pub fn nvfp4_shaped(client: &Client) -> TensorBinding {
    let geometry = StorageLevels::new(&[(K, 8)])
        .tile(&[(K, 2), (M, 2)])
        .tile(&[(K, 4), (M, 4)])
        .grid(&[K, M])
        .physical(&[(M, 64), (K, 64)])
        .unwrap();
    let mut tiled = binding(client, geometry.shape());
    tiled.strides = geometry.strides().into();
    tiled.tiling = geometry.tiling();
    tiled
}

/// A convolution-shaped input over [`batched_space`]: output positions `M` at `stride` and taps
/// `K` at `dilation` share one physical axis, channels `N` ride the other. Three dimensions over a
/// rank-2 buffer, which no list of axis labels describes.
pub fn window(stride: usize, dilation: usize, offset: impl Into<Offset>) -> Projection {
    Projection::new(
        &[M, K, N],
        &[
            PhysicalAxisMap::affine(&[(M, stride), (K, dilation)]).shifted(offset),
            PhysicalAxisMap::of(N),
        ],
    )
}

/// A launch over `m × k` whose leaves of 8 by 8 overhang `m` where 8 does not divide it.
pub fn overhanging_launch(client: &Client, m: usize, k: usize) -> Launcher {
    let space = Space::new(&[(M, m), (K, k)]);
    let levels = Levels::leaf(&[(M, 8), (K, 8)]).cubes(&[M, K]).build();
    Launcher::new(
        client,
        Partitioning::new(space.clone(), levels),
        &space,
        Grid::Stated {
            cube_count: CubeCount::new_single(),
            cube_dim: CubeDim::new_single(),
        },
    )
    .expect("one unit in one cube should launch")
}

/// An operand over `8 × 12` in lines of 4 whose leaves overhang `k`: the launch masks the
/// innermost dimension with zero, which whole lines check.
pub fn lines_masked_along_k(client: &Client) -> Bound {
    let launch = overhanging_launch(client, 8, 12);
    let bound = launch
        .arg(binding(client, &[8, 12]), f32::elem_type_native())
        .dimensions(&[M, K])
        .with_vector_value_count(4)
        .build()
        .expect("an operand whose lines lie wholly on either side of the edge should bind");
    assert_eq!(bound.spec().boundary_modes(), &[None, Some(Boundary::Zero)]);
    bound
}
