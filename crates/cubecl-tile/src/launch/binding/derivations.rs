//! What a [`Launcher`] reads off the concrete space and what its operands' bindings derive, on
//! the test device: the grid, the kernel space left dynamic, each binding's spec, and the
//! bindings it declines.

extern crate cubecl as test_cubecl;

use cubecl::{prelude::*, zspace::Tiling};

use crate::launch::BoundaryPolicy;
use crate::launch::test_launches::*;
use crate::{
    Dimension, Geometry, Launcher, Monoid, Partitioning, Projection, Space,
    kind::{Boundary, Storage},
    layout::{Divisor, Offset, PhysicalAxisMap, Scale, VectorTile},
};

#[test]
fn launcher_geometry_matches_concrete_space() {
    let client = test_cubecl::test_device().client();
    let launch = {
        let (space, levels) = batched_space(1, 1, 64, 64, 16);
        implied(&client, Partitioning::new(space, levels), Form::Dynamic)
    };

    // X: 64/16 cube tiles, Y: 64/32, nothing on Z.
    match launch.cube_count() {
        CubeCount::Static(x, y, z) => assert_eq!((x, y, z), (4, 2, 1)),
        _ => panic!("launcher geometry should be static"),
    }
    // Planes: within a 16×32 cube tile, 2×1 leaves of 8×32, each as wide as the device's plane.
    let plane = client.properties().hardware.plane_size_max;
    assert_eq!(launch.cube_dim(), CubeDim::new_2d(plane, 2));
}

/// The tiles of several dimensions distributed as one index: the shares ride the cubes even though
/// no dimension does, so the launch grid is their count, not `4 * 2 * 1`.
#[test]
fn shared_tiles_launch_their_instances() {
    let launcher = implied(
        &test_cubecl::test_device().client(),
        Partitioning::new(
            Space::new(&[(M, 64), (N, 64), (K, 16)]),
            crate::Levels::leaf(&[(M, 16), (N, 32), (K, 4)])
                .walk(&[(K, 4)])
                .cubes(&[M, N, K])
                .shared_by(5)
                .build(),
        ),
        Form::Static,
    );
    assert!(matches!(launcher.cube_count(), CubeCount::Static(5, 1, 1)));
}

/// Batch dimensions ride `Z` one tile each, one cube per `(B0, B1)` pair, behind the `4 x 2` grid
/// on `X` and `Y`.
#[test]
fn batches_ride_z_a_cube_each() {
    let launcher = implied(
        &test_cubecl::test_device().client(),
        Partitioning::new(
            Space::new(&[(B0, 2), (B1, 3), (M, 64), (N, 64), (K, 16)]),
            crate::Levels::leaf(&[(M, 16), (N, 32)])
                .cubes(&[M, N])
                .batches(&[B0, B1])
                .build(),
        ),
        Form::Static,
    );
    assert!(matches!(launcher.cube_count(), CubeCount::Static(4, 2, 6)));
}

/// One dimension cut across a count launches the dimension's own tiles.
#[test]
fn one_dimension_across_a_count_launches_its_tiles() {
    let launcher = implied(
        &test_cubecl::test_device().client(),
        Partitioning::new(
            Space::new(&[(M, 64), (N, 64), (K, 16)]),
            crate::Levels::leaf(&[(M, 16), (N, 32)])
                .walk_every(&[N])
                .cubes(&[M])
                .across(M, 4)
                .build(),
        ),
        Form::Static,
    );
    assert!(matches!(launcher.cube_count(), CubeCount::Static(4, 1, 1)));
}

/// A cube level that names no dimension launches one cube.
#[test]
fn a_cube_level_naming_no_dimension_launches_one_cube() {
    let launcher = implied(
        &test_cubecl::test_device().client(),
        Partitioning::new(
            Space::new(&[(M, 64), (N, 64), (K, 16)]),
            crate::Levels::leaf(&[(M, 16), (N, 32), (K, 16)])
                .walk_every(&[M, N, K])
                .cubes(&[])
                .build(),
        ),
        Form::Static,
    );
    assert!(matches!(launcher.cube_count(), CubeCount::Static(1, 1, 1)));
}

#[test]
fn launcher_kernel_space_is_dynamic_concrete_is_not() {
    let client = test_cubecl::test_device().client();
    let launch = {
        let (space, levels) = batched_space(1, 1, 64, 64, 16);
        implied(&client, Partitioning::new(space, levels), Form::Dynamic)
    };

    for dimension in [M, N, K] {
        assert!(launch.partitioning().space().is_dynamic(dimension));
        assert!(!launch.space().is_dynamic(dimension));
    }
    assert_eq!(launch.space().extent(M), 64);
}

#[test]
fn dynamic_along_frees_only_the_listed_dimensions() {
    let client = test_cubecl::test_device().client();
    let launch = {
        let (space, levels) = batched_space(1, 1, 64, 64, 16);
        implied(
            &client,
            Partitioning::new(space, levels),
            Form::DynamicAlong(&[M, K]),
        )
    };

    assert!(launch.partitioning().space().is_dynamic(M));
    assert!(launch.partitioning().space().is_dynamic(K));
    assert!(!launch.partitioning().space().is_dynamic(N));
}

// ---- Launcher::arg ---------------------------------------------------------

/// A launch over `k` = 18, which overhangs its leaf of 4 while `M` and `N` divide everywhere.
fn overhanging_k(client: &Client) -> Launcher {
    let (space, levels) = batched_space(1, 1, 64, 64, 18);
    implied(client, Partitioning::new(space, levels), Form::Dynamic)
}

/// Only the dimension that overhangs carries the mask: `M` divides, so its coordinate is settled
/// and masking it would cost a comparison on every access that can never fail.
#[test]
fn arg_checks_only_the_dimension_it_overhangs() {
    let client = test_cubecl::test_device().client();
    let touches_k = overhanging_k(&client)
        .arg(binding(&client, &[64, 18]), f32::elem_type_native())
        .dimensions(&[M, K])
        .build()
        .unwrap();
    assert_eq!(
        touches_k.spec().boundary_modes(),
        &[None, Some(Boundary::Zero)]
    );
}

/// An operand that spans no overhanging dimension is unchecked.
#[test]
fn arg_spanning_no_overhang_is_unchecked() {
    let client = test_cubecl::test_device().client();
    let avoids_k = overhanging_k(&client)
        .arg(binding(&client, &[64, 64]), f32::elem_type_native())
        .dimensions(&[M, N])
        .build()
        .unwrap();
    assert!(!avoids_k.spec().is_checked());
}

/// An explicit policy wins over the derivation.
#[test]
fn arg_stated_unchecked_overrides_the_derived_check() {
    let client = test_cubecl::test_device().client();
    let forced = overhanging_k(&client)
        .arg(binding(&client, &[64, 18]), f32::elem_type_native())
        .dimensions(&[M, K])
        .boundary(BoundaryPolicy::Unchecked)
        .build()
        .unwrap();
    assert!(!forced.spec().is_checked());
}

/// The edge modes an `[M, K]` operand binds under `policy`, or the default, at `k`. `K` alone is
/// dynamic in the kernel and its leaf cuts it in 4: 16 divides, 18 does not. `M` is static and
/// divides, so it is in bounds whatever `K` is.
fn k_operand_modes(
    client: &Client,
    k: usize,
    policy: Option<BoundaryPolicy>,
) -> Vec<Option<Boundary>> {
    let (space, levels) = batched_space(1, 1, 64, 64, k);
    let launch = implied(
        client,
        Partitioning::new(space, levels),
        Form::DynamicAlong(&[K]),
    );
    let arg = launch
        .arg(binding(client, &[64, k]), f32::elem_type_native())
        .dimensions(&[M, K]);
    let arg = match policy {
        Some(policy) => arg.boundary(policy),
        None => arg,
    };
    arg.build().unwrap().spec().boundary_modes().to_vec()
}

/// Under [`BoundaryPolicy::AnyExtent`] an operand checks the dimensions some extent could
/// overhang, so a launch whose extents divide every tile binds the checks one whose extents do not
/// binds: both compile one kernel.
#[test]
fn any_extent_binds_the_same_checks_at_every_extent() {
    let client = test_cubecl::test_device().client();
    let any_extent = Some(BoundaryPolicy::AnyExtent(Boundary::Zero));
    assert_eq!(
        k_operand_modes(&client, 16, any_extent),
        k_operand_modes(&client, 18, any_extent)
    );
}

/// [`BoundaryPolicy::AnyExtent`] checks a dynamic dimension this launch's extent divides.
#[test]
fn any_extent_checks_a_dimension_the_launch_divides() {
    let client = test_cubecl::test_device().client();
    let any_extent = Some(BoundaryPolicy::AnyExtent(Boundary::Zero));
    assert_eq!(
        k_operand_modes(&client, 16, any_extent),
        [None, Some(Boundary::Zero)]
    );
}

/// The default checks only what this launch's extents overhang: nothing where they divide.
#[test]
fn the_default_leaves_a_dividing_extent_unchecked() {
    let client = test_cubecl::test_device().client();
    assert!(k_operand_modes(&client, 16, None).is_empty());
}

/// The default checks a dimension this launch's extent overhangs.
#[test]
fn the_default_checks_an_overhanging_extent() {
    let client = test_cubecl::test_device().client();
    assert_eq!(
        k_operand_modes(&client, 18, None),
        [None, Some(Boundary::Zero)]
    );
}

/// An operand whose edge reads a monoid's identity binds where its values are read into
/// registers.
#[test]
fn an_identity_edge_binds_in_registers() {
    let client = test_cubecl::test_device().client();
    let registers = overhanging_m(&client)
        .arg(binding(&client, &[18, 64]), f32::elem_type_native())
        .dimensions(&[M, K])
        .boundary(BoundaryPolicy::Every(Boundary::Identity(Monoid::Max)))
        .build()
        .unwrap();
    assert_eq!(
        registers.spec().boundary_modes(),
        &[Some(Boundary::Identity(Monoid::Max)), None]
    );
}

/// A storage-tiled operand is addressed by fewer coordinates than its buffer has axes, and the
/// boundary list follows the coordinates: sized off the physical rank it would land its
/// per-dimension modes on the grid fragments, which no [`Window`] ever reads.
#[test]
fn arg_sizes_boundaries_by_coordinate_rank_under_storage_tiling() {
    let client = test_cubecl::test_device().client();
    // k = 18 overhangs its leaf (4), so K's coordinate is the one that needs the mode.
    let launch = {
        let (space, levels) = batched_space(1, 1, 64, 64, 18);
        implied(&client, Partitioning::new(space, levels), Form::Dynamic)
    };

    // 2 coordinate dimensions (M, K), tiled into 4 physical buffer axes: 4*16 = 64 and 5*4 = 20, in
    // blocks of (16, 4) that no level cuts to, so the checked operand keeps no storage level.
    let mut tiled = binding(&client, &[4, 5, 16, 4]);
    tiled.tiling = Tiling::new(&[2, 2]).unwrap();
    let tiled = launch
        .arg(tiled, f32::elem_type_native())
        .dimensions(&[M, K])
        .boundary(BoundaryPolicy::Every(Boundary::Clamp))
        .build()
        .unwrap();

    assert_eq!(tiled.spec().projection().physical_rank(), 4);
    assert_eq!(tiled.spec().projection().coordinate_rank(), 2);
    assert_eq!(
        tiled.spec().boundary_modes(),
        &[None, Some(Boundary::Clamp)]
    );
}

/// The tiling is a fact of the tensor, read off its binding: no launch has to be told how its
/// own inputs are stored, and the projection it derives is the tiled one.
#[test]
fn arg_reads_the_storage_tiling_off_the_binding() {
    let client = test_cubecl::test_device().client();
    let launch = {
        let (space, levels) = batched_space(1, 1, 64, 64, 8);
        implied(&client, Partitioning::new(space, levels), Form::Dynamic)
    };

    // The buffer says for itself that both its axes are stored two fragments deep.
    let mut tiled = binding(&client, &[8, 2, 8, 4]);
    tiled.tiling = Tiling::new(&[2, 2]).unwrap();
    let off_the_tensor = launch
        .arg(tiled, f32::elem_type_native())
        .dimensions(&[M, K])
        .build()
        .unwrap();

    assert_eq!(
        off_the_tensor.spec().projection(),
        &Projection::tiled(&[M, K], &[(M, 0), (K, 0), (M, 1), (K, 1)])
    );
}

/// A storage tile is the tile of one of the kernel's levels: the space owns the block size,
/// so the launch names that level and the kernel descends into the block rather than checking
/// a boundary it cannot see. An untiled operand is one block over the whole buffer.
#[test]
fn arg_matches_a_storage_tile_to_the_level_it_is() {
    let client = test_cubecl::test_device().client();
    let launch = {
        let (space, levels) = batched_space(1, 1, 64, 64, 8);
        implied(&client, Partitioning::new(space, levels), Form::Dynamic)
    };

    // Storage of (8, 4) are the leaf, the third level's tile.
    let mut leaf_tiles = binding(&client, &[8, 2, 8, 4]);
    leaf_tiles.tiling = Tiling::new(&[2, 2]).unwrap();
    let leaf = launch
        .arg(leaf_tiles, f32::elem_type_native())
        .dimensions(&[M, K])
        .build()
        .unwrap();
    assert_eq!(leaf.spec().storage(), Storage::Tiled(Some(2)));

    // Storage of (16, K whole) are the cube's tile, the first level's, where that level hands K
    // down static: a level that leaves a dimension whole matches a tile stored whole along it. With
    // K dynamic in the kernel the level has no fixed tile, so nothing matches.
    let cube_tiles = || {
        let mut tiles = binding(&client, &[4, 8, 16]);
        tiles.tiling = Tiling::new(&[2, 1]).unwrap();
        tiles
    };
    let fixed = {
        let (space, levels) = batched_space(1, 1, 64, 64, 8);
        implied(&client, Partitioning::new(space, levels), Form::Static)
    };
    let cube = fixed
        .arg(cube_tiles(), f32::elem_type_native())
        .dimensions(&[M, K])
        .build()
        .unwrap();
    assert_eq!(cube.spec().storage(), Storage::Tiled(Some(0)));
    let cube = launch
        .arg(cube_tiles(), f32::elem_type_native())
        .dimensions(&[M, K])
        .build()
        .unwrap();
    assert_eq!(cube.spec().storage(), Storage::Tiled(None));

    let plain = launch
        .arg(binding(&client, &[64, 8]), f32::elem_type_native())
        .dimensions(&[M, K])
        .build()
        .unwrap();
    assert_eq!(plain.spec().storage(), Storage::Strided);
}

/// A storage tile that reaches a padded stride is no contiguous run: a buffer whose coarsest
/// piece starts past the run below it does not match the level whose window spans that pad.
#[test]
fn arg_matches_no_level_across_a_padded_stride() {
    let client = test_cubecl::test_device().client();
    let launch = {
        let (space, levels) = batched_space(1, 1, 16, 64, 8);
        implied(&client, Partitioning::new(space, levels), Form::Static)
    };
    // `[m, k]` of 16 by 8 stored as tiles of 8 along K, the rest of K, then M: `[M, K, K]`.
    let stored = |m_stride: usize| {
        let mut tiles = binding(&client, &[16, 1, 8]);
        tiles.strides = vec![m_stride, 8, 1].into();
        tiles.tiling = Tiling::new(&[1, 2]).unwrap();
        tiles
    };

    // Back to back, the whole buffer is the cube's window, one run.
    let dense = launch
        .arg(stored(8), f32::elem_type_native())
        .dimensions(&[M, K])
        .build()
        .unwrap();
    assert_eq!(dense.spec().storage(), Storage::Tiled(Some(0)));

    // Rows three 32-byte transactions apart: the cube's window holds a gap after every row.
    let padded = launch
        .arg(stored(24), f32::elem_type_native())
        .dimensions(&[M, K])
        .build()
        .unwrap();
    assert_eq!(padded.spec().storage(), Storage::Tiled(None));
}

/// A buffer stored in tiles says so in its spec, and a load of 32 values binds as the 16 by 2
/// rectangle those tiles make: how the buffer is stored is the operand's to state, what a load
/// covers the kernel's to pick out of it.
#[test]
fn arg_binds_a_load_across_the_tiles_a_buffer_stores() {
    let client = test_cubecl::test_device().client();
    let launch = {
        let (space, levels) = batched_space(1, 1, 64, 64, 64);
        implied(&client, Partitioning::new(space, levels), Form::Dynamic)
    };
    let arg = launch
        .arg(nvfp4_shaped(&client), f32::elem_type_native())
        .dimensions(&[M, K])
        .with_vector_value_count(32)
        .build()
        .unwrap();
    assert_eq!(
        arg.spec().stored_tiles(),
        vec![(K, 8), (K, 2), (M, 2), (K, 4), (M, 4)]
    );
    assert_eq!(
        VectorTile::new(arg.spec().stored_tiles(), K, 32)
            .unwrap()
            .extents(),
        &[(K, 16), (M, 2)]
    );
}

/// A tensor whose block is no level's tile is still an operand: (16, 4) is the cube's M with the
/// leaf's K, which no level cuts to, so no window is known to lie inside one storage tile and every
/// read goes through the layout walk.
#[test]
fn arg_reads_a_storage_tile_that_is_no_level_through_its_layout() {
    let client = test_cubecl::test_device().client();
    let launch = {
        let (space, levels) = batched_space(1, 1, 64, 64, 8);
        implied(&client, Partitioning::new(space, levels), Form::Dynamic)
    };
    let mut tiled = binding(&client, &[4, 2, 16, 4]);
    tiled.tiling = Tiling::new(&[2, 2]).unwrap();
    let arg = launch
        .arg(tiled, f32::elem_type_native())
        .dimensions(&[M, K])
        .build()
        .unwrap();
    assert_eq!(arg.spec().storage(), Storage::Tiled(None));
}

/// A batch axis ahead of the tiled block: the metadata describes every logical axis, the operand's
/// subspace only the inner two, and the leading one carries through as a plain batch axis that
/// the block is not matched on.
#[test]
fn arg_reads_a_tiling_stated_over_batch_axes_too() {
    let client = test_cubecl::test_device().client();
    let launch = {
        let (space, levels) = batched_space(3, 1, 64, 64, 20);
        implied(&client, Partitioning::new(space, levels), Form::Dynamic)
    };

    let mut tiled = binding(&client, &[3, 8, 5, 8, 4]);
    tiled.tiling = Tiling::new(&[1, 2, 2]).unwrap();
    let arg = launch
        .arg(tiled, f32::elem_type_native())
        .dimensions(&[M, K])
        .batches(&[B0, B1])
        .build()
        .unwrap();

    assert_eq!(arg.spec().projection().physical_rank(), 5);
    assert_eq!(arg.spec().projection().coordinate_rank(), 3);
    assert_eq!(arg.spec().storage(), Storage::Tiled(Some(2)));
}

#[test]
fn arg_right_aligns_batches_and_drops_size_one() {
    let client = test_cubecl::test_device().client();
    let launch = {
        let (space, levels) = batched_space(4, 3, 64, 64, 16);
        implied(&client, Partitioning::new(space, levels), Form::Dynamic)
    };

    // One leading axis: right-aligns to B1 (the trailing dimension of the full list).
    let one_batch = launch
        .arg(binding(&client, &[3, 64, 16]), f32::elem_type_native())
        .dimensions(&[M, K])
        .batches(&[B0, B1])
        .build()
        .unwrap();
    assert!(one_batch.spec().dimensions().contains(&B1));
    assert!(!one_batch.spec().dimensions().contains(&B0));

    // A size-1 axis drops out entirely (broadcast omission).
    let broadcast = launch
        .arg(binding(&client, &[1, 64, 16]), f32::elem_type_native())
        .dimensions(&[M, K])
        .batches(&[B0, B1])
        .build()
        .unwrap();
    assert!(!broadcast.spec().dimensions().contains(&B0));
    assert!(!broadcast.spec().dimensions().contains(&B1));
}

// ---- Launcher::geometry ----------------------------------------------------

/// The pair the API exists for: a destination with no tensor to bind derives *the same* spec a
/// bound one does. If these ever diverge, a fused store walks a different tile than the unfused
/// kernel it replaces, which is the whole thing `build_spec` is a shared derivation to prevent.
#[test]
fn spec_derives_what_a_bound_operand_derives() {
    let client = test_cubecl::test_device().client();
    // k = 18 overhangs its leaf (4), so the derivation has a check to arm and something to say.
    let launch = {
        let (space, levels) = batched_space(1, 1, 64, 64, 18);
        implied(&client, Partitioning::new(space, levels), Form::Dynamic)
    };
    let geometry = Geometry::new(&[(64, 18), (18, 1)]);

    let bound = launch
        .arg(binding(&client, geometry.shape()), f32::elem_type_native())
        .dimensions(&[M, K])
        .with_vector_value_count(1)
        .build()
        .unwrap();
    let derived = launch
        .unbound(&geometry)
        .dimensions(&[M, K])
        .with_vector_value_count(1)
        .build_spec()
        .unwrap();

    // The spec alone: `vector_size` is the argument echoed back by both, so comparing the two
    // would compare `1` with `1` and pass however far apart the derivations drifted.
    assert_eq!(&derived.spec, bound.spec());
}

/// A bound operand tunes the same knobs an unbound one does, so what comes back is the builder,
/// not a finished spec. A fused operand that knows its bounds better than the concrete overhang
/// states it *on* the derivation; a spec hand-built beside it is the drift `build_spec` removes.
#[test]
fn spec_tunes_what_a_bound_operand_tunes() {
    let client = test_cubecl::test_device().client();
    // k = 18 overhangs its leaf (4), so the derivation arms a check there is something to disarm.
    let launch = {
        let (space, levels) = batched_space(1, 1, 64, 64, 18);
        implied(&client, Partitioning::new(space, levels), Form::Dynamic)
    };
    let geometry = Geometry::new(&[(64, 18), (18, 1)]);

    let derived = launch
        .unbound(&geometry)
        .dimensions(&[M, K])
        .with_vector_value_count(1)
        .build_spec()
        .unwrap();
    assert!(derived.spec.is_checked());

    let tuned = launch
        .unbound(&geometry)
        .dimensions(&[M, K])
        .with_vector_value_count(1)
        .boundary(BoundaryPolicy::Unchecked)
        .build_spec()
        .unwrap();
    assert!(!tuned.spec.is_checked());
}

/// The geometry comes back with the spec, because that is the pair [`Tile::of_sink`] takes and
/// re-deriving it at the call site is the drift `build_spec` removes. No batch dimensions are
/// stated, so nothing is dropped, yet the caller reads the settled pair rather than trusting the
/// stated one.
///
/// See [`spec_settles_a_broadcast_batch_axis_away`] for the case where the two differ.
#[test]
fn spec_returns_the_geometry_it_settled_on() {
    let client = test_cubecl::test_device().client();
    let launch = {
        let (space, levels) = batched_space(1, 1, 64, 64, 16);
        implied(&client, Partitioning::new(space, levels), Form::Dynamic)
    };

    let derived = launch
        .unbound(&Geometry::new(&[(64, 16), (16, 1)]))
        .dimensions(&[M, K])
        .with_vector_value_count(1)
        .build_spec()
        .unwrap();

    assert_eq!(derived.geometry.shape(), [64, 16]);
    assert_eq!(derived.geometry.strides(), [16, 1]);
    assert_eq!(
        derived.spec.projection().physical_rank(),
        derived.geometry.rank()
    );
}

/// A broadcast batch axis is dropped from the geometry that comes back, which is the case the
/// stated and the settled pair actually part company over.
///
/// [`batches`](crate::launch::Arg::batches) right-aligns above the operand's own
/// dimensions as for a bound operand, and a size-one batch axis drops out. A caller handing
/// [`Tile::of_sink`] the *stated* geometry would address a rank the projection lost; the settled
/// one is returned.
#[test]
fn spec_settles_a_broadcast_batch_axis_away() {
    let client = test_cubecl::test_device().client();
    let launch = {
        let (space, levels) = batched_space(4, 3, 64, 64, 16);
        implied(&client, Partitioning::new(space, levels), Form::Dynamic)
    };

    // Three axes stated, the leading one broadcast over B1.
    let derived = launch
        .unbound(&Geometry::new(&[(1, 1024), (64, 16), (16, 1)]))
        .dimensions(&[M, K])
        .batches(&[B0, B1])
        .with_vector_value_count(1)
        .build_spec()
        .unwrap();

    assert!(!derived.spec.dimensions().contains(&B1));
    assert_eq!(derived.geometry.shape(), [64, 16]);
    assert_eq!(derived.geometry.strides(), [16, 1]);
    assert_eq!(
        derived.spec.projection().physical_rank(),
        derived.geometry.rank()
    );
}

#[test]
fn stride_order_vectorizes_the_varying_dimension_of_a_broadcast_view() {
    let client = test_cubecl::test_device().client();
    let space = Space::new(&[(K, 2), (N, 3)]);
    let launcher = uncut(&client, &space, &space);
    launcher
        .unbound(&Geometry::new(&[(2, 1), (3, 0)]))
        .dimensions(&[K, N])
        .in_stride_order()
        .with_vector_value_count(2)
        .build_spec()
        .expect("the binding should serve a pair along K");
}

// ---- Arg::gathered -------------------------------------------

/// The mapping reaches the spec as given: the buffer keeps its two axes and the tile spans the
/// three dimensions, in the projection's own order.
#[test]
fn arg_gathered_states_its_own_mapping() {
    let client = test_cubecl::test_device().client();
    let launch = {
        let (space, levels) = batched_space(1, 1, 64, 64, 16);
        implied(
            &client,
            Partitioning::new(space, levels),
            Form::DynamicAlong(&[N]),
        )
    };

    let input = launch
        .arg(binding(&client, &[79, 64]), f32::elem_type_native())
        .gathered(window(1, 1, 0))
        .build()
        .unwrap();

    assert_eq!(input.spec().dimensions(), &[M, K, N]);
    assert_eq!(input.spec().projection(), &window(1, 1, 0));
    assert_eq!(input.spec().projection().physical_rank(), 2);
    // Nothing overhangs and the origin cannot go negative, so the gather stays unchecked.
    assert!(input.spec().boundary_modes().is_empty());
}

/// An overhanging dimension arms the check through the affine map just as it does through a label:
/// the tap dimension `K` is one of the two the gathered axis is addressed by.
#[test]
fn arg_gathered_derives_check_from_overhang() {
    let client = test_cubecl::test_device().client();
    // k = 18 overhangs its leaf (4).
    let launch = {
        let (space, levels) = batched_space(1, 1, 64, 64, 18);
        implied(
            &client,
            Partitioning::new(space, levels),
            Form::DynamicAlong(&[N]),
        )
    };

    let input = launch
        .arg(binding(&client, &[81, 64]), f32::elem_type_native())
        .gathered(window(1, 1, 0))
        .build()
        .unwrap();
    // The gathered coordinate takes the mask; N is its own coordinate and divides, so it is
    // settled whatever the gather does.
    assert_eq!(input.spec().boundary_modes(), &[Some(Boundary::Zero), None]);

    // An explicit override still wins over the derivation.
    let forced = launch
        .arg(binding(&client, &[81, 64]), f32::elem_type_native())
        .gathered(window(1, 1, 0))
        .boundary(BoundaryPolicy::Unchecked)
        .build()
        .unwrap();
    assert!(forced.spec().boundary_modes().is_empty());
}

/// A padded window reads before the buffer's start whatever the tiling divides, so the derivation
/// arms on the offset's sign alone. A forward shift cannot underflow and stays unchecked.
#[test]
fn arg_gathered_derives_check_from_underflow() {
    let client = test_cubecl::test_device().client();
    let launch = {
        let (space, levels) = batched_space(1, 1, 64, 64, 16);
        implied(
            &client,
            Partitioning::new(space, levels),
            Form::DynamicAlong(&[N]),
        )
    };

    let padded = launch
        .arg(binding(&client, &[64, 64]), f32::elem_type_native())
        .gathered(window(1, 1, -1))
        .build()
        .unwrap();
    assert_eq!(
        padded.spec().boundary_modes(),
        &[Some(Boundary::Zero), None]
    );

    // A runtime offset's sign is unknown at launch, so it arms the guard conservatively.
    let dynamic = launch
        .arg(binding(&client, &[64, 64]), f32::elem_type_native())
        .gathered(window(1, 1, Offset::Dynamic))
        .build()
        .unwrap();
    assert_eq!(
        dynamic.spec().boundary_modes(),
        &[Some(Boundary::Zero), None]
    );

    let shifted = launch
        .arg(binding(&client, &[96, 64]), f32::elem_type_native())
        .gathered(window(1, 1, 1))
        .build()
        .unwrap();
    assert!(shifted.spec().boundary_modes().is_empty());
}

/// A dimension sharing its axis with another has no extent of its own to read back here, but the
/// operand may ride it [`Dynamic`] anyway: whoever maps it identically states its size when the op
/// walks it. The builder sees one operand; `witnessed_space` flags an unanswered dimension at
/// expansion.
#[test]
fn arg_gathered_dynamic_dimension_is_accepted() {
    let client = test_cubecl::test_device().client();
    // `K` shares the gathered axis with `M`, so neither reads an extent off *this* operand.
    let launch = {
        let (space, levels) = batched_space(1, 1, 64, 64, 16);
        implied(
            &client,
            Partitioning::new(space, levels),
            Form::DynamicAlong(&[N, K]),
        )
    };
    let _ = launch
        .arg(binding(&client, &[79, 64]), f32::elem_type_native())
        .gathered(window(1, 1, 0))
        .build()
        .unwrap();
}

/// The dimension a gather does identity-map still reads its own extent, so it is free to stay
/// runtime alongside the two that share an axis.
#[test]
fn arg_gathered_identity_dimension_may_stay_dynamic() {
    let client = test_cubecl::test_device().client();
    let launch = {
        let (space, levels) = batched_space(1, 1, 64, 64, 16);
        implied(
            &client,
            Partitioning::new(space, levels),
            Form::DynamicAlong(&[N]),
        )
    };

    let input = launch
        .arg(binding(&client, &[79, 64]), f32::elem_type_native())
        .gathered(window(1, 1, 0))
        .build()
        .unwrap();
    assert_eq!(input.spec().dimensions(), &[M, K, N]);
    assert!(launch.partitioning().space().is_dynamic(N));
    assert!(!launch.partitioning().space().is_dynamic(M));
}

/// A runtime coefficient sizes its compacted window by its declared `max`, so the smem it stages
/// into holds every window the launch can then ask for.
#[test]
fn arg_gathered_dynamic_coefficient_stages_to_its_bound() {
    let client = test_cubecl::test_device().client();
    let staged = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, 64), (N, 64), (K, 16)]),
            crate::Levels::leaf(&[(M, 16), (N, 32)])
                .cubes(&[M, N])
                .build(),
        ),
        Form::DynamicAlong(&[N]),
    );
    let _ = staged
        .arg(binding(&client, &[79, 64]), f32::elem_type_native())
        .gathered(Projection::new(
            &[M, K, N],
            &[
                PhysicalAxisMap::scaled(&[
                    (M, Scale::Dynamic { max: 2 }),
                    (K, Scale::Dynamic { max: 3 }),
                ]),
                PhysicalAxisMap::of(N),
            ],
        ))
        .build()
        .unwrap();
}

/// A static rational projection stages uncompacted into shared memory.
#[test]
fn arg_gathered_rational_stages() {
    let client = test_cubecl::test_device().client();
    let staged = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, 64), (N, 64), (K, 16)]),
            crate::Levels::leaf(&[(M, 16), (N, 32)])
                .cubes(&[M, N])
                .build(),
        ),
        Form::DynamicAlong(&[N]),
    );
    let _ = staged
        .arg(binding(&client, &[79, 64]), f32::elem_type_native())
        .gathered(Projection::new(
            &[M, K, N],
            &[
                PhysicalAxisMap::affine(&[(M, 3), (K, 4)]).over(4),
                PhysicalAxisMap::of(N),
            ],
        ))
        .build()
        .unwrap();
}

/// A dynamic divisor stages against its `min`, the smallest divisor and so the widest window any
/// launch can ask for.
#[test]
fn arg_gathered_dynamic_divisor_stages_to_its_bound() {
    let client = test_cubecl::test_device().client();
    let staged = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, 64), (N, 64), (K, 16)]),
            crate::Levels::leaf(&[(M, 16), (N, 32)])
                .cubes(&[M, N])
                .build(),
        ),
        Form::DynamicAlong(&[N]),
    );
    let _ = staged
        .arg(binding(&client, &[79, 64]), f32::elem_type_native())
        .gathered(Projection::new(
            &[M, K, N],
            &[
                PhysicalAxisMap::affine(&[(M, 3), (K, 4)]).over(Divisor::Dynamic { min: 4 }),
                PhysicalAxisMap::of(N),
            ],
        ))
        .build()
        .unwrap();
}

/// The same shape with a divisor its coefficients cancel: `⌊(8m + 4k)/4⌋` steps like `2m + k`, so
/// `over` reduces it away and what reaches the stage is a plain strided gather, which compacts.
#[test]
fn arg_gathered_cancelling_divisor_stages() {
    let client = test_cubecl::test_device().client();
    let staged = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, 64), (N, 64), (K, 16)]),
            crate::Levels::leaf(&[(M, 16), (N, 32)])
                .cubes(&[M, N])
                .build(),
        ),
        Form::DynamicAlong(&[N]),
    );
    let projection = Projection::new(
        &[M, K, N],
        &[
            PhysicalAxisMap::affine(&[(M, 8), (K, 4)]).over(4),
            PhysicalAxisMap::of(N),
        ],
    );
    // Every coefficient divides by 4, so the division reduces away.
    assert_eq!(
        projection,
        Projection::new(
            &[M, K, N],
            &[
                PhysicalAxisMap::affine(&[(M, 2), (K, 1)]),
                PhysicalAxisMap::of(N)
            ],
        )
    );
    let _ = staged
        .arg(binding(&client, &[512, 64]), f32::elem_type_native())
        .gathered(projection)
        .build()
        .unwrap();
}

// ---- Launcher::vector_size -------------------------------------------------

#[test]
fn vector_size_picks_widest_qualifying_line() {
    let client = test_cubecl::test_device().client();
    // Everything divides: N's leaf edge is 32, both inner extents are 64.
    let launch = {
        let (space, levels) = batched_space(1, 1, 64, 64, 16);
        implied(&client, Partitioning::new(space, levels), Form::Dynamic)
    };
    // Off real bindings, not hand-written axes: the strides are the allocator's, so a pitched
    // one that padded a row is what the gate sees.
    let rhs = Geometry::from(&binding(&client, &[16, 64]));
    let out = Geometry::from(&binding(&client, &[64, 64]));

    let v = launch.vector_size(N, &[(&rhs, &[K, N]), (&out, &[M, N])], size_of::<f32>());
    // The gate passed, so the pick is the hardware's widest line fitting the leaf edge (32).
    let expected = client
        .io_optimized_vector_sizes(size_of::<f32>())
        .filter(|&v| 32 % v == 0)
        .max()
        .unwrap_or(1);
    assert_eq!(v, expected);
    assert_eq!(32 % v, 0);
    assert_eq!(64 % v, 0);
}

#[test]
fn vector_size_falls_back_to_scalar() {
    let client = test_cubecl::test_device().client();
    let launch = {
        let (space, levels) = batched_space(1, 1, 64, 64, 16);
        implied(&client, Partitioning::new(space, levels), Form::Dynamic)
    };
    let out = Geometry::from(&binding(&client, &[64, 64]));

    // An overhanging operand (k = 18 vs leaf 4) stays scalar: its masked accesses report
    // their length in lines and would wrongly clip.
    let overhang = {
        let (space, levels) = batched_space(1, 1, 64, 64, 18);
        implied(&client, Partitioning::new(space, levels), Form::Dynamic)
    };
    let rhs = Geometry::from(&binding(&client, &[18, 64]));
    assert_eq!(
        overhang.vector_size(N, &[(&rhs, &[K, N]), (&out, &[M, N])], size_of::<f32>()),
        1
    );

    // Col-major (innermost stride ≠ 1): lines wouldn't land on contiguous scalars.
    let col_major = Geometry::new(&[(16, 1), (64, 16)]);
    assert_eq!(
        launch.vector_size(
            N,
            &[(&col_major, &[K, N]), (&out, &[M, N])],
            size_of::<f32>()
        ),
        1
    );

    // An inner extent no width divides (63) blocks every line size.
    let odd = Geometry::from(&binding(&client, &[16, 63]));
    assert_eq!(
        launch.vector_size(N, &[(&odd, &[K, N])], size_of::<f32>()),
        1
    );
}

/// An overhanging innermost dimension is checked a line at a time against a bound counted in lines,
/// so a width dividing its extent is admitted: k = 18 overhangs its leaf, and its 2-wide lines lie
/// wholly before the edge or wholly past it.
#[test]
fn arg_checked_and_vectorized_at_a_width_dividing_the_extent_is_admitted() {
    let client = test_cubecl::test_device().client();
    let launch = {
        let (space, levels) = batched_space(1, 1, 64, 64, 18);
        implied(&client, Partitioning::new(space, levels), Form::Dynamic)
    };
    let admitted = launch
        .arg(binding(&client, &[64, 18]), f32::elem_type_native())
        .dimensions(&[M, K])
        .with_vector_value_count(2)
        .build()
        .err();
    assert!(admitted.is_none(), "{admitted:?}");
}

/// A contiguous axis the launch counts in blocks and a position inside one is in bounds as a single
/// dimension would be: where only the rows overhang, it takes lines wider than one and no mask, and
/// the rows take the mask.
#[test]
fn arg_vectorized_along_a_blocked_axis_with_overhanging_rows_succeeds() {
    let client = test_cubecl::test_device().client();
    const KB: Dimension = Dimension(3);
    const KI: Dimension = Dimension(4);
    // M = 3 overhangs its leaf (8); K = 4 blocks of 16, whole.
    let launch = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, 3), (KB, 4), (KI, 16)]),
            crate::Levels::leaf(&[(M, 8), (KB, 1), (KI, 16)])
                .walk_every(&[KB])
                .cubes(&[M])
                .build(),
        ),
        Form::Dynamic,
    );
    let blocked = Projection::new(
        &[M, KB, KI],
        &[
            PhysicalAxisMap::of(M),
            PhysicalAxisMap::disjoint(&[(KB, 16), (KI, 1)]),
        ],
    );
    let arg = launch
        .arg(binding(&client, &[3, 64]), f32::elem_type_native())
        .gathered(blocked)
        .with_vector_value_count(4)
        .build()
        .unwrap();
    assert_eq!(arg.spec().boundary_modes(), &[Some(Boundary::Zero), None]);
}

#[test]
fn arg_vectorized_with_outer_dimension_overhang_succeeds() {
    let client = test_cubecl::test_device().client();
    // M = 63 overhangs its leaf (8); N = 64 divides cleanly.
    let launch = {
        let (space, levels) = batched_space(1, 1, 63, 64, 16);
        implied(&client, Partitioning::new(space, levels), Form::Dynamic)
    };
    let arg = launch
        .arg(binding(&client, &[63, 64]), f32::elem_type_native())
        .dimensions(&[M, N])
        .with_vector_value_count(4)
        .build()
        .unwrap();
    assert!(arg.spec().is_checked());
    // M takes the mask, N carries the lines and needs none.
    assert_eq!(arg.spec().boundary_modes(), &[Some(Boundary::Zero), None]);
}

/// `checked(true)` states the mode, not the dimension list: the per-dimension derivation still
/// keeps it off the dimensions that cannot leave the buffer. Only `checked(false)` disarms
/// outright.
#[test]
fn arg_explicit_check_still_narrows_to_the_unsettled_dimensions() {
    let client = test_cubecl::test_device().client();
    // k = 18 overhangs its leaf (4); M divides, so no override can put a mask on it.
    let launch = {
        let (space, levels) = batched_space(1, 1, 64, 64, 18);
        implied(&client, Partitioning::new(space, levels), Form::Dynamic)
    };

    let forced = launch
        .arg(binding(&client, &[64, 18]), f32::elem_type_native())
        .dimensions(&[M, K])
        .boundary(BoundaryPolicy::Every(Boundary::Zero))
        .build()
        .unwrap();
    assert_eq!(
        forced.spec().boundary_modes(),
        &[None, Some(Boundary::Zero)]
    );
}

#[test]
fn arg_gathered_clamp_vectorized_exemption() {
    let client = test_cubecl::test_device().client();
    let launch = {
        let (space, levels) = batched_space(1, 1, 64, 64, 16);
        implied(
            &client,
            Partitioning::new(space, levels),
            Form::DynamicAlong(&[N]),
        )
    };
    // 3 dimensions [M, K, N] mapped over 2 coordinate dimensions:
    // Spatial (M, K) on coordinate 0 (clamped), channel N on coordinate 1 (vectorized & in-bounds).
    let input = launch
        .arg(binding(&client, &[79, 64]), f32::elem_type_native())
        .gathered(window(1, 1, 0))
        .with_vector_value_count(4)
        .boundary(BoundaryPolicy::Every(Boundary::Clamp))
        .build()
        .unwrap();

    assert_eq!(
        input.spec().boundary_modes(),
        &[Some(Boundary::Clamp), None]
    );
}

/// Stating no check where the launch checks an overhanging dimension keeps the launch's check.
#[test]
fn added_edges_keep_the_launch_checks() {
    let client = test_cubecl::test_device().client();
    let launch = overhanging_launch(&client, 12, 8);
    let bound = launch
        .arg(binding(&client, &[12, 8]), f32::elem_type_native())
        .dimensions(&[M, K])
        .build()
        .expect("an overhanging operand should bind checked");
    let kept = bound.spec().boundary_modes().to_vec();
    assert_eq!(kept, vec![Some(Boundary::Zero), None]);
    let bound = bound
        .with_boundaries(&[None, None])
        .expect("adding nothing should bind");
    assert_eq!(bound.spec().boundary_modes(), kept.as_slice());
}

/// A mode stated on a dimension the launch already checks replaces the launch's: the edge reads
/// what the caller states, a monoid's identity here, not the zero the launch put there.
#[test]
fn a_stated_edge_replaces_the_launch_check() {
    let client = test_cubecl::test_device().client();
    let launch = overhanging_launch(&client, 12, 8);
    let bound = launch
        .arg(binding(&client, &[12, 8]), f32::elem_type_native())
        .dimensions(&[M, K])
        .build()
        .expect("an overhanging operand should bind checked");
    let max = Some(Boundary::Identity(crate::Monoid::Max));
    let bound = bound
        .with_boundaries(&[max, None])
        .expect("a max's identity on the overhanging dimension should bind");
    assert_eq!(bound.spec().boundary_modes(), &[max, None]);
}

/// A mask replaced by another mask still checks whole lines.
#[test]
fn a_mask_replaced_by_a_mask_across_lines_binds() {
    let client = test_cubecl::test_device().client();
    let max = Some(Boundary::Identity(crate::Monoid::Max));
    let bound = lines_masked_along_k(&client)
        .with_boundaries(&[None, max])
        .expect("a mask in place of a mask should bind");
    assert_eq!(bound.spec().boundary_modes(), &[None, max]);
}
