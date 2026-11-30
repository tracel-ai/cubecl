//! The bindings [`Arg::build`](super::Arg::build) declines, on the test device.

extern crate cubecl as test_cubecl;

use cubecl::prelude::*;
use cubecl::quant::scheme::QuantValue;
use cubecl::zspace::Tiling;

use crate::launch::test_launches::*;
use crate::launch::{BoundaryPolicy, Decline, Delivery, Grid};
use crate::{
    Boundary, Geometry, Launcher, Levels, Monoid, Partitioning, Projection, Space, kind::Field,
    layout::PhysicalAxisMap,
};

/// A launch over `m × k` cut by no level, one unit in one cube.
fn launch(client: &Client, m: usize, k: usize) -> Launcher {
    let space = Space::new(&[(M, m), (K, k)]);
    Launcher::new(
        client,
        Partitioning::new(space.clone(), Vec::new()),
        &space,
        Grid::Stated {
            cube_count: CubeCount::new_single(),
            cube_dim: CubeDim::new_single(),
        },
    )
    .expect("one unit in one cube should launch")
}

/// A launch over `m × k` whose leaves of 8 by 8 overhang `m` where 8 does not divide it.
fn overhanging_launch(client: &Client, m: usize, k: usize) -> Launcher {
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

/// A buffer of fewer axes than it labels has no axes to order by stride: the binding declines
/// rather than reading the labels off axes it does not have.
#[test]
fn stride_order_over_fewer_axes_than_labels_declines() {
    let client = test_cubecl::test_device().client();
    let launch = launch(&client, 8, 8);
    let declined = launch
        .arg(binding(&client, &[8]), f32::elem_type_native())
        .dimensions(&[M, K])
        .in_stride_order()
        .build()
        .err();
    assert_eq!(
        declined,
        Some(Decline::RankBelowLabels { rank: 1, block: 2 })
    );
}

/// A tensor is moved by its units; a delivery that moves a tensor map's box declines.
#[test]
fn a_tensor_moved_as_a_tensor_map_declines() {
    let client = test_cubecl::test_device().client();
    let launch = launch(&client, 8, 8);
    let declined = launch
        .arg(binding(&client, &[8, 8]), f32::elem_type_native())
        .dimensions(&[M, K])
        .delivery(Delivery::Tma)
        .build()
        .err();
    assert_eq!(
        declined,
        Some(Decline::TensorMovedAsTensorMap(Delivery::Tma))
    );
}

/// A check added on the innermost dimension of an operand served in lines could cut a line,
/// which a launch cannot check: it declines.
#[test]
fn an_edge_added_across_lines_declines() {
    let client = test_cubecl::test_device().client();
    let launch = launch(&client, 8, 8);
    let bound = launch
        .arg(binding(&client, &[8, 8]), f32::elem_type_native())
        .dimensions(&[M, K])
        .vectorize(4)
        .build()
        .expect("an unchecked operand should bind");
    let declined = bound.with_boundaries(&[None, Some(Boundary::Zero)]).err();
    assert_eq!(declined, Some(Decline::UncheckableVectorEdge));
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

/// A statement of a mode for each of fewer dimensions than the operand has is no statement of its
/// edges.
#[test]
#[should_panic(expected = "Bound::with_boundaries: 1 modes stated")]
fn restated_edges_name_every_coordinate_dimension() {
    let client = test_cubecl::test_device().client();
    let launch = launch(&client, 8, 8);
    let bound = launch
        .arg(binding(&client, &[8, 8]), f32::elem_type_native())
        .dimensions(&[M, K])
        .vectorize(4)
        .build()
        .expect("an unchecked operand should bind");
    let _ = bound.with_boundaries(&[Some(Boundary::Zero)]);
}

/// An operand over `8 × 12` in lines of 4 whose leaves overhang `k`: the launch masks the
/// innermost dimension with zero, which whole lines check.
fn lines_masked_along_k(client: &Client) -> super::Bound {
    let launch = overhanging_launch(client, 8, 12);
    let bound = launch
        .arg(binding(client, &[8, 12]), f32::elem_type_native())
        .dimensions(&[M, K])
        .vectorize(4)
        .build()
        .expect("an operand whose lines lie wholly on either side of the edge should bind");
    assert_eq!(bound.spec().boundary_modes(), &[None, Some(Boundary::Zero)]);
    bound
}

/// A clamp moves each value of a line onto the edge, so turning the innermost mask of an operand
/// served in lines into one could cut a line: it declines.
#[test]
fn a_mask_turned_into_a_clamp_across_lines_declines() {
    let client = test_cubecl::test_device().client();
    let declined = lines_masked_along_k(&client)
        .with_boundaries(&[None, Some(Boundary::Clamp)])
        .err();
    assert_eq!(declined, Some(Decline::UncheckableVectorEdge));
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

/// An identity stated beside the zero the launch put on another dimension would read two values
/// past the edges, which one masked read cannot: it declines.
#[test]
fn a_restated_edge_that_fills_otherwise_declines() {
    let client = test_cubecl::test_device().client();
    let launch = overhanging_launch(&client, 12, 8);
    let bound = launch
        .arg(binding(&client, &[12, 8]), f32::elem_type_native())
        .dimensions(&[M, K])
        .build()
        .expect("an overhanging operand should bind checked");
    let max = Some(Boundary::Identity(crate::Monoid::Max));
    let declined = bound.with_boundaries(&[None, max]).err();
    assert_eq!(declined, Some(Decline::MixedEdgeFills));
}

/// An edge that reads a monoid's identity declines through an engine that copies memory to
/// memory, which writes zero past the edge.
#[test]
fn an_identity_edge_through_a_copy_engine_declines() {
    let client = test_cubecl::test_device().client();
    let launch = overhanging_m(&client);
    for delivery in [Delivery::AsyncPerUnit, Delivery::Tma] {
        let refused = launch
            .arg(binding(&client, &[18, 64]), f32::elem_type_native())
            .dimensions(&[M, K])
            .boundary(BoundaryPolicy::Every(Boundary::Identity(Monoid::Max)))
            .delivery(delivery)
            .build()
            .err();
        assert_eq!(refused, Some(Decline::IdentityEdgePastDelivery(delivery)));
    }
}

/// An edge that reads a monoid's identity declines over packed words, which no one value's
/// identity fills.
#[test]
fn an_identity_edge_over_packed_values_declines() {
    let client = test_cubecl::test_device().client();
    let refused = overhanging_m(&client)
        .arg(binding(&client, &[18, 8]), u32::elem_type_native())
        .dimensions(&[M, K])
        .boundary(BoundaryPolicy::Every(Boundary::Identity(Monoid::Max)))
        .packed(Field::from(QuantValue::E2M1))
        .build()
        .err();
    assert_eq!(refused, Some(Decline::IdentityEdgeOfPackedValues));
}

/// Why an `[M, K]` operand served in 2-wide lines declines under `policy`, `k` = 18 overhanging
/// its leaf, or `None` where it binds.
fn lines_over_overhanging_k(client: &Client, policy: BoundaryPolicy) -> Option<Decline> {
    let (space, levels) = batched_space(1, 1, 64, 64, 18);
    implied(client, Partitioning::new(space, levels), Form::Dynamic)
        .arg(binding(client, &[64, 18]), f32::elem_type_native())
        .dimensions(&[M, K])
        .boundary(policy)
        .vectorize(2)
        .build()
        .err()
}

/// A clamp moves each element to the edge, so it declines the overhanging lines a zeroing mask
/// admits.
#[test]
fn a_clamp_vectorized_over_an_overhang_declines() {
    let client = test_cubecl::test_device().client();
    assert_eq!(
        lines_over_overhanging_k(&client, BoundaryPolicy::Every(Boundary::Clamp)),
        Some(Decline::UncheckableVectorEdge)
    );
}

/// `AnyExtent` serves extents the width need not divide, so it declines the overhanging lines a
/// zeroing mask admits.
#[test]
fn any_extent_vectorized_over_an_overhang_declines() {
    let client = test_cubecl::test_device().client();
    assert_eq!(
        lines_over_overhanging_k(&client, BoundaryPolicy::AnyExtent(Boundary::Zero)),
        Some(Decline::UncheckableVectorEdge)
    );
}

/// A load that would cut a stored tile does not bind: four values are half a word.
#[test]
fn arg_refuses_a_load_that_cuts_a_stored_tile() {
    let client = test_cubecl::test_device().client();
    let launch = {
        let (space, levels) = batched_space(1, 1, 64, 64, 64);
        implied(&client, Partitioning::new(space, levels), Form::Dynamic)
    };
    let refused = launch
        .arg(nvfp4_shaped(&client), f32::elem_type_native())
        .dimensions(&[M, K])
        .vectorize(4)
        .build()
        .err();
    assert!(
        matches!(refused, Some(Decline::WidthNotServed { width: 4, .. })),
        "{refused:?}"
    );
}

/// The same operand under a launch whose `K`, 18, ends inside the last stored tile: the walk
/// overhangs `K` only into the tile's padding, and the operand is still checked, so it is refused
/// at the level whose tile is its block.
#[test]
fn arg_refuses_a_checked_operand_whose_block_is_a_level_tile() {
    let client = test_cubecl::test_device().client();
    let launch = {
        let (space, levels) = batched_space(3, 1, 64, 64, 18);
        implied(&client, Partitioning::new(space, levels), Form::Dynamic)
    };

    let mut tiled = binding(&client, &[3, 8, 5, 8, 4]);
    tiled.tiling = Tiling::new(&[1, 2, 2]).unwrap();
    let refused = launch
        .arg(tiled, f32::elem_type_native())
        .dimensions(&[M, K])
        .batches(&[B0, B1])
        .build();

    assert_eq!(
        refused.map(|_| ()),
        Err(Decline::CheckedInsideStorageTile { level: 2 })
    );
}

/// A leading broadcast axis is refused, not silently dropped. `geometry` labels the operand's own
/// dimensions and no batches are stated, so an axis past them has no dimension to belong to and the
/// derivation that *would* drop it never runs; the rank fails at launch, not as a misplaced store.
#[test]
fn spec_refuses_an_axis_it_cannot_label() {
    let client = test_cubecl::test_device().client();
    let launch = {
        let (space, levels) = batched_space(1, 1, 64, 64, 16);
        implied(&client, Partitioning::new(space, levels), Form::Dynamic)
    };

    let refused = launch
        .unbound(&Geometry::new(&[(1, 1024), (64, 16), (16, 1)]))
        .dimensions(&[M, K])
        .vectorize(1)
        .build_spec()
        .err();
    assert!(
        matches!(
            refused,
            Some(Decline::UnlabelledBatchAxes { dimensions: 0, .. })
        ),
        "{refused:?}"
    );
}

/// A width the operand cannot be served in is refused where it is stated, not left to truncate.
///
/// The kernel re-expresses the geometry in lines, a coarser stride becoming `stride / v`. A `v`
/// that does not divide it addresses a fraction of the operand: in bounds, no fault, wrong numbers.
/// `Launcher::vector_size` derives a dividing width for a bound operand; a stated one has none.
#[test]
fn spec_refuses_a_width_the_geometry_cannot_serve() {
    let client = test_cubecl::test_device().client();
    let launch = {
        let (space, levels) = batched_space(1, 1, 64, 64, 16);
        implied(&client, Partitioning::new(space, levels), Form::Dynamic)
    };

    // Row stride 17: an odd number of scalars, so no whole number of 2-wide lines steps a row.
    let refused = launch
        .unbound(&Geometry::new(&[(64, 17), (16, 1)]))
        .dimensions(&[M, K])
        .vectorize(2)
        .build_spec()
        .err();
    assert!(
        matches!(refused, Some(Decline::WidthNotServed { width: 2, .. })),
        "{refused:?}"
    );
}

/// One map per buffer axis: a mapping that addresses fewer axes than the operand has would read
/// every coarser stride as if it were the operand's own.
#[test]
fn arg_gathered_rank_mismatch_is_refused() {
    let client = test_cubecl::test_device().client();
    let launch = {
        let (space, levels) = batched_space(1, 1, 64, 64, 16);
        implied(
            &client,
            Partitioning::new(space, levels),
            Form::DynamicAlong(&[N]),
        )
    };
    let refused = launch
        .arg(binding(&client, &[4, 79, 64]), f32::elem_type_native())
        .gathered(window(1, 1, 0))
        .build()
        .err();
    assert!(
        matches!(
            refused,
            Some(Decline::GatherRankMismatch { mapped: 2, rank: 3 })
        ),
        "{refused:?}"
    );
}

/// The gather contract runs on the caller's thread now that the builder knows the served width:
/// the innermost axis is addressed in lines, so it must be one dimension at coefficient 1.
#[test]
fn arg_gathered_validates_the_innermost_axis() {
    let client = test_cubecl::test_device().client();
    let launch = {
        let (space, levels) = batched_space(1, 1, 64, 64, 16);
        implied(
            &client,
            Partitioning::new(space, levels),
            Form::DynamicAlong(&[M]),
        )
    };
    let refused = launch
        .arg(binding(&client, &[64, 79]), f32::elem_type_native())
        .gathered(Projection::new(
            &[M, K, N],
            &[
                PhysicalAxisMap::of(M),
                PhysicalAxisMap::affine(&[(N, 1), (K, 2)]),
            ],
        ))
        .vectorize(4)
        .boundary(BoundaryPolicy::Unchecked)
        .build()
        .err();
    assert!(
        matches!(refused, Some(Decline::GatherInnermostNotInLines)),
        "{refused:?}"
    );
}

#[test]
fn arg_more_batch_dims_than_dimensions_is_refused() {
    let client = test_cubecl::test_device().client();
    let launch = {
        let (space, levels) = batched_space(4, 3, 64, 64, 16);
        implied(&client, Partitioning::new(space, levels), Form::Dynamic)
    };
    let refused = launch
        .arg(binding(&client, &[4, 3, 64, 16]), f32::elem_type_native())
        .dimensions(&[M, K])
        .batches(&[B1])
        .build()
        .err();
    assert!(
        matches!(refused, Some(Decline::UnlabelledBatchAxes { .. })),
        "{refused:?}"
    );
}
