//! The launches and bindings [`Launcher::new`], [`Arg::build`](super::Arg::build) and
//! [`TileTensorLaunch::indexed`](crate::TileTensorLaunch::indexed) decline, on the test device.

extern crate cubecl as test_cubecl;

use cubecl::ir::{ElemType, OpaqueType};
use cubecl::prelude::*;
use cubecl::quant::scheme::QuantValue;
use cubecl::zspace::Tiling;

use crate::launch::test_launches::*;
use crate::launch::{BoundaryPolicy, Decline, Delivery, Grid};
use crate::{
    Boundary, Dimension, Geometry, Launcher, Levels, Monoid, Partitioning, Projection, Space,
    kind::Field,
    layout::{LineMisfit, PhysicalAxisMap, StorageLevels, TileMisfit},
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
        .vectorized_at_width(4)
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
        .vectorized_at_width(4)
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
        .vectorized_at_width(4)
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
        .vectorized_at_width(2)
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
        .vectorized_at_width(4)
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
        .vectorized_at_width(1)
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
        .vectorized_at_width(2)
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
        .vectorized_at_width(4)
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

/// The two roles meet on a barrier and nowhere else, so a device without one is told so by name
/// rather than handed two loops with no rendezvous between them.
#[test]
fn a_device_without_barriers_refuses_a_walk_filled_by_planes_of_its_own() {
    let (m, n, k, tile) = (8usize, 8usize, 16usize, 4usize);
    let client = test_cubecl::test_device().client();
    let partitioning = Partitioning::new(
        Space::new(&[(M, m), (N, n), (K, k)]),
        Levels::leaf(&[(M, tile), (N, tile), (K, tile)])
            .walk(&[(M, m / tile), (N, n / tile), (K, 1)])
            .walk_every(&[M, N, K])
            .filled_by(1)
            .build(),
    );
    let concrete = partitioning.space().clone();
    let launched = Launcher::new(&client, partitioning, &concrete, Grid::FromLevels);
    let barriers = client
        .properties()
        .features
        .types
        .opaque
        .contains(&OpaqueType::Barrier);
    match barriers {
        true => assert!(launched.is_ok()),
        false => assert!(matches!(
            launched.err(),
            Some(Decline::FillersWithoutBarriers { fillers: 1 })
        )),
    }
}

/// A dimension spanning several axes stated out of the order of its innermost axes is refused:
/// its coordinates and its line would disagree.
#[test]
fn dimensions_out_of_axis_order_are_refused() {
    let client = test_cubecl::test_device().client();
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(B0, 24), (K, 5)]),
            Levels::leaf(&[(K, 1), (B0, 4)])
                .walk_every(&[K, B0])
                .build(),
        ),
        Form::Static,
    );
    let refused = launcher
        .arg(binding(&client, &[3, 5, 8]), f32::elem_type_native())
        .gathered(Projection::tiled(&[B0, K], &[(B0, 0), (K, 0), (B0, 1)]))
        .vectorized_at_width(4)
        .build()
        .err();
    assert!(
        matches!(refused, Some(Decline::DimensionsOutOfAxisOrder { .. })),
        "{refused:?}"
    );
}

/// Four values of `K` are two pieces of two, and what lies beside the first is the other half of
/// the rows: no load of four holds them.
#[test]
fn a_vector_across_the_pieces_is_declined() {
    const ROWS: usize = 48;
    const COLUMNS: usize = 80;
    let client = test_cubecl::test_device().client();
    let space = Space::new(&[(M, ROWS), (K, COLUMNS)]);
    let launch = uncut(&client, &space, &space);
    let mut pieces = binding(&client, &[ROWS / 16, COLUMNS / 16, 8, 4, 2, 2, 2]);
    pieces.tiling = Tiling::from_physical_dims(&[&[0, 5, 2][..], &[1, 4, 3, 6]])
        .expect("each dim should be one piece");
    let declined = launch
        .arg(pieces, f32::elem_type_native())
        .dimensions(&[M, K])
        .vectorized_at_width(4)
        .build()
        .err();
    assert_eq!(
        declined,
        Some(Decline::WidthNotServed {
            width: 4,
            why: LineMisfit::Tile(TileMisfit::RunsOut { wanted: K }),
        })
    );
}

/// Operands stored as NVFP4 tile order lays them, read inside their storage tiles by a launch
/// that reaches past them.
mod inside_storage_tiles {
    use super::*;
    use crate::space::{CubeOrder, PlaneOrder};

    /// Columns of the operand, its outermost dimension.
    const COLUMN: Dimension = Dimension(0);
    /// The blocks of `K`.
    const KB: Dimension = Dimension(1);
    /// The values within a block of `K`.
    const KI: Dimension = Dimension(2);
    /// Values in a block of `K`.
    const BLOCK: usize = 16;
    /// Columns side by side in one storage tile.
    const TILE_COLUMNS: usize = 8;
    /// Columns a plane's window spans, two storage tiles side by side.
    const PLANE_COLUMNS: usize = 2 * TILE_COLUMNS;

    /// The units of a plane in rows of `PLANE_COLUMNS` columns, `None` where the plane does not
    /// split into such rows.
    fn units_down_k(client: &Client) -> Option<usize> {
        let plane = client.properties().hardware.plane_size_max as usize;
        plane
            .is_multiple_of(PLANE_COLUMNS)
            .then_some(plane / PLANE_COLUMNS)
    }

    /// An operand over `cols` columns and `blocks` blocks of `K`, stored in NVFP4 tile order.
    fn stored(client: &Client, cols: usize, blocks: usize) -> TensorBinding {
        let geometry = StorageLevels::new(&[(KI, 8)])
            .tile(&[(KI, BLOCK / 8), (KB, 4), (COLUMN, TILE_COLUMNS)])
            .grid(&[KI, KB, COLUMN])
            .physical(&[(COLUMN, cols), (KB, blocks), (KI, BLOCK)])
            .unwrap();
        let mut tiled = binding(client, geometry.shape());
        tiled.strides = geometry.strides().into();
        tiled.tiling = geometry.tiling();
        tiled
    }

    /// The operand one plane's columns wide under a launch of planes two a cube along `COLUMN`:
    /// the launch overhangs `COLUMN`, and the units' level is the storage tile's, where a window
    /// is read as one unmasked run. The binding is refused rather than expanded into a kernel that
    /// would read the storage tiles past the operand's end.
    #[test]
    fn an_overhanging_launch_refuses_an_operand_read_inside_its_storage_tile() {
        let client = test_cubecl::test_device().client();
        let Some(units_down_k) = units_down_k(&client) else {
            eprintln!("skipped: the plane does not split into rows of {PLANE_COLUMNS} columns");
            return;
        };
        let (cols, blocks) = (PLANE_COLUMNS, 4 * units_down_k);
        let launcher = implied(
            &client,
            Partitioning::new(
                Space::new(&[(COLUMN, cols), (KB, blocks), (KI, BLOCK)]),
                Levels::leaf(&[(COLUMN, 1), (KB, 4), (KI, BLOCK)])
                    .units(&[(COLUMN, PLANE_COLUMNS), (KB, units_down_k)])
                    .interleaved(KB)
                    .walk_every(&[KB])
                    .planes(&[(COLUMN, 2)])
                    .cubes(&[COLUMN])
                    .build(),
            ),
            Form::Static,
        );

        let refused = launcher
            .arg(stored(&client, cols, blocks), f32::elem_type_native())
            .dimensions(&[COLUMN, KB, KI])
            .build();

        assert_eq!(
            refused.map(|_| ()),
            Err(Decline::CheckedInsideStorageTile { level: 3 })
        );
    }

    /// The same operand, its planes spanning the launch in cubes of two side by side along
    /// `COLUMN`: the plane's tile divides the extent, but the order starts the second plane of the
    /// cube past the last column, inside storage tiles the operand does not have. The binding is
    /// refused rather than expanded into a kernel that reads them as one unmasked run.
    #[test]
    fn a_launch_order_past_the_operand_refuses_an_operand_read_inside_its_storage_tile() {
        let client = test_cubecl::test_device().client();
        let Some(units_down_k) = units_down_k(&client) else {
            eprintln!("skipped: the plane does not split into rows of {PLANE_COLUMNS} columns");
            return;
        };
        let (cols, blocks) = (PLANE_COLUMNS, 4 * units_down_k);
        let launcher = implied(
            &client,
            Partitioning::new(
                Space::new(&[(COLUMN, cols), (KB, blocks), (KI, BLOCK)]),
                Levels::leaf(&[(COLUMN, 1), (KB, 4), (KI, BLOCK)])
                    .units(&[(COLUMN, PLANE_COLUMNS), (KB, units_down_k)])
                    .interleaved(KB)
                    .walk_every(&[KB])
                    .launch_planes(
                        &[COLUMN],
                        PlaneOrder::new(&[(COLUMN, 2)], CubeOrder::RowMajor),
                    )
                    .build(),
            ),
            Form::Static,
        );

        let refused = launcher
            .arg(stored(&client, cols, blocks), f32::elem_type_native())
            .dimensions(&[COLUMN, KB, KI])
            .build();

        assert!(
            matches!(refused, Err(Decline::CheckedInsideStorageTile { .. })),
            "{:?}",
            refused.map(|_| ())
        );
    }
}

/// A table's statement is checked where it is bound, on the caller's thread.
mod index_tables {
    use super::*;
    use crate::{Indexing, TileSpec, TileTensorLaunch};

    /// The expert each row is routed to, which the weights' table places.
    const EXPERT: Dimension = Dimension(3);
    const ROWS: usize = 4;
    const FEATURES: usize = 4;
    const EXPERTS: usize = 3;

    /// A buffer of `shape` read as `dtype` values over `dimensions`, one a line.
    fn operand(
        client: &Client,
        shape: &[usize],
        dtype: ElemType,
        dimensions: &[Dimension],
    ) -> TileTensorLaunch {
        TileTensorLaunch::new(
            binding(client, shape).into_tensor_arg(),
            dtype,
            1,
            TileSpec::direct(dimensions),
        )
    }

    /// The weights, read four values a line along `N`.
    fn weights(client: &Client) -> TileTensorLaunch {
        TileTensorLaunch::new(
            binding(client, &[EXPERTS, FEATURES, FEATURES]).into_tensor_arg(),
            f32::elem_type_native(),
            FEATURES,
            TileSpec::direct(&[EXPERT, K, N]),
        )
    }

    /// What the weights decline a `table` placing `indexing` with.
    fn decline(table: TileTensorLaunch, indexing: Indexing) -> Decline {
        let client = test_cubecl::test_device().client();
        match weights(&client).indexed(table, indexing) {
            Ok(_) => panic!("the statement was taken"),
            Err(decline) => decline,
        }
    }

    #[test]
    fn a_table_of_floats() {
        let client = test_cubecl::test_device().client();
        let floats = operand(&client, &[ROWS], f32::elem_type_native(), &[M]);
        assert_eq!(
            decline(floats, Indexing::Coordinate(EXPERT)),
            Decline::IndexTableNotU32
        );
    }

    #[test]
    fn a_table_of_more_axes_than_keys() {
        let client = test_cubecl::test_device().client();
        let two_axes = operand(&client, &[2, 2], u32::elem_type_native(), &[M]);
        assert_eq!(
            decline(two_axes, Indexing::Coordinate(EXPERT)),
            Decline::IndexTableRank { keys: 1, rank: 2 }
        );
    }

    /// The weights read four values a line along `N`: a coordinate there would split a line.
    #[test]
    fn an_entry_placing_the_innermost_dimension_read_in_lines() {
        let client = test_cubecl::test_device().client();
        let routes = operand(&client, &[ROWS], u32::elem_type_native(), &[M]);
        assert_eq!(
            decline(routes, Indexing::Coordinate(N)),
            Decline::IndexAlongALine(N)
        );
    }

    #[test]
    fn an_entry_placing_a_dimension_the_operand_does_not_span() {
        let client = test_cubecl::test_device().client();
        let routes = operand(&client, &[ROWS], u32::elem_type_native(), &[M]);
        assert_eq!(
            decline(routes, Indexing::Coordinate(M)),
            Decline::IndexOfADimensionNotSpanned(M)
        );
    }

    #[test]
    fn a_run_keyed_by_two_dimensions() {
        let client = test_cubecl::test_device().client();
        let ends = operand(&client, &[2, 2], u32::elem_type_native(), &[M, N]);
        assert_eq!(
            decline(ends, Indexing::Run(EXPERT)),
            Decline::RunKeyedByMany(2)
        );
    }

    /// A pool of pages a page table places, over its sequences `B`, positions `S` and features
    /// `F`.
    mod paged {
        use super::*;
        use crate::launch::Bound;

        const B: Dimension = Dimension(0);
        const S: Dimension = Dimension(1);
        const F: Dimension = Dimension(2);
        const SEQUENCES: usize = 3;
        const PAGES_EACH: usize = 3;
        const POOL: usize = 7;
        const READ_BLOCK: usize = 4;

        /// A launch reading each sequence's positions `READ_BLOCK` at a time.
        fn launcher(client: &Client) -> Launcher {
            implied(
                client,
                Partitioning::new(
                    Space::new(&[(B, SEQUENCES), (S, PAGES_EACH * 3), (F, 4)]),
                    Levels::leaf(&[(B, 1), (S, READ_BLOCK)])
                        .walk_every(&[S])
                        .walk_every(&[B])
                        .build(),
                ),
                Form::Static,
            )
        }

        /// What a pool bound as `bound` declines a table keyed by `keys` placing the sequence
        /// they name first with.
        fn placed(
            client: &Client,
            bound: Result<Bound, Decline>,
            (sequence, position): (Dimension, Dimension),
        ) -> Option<Decline> {
            let table = operand(
                client,
                &[SEQUENCES, PAGES_EACH],
                u32::elem_type_native(),
                &[sequence, position],
            );
            bound
                .and_then(|pool| pool.arg().indexed(table, Indexing::Coordinate(sequence)))
                .err()
        }

        /// What a pool of `shape` over `dimensions`, read `width` values a line, declines a table
        /// keyed by `keys` with.
        fn decline(
            shape: &[usize],
            dimensions: &[Dimension],
            keys: (Dimension, Dimension),
            width: usize,
        ) -> Option<Decline> {
            let client = test_cubecl::test_device().client();
            let pool = launcher(&client)
                .arg(binding(&client, shape), f32::elem_type_native())
                .dimensions(dimensions)
                .vectorized_at_width(width)
                .build();
            placed(&client, pool, keys)
        }

        #[test]
        fn a_table_of_another_rank_than_its_keys_is_refused() {
            let client = test_cubecl::test_device().client();
            let flat = operand(
                &client,
                &[SEQUENCES * PAGES_EACH],
                u32::elem_type_native(),
                &[B, S],
            );
            let refused = launcher(&client)
                .arg(binding(&client, &[POOL, 3, 4]), f32::elem_type_native())
                .dimensions(&[B, S, F])
                .build()
                .and_then(|pool| pool.arg().indexed(flat, Indexing::Coordinate(B)))
                .err();
            assert_eq!(refused, Some(Decline::IndexTableRank { keys: 2, rank: 1 }));
        }

        #[test]
        fn one_axis_for_both_keys_is_refused() {
            assert_eq!(
                decline(&[POOL, 3, 4], &[B, S, F], (S, S), 1),
                Some(Decline::PagingOfOneAxis(S))
            );
        }

        #[test]
        fn pages_along_the_innermost_axis_are_refused() {
            assert_eq!(
                decline(&[POOL, 3, 4], &[S, F, B], (B, S), 1),
                Some(Decline::PagesAlongALine(B))
            );
        }

        #[test]
        fn a_pool_of_no_pages_is_refused() {
            assert_eq!(
                decline(&[0, 3, 4], &[B, S, F], (B, S), 1),
                Some(Decline::PagingOfAnEmptyPool)
            );
        }
    }
}
