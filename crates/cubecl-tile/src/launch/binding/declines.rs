//! The bindings [`Arg::build`](super::Arg::build) declines, on the test device.

extern crate cubecl as test_cubecl;

use cubecl::prelude::*;
use cubecl::zspace::Tiling;

use crate::launch::{Decline, Delivery, Grid};
use crate::{Boundary, Dimension, Launcher, Levels, Partitioning, Space};

const M: Dimension = Dimension(0);
const K: Dimension = Dimension(1);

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

/// A row-major `f32` buffer of `shape`.
fn binding(client: &Client, shape: &[usize]) -> TensorBinding {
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
