//! The bindings [`Arg::build`](super::Arg::build) declines, on the test device.

extern crate cubecl as test_cubecl;

use cubecl::prelude::*;
use cubecl::zspace::Tiling;

use crate::launch::{Decline, Delivery, Grid};
use crate::{Dimension, Launcher, Partitioning, Space};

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
