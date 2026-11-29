//! A matmul whose rhs and output lay their columns out under one [`DimensionSpread`]: each cube's
//! box of `N` reads short runs one pitch apart, and the product still lands on the cells the
//! spread names.

use crate::support::{HostData, HostDataType, TestInput};
use cubecl::{prelude::*, std::tensor::TensorHandle, zspace::shape};

use cubecl_tile::layout::DimensionSpread;
use cubecl_tile::*;

use super::matmul::matmul_smem_ring;
use super::{Form, implied};

const M: Dimension = Dimension(0);
const N: Dimension = Dimension(1);
const K: Dimension = Dimension(2);

/// `C = A·B` over row-major `m × k` and `k × n` operands, B's and C's columns laid out under
/// `spread`, read in lines `width` wide, each cube's box `spread.box_coordinates()` columns.
fn check_spread_matmul(m: usize, k: usize, spread: DimensionSpread, width: usize) {
    let n = spread.extent_coordinates;
    let client = cubecl::test_device().client();
    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, 4), (N, spread.run_coordinates), (K, 4)])
                .walk_every(&[M, K])
                .walk(&[(N, spread.run_count)])
                .cubes(&[N])
                .build(),
        ),
        Form::Static,
    );
    let lhs: Vec<f32> = (0..m * k).map(|i| (i % 13) as f32).collect();
    let rhs: Vec<f32> = (0..k * n).map(|i| (i % 7) as f32).collect();
    let mut spread_rhs = vec![0.0f32; k * n];
    for p in 0..k {
        for j in 0..n {
            spread_rhs[p * n + spread.physical_of_coordinate(j)] = rhs[p * n + j];
        }
    }
    let a = upload(&client, shape![m, k], lhs.clone());
    let b = upload(&client, shape![k, n], spread_rhs);
    let c = upload(&client, shape![m, n], vec![-1.0; m * n]);

    let bound = |handle: &TensorHandle, dimensions: &'static [Dimension], spread_it: bool| {
        let arg = launcher.arg(handle.clone().binding(), handle.dtype);
        let arg = match spread_it {
            true => arg.gathered(Projection::direct(dimensions).spread_along(&spread)),
            false => arg.dimensions(dimensions),
        };
        arg.vectorize(width)
            .build()
            .unwrap_or_else(|decline| panic!("spread matmul: {decline}"))
            .arg()
    };
    let (runs, steps) = match launcher.partitioning().levels().len() {
        2 => (None, launcher.partitioning().level(1)),
        depth => panic!("check_spread_matmul: the kernel walks two levels, not {depth}"),
    };
    matmul_smem_ring::launch(
        &client,
        launcher.cube_count(),
        launcher.cube_dim(),
        bound(&a, &[M, K], false),
        bound(&b, &[K, N], true),
        bound(&c, &[M, N], true),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        runs,
        steps,
        1,
    );

    let got = HostData::from_tensor_handle(&client, c, HostDataType::F32);
    for i in 0..m {
        for j in 0..n {
            let want: f32 = (0..k).map(|p| lhs[i * k + p] * rhs[p * n + j]).sum();
            let at = [i, spread.physical_of_coordinate(j)];
            assert_eq!(
                got.get_f32(&at),
                want,
                "{spread:?} at width {width}: column {j} of row {i}, stored at {at:?}"
            );
        }
    }
}

fn upload(client: &Client, shape: cubecl::zspace::Shape, data: Vec<f32>) -> TensorHandle {
    let (handle, _) = TestInput::builder(client.clone(), shape)
        .dtype(f32::elem_type_native())
        .custom(data)
        .generate_with_f32_host_data();
    handle
}

/// An f32 operand on a 256 B granule: runs of 8 columns, 8 runs a box, a pitch of 64.
fn f32_on_a_256_byte_granule(n: usize) -> DimensionSpread {
    DimensionSpread {
        dimension: N,
        extent_coordinates: n,
        run_coordinates: 8,
        run_count: 8,
        pitch_coordinates: 64,
    }
}

#[test]
fn a_spread_matmul_matches_the_reference_in_scalars() {
    check_spread_matmul(8, 8, f32_on_a_256_byte_granule(1024), 1);
}

#[test]
fn a_spread_matmul_matches_the_reference_in_lines() {
    check_spread_matmul(8, 8, f32_on_a_256_byte_granule(1024), 4);
}
