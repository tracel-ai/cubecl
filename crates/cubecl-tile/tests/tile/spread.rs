//! A matmul whose rhs and output lay their columns out under one [`DimensionSpread`]: each cube's
//! box of `N` reads short runs one pitch apart, and the product still lands on the cells the
//! spread names, through the stage ring that fills its slots ahead and through the one that
//! prefetches its lines into registers.

use crate::support::{HostData, HostDataType, TestInput};
use cubecl::{prelude::*, std::tensor::TensorHandle, zspace::shape};

use cubecl::ir::MemoryInterleave;
use cubecl_tile::launch::{Delivery, Grid, SpreadOperand};
use cubecl_tile::layout::DimensionSpread;
use cubecl_tile::stage::Prefetch;
use cubecl_tile::*;

use super::matmul::{matmul_smem_ring, matmul_smem_ring_scheduled};
use super::{Form, implied};

const M: Dimension = Dimension(0);
const N: Dimension = Dimension(1);
const K: Dimension = Dimension(2);

/// The stage ring a spread matmul is staged through.
#[derive(Clone, Copy, Debug)]
enum Ring {
    /// Each cube's box of `N` walked in leaves, every slot filled ahead of its contraction.
    Slots,
    /// Each cube's box of `N` one leaf, two slots deep, prefetched into the registers of
    /// `units` units.
    Registers { units: u32 },
}

/// Who lays B's and C's columns out.
#[derive(Clone, Copy, Debug)]
enum Statement {
    /// Each operand states the spread in its own projection.
    Stated(DimensionSpread),
    /// The launch decides it for a device stating a 256 B granule over 16 channels, and each
    /// operand takes it ([`Arg::spread`](cubecl_tile::Arg::spread)): this spread, on `n` columns.
    Decided(DimensionSpread),
}

impl Statement {
    fn spread(self) -> DimensionSpread {
        match self {
            Statement::Stated(spread) | Statement::Decided(spread) => spread,
        }
    }
}

/// `C = A·B` over row-major `m × k` and `k × n` operands, B's and C's columns laid out under the
/// spread `statement` names, read in lines `width` wide, each cube's box 64 columns, staged
/// through `ring`.
fn check_spread_matmul(m: usize, k: usize, statement: Statement, width: usize, ring: Ring) {
    let spread = statement.spread();
    let n = spread.extent_coordinates;
    let client = cubecl::test_device().client();
    let space = Space::new(&[(M, m), (N, n), (K, k)]);
    let launcher = match ring {
        Ring::Slots => implied(
            &client,
            Partitioning::new(
                space,
                Levels::leaf(&[(M, 4), (N, 8), (K, 4)])
                    .walk_every(&[M, K])
                    .walk(&[(N, 8)])
                    .cubes(&[N])
                    .build(),
            ),
            Form::Static,
        ),
        Ring::Registers { units } => {
            let partitioning = Partitioning::new(
                space.clone(),
                Levels::leaf(&[(M, m), (N, 64), (K, 4)])
                    .walk_every(&[K])
                    .cubes(&[M, N])
                    .build(),
            );
            let grid = Grid::Stated {
                cube_count: partitioning.cube_count(),
                cube_dim: CubeDim::new_1d(units),
            };
            Launcher::new(&client, partitioning, &space, grid).unwrap()
        }
    };
    let (rhs_geometry, out_geometry) = (Geometry::row_major(&[k, n]), Geometry::row_major(&[m, n]));
    let launcher = match statement {
        Statement::Stated(_) => launcher,
        Statement::Decided(_) => {
            let mut hardware = client.properties().hardware.clone();
            hardware.memory_interleave = Some(MemoryInterleave {
                granule_bytes: 256,
                channel_count: 16,
            });
            let offered = |geometry| SpreadOperand {
                geometry,
                dimensions: &[K, N],
                element_bytes: 4,
                stretch_elements: width,
                delivery: Delivery::SyncPerUnit,
            };
            let launcher = launcher.spread_along(
                &hardware,
                N,
                &[offered(&rhs_geometry), offered(&out_geometry)],
            );
            assert_eq!(launcher.spread(), Some(spread), "the launch's decision");
            launcher
        }
    };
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
        let arg = match (spread_it, statement) {
            (true, Statement::Stated(_)) => {
                arg.gathered(Projection::direct(dimensions).spread_along(&spread))
            }
            (true, Statement::Decided(_)) => arg.dimensions(dimensions).spread(),
            (false, _) => arg.dimensions(dimensions),
        };
        arg.vectorize(width)
            .build()
            .unwrap_or_else(|decline| panic!("spread matmul: {decline}"))
            .arg()
    };
    let levels = launcher.partitioning().levels().len();
    match ring {
        Ring::Slots => matmul_smem_ring::launch(
            &client,
            launcher.cube_count(),
            launcher.cube_dim(),
            bound(&a, &[M, K], false),
            bound(&b, &[K, N], true),
            bound(&c, &[M, N], true),
            launcher.partitioning_arg(),
            launcher.partitioning().level(0),
            (levels == 3).then(|| launcher.partitioning().level(1)),
            launcher.partitioning().level(levels - 1),
            1,
        ),
        // The kernel asserts the pair is prefetched into registers where the walk streams.
        Ring::Registers { .. } => matmul_smem_ring_scheduled::launch(
            &client,
            launcher.cube_count(),
            launcher.cube_dim(),
            bound(&a, &[M, K], false),
            bound(&b, &[K, N], true),
            bound(&c, &[M, N], true),
            launcher.partitioning_arg(),
            launcher.partitioning().level(0),
            launcher.partitioning().level(1),
            2,
            Prefetch::InRegisters,
            false,
            k > 4,
        ),
    }

    let got = HostData::from_tensor_handle(&client, c, HostDataType::F32);
    let mut wrong = Vec::new();
    for i in 0..m {
        for j in 0..n {
            let want: f32 = (0..k).map(|p| lhs[i * k + p] * rhs[p * n + j]).sum();
            let at = [i, spread.physical_of_coordinate(j)];
            if got.get_f32(&at) != want {
                wrong.push((i, j, at[1], got.get_f32(&at), want));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{statement:?} at width {width} through {ring:?}: {} of {} cells wrong, first (row, column, \
         stored at, got, want): {:?}",
        wrong.len(),
        m * n,
        &wrong[..wrong.len().min(12)]
    );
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
    check_spread_matmul(
        8,
        8,
        Statement::Stated(f32_on_a_256_byte_granule(1024)),
        1,
        Ring::Slots,
    );
}

#[test]
fn a_spread_matmul_matches_the_reference_in_lines() {
    check_spread_matmul(
        8,
        8,
        Statement::Stated(f32_on_a_256_byte_granule(1024)),
        4,
        Ring::Slots,
    );
}

#[test]
fn a_spread_stage_prefetched_into_registers_matches_the_reference() {
    check_spread_matmul(
        8,
        16,
        Statement::Stated(f32_on_a_256_byte_granule(1024)),
        4,
        Ring::Registers { units: 64 },
    );
}

/// Lines four wide give runs of four: sixteen runs a box, one per channel.
#[test]
fn a_spread_the_launch_decides_matches_the_reference() {
    let decided = DimensionSpread {
        dimension: N,
        extent_coordinates: 1024,
        run_coordinates: 4,
        run_count: 16,
        pitch_coordinates: 64,
    };
    for ring in [Ring::Slots, Ring::Registers { units: 64 }] {
        check_spread_matmul(8, 16, Statement::Decided(decided), 4, ring);
    }
}
