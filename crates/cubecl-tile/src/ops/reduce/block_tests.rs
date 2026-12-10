//! Regression tests for register-block reductions (`Tile::block_reducer`).

extern crate cubecl as test_cubecl;

use cubecl::ir::ElemType;
use cubecl::prelude::*;
use test_cubecl::bytes::Bytes;
use test_cubecl::quant::scheme::QuantValue;
use test_cubecl::std::tensor::TensorHandle;

use crate::launch::test_launches::{Form, implied};
use crate::layout::PhysicalAxisMap;
use crate::{
    Dimension, Launcher, Level, Levels, Monoid, Partitioning, Projection, SoftwareMatmul, Space,
    TileSpec, TileTensor, TileTensorLaunch,
};

const M: Dimension = Dimension(0);
const N: Dimension = Dimension(1);
const K: Dimension = Dimension(2);

const ROW: Dimension = Dimension(0);
const CB: Dimension = Dimension(1);
const CI: Dimension = Dimension(2);
const C: Dimension = Dimension(3);

const SOFTWARE_MATMUL: SoftwareMatmul = SoftwareMatmul::with_register_budget(16);

fn skip_unless_plane_holds(client: &Client, units: u32) -> bool {
    let plane = client.properties().hardware.plane_size_max;
    if plane < units {
        eprintln!("Skipped: needs a plane of at least {units} units; this runtime reports {plane}");
        return true;
    }
    false
}

fn read_f32(client: &Client, handle: TensorHandle) -> Vec<f32> {
    f32::from_bytes(&client.read_one(handle.handle).unwrap()).to_vec()
}

/// A `Max` reduce whose accumulator lives in registers while the reduced dimension is split across
/// the plane's units: each unit reduces its own `K` slice, so each holds a partial maximum, and the
/// drain combines them under the same monoid the accumulator was built with.
///
/// The data is all negative, so any identity leaking in (a zero from a sum-shaped combine, or
/// from an out-of-bounds read) wins the maximum and the assert catches it.
#[cube(launch)]
fn resident_reduce_kernel<E: Numeric>(
    input: &TileTensor<'_>,
    output: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] level: Level,
    #[comptime] monoid: Monoid,
    #[define(E)] _dtype: ElemType,
) {
    let input = input.tile(&space);
    let out = output.tile_mut(&space);
    let mut acc = out.block_reducer::<E>(&input, SOFTWARE_MATMUL, monoid);
    acc.init::<E>(Monoid::identity::<E>(monoid));
    for region in space.over(&level) {
        let mut acc_region = acc.at(&region);
        acc_region.reduce_dimension_accumulate(&input.at(&region), monoid);
    }
    acc.drained_into(&out);
}

/// Runs [`resident_reduce_kernel`] under `Monoid::Max` over all-negative `[m, n, k]` inputs into
/// a positively poisoned `[m, n]` output, checking every cell against the reference maximum.
fn check_resident_max(client: &Client, launcher: &Launcher, m: usize, n: usize, k: usize) {
    let values: Vec<f32> = (0..m * n * k).map(|i| -1.0 - ((i % 13) as f32)).collect();
    let f32_ty = f32::elem_type_native();
    let in_handle = TensorHandle::new_contiguous(
        vec![m, n, k],
        client.create(Bytes::from_elems(values.clone())),
        f32_ty,
    );
    // Poisoned with values above every input, so a reduction that let the sink take part would win
    // the maximum and be caught.
    let out_handle = TensorHandle::new_contiguous(
        vec![m, n],
        client.create(Bytes::from_elems(vec![1.5f32; m * n])),
        f32_ty,
    );

    resident_reduce_kernel::launch(
        client,
        launcher.cube_count(),
        launcher.cube_dim(),
        TileTensorLaunch::new(
            in_handle.binding().into_tensor_arg(),
            f32_ty,
            1,
            TileSpec::direct(&[M, N, K]),
        ),
        TileTensorLaunch::new(
            out_handle.clone().binding().into_tensor_arg(),
            f32_ty,
            1,
            TileSpec::direct(&[M, N]),
        ),
        launcher.partitioning_arg(),
        launcher.partitioning().level(0),
        Monoid::Max,
        f32_ty,
    );

    let got = read_f32(client, out_handle);
    for i in 0..m {
        for j in 0..n {
            let want = (0..k)
                .map(|p| values[(i * n + j) * k + p])
                .fold(f32::NEG_INFINITY, f32::max);
            assert_eq!(got[i * n + j], want, "max mismatch at ({i}, {j})");
        }
    }
}

#[test]
fn resident_max_over_unit_split_contraction() {
    let client = test_cubecl::test_device().client();
    let plane_size = client.properties().hardware.plane_size_max as usize;
    let (m, n, kr) = (4usize, 4usize, 2usize);
    let k = plane_size * kr;

    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(K, kr)]).units(&[(K, plane_size)]).build(),
        ),
        Form::Static,
    );
    check_resident_max(&client, &launcher, m, n, k);
}

/// The twin of [`resident_max_over_unit_split_contraction`] at a **segmented** reduction: the plane
/// splits into aligned groups, each holding one `(m, n)` cell's partials, rather than the whole
/// plane holding one (`UnitShare::Group` where that test is `UnitShare::Plane`).
#[test]
fn resident_max_over_unit_group_k() {
    let client = test_cubecl::test_device().client();
    let group_units = 8usize;
    if skip_unless_plane_holds(&client, group_units as u32) {
        return;
    }
    let plane_size = client.properties().hardware.plane_size_max as usize;
    let (kr, n) = (2usize, 2usize);
    let (groups, k) = (plane_size / group_units, group_units * kr);
    let m = groups;

    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(M, 1), (K, kr)])
                .units(&[(M, groups), (K, group_units)])
                .interleaved(K)
                .build(),
        ),
        Form::Static,
    );
    check_resident_max(&client, &launcher, m, n, k);
}

/// Reversed level-vs-space dimension order (`units([(K, ...), (M, ...)])` over `[M, N, K]`):
/// verifies `DimensionDistribution::inner` and `UnitShare::unit_bits` agree on `level.dimensions()`
/// order.
#[test]
fn resident_max_over_unit_group_k_reversed_level_order() {
    let client = test_cubecl::test_device().client();
    let group_units = 8usize;
    if skip_unless_plane_holds(&client, group_units as u32) {
        return;
    }
    let plane_size = client.properties().hardware.plane_size_max as usize;
    let (kr, n) = (2usize, 2usize);
    let (groups, k) = (plane_size / group_units, group_units * kr);
    let m = groups;

    let launcher = implied(
        &client,
        Partitioning::new(
            Space::new(&[(M, m), (N, n), (K, k)]),
            Levels::leaf(&[(K, kr), (M, 1)])
                .units(&[(K, group_units), (M, groups)])
                .interleaved(K)
                .build(),
        ),
        Form::Static,
    );
    check_resident_max(&client, &launcher, m, n, k);
}

/// Scaled reduction into a register block that lives across the walk.
#[cube(launch)]
fn reduce_scaled_in_registers(
    weights: &TileTensor<'_>,
    scales: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    space: Partitioning,
    #[comptime] level: Level,
) {
    let weights = weights.tile(&space).mul(&scales.tile(&space));
    let out = out.tile_mut(&space);
    let mut sum = out.block_reducer::<f32>(&weights, SOFTWARE_MATMUL, Monoid::Sum);
    sum.init::<f32>(0.0f32);
    for region in space.over(&level) {
        let mut sum_region = sum.at(&region);
        sum_region.reduce_dimension_accumulate(&weights.at(&region), Monoid::Sum);
    }
    sum.drained_into(&out);
}

fn check_reduce_under_scales_in_registers(blocks: usize, leaf_blocks: usize) {
    let (rows, inside) = (4, 8);
    let cols = blocks * inside;
    let field = QuantValue::Q4S;
    let bits = field.size_bits();
    let factor = 32 / bits;

    let client = test_cubecl::test_device().client();
    let dtype = f32::elem_type_native();

    let span = 1i32 << bits;
    let w: Vec<i32> = (0..rows * cols)
        .map(|i| -(span / 2) + ((i * 5) as i32 % span))
        .collect();
    let mask = (1u32 << bits) - 1;
    let words: Vec<u32> = w
        .chunks(factor)
        .map(|word| {
            word.iter()
                .enumerate()
                .fold(0u32, |acc, (j, &v)| acc | ((v as u32 & mask) << (j * bits)))
        })
        .collect();
    let s: Vec<f32> = (0..rows * blocks).map(|i| (i as f32 + 1.0) / 2.0).collect();
    let want: Vec<f32> = (0..rows)
        .map(|row| {
            (0..cols)
                .map(|col| w[row * cols + col] as f32 * s[row * blocks + col / inside])
                .sum()
        })
        .collect();

    let launch = implied(
        &client,
        Partitioning::new(
            Space::new(&[(ROW, rows), (C, 1), (CB, blocks), (CI, inside)]),
            Levels::leaf(&[(ROW, rows), (C, 1), (CB, leaf_blocks), (CI, inside)])
                .walk_every(&[CB])
                .build(),
        ),
        Form::Static,
    );

    let w_tensor = TensorHandle::new_contiguous(
        vec![rows, cols],
        client.create(Bytes::from_elems(words)),
        u32::elem_type_native(),
    );
    let s_tensor = TensorHandle::new_contiguous(
        vec![rows, blocks],
        client.create(Bytes::from_elems(s)),
        dtype,
    );
    let out = TensorHandle::new_contiguous(
        vec![rows, 1],
        client.create(Bytes::from_elems(vec![0.0f32; rows])),
        dtype,
    );
    let w_op = launch
        .arg(w_tensor.clone().binding(), w_tensor.dtype)
        .gathered(Projection::new(
            &[ROW, CB, CI],
            &[
                PhysicalAxisMap::of(ROW),
                PhysicalAxisMap::disjoint(&[(CB, inside), (CI, 1)]),
            ],
        ))
        .packed(field)
        .vectorize(factor)
        .build()
        .unwrap();
    let s_op = launch
        .arg(s_tensor.binding(), dtype)
        .dimensions(&[ROW, CB])
        .build()
        .unwrap();
    let out_op = launch
        .arg(out.clone().binding(), dtype)
        .dimensions(&[ROW, C])
        .build()
        .unwrap();
    let level = launch.partitioning().level(0);
    reduce_scaled_in_registers::launch(
        &client,
        launch.cube_count(),
        launch.cube_dim(),
        w_op.arg(),
        s_op.arg(),
        out_op.arg(),
        launch.partitioning_arg(),
        level,
    );

    let got = read_f32(&client, out);
    for (row, want) in want.iter().enumerate() {
        let have = got[row];
        assert!(
            (have - want).abs() < 1e-3,
            "registers, row {row}: got {have}, want {want}"
        );
    }
}

#[test]
fn a_reduction_in_registers_reads_its_values_under_their_scales() {
    check_reduce_under_scales_in_registers(4, 1);
}

/// A leaf of 32 lines, past the walk the leaf unrolls, sums the same rolled in registers.
#[test]
fn a_long_leaf_in_registers_reads_its_values_under_their_scales_rolled() {
    check_reduce_under_scales_in_registers(64, 32);
}
