//! Float contraction: a kernel that turns it off rounds every product and sum on its own, and
//! one that allows it fuses the same products at every vector size.
//!
//! The operands make the two roundings visible. With `a = b = 1 + 2^-12`, the exact product is
//! `1 + 2^-11 + 2^-24`, which rounds to `1 + 2^-11` in `f32`. Adding `c = -(1 + 2^-11)` then
//! gives `0` when the product was rounded first, and `2^-24` when it was fused with the add.

use crate::{self as cubecl};
use alloc::vec::Vec;
use cubecl::prelude::*;
use cubecl_ir::features::TypeUsage;
use half::f16;

/// The lanes of the widest vector the tests launch.
const LANES: usize = 4;

/// `1 + 2^-12`, whose square rounds differently on its own and fused with an add.
const FACTOR: f32 = 1.0 + 1.0 / 4096.0;

/// `-(1 + 2^-11)`, the rounded square of [`FACTOR`], negated.
const ADDEND: f32 = -(1.0 + 1.0 / 2048.0);

#[cube(launch_unchecked, no_contraction)]
pub fn kernel_mul_add_rounded<N: Size>(
    a: &[Vector<f32, N>],
    b: &[Vector<f32, N>],
    c: &[Vector<f32, N>],
    output: &mut [Vector<f32, N>],
) {
    // Each output reads its own copy of the operands: a product with two uses is never fused.
    output[0] = a[0] * b[0] + c[0];
    output[1] = -c[1] - a[1] * b[1];
}

/// `a * 1 + c * d`, and `(a * 1) + c * d` with `a` a constant, for which a one-lane kernel
/// drops the `* 1` or folds the constant product, then fuses `c * d`. A wider vector must fuse
/// the same product, not the `a * 1` it sees first.
#[cube(launch_unchecked)]
pub fn kernel_mul_add_through_folds<N: Size>(
    a: &[Vector<f32, N>],
    c: &[Vector<f32, N>],
    d: &[Vector<f32, N>],
    output: &mut [Vector<f32, N>],
) {
    output[0] = a[0] * Vector::new(1.0f32) + c[0] * d[0];
    let constant = Vector::<f32, N>::new(ADDEND) * Vector::new(1.0f32);
    output[1] = constant + c[1] * d[1];
}

/// `a * b + c * d` and `c * d + a * b`, two runtime products of which a one-lane kernel fuses
/// the left one. A wider vector must fuse the same product.
#[cube(launch_unchecked)]
pub fn kernel_mul_add_of_two_products<N: Size>(
    a: &[Vector<f32, N>],
    b: &[Vector<f32, N>],
    c: &[Vector<f32, N>],
    d: &[Vector<f32, N>],
    output: &mut [Vector<f32, N>],
) {
    output[0] = a[0] * b[0] + c[0] * d[0];
    output[1] = c[1] * d[1] + a[1] * b[1];
}

/// `c + a · b` over the lanes of two `f16` vectors, accumulated in `f32`.
#[cube(launch_unchecked)]
pub fn kernel_widened_dot<N: Size>(
    a: &[Vector<f16, N>],
    b: &[Vector<f16, N>],
    c: &[f32],
    output: &mut [f32],
) {
    let lhs = Vector::<f32, N>::cast_from(a[ABSOLUTE_POS]);
    let rhs = Vector::<f32, N>::cast_from(b[ABSOLUTE_POS]);
    let mut sum = c[ABSOLUTE_POS];
    #[unroll]
    for lane in 0..lhs.vector_size() {
        sum += lhs.extract(lane) * rhs.extract(lane);
    }
    output[ABSOLUTE_POS] = sum;
}

/// Two vectors of `value`, one per output.
fn operand(value: f32, vector_size: usize) -> Vec<f32> {
    alloc::vec![value; 2 * vector_size]
}

/// The outputs of a two-output kernel at `vector_size`, launched by `launch` on a buffer of
/// [`operand`]s per value and an output of two vectors.
fn run<const OPERANDS: usize>(
    client: &Client,
    values: [f32; OPERANDS],
    vector_size: usize,
    launch: impl FnOnce([BufferArg; OPERANDS], BufferArg),
) -> Vec<f32> {
    let outputs = 2 * vector_size;
    let operands = values.map(|value| {
        let values = operand(value, vector_size);
        let handle = client.create_from_slice(f32::as_bytes(&values));
        // SAFETY: `handle` holds exactly `values.len()` f32s.
        unsafe { BufferArg::from_raw_parts(handle, values.len()) }
    });
    let output = client.empty(outputs * core::mem::size_of::<f32>());
    // SAFETY: `output` was allocated for exactly `outputs` f32s.
    launch(operands, unsafe {
        BufferArg::from_raw_parts(output.clone(), outputs)
    });
    f32::from_bytes(&client.read_one_unchecked(output)).to_vec()
}

/// `a * b + c` and `-c - a * b` for every lane of a vector of `vector_size`.
fn mul_adds(client: &Client, vector_size: usize) -> Vec<f32> {
    run(
        client,
        [FACTOR, FACTOR, ADDEND],
        vector_size,
        |[a, b, c], output| {
            // SAFETY: the kernel reads and writes indices 0 and 1 only, and every buffer holds two
            // vectors of `vector_size`.
            unsafe {
                kernel_mul_add_rounded::launch_unchecked(
                    client,
                    CubeCount::new_single(),
                    CubeDim::new_1d(1),
                    vector_size,
                    a,
                    b,
                    c,
                    output,
                )
            }
        },
    )
}

/// Both sums of `kernel_mul_add_through_folds` for every lane of a vector of `vector_size`.
fn mul_adds_through_folds(client: &Client, vector_size: usize) -> Vec<f32> {
    run(
        client,
        [ADDEND, FACTOR, FACTOR],
        vector_size,
        |[a, c, d], output| {
            // SAFETY: the kernel reads and writes indices 0 and 1 only, and every buffer holds two
            // vectors of `vector_size`.
            unsafe {
                kernel_mul_add_through_folds::launch_unchecked(
                    client,
                    CubeCount::new_single(),
                    CubeDim::new_1d(1),
                    vector_size,
                    a,
                    c,
                    d,
                    output,
                )
            }
        },
    )
}

pub fn test_every_vector_size_fuses_the_same_products(client: Client) {
    let one_lane = mul_adds_through_folds(&client, 1);
    assert_eq!(one_lane.len(), 2, "the one-lane kernel wrote {one_lane:?}");
    let expected: Vec<u32> = one_lane
        .iter()
        .flat_map(|value| core::iter::repeat_n(value.to_bits(), LANES))
        .collect();
    let lanes = mul_adds_through_folds(&client, LANES);
    assert_eq!(
        lanes
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        expected,
        "{LANES} lanes gave {lanes:?}, one lane {one_lane:?}",
    );
}

/// Both sums of `kernel_mul_add_of_two_products` for every lane of a vector of `vector_size`.
fn mul_adds_of_two_products(client: &Client, vector_size: usize) -> Vec<f32> {
    run(
        client,
        [FACTOR, FACTOR, ADDEND, 1.0],
        vector_size,
        |[a, b, c, d], output| {
            // SAFETY: the kernel reads and writes indices 0 and 1 only, and every buffer holds two
            // vectors of `vector_size`.
            unsafe {
                kernel_mul_add_of_two_products::launch_unchecked(
                    client,
                    CubeCount::new_single(),
                    CubeDim::new_1d(1),
                    vector_size,
                    a,
                    b,
                    c,
                    d,
                    output,
                )
            }
        },
    )
}

pub fn test_every_vector_size_fuses_the_same_runtime_product(client: Client) {
    let one_lane = mul_adds_of_two_products(&client, 1);
    assert_eq!(one_lane.len(), 2, "the one-lane kernel wrote {one_lane:?}");
    let expected: Vec<u32> = one_lane
        .iter()
        .flat_map(|value| core::iter::repeat_n(value.to_bits(), LANES))
        .collect();
    let lanes = mul_adds_of_two_products(&client, LANES);
    assert_eq!(
        lanes
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        expected,
        "{LANES} lanes gave {lanes:?}, one lane {one_lane:?}",
    );
}

pub fn test_no_contraction_rounds_each_operation(client: Client) {
    // WGSL has no way to keep the driver from fusing, and wgpu compiles MSL with fast math,
    // which fuses whatever the source asks.
    if ["wgpu<wgsl", "wgpu<msl"]
        .iter()
        .any(|name| client.name().starts_with(name))
    {
        return;
    }
    for vector_size in [1, LANES] {
        let rounded = [0.0f32; 2];
        let expected: Vec<f32> = rounded
            .iter()
            .flat_map(|&value| core::iter::repeat_n(value, vector_size))
            .collect();
        let actual = mul_adds(&client, vector_size);
        assert_eq!(
            actual
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            "vector size {vector_size}: {actual:?}, where a product fused with its sum gives \
             ±2^-24",
        );
    }
}

/// The operands are exact at every step, so any fusion gives the same sums. The products of the
/// second row overflow `f16`.
pub fn test_widened_dot_accumulates_in_f32(client: Client) {
    if !f16::supported_uses(&client).contains(TypeUsage::Arithmetic) {
        return;
    }
    let a = [
        [1.5, -2.0, 0.25, 3.0],
        [65504.0, 65504.0, 65504.0, 1.0],
        [0.0, 7.0, -0.5, 1024.0],
    ];
    let b = [
        [4.0, 0.5, -8.0, 1024.0],
        [65504.0, -65504.0, 2.0, -1.0],
        [5.0, -3.0, 0.125, 0.5],
    ];
    let c = [10.0f32, 0.0, -0.5];
    let expected = [3085.0f32, 131007.0, 490.4375];

    let [a, b] = [a, b].map(|rows| {
        let lanes = rows.as_flattened().iter().map(|&lane| f16::from_f32(lane));
        client.create_from_slice(f16::as_bytes(&lanes.collect::<Vec<_>>()))
    });
    let c = client.create_from_slice(f32::as_bytes(&c));
    let output = client.empty(expected.len() * core::mem::size_of::<f32>());
    // SAFETY: each unit reads and writes its own index, and every buffer holds one vector of
    // `LANES` or one scalar per unit.
    unsafe {
        kernel_widened_dot::launch_unchecked(
            &client,
            CubeCount::new_single(),
            CubeDim::new_1d(expected.len() as u32),
            LANES,
            BufferArg::from_raw_parts(a, expected.len() * LANES),
            BufferArg::from_raw_parts(b, expected.len() * LANES),
            BufferArg::from_raw_parts(c, expected.len()),
            BufferArg::from_raw_parts(output.clone(), expected.len()),
        )
    };
    let actual = client.read_one_unchecked(output);
    assert_eq!(f32::from_bytes(&actual), expected);
}

#[allow(missing_docs)]
#[macro_export]
macro_rules! testgen_contraction {
    () => {
        use super::*;

        #[$crate::runtime_tests::test_log::test]
        fn test_widened_dot_accumulates_in_f32() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::contraction::test_widened_dot_accumulates_in_f32(client);
        }

        #[$crate::runtime_tests::test_log::test]
        fn test_every_vector_size_fuses_the_same_products() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::contraction::test_every_vector_size_fuses_the_same_products(
                client,
            );
        }

        #[$crate::runtime_tests::test_log::test]
        fn test_every_vector_size_fuses_the_same_runtime_product() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::contraction::test_every_vector_size_fuses_the_same_runtime_product(
                client,
            );
        }

        #[$crate::runtime_tests::test_log::test]
        fn test_no_contraction_rounds_each_operation() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::contraction::test_no_contraction_rounds_each_operation(
                client,
            );
        }
    };
}
