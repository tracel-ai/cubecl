use crate::runtime_tests::binary::assert_equals_approx;
use crate::{self as cubecl};
use alloc::{fmt::Display, vec, vec::Vec};
use cubecl::prelude::polyfills::plane::{
    OpAdd, OpMax, OpMin, OpMul, plane_reduce, plane_reduce_exclusive, plane_reduce_inclusive,
};
use cubecl::prelude::*;
use cubecl_ir::features::Plane;
use cubecl_runtime::runtime::Runtime;

#[cube(launch)]
pub fn kernel_polyfill_reduce_sum<F: Float, N: Size>(
    input: &Tensor<Vector<F, N>>,
    output: &mut Tensor<Vector<F, N>>,
    plane_dim_out: &mut Tensor<u32>,
) {
    let val = input[UNIT_POS as usize];
    output[UNIT_POS as usize] = plane_reduce::<F, N, OpAdd>(val);
    if UNIT_POS == 0 {
        plane_dim_out[0] = PLANE_DIM;
    }
}

#[cube(launch)]
pub fn kernel_polyfill_reduce_prod<F: Float, N: Size>(
    input: &Tensor<Vector<F, N>>,
    output: &mut Tensor<Vector<F, N>>,
    plane_dim_out: &mut Tensor<u32>,
) {
    let val = input[UNIT_POS as usize];
    output[UNIT_POS as usize] = plane_reduce::<F, N, OpMul>(val);
    if UNIT_POS == 0 {
        plane_dim_out[0] = PLANE_DIM;
    }
}

#[cube(launch)]
pub fn kernel_polyfill_reduce_min<F: Float, N: Size>(
    input: &Tensor<Vector<F, N>>,
    output: &mut Tensor<Vector<F, N>>,
    plane_dim_out: &mut Tensor<u32>,
) {
    let val = input[UNIT_POS as usize];
    output[UNIT_POS as usize] = plane_reduce::<F, N, OpMin>(val);
    if UNIT_POS == 0 {
        plane_dim_out[0] = PLANE_DIM;
    }
}

#[cube(launch)]
pub fn kernel_polyfill_reduce_max<F: Float, N: Size>(
    input: &Tensor<Vector<F, N>>,
    output: &mut Tensor<Vector<F, N>>,
    plane_dim_out: &mut Tensor<u32>,
) {
    let val = input[UNIT_POS as usize];
    output[UNIT_POS as usize] = plane_reduce::<F, N, OpMax>(val);
    if UNIT_POS == 0 {
        plane_dim_out[0] = PLANE_DIM;
    }
}

#[cube(launch)]
pub fn kernel_polyfill_inclusive_sum<F: Float, N: Size>(
    input: &Tensor<Vector<F, N>>,
    output: &mut Tensor<Vector<F, N>>,
    plane_dim_out: &mut Tensor<u32>,
) {
    let val = input[UNIT_POS as usize];
    output[UNIT_POS as usize] = plane_reduce_inclusive::<F, N, OpAdd>(val);
    if UNIT_POS == 0 {
        plane_dim_out[0] = PLANE_DIM;
    }
}

#[cube(launch)]
pub fn kernel_polyfill_inclusive_prod<F: Float, N: Size>(
    input: &Tensor<Vector<F, N>>,
    output: &mut Tensor<Vector<F, N>>,
    plane_dim_out: &mut Tensor<u32>,
) {
    let val = input[UNIT_POS as usize];
    output[UNIT_POS as usize] = plane_reduce_inclusive::<F, N, OpMul>(val);
    if UNIT_POS == 0 {
        plane_dim_out[0] = PLANE_DIM;
    }
}

#[cube(launch)]
pub fn kernel_polyfill_exclusive_sum<F: Float, N: Size>(
    input: &Tensor<Vector<F, N>>,
    output: &mut Tensor<Vector<F, N>>,
    plane_dim_out: &mut Tensor<u32>,
) {
    let val = input[UNIT_POS as usize];
    output[UNIT_POS as usize] = plane_reduce_exclusive::<F, N, OpAdd>(val, 0);
    if UNIT_POS == 0 {
        plane_dim_out[0] = PLANE_DIM;
    }
}

#[cube(launch)]
pub fn kernel_polyfill_exclusive_prod<F: Float, N: Size>(
    input: &Tensor<Vector<F, N>>,
    output: &mut Tensor<Vector<F, N>>,
    plane_dim_out: &mut Tensor<u32>,
) {
    let val = input[UNIT_POS as usize];
    output[UNIT_POS as usize] = plane_reduce_exclusive::<F, N, OpMul>(val, 1);
    if UNIT_POS == 0 {
        plane_dim_out[0] = PLANE_DIM;
    }
}

#[cube(launch)]
pub fn kernel_plane_sum_all_lanes<F: Float, N: Size>(
    input: &Tensor<Vector<F, N>>,
    output: &mut Tensor<Vector<F, N>>,
    plane_dim_out: &mut Tensor<u32>,
) {
    let val = input[UNIT_POS as usize];
    output[UNIT_POS as usize] = plane_sum(val);
    if UNIT_POS == 0 {
        plane_dim_out[0] = PLANE_DIM;
    }
}

#[cube(launch)]
pub fn kernel_plane_prod_all_lanes<F: Float, N: Size>(
    input: &Tensor<Vector<F, N>>,
    output: &mut Tensor<Vector<F, N>>,
    plane_dim_out: &mut Tensor<u32>,
) {
    let val = input[UNIT_POS as usize];
    output[UNIT_POS as usize] = plane_prod(val);
    if UNIT_POS == 0 {
        plane_dim_out[0] = PLANE_DIM;
    }
}

#[cube(launch)]
pub fn kernel_plane_min_all_lanes<F: Float, N: Size>(
    input: &Tensor<Vector<F, N>>,
    output: &mut Tensor<Vector<F, N>>,
    plane_dim_out: &mut Tensor<u32>,
) {
    let val = input[UNIT_POS as usize];
    output[UNIT_POS as usize] = plane_min(val);
    if UNIT_POS == 0 {
        plane_dim_out[0] = PLANE_DIM;
    }
}

#[cube(launch)]
pub fn kernel_plane_max_all_lanes<F: Float, N: Size>(
    input: &Tensor<Vector<F, N>>,
    output: &mut Tensor<Vector<F, N>>,
    plane_dim_out: &mut Tensor<u32>,
) {
    let val = input[UNIT_POS as usize];
    output[UNIT_POS as usize] = plane_max(val);
    if UNIT_POS == 0 {
        plane_dim_out[0] = PLANE_DIM;
    }
}

#[cube(launch)]
pub fn kernel_sum<F: Float, N: Size>(output: &mut Tensor<Vector<F, N>>) {
    let val = output[UNIT_POS as usize];
    let val2 = plane_sum(val);

    if UNIT_POS == 0 {
        output[0] = val2;
    }
}

#[cube(launch)]
pub fn kernel_inclusive_sum<F: Float, N: Size>(output: &mut Tensor<Vector<F, N>>) {
    let val = output[UNIT_POS as usize];
    let val2 = plane_inclusive_sum(val);

    output[UNIT_POS as usize] = val2;
}

#[cube(launch)]
pub fn kernel_exclusive_sum<F: Float, N: Size>(output: &mut Tensor<Vector<F, N>>) {
    let val = output[UNIT_POS as usize];
    let val2 = plane_exclusive_sum(val);

    output[UNIT_POS as usize] = val2;
}

#[cube(launch)]
pub fn kernel_prod<F: Float, N: Size>(output: &mut Tensor<Vector<F, N>>) {
    let val = output[UNIT_POS as usize];
    let val2 = plane_prod(val);

    if UNIT_POS == 0 {
        output[0] = val2;
    }
}

#[cube(launch)]
pub fn kernel_inclusive_prod<F: Float, N: Size>(output: &mut Tensor<Vector<F, N>>) {
    let val = output[UNIT_POS as usize];
    let val2 = plane_inclusive_prod(val);

    output[UNIT_POS as usize] = val2;
}

#[cube(launch)]
pub fn kernel_exclusive_prod<F: Float, N: Size>(output: &mut Tensor<Vector<F, N>>) {
    let val = output[UNIT_POS as usize];
    let val2 = plane_exclusive_prod(val);

    output[UNIT_POS as usize] = val2;
}

#[cube(launch)]
pub fn kernel_max<F: Float, N: Size>(output: &mut Tensor<Vector<F, N>>) {
    let val = output[UNIT_POS as usize];
    let val2 = plane_max(val);

    if UNIT_POS == 0 {
        output[0] = val2;
    }
}

#[cube(launch)]
pub fn kernel_min<F: Float, N: Size>(output: &mut Tensor<Vector<F, N>>) {
    let val = output[UNIT_POS as usize];
    let val2 = plane_min(val);

    if UNIT_POS == 0 {
        output[0] = val2;
    }
}

#[cube(launch)]
pub fn kernel_all<F: Float>(output: &mut Tensor<F>) {
    let val = output[UNIT_POS as usize];
    let val2 = plane_all(val < F::new(5.0));
    output[UNIT_POS as usize] = F::cast_from(val2);
}

#[cube(launch)]
pub fn kernel_any<F: Float>(output: &mut Tensor<F>) {
    let val = output[UNIT_POS as usize];
    let val2 = plane_any(val > F::new(5.0));
    output[UNIT_POS as usize] = F::cast_from(val2);
}

#[cube(launch)]
pub fn kernel_elect<F: Float>(output: &mut Tensor<F>) {
    let elect = plane_elect();
    if elect {
        output[20] += F::new(1.0);
    }
}

#[cube(launch)]
pub fn kernel_broadcast<F: Float, N: Size>(output: &mut Tensor<Vector<F, N>>) {
    let val = output[UNIT_POS as usize];
    let val2 = plane_broadcast(val, 2u32);

    if UNIT_POS == 0 {
        output[0] = val2;
    }
}

#[cube(launch)]
pub fn kernel_ballot(output: &mut Tensor<Vector<u32, Const<4>>>) {
    let val2 = plane_ballot(UNIT_POS < 8);

    if UNIT_POS == 0 {
        output[0] = Vector::cast_from(val2);
    }
}

/// Votes taken by the first half of the plane only: each counts the lanes that reach it.
#[cube(launch)]
pub fn kernel_diverged_votes(output: &mut Tensor<Vector<u32, Const<4>>>) {
    if UNIT_POS < 16 {
        let ballot = plane_ballot(UNIT_POS < 8);
        let all = plane_all(UNIT_POS < 16);
        let any = plane_any(UNIT_POS >= 16);

        if UNIT_POS == 0 {
            output[0] = Vector::cast_from(ballot);
            output[1] = Vector::new(u32::cast_from(all));
            output[2] = Vector::new(u32::cast_from(any));
        }
    }
}

#[cube(launch)]
pub fn kernel_shuffle<F: Float, N: Size>(output: &mut Tensor<Vector<F, N>>) {
    let val = output[UNIT_POS as usize];
    let val2 = plane_shuffle(val, 0); // All lanes read from lane 0

    if UNIT_POS == 0 {
        output[0] = val2;
    }
}

#[cube(launch)]
pub fn kernel_shuffle_xor<F: Float, N: Size>(output: &mut Tensor<Vector<F, N>>) {
    let val = output[UNIT_POS as usize];
    let val2 = plane_shuffle_xor(val, 1);

    output[UNIT_POS as usize] = val2;
}

#[cube(launch)]
pub fn kernel_shuffle_up<F: Float, N: Size>(output: &mut Tensor<Vector<F, N>>) {
    let val = output[UNIT_POS as usize];
    let val2 = plane_shuffle_up(val, 1);

    if UNIT_POS_PLANE >= 1 {
        output[UNIT_POS as usize] = val2;
    }
}

#[cube(launch)]
pub fn kernel_shuffle_down<F: Float, N: Size>(output: &mut Tensor<Vector<F, N>>) {
    let val = output[UNIT_POS as usize];
    let val2 = plane_shuffle_down(val, 1);

    if UNIT_POS_PLANE + 1 < PLANE_DIM {
        output[UNIT_POS as usize] = val2;
    }
}

pub fn test_plane_sum<
    TestRuntime: Runtime,
    F: Float + num_traits::Float + CubeElement + Display,
>(
    client: Client,
    vectorization: VectorSize,
) {
    let plane_size = 32;
    let input: Vec<f64> = (0..plane_size * vectorization as u32)
        .map(|x| x as f64)
        .collect();
    let mut expected = input.clone();

    for k in 1..plane_size as usize {
        for v in 0..vectorization {
            expected[v] += input[v + k * vectorization];
        }
    }
    let input: Vec<F> = input.into_iter().map(|x| F::new(x)).collect();
    let expected: Vec<F> = expected.into_iter().map(|x| F::new(x)).collect();

    test_plane_operation::<F, _>(&input, &expected, client.clone(), |cube_count, handle| {
        kernel_sum::launch::<F>(
            &client,
            cube_count,
            CubeDim::new_1d(plane_size),
            vectorization,
            handle,
        )
    });
}

pub fn test_plane_inclusive_sum<
    TestRuntime: Runtime,
    F: Float + num_traits::Float + CubeElement + Display,
>(
    client: Client,
    vectorization: VectorSize,
) {
    let plane_size = 32;
    let input: Vec<f64> = (0..plane_size * vectorization as u32)
        .map(|x| x as f64)
        .collect();
    let mut expected = input.clone();

    for k in 1..plane_size as usize {
        let offs_out = k * vectorization;
        for k_1 in 0..k {
            let offs_in = k_1 * vectorization;
            for v in 0..vectorization {
                expected[v + offs_out] += input[v + offs_in];
            }
        }
    }

    let input: Vec<F> = input.into_iter().map(|x| F::new(x)).collect();
    let expected: Vec<F> = expected.into_iter().map(|x| F::new(x)).collect();

    test_plane_operation::<F, _>(&input, &expected, client.clone(), |cube_count, handle| {
        kernel_inclusive_sum::launch::<F>(
            &client,
            cube_count,
            CubeDim::new_1d(plane_size),
            vectorization,
            handle,
        )
    });
}

pub fn test_plane_exclusive_sum<
    TestRuntime: Runtime,
    F: Float + num_traits::Float + CubeElement + Display,
>(
    client: Client,
    vectorization: VectorSize,
) {
    let plane_size = 32;
    let input: Vec<f64> = (0..plane_size * vectorization as u32)
        .map(|x| x as f64)
        .collect();
    let mut expected = vec![0.0; input.len()];

    for k in 1..plane_size as usize {
        let offs_out = k * vectorization;
        for k_1 in 0..k {
            let offs_in = k_1 * vectorization;
            for v in 0..vectorization {
                expected[v + offs_out] += input[v + offs_in];
            }
        }
    }

    let input: Vec<F> = input.into_iter().map(|x| F::new(x)).collect();
    let expected: Vec<F> = expected.into_iter().map(|x| F::new(x)).collect();

    test_plane_operation::<F, _>(&input, &expected, client.clone(), |cube_count, handle| {
        kernel_exclusive_sum::launch::<F>(
            &client,
            cube_count,
            CubeDim::new_1d(plane_size),
            vectorization,
            handle,
        )
    });
}

pub fn test_plane_prod<
    TestRuntime: Runtime,
    F: Float + num_traits::Float + CubeElement + Display,
>(
    client: Client,
    vectorization: VectorSize,
) {
    let plane_size = 32;
    let input: Vec<f64> = (0..plane_size * vectorization as u32)
        .map(|x| match x % 3 {
            0 => 0.5,
            1 => 1.25,
            2 => 1.75,
            _ => unreachable!(),
        }) // keep the values relatively close to 1 to avoid overflow.
        .collect();
    let mut expected = input.clone();

    for k in 1..plane_size as usize {
        for v in 0..vectorization {
            expected[v] *= input[v + k * vectorization];
        }
    }
    let input: Vec<F> = input.into_iter().map(|x| F::new(x)).collect();
    let expected: Vec<F> = expected.into_iter().map(|x| F::new(x)).collect();

    test_plane_operation::<F, _>(&input, &expected, client.clone(), |cube_count, handle| {
        kernel_prod::launch::<F>(
            &client,
            cube_count,
            CubeDim::new_1d(plane_size),
            vectorization,
            handle,
        )
    });
}

pub fn test_plane_inclusive_prod<
    TestRuntime: Runtime,
    F: Float + num_traits::Float + CubeElement + Display,
>(
    client: Client,
    vectorization: VectorSize,
) {
    let plane_size = 32;
    let input: Vec<f64> = (0..plane_size * vectorization as u32)
        .map(|x| match x % 3 {
            0 => 0.5,
            1 => 1.25,
            2 => 1.75,
            _ => unreachable!(),
        }) // keep the values relatively close to 1 to avoid overflow.
        .collect();
    let mut expected = input.clone();

    for k in 1..plane_size as usize {
        let offs_out = k * vectorization;
        for k_1 in 0..k {
            let offs_in = k_1 * vectorization;
            for v in 0..vectorization {
                expected[v + offs_out] *= input[v + offs_in];
            }
        }
    }
    let input: Vec<F> = input.into_iter().map(|x| F::new(x)).collect();
    let expected: Vec<F> = expected.into_iter().map(|x| F::new(x)).collect();

    test_plane_operation::<F, _>(&input, &expected, client.clone(), |cube_count, handle| {
        kernel_inclusive_prod::launch::<F>(
            &client,
            cube_count,
            CubeDim::new_1d(plane_size),
            vectorization,
            handle,
        )
    });
}

pub fn test_plane_exclusive_prod<
    TestRuntime: Runtime,
    F: Float + num_traits::Float + CubeElement + Display,
>(
    client: Client,
    vectorization: VectorSize,
) {
    let plane_size = 32;
    let input: Vec<f64> = (0..plane_size * vectorization as u32)
        .map(|x| match x % 3 {
            0 => 0.5,
            1 => 1.25,
            2 => 1.75,
            _ => unreachable!(),
        }) // keep the values relatively close to 1 to avoid overflow.
        .collect();
    let mut expected = vec![1.0; input.len()];

    for k in 1..plane_size as usize {
        let offs_out = k * vectorization;
        for k_1 in 0..k {
            let offs_in = k_1 * vectorization;
            for v in 0..vectorization {
                expected[v + offs_out] *= input[v + offs_in];
            }
        }
    }
    let input: Vec<F> = input.into_iter().map(|x| F::new(x)).collect();
    let expected: Vec<F> = expected.into_iter().map(|x| F::new(x)).collect();

    test_plane_operation::<F, _>(&input, &expected, client.clone(), |cube_count, handle| {
        kernel_exclusive_prod::launch::<F>(
            &client,
            cube_count,
            CubeDim::new_1d(plane_size),
            vectorization,
            handle,
        )
    });
}

pub fn test_plane_max<
    TestRuntime: Runtime,
    F: Float + num_traits::Float + CubeElement + Display,
>(
    client: Client,
    vectorization: VectorSize,
) {
    let plane_size = 32;
    let mut input: Vec<f64> = (0..plane_size * vectorization as u32)
        .map(|x| x as f64)
        .collect();
    input[16] = 999.0; // I don't want the max to always be the last element.

    let mut expected = input.clone();

    for k in 1..plane_size as usize {
        for v in 0..vectorization {
            expected[v] = expected[v].max(input[v + k * vectorization]);
        }
    }
    let input: Vec<F> = input.into_iter().map(|x| F::new(x)).collect();
    let expected: Vec<F> = expected.into_iter().map(|x| F::new(x)).collect();

    test_plane_operation::<F, _>(&input, &expected, client.clone(), |cube_count, handle| {
        kernel_max::launch::<F>(
            &client,
            cube_count,
            CubeDim::new_1d(plane_size),
            vectorization,
            handle,
        )
    });
}

pub fn test_plane_min<
    TestRuntime: Runtime,
    F: Float + num_traits::Float + CubeElement + Display,
>(
    client: Client,
    vectorization: VectorSize,
) {
    let plane_size = 32;
    let mut input: Vec<f64> = (0..plane_size * vectorization as u32)
        .map(|x| x as f64)
        .collect();
    input[16] = -5.0; // I don't want the min to always be the first element.

    let mut expected = input.clone();

    for k in 1..plane_size as usize {
        for v in 0..vectorization {
            expected[v] = expected[v].min(input[v + k * vectorization]);
        }
    }
    let input: Vec<F> = input.into_iter().map(|x| F::new(x)).collect();
    let expected: Vec<F> = expected.into_iter().map(|x| F::new(x)).collect();

    test_plane_operation::<F, _>(&input, &expected, client.clone(), |cube_count, handle| {
        kernel_min::launch::<F>(
            &client,
            cube_count,
            CubeDim::new_1d(plane_size),
            vectorization,
            handle,
        )
    });
}

const PARTIAL_CUBE_DIMS: &[CubeDim] = &[
    CubeDim::new_1d(1),
    CubeDim::new_1d(3),
    CubeDim::new_1d(5),
    CubeDim::new_1d(7),
    CubeDim::new_1d(15),
    CubeDim::new_1d(31),
    CubeDim::new_1d(32),
    CubeDim::new_1d(33),
    CubeDim::new_1d(40),
    CubeDim::new_1d(48),
    CubeDim::new_1d(63),
    CubeDim::new_1d(64),
    CubeDim::new_1d(67),
    CubeDim::new_2d(5, 3),
    CubeDim::new_2d(7, 5),
    CubeDim::new_3d(3, 5, 3),
];

fn run_partial_plane_op<F, Launch>(
    client: &Client,
    cube_dim: CubeDim,
    vectorization: VectorSize,
    input_f64: &[f64],
    label: &str,
    expect: impl Fn(&[f64], usize, usize, usize, usize) -> Vec<f64>,
    launch: Launch,
) where
    F: Float + num_traits::Float + CubeElement + Display,
    Launch: Fn(CubeDim, TensorArg, TensorArg, TensorArg),
{
    let num_units = cube_dim.num_elems() as usize;
    let input_t: Vec<F> = input_f64.iter().map(|&x| F::new(x)).collect();
    let output_init: Vec<F> = vec![F::new(0.0); input_t.len()];
    let plane_dim_init = vec![0u32; 1];

    let in_handle = client.create_from_slice(F::as_bytes(&input_t));
    let out_handle = client.create_from_slice(F::as_bytes(&output_init));
    let pd_handle = client.create_from_slice(u32::as_bytes(&plane_dim_init));

    let (shape, strides) = ([input_t.len()], [1]);
    let (pd_shape, pd_strides) = ([1usize], [1usize]);

    unsafe {
        launch(
            cube_dim,
            TensorArg::from_raw_parts(in_handle.clone(), strides.into(), shape.into()),
            TensorArg::from_raw_parts(out_handle.clone(), strides.into(), shape.into()),
            TensorArg::from_raw_parts(pd_handle.clone(), pd_strides.into(), pd_shape.into()),
        );
    }

    let pd_bytes = client.read_one_unchecked(pd_handle);
    let plane_dim = u32::from_bytes(&pd_bytes)[0] as usize;
    assert!(plane_dim >= 1, "{label}: invalid PLANE_DIM={plane_dim}");

    let mut expected_f64 = vec![0.0; input_f64.len()];
    let mut base = 0;
    while base < num_units {
        let end = (base + plane_dim).min(num_units);
        let plane_expected = expect(input_f64, base, end, vectorization, plane_dim);
        expected_f64[base * vectorization..end * vectorization].copy_from_slice(&plane_expected);
        base = end;
    }

    let expected_t: Vec<F> = expected_f64.iter().map(|&x| F::new(x)).collect();
    let actual_bytes = client.read_one_unchecked(out_handle);
    let actual_t = F::from_bytes(&actual_bytes);
    let tol = 1e-4_f32.max(F::epsilon().to_f32().unwrap() * 8.0);

    for (idx, (&a, &e)) in actual_t.iter().zip(expected_t.iter()).enumerate() {
        let af = a.to_f32().unwrap();
        let ef = e.to_f32().unwrap();
        let diff = (af - ef).abs();
        let limit = tol * ef.abs().max(1.0);
        assert!(
            diff <= limit,
            "{label} mismatch for cube_dim={cube_dim:?} plane_dim={plane_dim} vec={vectorization} idx={idx} (unit={}, lane={}): actual={af} expected={ef} diff={diff} limit={limit}",
            idx / vectorization,
            (idx / vectorization) % plane_dim
        );
    }
}

fn partial_sum_inputs(len: usize) -> Vec<f64> {
    // Negative entries are -0.5 while positive entries are integers 1..=4 spaced at most once
    // every 7 lanes, so no contiguous plane slice of any width can cancel to zero.
    (0..len)
        .map(|u| {
            if u % 7 == 2 {
                -0.5
            } else {
                ((u % 4) + 1) as f64
            }
        })
        .collect()
}

fn partial_prod_inputs(len: usize) -> Vec<f64> {
    // Alternating 3/2 and -3/4 is exact in f16/bf16/f32, keeps products bounded well below f16
    // overflow up to wave64 (<= 58), and yields magnitude 3^k / 2^m != 1 for every non-empty
    // contiguous plane slice regardless of plane width (including 3, 4, 12, 32, and 64).
    (0..len)
        .map(|u| if u % 2 == 0 { 1.5 } else { -0.75 })
        .collect()
}

fn partial_minmax_inputs(len: usize) -> Vec<f64> {
    (0..len)
        .map(|u| ((u * 13 + 5) % 29) as f64 - 14.0)
        .collect()
}

fn expect_reduce(
    input: &[f64],
    base: usize,
    end: usize,
    vec_size: usize,
    op: impl Fn(f64, f64) -> f64,
    check_non_trivial: impl Fn(f64),
) -> Vec<f64> {
    let active = end - base;
    let mut reduced = input[base * vec_size..(base + 1) * vec_size].to_vec();
    for u in (base + 1)..end {
        for v in 0..vec_size {
            reduced[v] = op(reduced[v], input[u * vec_size + v]);
        }
    }
    for &r in &reduced {
        check_non_trivial(r);
    }
    let mut out = Vec::with_capacity(active * vec_size);
    for _ in 0..active {
        out.extend_from_slice(&reduced);
    }
    out
}

fn expect_inclusive(
    input: &[f64],
    base: usize,
    end: usize,
    vec_size: usize,
    op: impl Fn(f64, f64) -> f64,
) -> Vec<f64> {
    let active = end - base;
    let mut out = vec![0.0; active * vec_size];
    let mut acc = input[base * vec_size..(base + 1) * vec_size].to_vec();
    out[0..vec_size].copy_from_slice(&acc);
    for lane in 1..active {
        for v in 0..vec_size {
            acc[v] = op(acc[v], input[(base + lane) * vec_size + v]);
        }
        out[lane * vec_size..(lane + 1) * vec_size].copy_from_slice(&acc);
    }
    out
}

fn expect_exclusive(
    input: &[f64],
    base: usize,
    end: usize,
    vec_size: usize,
    identity: f64,
    op: impl Fn(f64, f64) -> f64,
) -> Vec<f64> {
    let active = end - base;
    let mut out = vec![0.0; active * vec_size];
    let mut acc = vec![identity; vec_size];
    for lane in 0..active {
        out[lane * vec_size..(lane + 1) * vec_size].copy_from_slice(&acc);
        for v in 0..vec_size {
            acc[v] = op(acc[v], input[(base + lane) * vec_size + v]);
        }
    }
    out
}

/// Tests `polyfills::plane::{plane_reduce, plane_reduce_inclusive, plane_reduce_exclusive}`
/// directly across partial trailing planes, non-power-of-2 single planes, and 2D/3D cubes.
pub fn test_plane_reduce_polyfill_partial<
    TestRuntime: Runtime,
    F: Float + num_traits::Float + CubeElement + Display,
>(
    client: Client,
) {
    if !client.features().plane.contains(Plane::Ops) {
        return;
    }

    let vectorization = 1;
    for &cube_dim in PARTIAL_CUBE_DIMS {
        let len = cube_dim.num_elems() as usize * vectorization;
        let sum_in = partial_sum_inputs(len);
        let prod_in = partial_prod_inputs(len);
        let minmax_in = partial_minmax_inputs(len);

        run_partial_plane_op::<F, _>(
            &client,
            cube_dim,
            vectorization,
            &sum_in,
            "polyfill plane_reduce sum",
            |inp, b, e, v, _| {
                expect_reduce(
                    inp,
                    b,
                    e,
                    v,
                    |a, x| a + x,
                    |s| assert!(s.abs() > 1e-3, "sum test input cancelled to zero"),
                )
            },
            |cd, inp, out, pd| {
                kernel_polyfill_reduce_sum::launch::<F>(
                    &client,
                    CubeCount::Static(1, 1, 1),
                    cd,
                    vectorization,
                    inp,
                    out,
                    pd,
                )
            },
        );
        run_partial_plane_op::<F, _>(
            &client,
            cube_dim,
            vectorization,
            &prod_in,
            "polyfill plane_reduce prod",
            |inp, b, e, v, _| {
                expect_reduce(
                    inp,
                    b,
                    e,
                    v,
                    |a, x| a * x,
                    |p| assert!((p.abs() - 1.0).abs() > 1e-3, "prod test input was unit"),
                )
            },
            |cd, inp, out, pd| {
                kernel_polyfill_reduce_prod::launch::<F>(
                    &client,
                    CubeCount::Static(1, 1, 1),
                    cd,
                    vectorization,
                    inp,
                    out,
                    pd,
                )
            },
        );
        run_partial_plane_op::<F, _>(
            &client,
            cube_dim,
            vectorization,
            &minmax_in,
            "polyfill plane_reduce min",
            |inp, b, e, v, _| expect_reduce(inp, b, e, v, f64::min, |_| {}),
            |cd, inp, out, pd| {
                kernel_polyfill_reduce_min::launch::<F>(
                    &client,
                    CubeCount::Static(1, 1, 1),
                    cd,
                    vectorization,
                    inp,
                    out,
                    pd,
                )
            },
        );
        run_partial_plane_op::<F, _>(
            &client,
            cube_dim,
            vectorization,
            &minmax_in,
            "polyfill plane_reduce max",
            |inp, b, e, v, _| expect_reduce(inp, b, e, v, f64::max, |_| {}),
            |cd, inp, out, pd| {
                kernel_polyfill_reduce_max::launch::<F>(
                    &client,
                    CubeCount::Static(1, 1, 1),
                    cd,
                    vectorization,
                    inp,
                    out,
                    pd,
                )
            },
        );
        run_partial_plane_op::<F, _>(
            &client,
            cube_dim,
            vectorization,
            &sum_in,
            "polyfill plane_reduce_inclusive sum",
            |inp, b, e, v, _| expect_inclusive(inp, b, e, v, |a, x| a + x),
            |cd, inp, out, pd| {
                kernel_polyfill_inclusive_sum::launch::<F>(
                    &client,
                    CubeCount::Static(1, 1, 1),
                    cd,
                    vectorization,
                    inp,
                    out,
                    pd,
                )
            },
        );
        run_partial_plane_op::<F, _>(
            &client,
            cube_dim,
            vectorization,
            &prod_in,
            "polyfill plane_reduce_inclusive prod",
            |inp, b, e, v, _| expect_inclusive(inp, b, e, v, |a, x| a * x),
            |cd, inp, out, pd| {
                kernel_polyfill_inclusive_prod::launch::<F>(
                    &client,
                    CubeCount::Static(1, 1, 1),
                    cd,
                    vectorization,
                    inp,
                    out,
                    pd,
                )
            },
        );
        run_partial_plane_op::<F, _>(
            &client,
            cube_dim,
            vectorization,
            &sum_in,
            "polyfill plane_reduce_exclusive sum",
            |inp, b, e, v, _| expect_exclusive(inp, b, e, v, 0.0, |a, x| a + x),
            |cd, inp, out, pd| {
                kernel_polyfill_exclusive_sum::launch::<F>(
                    &client,
                    CubeCount::Static(1, 1, 1),
                    cd,
                    vectorization,
                    inp,
                    out,
                    pd,
                )
            },
        );
        run_partial_plane_op::<F, _>(
            &client,
            cube_dim,
            vectorization,
            &prod_in,
            "polyfill plane_reduce_exclusive prod",
            |inp, b, e, v, _| expect_exclusive(inp, b, e, v, 1.0, |a, x| a * x),
            |cd, inp, out, pd| {
                kernel_polyfill_exclusive_prod::launch::<F>(
                    &client,
                    CubeCount::Static(1, 1, 1),
                    cd,
                    vectorization,
                    inp,
                    out,
                    pd,
                )
            },
        );
    }
}

/// Tests `plane_sum`, `plane_prod`, `plane_min`, and `plane_max` across partial trailing planes,
/// non-power-of-2 single planes, and 2D/3D cubes.
pub fn test_plane_ops_partial<
    TestRuntime: Runtime,
    F: Float + num_traits::Float + CubeElement + Display,
>(
    client: Client,
) {
    if !client.features().plane.contains(Plane::Ops) {
        return;
    }

    let vectorization = 1;
    for &cube_dim in PARTIAL_CUBE_DIMS {
        let len = cube_dim.num_elems() as usize * vectorization;
        let sum_in = partial_sum_inputs(len);
        let prod_in = partial_prod_inputs(len);
        let minmax_in = partial_minmax_inputs(len);

        run_partial_plane_op::<F, _>(
            &client,
            cube_dim,
            vectorization,
            &sum_in,
            "plane_sum partial",
            |inp, b, e, v, _| expect_reduce(inp, b, e, v, |a, x| a + x, |_| {}),
            |cd, inp, out, pd| {
                kernel_plane_sum_all_lanes::launch::<F>(
                    &client,
                    CubeCount::Static(1, 1, 1),
                    cd,
                    vectorization,
                    inp,
                    out,
                    pd,
                )
            },
        );
        run_partial_plane_op::<F, _>(
            &client,
            cube_dim,
            vectorization,
            &prod_in,
            "plane_prod partial",
            |inp, b, e, v, _| expect_reduce(inp, b, e, v, |a, x| a * x, |_| {}),
            |cd, inp, out, pd| {
                kernel_plane_prod_all_lanes::launch::<F>(
                    &client,
                    CubeCount::Static(1, 1, 1),
                    cd,
                    vectorization,
                    inp,
                    out,
                    pd,
                )
            },
        );
        run_partial_plane_op::<F, _>(
            &client,
            cube_dim,
            vectorization,
            &minmax_in,
            "plane_min partial",
            |inp, b, e, v, _| expect_reduce(inp, b, e, v, f64::min, |_| {}),
            |cd, inp, out, pd| {
                kernel_plane_min_all_lanes::launch::<F>(
                    &client,
                    CubeCount::Static(1, 1, 1),
                    cd,
                    vectorization,
                    inp,
                    out,
                    pd,
                )
            },
        );
        run_partial_plane_op::<F, _>(
            &client,
            cube_dim,
            vectorization,
            &minmax_in,
            "plane_max partial",
            |inp, b, e, v, _| expect_reduce(inp, b, e, v, f64::max, |_| {}),
            |cd, inp, out, pd| {
                kernel_plane_max_all_lanes::launch::<F>(
                    &client,
                    CubeCount::Static(1, 1, 1),
                    cd,
                    vectorization,
                    inp,
                    out,
                    pd,
                )
            },
        );
    }
}

/// Plane reduction over a cube smaller than the plane, where the upper lanes are inactive.
/// Inputs are strictly positive so a fold reaching an inactive lane shows up in the result.
pub fn test_plane_min_partial<
    TestRuntime: Runtime,
    F: Float + num_traits::Float + CubeElement + Display,
>(
    client: Client,
) {
    let vectorization = 1;
    // Below the minimum plane width of any supported backend.
    let cube_dim = 4usize;
    let buffer_len = 32usize;

    let input: Vec<f64> = (0..buffer_len).map(|x| (x + 1) as f64).collect();

    let mut expected = input.clone();
    expected[0] = input[..cube_dim]
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);

    let input: Vec<F> = input.into_iter().map(|x| F::new(x)).collect();
    let expected: Vec<F> = expected.into_iter().map(|x| F::new(x)).collect();

    test_plane_operation::<F, _>(&input, &expected, client.clone(), |cube_count, handle| {
        kernel_min::launch::<F>(
            &client,
            cube_count,
            CubeDim::new_1d(cube_dim as u32),
            vectorization,
            handle,
        )
    });
}

pub fn test_plane_all<
    TestRuntime: Runtime,
    F: Float + num_traits::Float + CubeElement + Display,
>(
    client: Client,
) {
    let vectorization = 1; // Vectorization can't work for all/any
    let plane_size = 32;
    let mut input: Vec<f64> = (0..plane_size * vectorization as u32)
        .map(|x| (x % 5) as f64) // the predicate is x < 5 which is always satisfied at this step.
        .collect();

    for k in 0..vectorization {
        if k % 2 == 0 {
            input[4 * vectorization + k] = 10.0; // Make all even batches false by setting an element to be > 5.
        }
    }

    let expected: Vec<f64> = (0..input.len())
        .map(|x| ((x % vectorization) % 2) as f64)
        .collect();

    let input: Vec<F> = input.into_iter().map(|x| F::new(x)).collect();
    let expected: Vec<F> = expected.into_iter().map(|x| F::new(x)).collect();

    test_plane_operation::<F, _>(&input, &expected, client.clone(), |cube_count, handle| {
        kernel_all::launch::<F>(&client, cube_count, CubeDim::new_1d(plane_size), handle)
    });
}

pub fn test_plane_any<
    TestRuntime: Runtime,
    F: Float + num_traits::Float + CubeElement + Display,
>(
    client: Client,
) {
    let vectorization = 1; // Vectorization can't work for all/any
    let plane_size = 32;
    let mut input: Vec<f64> = (0..plane_size * vectorization as u32)
        .map(|x| (x % 5) as f64) // the predicate is x > 5 which is never satisfied at this step.
        .collect();

    for k in 0..vectorization {
        if k % 2 == 0 {
            input[4 * vectorization + k] = 10.0; // Make all even batches true by setting an element to be > 5.
        }
    }

    let expected: Vec<f64> = (0..input.len())
        .map(|x| (1 - (x % vectorization) % 2) as f64)
        .collect();

    let input: Vec<F> = input.into_iter().map(|x| F::new(x)).collect();
    let expected: Vec<F> = expected.into_iter().map(|x| F::new(x)).collect();

    test_plane_operation::<F, _>(&input, &expected, client.clone(), |cube_count, handle| {
        kernel_any::launch::<F>(&client, cube_count, CubeDim::new_1d(plane_size), handle)
    });
}

pub fn test_plane_ballot<TestRuntime: Runtime>(client: Client) {
    if !client.features().plane.contains(Plane::Ops) {
        // Can't execute the test.
        return;
    }

    let handle = client.empty(size_of::<u32>() * 4);
    let (shape, strides) = ([1], [1]);

    unsafe {
        kernel_ballot::launch(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(32),
            TensorArg::from_raw_parts(handle.clone(), strides.into(), shape.into()),
        )
    }

    let expected = [0b1111_1111, 0, 0, 0];
    let actual = client.read_one_unchecked(handle);

    assert_eq!(u32::from_bytes(&actual), &expected);
}

/// A backend advertising non-uniform control flow counts only the lanes that reach a vote.
pub fn test_plane_diverged_votes<TestRuntime: Runtime>(client: Client) {
    let plane = client.features().plane;
    if !plane.contains(Plane::Ops) || !plane.contains(Plane::NonUniformControlFlow) {
        // Can't execute the test.
        return;
    }

    let handle = client.empty(size_of::<u32>() * 4 * 3);
    let (shape, strides) = ([3], [1]);

    unsafe {
        kernel_diverged_votes::launch(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(32),
            TensorArg::from_raw_parts(handle.clone(), strides.into(), shape.into()),
        )
    }

    // The ballot, then `all` held and `any` did not among the lanes that voted.
    let expected = [0b1111_1111, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0];
    let actual = client.read_one_unchecked(handle);

    assert_eq!(u32::from_bytes(&actual), &expected);
}

pub fn test_plane_elect<
    TestRuntime: Runtime,
    F: Float + num_traits::Float + CubeElement + Display,
>(
    client: Client,
) {
    let plane_size = 32;
    let input = vec![0.0; plane_size as usize];

    let mut expected = input.clone();
    expected[20] = 1.0;

    let input: Vec<F> = input.into_iter().map(|x| F::new(x)).collect();
    let expected: Vec<F> = expected.into_iter().map(|x| F::new(x)).collect();

    test_plane_operation::<F, _>(&input, &expected, client.clone(), |cube_count, handle| {
        kernel_elect::launch::<F>(&client, cube_count, CubeDim::new_1d(plane_size), handle);
    });
}

pub fn test_plane_broadcast<
    TestRuntime: Runtime,
    F: Float + num_traits::Float + CubeElement + Display,
>(
    client: Client,
    vectorization: VectorSize,
) {
    let plane_size = 32;
    let input: Vec<f64> = (0..plane_size * vectorization as u32)
        .map(|x| x as f64)
        .collect();
    let mut expected = input.clone();

    for v in 0..vectorization {
        expected[v] = input[v + 2 * vectorization];
    }
    let input: Vec<F> = input.into_iter().map(|x| F::new(x)).collect();
    let expected: Vec<F> = expected.into_iter().map(|x| F::new(x)).collect();

    test_plane_operation::<F, _>(&input, &expected, client.clone(), |cube_count, handle| {
        kernel_broadcast::launch::<F>(
            &client,
            cube_count,
            CubeDim::new_1d(plane_size),
            vectorization,
            handle,
        )
    });
}

pub fn test_plane_shuffle<
    TestRuntime: Runtime,
    F: Float + num_traits::Float + CubeElement + Display,
>(
    client: Client,
    vectorization: VectorSize,
) {
    let plane_size = client.properties().hardware.plane_size_max;
    let input: Vec<f64> = (0..plane_size * vectorization as u32)
        .map(|x| x as f64)
        .collect();
    let mut expected = input.clone();

    // All lanes read from lane 0 (same as broadcast(value, 0))
    expected[..vectorization].copy_from_slice(&input[..vectorization]);

    let input: Vec<F> = input.into_iter().map(|x| F::new(x)).collect();
    let expected: Vec<F> = expected.into_iter().map(|x| F::new(x)).collect();

    test_plane_operation::<F, _>(&input, &expected, client.clone(), |cube_count, handle| {
        kernel_shuffle::launch::<F>(
            &client,
            cube_count,
            CubeDim::new_1d(plane_size),
            vectorization,
            handle,
        )
    });
}

pub fn test_plane_shuffle_xor<
    TestRuntime: Runtime,
    F: Float + num_traits::Float + CubeElement + Display,
>(
    client: Client,
    vectorization: VectorSize,
) {
    let plane_size = 32;
    let input: Vec<f64> = (0..plane_size * vectorization as u32)
        .map(|x| x as f64)
        .collect();
    let mut expected = input.clone();

    // XOR with mask=1: lane i gets value from lane (i XOR 1)
    // So lane 0 <-> 1, lane 2 <-> 3, lane 4 <-> 5, etc.
    for lane in 0..plane_size as usize {
        let partner = lane ^ 1;
        for v in 0..vectorization {
            expected[lane * vectorization + v] = input[partner * vectorization + v];
        }
    }

    let input: Vec<F> = input.into_iter().map(|x| F::new(x)).collect();
    let expected: Vec<F> = expected.into_iter().map(|x| F::new(x)).collect();

    test_plane_operation::<F, _>(&input, &expected, client.clone(), |cube_count, handle| {
        kernel_shuffle_xor::launch::<F>(
            &client,
            cube_count,
            CubeDim::new_1d(plane_size),
            vectorization,
            handle,
        )
    });
}

pub fn test_plane_shuffle_up<
    TestRuntime: Runtime,
    F: Float + num_traits::Float + CubeElement + Display,
>(
    client: Client,
    vectorization: VectorSize,
) {
    let plane_size = client.properties().hardware.plane_size_max;
    let input: Vec<f64> = (0..plane_size * vectorization as u32)
        .map(|x| x as f64)
        .collect();
    let mut expected = input.clone();

    // Unit 0's read is indeterminate, so the kernel skips its write and it keeps its input.
    for lane in 1..plane_size as usize {
        for v in 0..vectorization {
            expected[lane * vectorization + v] = input[(lane - 1) * vectorization + v];
        }
    }

    let input: Vec<F> = input.into_iter().map(|x| F::new(x)).collect();
    let expected: Vec<F> = expected.into_iter().map(|x| F::new(x)).collect();

    test_plane_operation::<F, _>(&input, &expected, client.clone(), |cube_count, handle| {
        kernel_shuffle_up::launch::<F>(
            &client,
            cube_count,
            CubeDim::new_1d(plane_size),
            vectorization,
            handle,
        )
    });
}

pub fn test_plane_shuffle_down<
    TestRuntime: Runtime,
    F: Float + num_traits::Float + CubeElement + Display,
>(
    client: Client,
    vectorization: VectorSize,
) {
    let plane_size = client.properties().hardware.plane_size_max;
    let input: Vec<f64> = (0..plane_size * vectorization as u32)
        .map(|x| x as f64)
        .collect();
    let mut expected = input.clone();

    // The last unit's read is indeterminate, so the kernel skips its write and it keeps its input.
    for lane in 0..(plane_size - 1) as usize {
        for v in 0..vectorization {
            expected[lane * vectorization + v] = input[(lane + 1) * vectorization + v];
        }
    }

    let input: Vec<F> = input.into_iter().map(|x| F::new(x)).collect();
    let expected: Vec<F> = expected.into_iter().map(|x| F::new(x)).collect();

    test_plane_operation::<F, _>(&input, &expected, client.clone(), |cube_count, handle| {
        kernel_shuffle_down::launch::<F>(
            &client,
            cube_count,
            CubeDim::new_1d(plane_size),
            vectorization,
            handle,
        )
    });
}

fn test_plane_operation<F: Float + num_traits::Float + CubeElement + Display, Launch>(
    input: &[F],
    expected: &[F],
    client: Client,
    launch: Launch,
) where
    Launch: Fn(CubeCount, TensorArg),
{
    if !client.features().plane.contains(Plane::Ops) {
        // Can't execute the test.
        return;
    }

    let handle = client.create_from_slice(F::as_bytes(input));
    let (shape, strides) = ([input.len()], [1]);

    unsafe {
        launch(
            CubeCount::Static(1, 1, 1),
            TensorArg::from_raw_parts(handle.clone(), strides.into(), shape.into()),
        )
    }

    assert_equals_approx::<F>(&client, handle, expected, 1e-5);
}

#[allow(missing_docs)]
#[macro_export]
macro_rules! testgen_plane {
    () => {
        use super::*;

        fn impl_test_plane_sum(vectorization: VectorSize) {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::plane::test_plane_sum::<TestRuntime, FloatType>(
                client.clone(),
                vectorization,
            );
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_sum_vec1() {
            impl_test_plane_sum(1);
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_sum_vec2() {
            impl_test_plane_sum(2);
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_sum_vec4() {
            impl_test_plane_sum(4);
        }

        fn impl_test_plane_inclusive_sum(vectorization: VectorSize) {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::plane::test_plane_inclusive_sum::<TestRuntime, FloatType>(
                client.clone(),
                vectorization,
            );
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_inclusive_sum_vec1() {
            impl_test_plane_inclusive_sum(1);
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_inclusive_sum_vec2() {
            impl_test_plane_inclusive_sum(2);
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_inclusive_sum_vec4() {
            impl_test_plane_inclusive_sum(4);
        }

        fn impl_test_plane_exclusive_sum(vectorization: VectorSize) {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::plane::test_plane_exclusive_sum::<TestRuntime, FloatType>(
                client.clone(),
                vectorization,
            );
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_exclusive_sum_vec1() {
            impl_test_plane_exclusive_sum(1);
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_exclusive_sum_vec2() {
            impl_test_plane_exclusive_sum(2);
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_exclusive_sum_vec4() {
            impl_test_plane_exclusive_sum(4);
        }

        fn impl_test_plane_prod(vectorization: VectorSize) {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::plane::test_plane_prod::<TestRuntime, FloatType>(
                client.clone(),
                vectorization,
            );
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_prod_vec1() {
            impl_test_plane_prod(1);
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_prod_vec2() {
            impl_test_plane_prod(2);
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_prod_vec4() {
            impl_test_plane_prod(4);
        }

        fn impl_test_plane_inclusive_prod(vectorization: VectorSize) {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::plane::test_plane_inclusive_prod::<TestRuntime, FloatType>(
                client.clone(),
                vectorization,
            );
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_inclusive_prod_vec1() {
            impl_test_plane_inclusive_prod(1);
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_inclusive_prod_vec2() {
            impl_test_plane_inclusive_prod(2);
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_inclusive_prod_vec4() {
            impl_test_plane_inclusive_prod(4);
        }

        fn impl_test_plane_exclusive_prod(vectorization: VectorSize) {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::plane::test_plane_exclusive_prod::<TestRuntime, FloatType>(
                client.clone(),
                vectorization,
            );
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_exclusive_prod_vec1() {
            impl_test_plane_exclusive_prod(1);
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_exclusive_prod_vec2() {
            impl_test_plane_exclusive_prod(2);
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_exclusive_prod_vec4() {
            impl_test_plane_exclusive_prod(4);
        }

        fn impl_test_plane_max(vectorization: VectorSize) {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::plane::test_plane_max::<TestRuntime, FloatType>(
                client.clone(),
                vectorization,
            );
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_max_vec1() {
            impl_test_plane_max(1);
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_max_vec2() {
            impl_test_plane_max(2);
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_max_vec4() {
            impl_test_plane_max(4);
        }

        fn impl_test_plane_min(vectorization: VectorSize) {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::plane::test_plane_min::<TestRuntime, FloatType>(
                client.clone(),
                vectorization,
            );
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_min_vec1() {
            impl_test_plane_min(1);
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_min_vec2() {
            impl_test_plane_min(2);
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_min_vec4() {
            impl_test_plane_min(4);
        }

        #[$crate::runtime_tests::test_log::test]
        fn test_plane_min_partial() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::plane::test_plane_min_partial::<TestRuntime, FloatType>(
                client.clone(),
            );
        }

        #[$crate::runtime_tests::test_log::test]
        fn test_plane_reduce_polyfill_partial() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::plane::test_plane_reduce_polyfill_partial::<
                TestRuntime,
                FloatType,
            >(client.clone());
        }

        #[$crate::runtime_tests::test_log::test]
        fn test_plane_ops_partial() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::plane::test_plane_ops_partial::<TestRuntime, FloatType>(
                client.clone(),
            );
        }

        #[$crate::runtime_tests::test_log::test]
        fn test_plane_all() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::plane::test_plane_all::<TestRuntime, FloatType>(
                client.clone(),
            );
        }

        #[$crate::runtime_tests::test_log::test]
        fn test_plane_any() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::plane::test_plane_any::<TestRuntime, FloatType>(
                client.clone(),
            );
        }

        fn impl_test_plane_elect() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::plane::test_plane_elect::<TestRuntime, FloatType>(
                client.clone(),
            );
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_elect_vec1() {
            impl_test_plane_elect();
        }

        fn impl_test_plane_broadcast(vectorization: VectorSize) {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::plane::test_plane_broadcast::<TestRuntime, FloatType>(
                client.clone(),
                vectorization,
            );
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_broadcast_vec1() {
            impl_test_plane_broadcast(1);
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_broadcast_vec2() {
            impl_test_plane_broadcast(2);
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_broadcast_vec4() {
            impl_test_plane_broadcast(4);
        }

        #[$crate::runtime_tests::test_log::test]
        fn test_plane_ballot() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::plane::test_plane_ballot::<TestRuntime>(client.clone());
        }

        #[$crate::runtime_tests::test_log::test]
        fn test_plane_diverged_votes() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::plane::test_plane_diverged_votes::<TestRuntime>(
                client.clone(),
            );
        }

        fn impl_test_plane_shuffle(vectorization: VectorSize) {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::plane::test_plane_shuffle::<TestRuntime, FloatType>(
                client.clone(),
                vectorization,
            );
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_shuffle_vec1() {
            impl_test_plane_shuffle(1);
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_shuffle_vec2() {
            impl_test_plane_shuffle(2);
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_shuffle_vec4() {
            impl_test_plane_shuffle(4);
        }

        fn impl_test_plane_shuffle_xor(vectorization: VectorSize) {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::plane::test_plane_shuffle_xor::<TestRuntime, FloatType>(
                client.clone(),
                vectorization,
            );
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_shuffle_xor_vec1() {
            impl_test_plane_shuffle_xor(1);
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_shuffle_xor_vec2() {
            impl_test_plane_shuffle_xor(2);
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_shuffle_xor_vec4() {
            impl_test_plane_shuffle_xor(4);
        }

        fn impl_test_plane_shuffle_up(vectorization: VectorSize) {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::plane::test_plane_shuffle_up::<TestRuntime, FloatType>(
                client.clone(),
                vectorization,
            );
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_shuffle_up_vec1() {
            impl_test_plane_shuffle_up(1);
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_shuffle_up_vec2() {
            impl_test_plane_shuffle_up(2);
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_shuffle_up_vec4() {
            impl_test_plane_shuffle_up(4);
        }

        fn impl_test_plane_shuffle_down(vectorization: VectorSize) {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::plane::test_plane_shuffle_down::<TestRuntime, FloatType>(
                client.clone(),
                vectorization,
            );
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_shuffle_down_vec1() {
            impl_test_plane_shuffle_down(1);
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_shuffle_down_vec2() {
            impl_test_plane_shuffle_down(2);
        }
        #[$crate::runtime_tests::test_log::test]
        fn test_plane_shuffle_down_vec4() {
            impl_test_plane_shuffle_down(4);
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_inputs_stay_non_trivial_across_plane_widths() {
        for plane_dim in [1usize, 2, 3, 4, 8, 12, 16, 32, 64] {
            for &cube_dim in PARTIAL_CUBE_DIMS {
                let num_units = cube_dim.num_elems() as usize;
                let sum_in = partial_sum_inputs(num_units);
                let prod_in = partial_prod_inputs(num_units);
                let mut base = 0;
                while base < num_units {
                    let end = (base + plane_dim).min(num_units);
                    expect_reduce(
                        &sum_in,
                        base,
                        end,
                        1,
                        |a, x| a + x,
                        |s| {
                            assert!(
                                s.abs() > 1e-3,
                                "sum cancelled for cube_dim={cube_dim:?} plane_dim={plane_dim} slice={base}..{end}"
                            )
                        },
                    );
                    expect_reduce(
                        &prod_in,
                        base,
                        end,
                        1,
                        |a, x| a * x,
                        |p| {
                            assert!(
                                (p.abs() - 1.0).abs() > 1e-3,
                                "prod was unit for cube_dim={cube_dim:?} plane_dim={plane_dim} slice={base}..{end}"
                            )
                        },
                    );
                    base = end;
                }
            }
        }
    }
}
