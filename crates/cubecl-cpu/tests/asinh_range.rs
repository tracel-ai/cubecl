//! Regression test for LLVM `asinh` polyfill across extreme, small, and non-finite inputs (#2388).

use cubecl_core as cubecl;
use cubecl_core::prelude::*;

mod common;

#[cube(launch_unchecked)]
fn asinh_kernel<F: Float>(input: &[F], output: &mut [F]) {
    if ABSOLUTE_POS < input.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS].asinh();
    }
}

fn run_asinh<F: Float + CubeElement>(inputs: &[F]) -> Vec<F> {
    let client = common::client_evaluating(None);
    let in_buf = client.create_from_slice(F::as_bytes(inputs));
    let out_buf = client.empty(core::mem::size_of_val(inputs));
    unsafe {
        asinh_kernel::launch_unchecked::<F>(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(inputs.len() as u32),
            BufferArg::from_raw_parts(in_buf, inputs.len()),
            BufferArg::from_raw_parts(out_buf.clone(), inputs.len()),
        );
    }
    F::from_bytes(&client.read_one_unchecked(out_buf)).to_vec()
}

#[test]
fn asinh_f32_full_range() {
    let inputs: &[f32] = &[
        -1e30,
        -1e20,
        -1e5,
        -1e4,
        -3000.0,
        -100.0,
        -1e-3,
        -1e-6,
        -0.0,
        0.0,
        1e-6,
        1e-3,
        100.0,
        3000.0,
        1e4,
        1e5,
        1e20,
        1e30,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::NAN,
    ];
    let outputs = run_asinh(inputs);
    for (&x, &got) in inputs.iter().zip(&outputs) {
        let want = x.asinh();
        if x.is_nan() {
            assert!(got.is_nan(), "asinh({x}) = {got}, expected NaN");
        } else if x.is_infinite() {
            assert_eq!(got, want, "asinh({x}) = {got}, expected {want}");
        } else if x == 0.0 {
            assert_eq!(got.to_bits(), want.to_bits(), "asinh({x:?}) lost sign bit");
        } else {
            let rel = (got - want).abs() / want.abs();
            assert!(
                got.is_finite() && rel < 1e-5,
                "asinh({x}) = {got}, expected {want} (rel={rel})"
            );
        }
    }
}

#[test]
fn asinh_f64_full_range() {
    let inputs: &[f64] = &[
        -1e200,
        -1e9,
        -1e8,
        -1e4,
        -1e-9,
        -0.0,
        0.0,
        1e-9,
        1e4,
        1e8,
        1e9,
        1e200,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NAN,
    ];
    let outputs = run_asinh(inputs);
    for (&x, &got) in inputs.iter().zip(&outputs) {
        let want = x.asinh();
        if x.is_nan() {
            assert!(got.is_nan(), "asinh({x}) = {got}, expected NaN");
        } else if x.is_infinite() {
            assert_eq!(got, want, "asinh({x}) = {got}, expected {want}");
        } else if x == 0.0 {
            assert_eq!(got.to_bits(), want.to_bits(), "asinh({x:?}) lost sign bit");
        } else {
            let rel = (got - want).abs() / want.abs();
            assert!(
                got.is_finite() && rel < 1e-12,
                "asinh({x}) = {got}, expected {want} (rel={rel})"
            );
        }
    }
}
