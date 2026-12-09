use alloc::boxed::Box;
use cubecl::prelude::*;
use cubecl_common::{e2m1x2, e4m3, ue8m0};
use cubecl_core::{
    self as cubecl,
    ir::{ElemType, FloatKind},
};
use cubecl_runtime::throughput::{CmmaDims, ComputeScaledMmaConfig, ThroughputError};

use crate::throughput::{KernelSampler, LaunchConfig, verify::verify};

/// Independent accumulator chains per plane to hide MMA instruction latency.
const CHAINS: usize = 4;

/// Packed `e2m1x2` word encoding eight `1.0` values (`0x2` is `1.0` in `e2m1`).
const E2M1X2_ONES: u32 = 0x2222_2222;

/// Packed `e4m3` word encoding four `1.0` scales (`0x38` is `1.0` in `e4m3`).
const E4M3_ONES: u32 = 0x3838_3838;

/// Packed `ue8m0` word encoding four `1.0` scales (`0x7f` is `2^0 = 1.0` in `ue8m0`).
const UE8M0_ONES: u32 = 0x7f7f_7f7f;

/// Build a saturating block-scaled MMA throughput sampler for `dtype` and `scaled_config`.
///
/// # Errors
///
/// [`ThroughputError::Unsupported`] when `dtype`, `accumulator_type`, or `scales_type` is not
/// implemented by this probe, or [`ThroughputError::Launch`] when the verification pass fails.
pub fn build_kernel(
    client: &Client,
    dtype: ElemType,
    scaled_config: ComputeScaledMmaConfig,
    config: LaunchConfig,
) -> Result<KernelSampler, ThroughputError> {
    if dtype != ElemType::Float(FloatKind::E2M1x2)
        || scaled_config.accumulator_type != ElemType::Float(FloatKind::F32)
    {
        return Err(ThroughputError::Unsupported);
    }

    match scaled_config.scales_type {
        ElemType::Float(FloatKind::E4M3) => {
            build_for_scales::<e4m3>(client, scaled_config, config, E4M3_ONES)
        }
        ElemType::Float(FloatKind::UE8M0) => {
            build_for_scales::<ue8m0>(client, scaled_config, config, UE8M0_ONES)
        }
        _ => Err(ThroughputError::Unsupported),
    }
}

fn build_for_scales<S: CubeElement + Scalar>(
    client: &Client,
    scaled_config: ComputeScaledMmaConfig,
    config: LaunchConfig,
    scale_word: u32,
) -> Result<KernelSampler, ThroughputError> {
    let client = client.clone();

    let ops_per_mma = 2 * scaled_config.cmma_dims.num_elems();
    let out_elems = config.plane_size;
    let out_bytes = out_elems * core::mem::size_of::<f32>();

    let out = client.empty(out_bytes);

    let (verifier, written) = (client.clone(), out.clone());
    let sample = Box::new(move |iterations: usize| {
        let start = cubecl_common::profile::Instant::now();
        unsafe {
            compute_scaled_mma_throughput::launch_unchecked::<S>(
                &client,
                CubeCount::Static(config.cube_count as u32, 1, 1),
                config.cube_dim,
                BufferArg::from_raw_parts(out.clone(), out_elems),
                iterations,
                scaled_config.cmma_dims,
                scaled_config.scales_factor as usize,
                scale_word,
            )
        };
        // A failure is not this sync's to report: `verify` checks the output.
        let _ = cubecl_core::future::block_on(client.sync());
        start.elapsed()
    });
    verify(&verifier, &sample, &written)?;

    let planes_per_cube = config.cube_dim.num_elems() as usize / config.plane_size;
    let ops_count = config.cube_count * planes_per_cube * CHAINS * ops_per_mma;

    Ok(KernelSampler::new(sample, ops_count, 1))
}

#[cube(launch_unchecked)]
pub fn compute_scaled_mma_throughput<S: Scalar>(
    output: &mut [f32],
    n_iter: usize,
    #[comptime] dims: CmmaDims,
    #[comptime] scales_factor: usize,
    #[comptime] scale_word: u32,
) {
    let CmmaDims { m, n, k } = dims;
    let def = cmma::MmaDefinition::<e2m1x2, e2m1x2, f32>::new_scaled::<S>(m, n, k, scales_factor);

    let size!(NA) = def.vector_size(cmma::MatrixIdent::A);
    let vector_count_a = def.vectors_per_lane(cmma::MatrixIdent::A);
    let size!(NB) = def.vector_size(cmma::MatrixIdent::B);
    let vector_count_b = def.vectors_per_lane(cmma::MatrixIdent::B);
    let size!(NC) = def.vector_size(cmma::MatrixIdent::Accumulator);
    let vector_count_c = def.vectors_per_lane(cmma::MatrixIdent::Accumulator);
    let size!(NS) = def.scales_vector_size();

    let lane = UNIT_POS_PLANE;
    // Distinct per-lane patterns prevent constant folding while every `e2m1` nibble stays finite.
    let word_a = E2M1X2_ONES ^ ((lane & 1u32) << 4u32);
    let word_b = E2M1X2_ONES ^ (((lane >> 1u32) & 1u32) << 4u32);

    let mut registers_a = Array::<Vector<e2m1x2, NA>>::new(vector_count_a);
    #[unroll]
    for i in 0..vector_count_a {
        registers_a[i] = Vector::<e2m1x2, NA>::reinterpret(word_a);
    }

    let mut registers_b = Array::<Vector<e2m1x2, NB>>::new(vector_count_b);
    #[unroll]
    for i in 0..vector_count_b {
        registers_b[i] = Vector::<e2m1x2, NB>::reinterpret(word_b);
    }

    let scale_a = Vector::<S, NS>::reinterpret(scale_word);
    let scale_b = Vector::<S, NS>::reinterpret(scale_word);

    // Independent accumulator chains seeded distinctly so each MMA carries its own accumulator
    // operand and cannot be common-subexpression eliminated.
    let mut c0 = Array::<Vector<f32, NC>>::new(vector_count_c);
    let mut c1 = Array::<Vector<f32, NC>>::new(vector_count_c);
    let mut c2 = Array::<Vector<f32, NC>>::new(vector_count_c);
    let mut c3 = Array::<Vector<f32, NC>>::new(vector_count_c);
    #[unroll]
    for i in 0..vector_count_c {
        let seed = f32::cast_from(lane + (i as u32) * 32u32);
        c0[i] = Vector::new(seed);
        c1[i] = Vector::new(seed + 1.0f32);
        c2[i] = Vector::new(seed + 2.0f32);
        c3[i] = Vector::new(seed + 3.0f32);
    }

    for _ in 0..n_iter {
        let d0 = def.execute_scaled(&registers_a, &registers_b, &c0, scale_a, scale_b);
        let d1 = def.execute_scaled(&registers_a, &registers_b, &c1, scale_a, scale_b);
        let d2 = def.execute_scaled(&registers_a, &registers_b, &c2, scale_a, scale_b);
        let d3 = def.execute_scaled(&registers_a, &registers_b, &c3, scale_a, scale_b);
        #[unroll]
        for i in 0..vector_count_c {
            c0[i] = d0[i];
            c1[i] = d1[i];
            c2[i] = d2[i];
            c3[i] = d3[i];
        }
    }

    // Only the first plane writes so cubes do not contend on output while keeping every chain live.
    if ABSOLUTE_POS < PLANE_DIM as usize {
        let mut sum = 0.0f32;
        #[unroll]
        for i in 0..vector_count_c {
            let combined = c0[i] + c1[i] + c2[i] + c3[i];
            let lanes = combined.vector_size();
            #[unroll]
            for elem in 0..lanes {
                sum += combined.extract(elem);
            }
        }
        output[lane as usize] = sum;
    }
}
