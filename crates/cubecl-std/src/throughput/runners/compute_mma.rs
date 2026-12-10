//! Throughput probe runners for manual plane MMA (`MmaDefinition::execute_inplace`) and
//! block-scaled plane MMA (`MmaDefinition::execute_scaled`).

use crate::throughput::{KernelSampler, LaunchConfig, verify::verify};
use cubecl::prelude::*;
use cubecl_core as cubecl;
use cubecl_core::ir::{ElemType, FloatKind, IntKind, UIntKind, features::ScaledMmaConfig};
use cubecl_runtime::server::Handle;
use cubecl_runtime::throughput::{CmmaDims, ComputeCmmaConfig, ThroughputError};

/// Independent accumulator chains per plane, hiding tensor-core pipeline latency so the probe
/// measures issue peak rather than a single serial dependency chain.
const CHAIN_COUNT: usize = 4;

/// Builds a verified sampler timing manual plane MMA instructions of `dtype` at `mma_config`.
pub fn build_kernel(
    client: &Client,
    dtype: ElemType,
    mma_config: ComputeCmmaConfig,
    config: LaunchConfig,
) -> Result<KernelSampler, ThroughputError> {
    let (seed_word, seed_bits) = unit_seed(dtype);
    let cube_count = CubeCount::new_1d(config.cube_count as u32);
    build_verified_sampler(
        client,
        mma_config.accumulator_type,
        mma_config.cmma_dims,
        config,
        move |client, out, plane_size, iterations| {
            // SAFETY: `out` holds `plane_size` accumulator scalars, and only the first plane
            // writes `output[UNIT_POS_PLANE]`.
            unsafe {
                compute_mma_throughput::launch_unchecked(
                    client,
                    cube_count.clone(),
                    config.cube_dim,
                    BufferArg::from_raw_parts(out, plane_size),
                    iterations,
                    seed_word,
                    seed_bits,
                    mma_config.cmma_dims,
                    dtype.size(),
                    dtype,
                    mma_config.accumulator_type,
                );
            }
        },
    )
}

/// Builds a verified sampler timing block-scaled plane MMA instructions described by `scaled`.
pub fn build_scaled_kernel(
    client: &Client,
    scaled: ScaledMmaConfig,
    config: LaunchConfig,
) -> Result<KernelSampler, ThroughputError> {
    let dims = CmmaDims::from(&scaled);
    let (input_word, input_bits) = unit_seed(scaled.a_type);
    let (scale_word, scale_bits) = unit_seed(scaled.scales_type);
    let cube_count = CubeCount::new_1d(config.cube_count as u32);
    build_verified_sampler(
        client,
        scaled.cd_type,
        dims,
        config,
        move |client, out, plane_size, iterations| {
            // SAFETY: `out` holds `plane_size` accumulator scalars, and only the first plane
            // writes `output[UNIT_POS_PLANE]`.
            unsafe {
                compute_scaled_mma_throughput::launch_unchecked(
                    client,
                    cube_count.clone(),
                    config.cube_dim,
                    BufferArg::from_raw_parts(out, plane_size),
                    iterations,
                    input_word,
                    input_bits,
                    scale_word,
                    scale_bits,
                    dims,
                    scaled.scales_factor as usize,
                    scaled.a_type.size(),
                    scaled.scales_type.size(),
                    scaled.a_type,
                    scaled.scales_type,
                    scaled.cd_type,
                );
            }
        },
    )
}

/// Allocates the accumulator sink, wraps `launch` in a synced timed sampler, and verifies one pass.
fn build_verified_sampler(
    client: &Client,
    acc_type: ElemType,
    dims: CmmaDims,
    config: LaunchConfig,
    launch: impl Fn(&Client, Handle, usize, usize) + Send + Sync + 'static,
) -> Result<KernelSampler, ThroughputError> {
    let plane_size = mma_plane_size(client, config);
    let ops_count = ops_per_pass(config, plane_size, dims).ok_or(ThroughputError::Unsupported)?;
    let out_len = plane_size.max(config.plane_size);
    let client = client.clone();
    let out = client.empty(out_len * acc_type.size());

    let (verifier, written) = (client.clone(), out.clone());
    let sample = Box::new(move |iterations: usize| {
        let start = cubecl_common::profile::Instant::now();
        launch(&client, out.clone(), out_len, iterations);
        // A failure is not this sync's to report: `verify` checks the output buffer.
        let _ = cubecl_core::future::block_on(client.sync());
        start.elapsed()
    });
    verify(&verifier, &sample, &written)?;

    Ok(KernelSampler::new(sample, ops_count, 1))
}

/// Plane width the target's manual MMA executes at, falling back to `config.plane_size` when
/// unstated.
fn mma_plane_size(client: &Client, config: LaunchConfig) -> usize {
    let lanes = client.target_properties().mma.const_plane_lane_count as usize;
    if lanes > 0 { lanes } else { config.plane_size }
}

/// Total floating-point or integer multiply-add operations retired by one iteration of the launch,
/// or `None` when `plane_size` is invalid, `cube_dim` does not consist of whole planes, or the
/// operation count overflows `usize`.
fn ops_per_pass(config: LaunchConfig, plane_size: usize, dims: CmmaDims) -> Option<usize> {
    let cube_elems = config.cube_dim.num_elems() as usize;
    if plane_size == 0 || !cube_elems.is_multiple_of(plane_size) {
        return None;
    }
    let planes_per_cube = cube_elems / plane_size;
    if planes_per_cube == 0 {
        return None;
    }
    let ops_per_mma = dims
        .m
        .checked_mul(dims.n)?
        .checked_mul(dims.k)?
        .checked_mul(2)?;
    CHAIN_COUNT
        .checked_mul(config.cube_count)?
        .checked_mul(planes_per_cube)?
        .checked_mul(ops_per_mma)
}

/// Finite non-zero bit patterns encoding `1.0` (floats/scales) or `1` (integers) repeated across
/// 32-bit and 64-bit words for bitcast initialization without device `CastOp`s.
fn unit_seed(elem: ElemType) -> (u32, u64) {
    let word = unit_word(elem);
    let bits = match elem {
        ElemType::Float(FloatKind::F64) => 0x3ff0_0000_0000_0000_u64,
        ElemType::Int(IntKind::I64) | ElemType::UInt(UIntKind::U64) => 1_u64,
        _ => (u64::from(word) << 32) | u64::from(word),
    };
    (word, bits)
}

/// A 32-bit word repeating the finite non-zero `1.0` / `1` bit pattern of `elem`.
fn unit_word(elem: ElemType) -> u32 {
    match elem {
        ElemType::Float(FloatKind::E2M1x2) => 0x2222_2222,
        // PTX 8-bit container `e2m1` places the 4-bit value in bits `[5:2]`: `0b0010 << 2 = 0x08`.
        ElemType::Float(FloatKind::E2M1) => 0x0808_0808,
        ElemType::Float(FloatKind::E2M3) => 0x0808_0808,
        ElemType::Float(FloatKind::E3M2) => 0x0c0c_0c0c,
        ElemType::Float(FloatKind::E4M3) => 0x3838_3838,
        ElemType::Float(FloatKind::E5M2) => 0x3c3c_3c3c,
        ElemType::Float(FloatKind::UE8M0) => 0x7f7f_7f7f,
        ElemType::Float(FloatKind::F16) => 0x3c00_3c00,
        ElemType::Float(FloatKind::BF16) => 0x3f80_3f80,
        ElemType::Float(FloatKind::F32 | FloatKind::TF32 | FloatKind::Flex32) => 0x3f80_0000,
        ElemType::Float(FloatKind::F64) => 0x3ff0_0000,
        ElemType::Int(IntKind::I8) | ElemType::UInt(UIntKind::U8) => 0x0101_0101,
        ElemType::Int(IntKind::I16) | ElemType::UInt(UIntKind::U16) => 0x0001_0001,
        _ => 0x0000_0001,
    }
}

/// Reinterprets the repeated seed bits into a `Vector<T, N>` without emitting any `CastOp`.
#[cube]
fn seed_vector<T: Scalar, N: Size>(
    #[comptime] elem_bytes: usize,
    seed_word: u32,
    seed_bits: u64,
) -> Vector<T, N> {
    let n = N::value().comptime();
    let vec_bytes = comptime!(n * elem_bytes);
    match vec_bytes {
        1 => Vector::<T, N>::reinterpret(seed_word as u8),
        2 => Vector::<T, N>::reinterpret(seed_word as u16),
        4 => Vector::<T, N>::reinterpret(seed_word),
        8 => Vector::<T, N>::reinterpret(seed_bits),
        _ => seed_wide_vector::<T, N>(vec_bytes, seed_word, seed_bits),
    }
}

/// Reinterprets a 64-bit or 32-bit word vector into a `Vector<T, N>` wider than 8 bytes.
#[cube]
fn seed_wide_vector<T: Scalar, N: Size>(
    #[comptime] vec_bytes: usize,
    seed_word: u32,
    seed_bits: u64,
) -> Vector<T, N> {
    if comptime!(vec_bytes > 0 && vec_bytes.is_multiple_of(8)) {
        seed_u64_vector::<T, N>(vec_bytes, seed_bits)
    } else {
        seed_u32_vector::<T, N>(vec_bytes, seed_word)
    }
}

/// Reinterprets a vector of 64-bit seed words into a `Vector<T, N>` of `vec_bytes` bytes.
#[cube]
fn seed_u64_vector<T: Scalar, N: Size>(
    #[comptime] vec_bytes: usize,
    seed_bits: u64,
) -> Vector<T, N> {
    let size!(NW) = comptime!(vec_bytes / 8usize);
    Vector::<T, N>::reinterpret(Vector::<u64, NW>::new(seed_bits))
}

/// Reinterprets a vector of 32-bit seed words into a `Vector<T, N>` of `vec_bytes` bytes.
#[cube]
fn seed_u32_vector<T: Scalar, N: Size>(
    #[comptime] vec_bytes: usize,
    seed_word: u32,
) -> Vector<T, N> {
    comptime!(assert!(
        vec_bytes > 0 && vec_bytes.is_multiple_of(4),
        "wide matrix operand vector byte width should be a non-zero multiple of 4"
    ));
    let size!(NW) = comptime!(vec_bytes / 4usize);
    Vector::<T, N>::reinterpret(Vector::<u32, NW>::new(seed_word))
}

/// Fills an operand register array of `count` vectors with the bitcast seed.
#[cube]
fn fill_operand<T: Scalar, N: Size>(
    #[comptime] count: usize,
    #[comptime] elem_bytes: usize,
    seed_word: u32,
    seed_bits: u64,
) -> Array<Vector<T, N>> {
    let mut registers = Array::<Vector<T, N>>::new(count);
    let value = seed_vector::<T, N>(elem_bytes, seed_word, seed_bits);
    #[unroll]
    for i in 0..count {
        registers[i] = value;
    }
    registers
}

/// Fills an accumulator register array of `vector_count` vectors with `seed`, keeping each
/// chain's initial value distinct so pure LLVM intrinsics cannot CSE chains together.
#[cube]
fn fill_accumulator_vector_count<ACC: Numeric, N: Size>(
    #[comptime] vector_count: usize,
    #[comptime] seed: i32,
) -> Array<Vector<ACC, N>> {
    let mut registers = Array::<Vector<ACC, N>>::new(vector_count);
    let init = Vector::<ACC, N>::new(ACC::cast_from(seed));
    #[unroll]
    for i in 0..vector_count {
        registers[i] = init;
    }
    registers
}

/// Sums every element of `chain` into a single `ACC` scalar.
#[cube]
fn sum_chain<ACC: Numeric, N: Size>(
    chain: &Array<Vector<ACC, N>>,
    #[comptime] count: usize,
) -> ACC {
    let mut sum = ACC::cast_from(0);
    #[unroll]
    for i in 0..count {
        let vec = chain[i];
        #[unroll]
        for lane in 0..N::value() {
            sum += vec.extract(lane);
        }
    }
    sum
}

/// Sums all four accumulator chains so no instruction can be dead-code eliminated.
#[cube]
fn sum_chains<ACC: Numeric, N: Size>(
    c0: &Array<Vector<ACC, N>>,
    c1: &Array<Vector<ACC, N>>,
    c2: &Array<Vector<ACC, N>>,
    c3: &Array<Vector<ACC, N>>,
    #[comptime] count: usize,
) -> ACC {
    sum_chain(c0, count) + sum_chain(c1, count) + sum_chain(c2, count) + sum_chain(c3, count)
}

/// Updates `dst` from `src` after `MmaDefinition::execute_scaled`, which returns a new
/// accumulator array rather than updating its input in place.
#[cube]
fn copy_accumulator<ACC: Numeric, NC: Size>(
    dst: &mut Array<Vector<ACC, NC>>,
    src: &Array<Vector<ACC, NC>>,
    #[comptime] acc_count: usize,
) {
    #[unroll]
    for i in 0..acc_count {
        dst[i] = src[i];
    }
}

/// Times manual plane MMA throughput across `CHAIN_COUNT` independent accumulators per plane.
///
/// # Operands
///
/// - `output`: plane-sized accumulator sink written by the first plane to keep results live.
/// - `n_iter`: loop iterations per launch.
/// - `seed_word`, `seed_bits`: repeated non-zero finite bit patterns for `I`.
/// - `dims`: `m`, `n`, `k` tile dimensions of the instruction.
/// - `input_bytes`: storage size in bytes of `I`.
#[cube(launch_unchecked)]
pub fn compute_mma_throughput<I: Numeric, ACC: Numeric>(
    output: &mut [ACC],
    n_iter: usize,
    seed_word: u32,
    seed_bits: u64,
    #[comptime] dims: CmmaDims,
    #[comptime] input_bytes: usize,
    #[define(I)] _dtype: ElemType,
    #[define(ACC)] _acc: ElemType,
) {
    let CmmaDims { m, n, k } = dims;
    let def = cmma::MmaDefinition::<I, I, ACC>::new(m, n, k);

    let size!(NA) = def.vector_size(cmma::MatrixIdent::A);
    let size!(NB) = def.vector_size(cmma::MatrixIdent::B);
    let size!(NC) = def.vector_size(cmma::MatrixIdent::Accumulator);
    let a_count = def.vectors_per_lane(cmma::MatrixIdent::A);
    let b_count = def.vectors_per_lane(cmma::MatrixIdent::B);
    let acc_count = def.vectors_per_lane(cmma::MatrixIdent::Accumulator);

    let a = fill_operand::<I, NA>(a_count, input_bytes, seed_word, seed_bits);
    let b = fill_operand::<I, NB>(b_count, input_bytes, seed_word, seed_bits);
    let mut c0 = fill_accumulator_vector_count::<ACC, NC>(acc_count, 0);
    let mut c1 = fill_accumulator_vector_count::<ACC, NC>(acc_count, 1);
    let mut c2 = fill_accumulator_vector_count::<ACC, NC>(acc_count, 2);
    let mut c3 = fill_accumulator_vector_count::<ACC, NC>(acc_count, 3);

    for _ in 0..n_iter {
        def.execute_inplace(&a, &b, &mut c0);
        def.execute_inplace(&a, &b, &mut c1);
        def.execute_inplace(&a, &b, &mut c2);
        def.execute_inplace(&a, &b, &mut c3);
    }

    if ABSOLUTE_POS < PLANE_DIM as usize && (UNIT_POS_PLANE as usize) < output.len() {
        output[UNIT_POS_PLANE as usize] = sum_chains(&c0, &c1, &c2, &c3, acc_count);
    }
}

/// Times block-scaled plane MMA throughput across `CHAIN_COUNT` independent accumulators per plane.
///
/// # Operands
///
/// - `output`: plane-sized accumulator sink written by the first plane to keep results live.
/// - `n_iter`: loop iterations per launch.
/// - `input_word`, `input_bits`: repeated non-zero finite bit patterns for `I`.
/// - `scale_word`, `scale_bits`: repeated non-zero finite bit patterns for `S`.
/// - `dims`: `m`, `n`, `k` tile dimensions of the instruction.
/// - `scales_factor`: scale blocks per tile along `k`.
/// - `input_bytes`, `scale_bytes`: storage sizes in bytes of `I` and `S`.
#[cube(launch_unchecked)]
pub fn compute_scaled_mma_throughput<I: Numeric, S: Numeric, ACC: Numeric>(
    output: &mut [ACC],
    n_iter: usize,
    input_word: u32,
    input_bits: u64,
    scale_word: u32,
    scale_bits: u64,
    #[comptime] dims: CmmaDims,
    #[comptime] scales_factor: usize,
    #[comptime] input_bytes: usize,
    #[comptime] scale_bytes: usize,
    #[define(I)] _dtype: ElemType,
    #[define(S)] _scale: ElemType,
    #[define(ACC)] _acc: ElemType,
) {
    let CmmaDims { m, n, k } = dims;
    let def = cmma::MmaDefinition::<I, I, ACC>::new_scaled::<S>(m, n, k, scales_factor);

    let size!(NA) = def.vector_size(cmma::MatrixIdent::A);
    let size!(NB) = def.vector_size(cmma::MatrixIdent::B);
    let size!(NC) = def.vector_size(cmma::MatrixIdent::Accumulator);
    let size!(NS) = def.scales_vector_size();
    let a_count = def.vectors_per_lane(cmma::MatrixIdent::A);
    let b_count = def.vectors_per_lane(cmma::MatrixIdent::B);
    let acc_count = def.vectors_per_lane(cmma::MatrixIdent::Accumulator);

    let a = fill_operand::<I, NA>(a_count, input_bytes, input_word, input_bits);
    let b = fill_operand::<I, NB>(b_count, input_bytes, input_word, input_bits);
    let scales_a = seed_vector::<S, NS>(scale_bytes, scale_word, scale_bits);
    let scales_b = seed_vector::<S, NS>(scale_bytes, scale_word, scale_bits);
    let mut c0 = fill_accumulator_vector_count::<ACC, NC>(acc_count, 0);
    let mut c1 = fill_accumulator_vector_count::<ACC, NC>(acc_count, 1);
    let mut c2 = fill_accumulator_vector_count::<ACC, NC>(acc_count, 2);
    let mut c3 = fill_accumulator_vector_count::<ACC, NC>(acc_count, 3);

    for _ in 0..n_iter {
        let d0 = def.execute_scaled(&a, &b, &c0, scales_a, scales_b);
        let d1 = def.execute_scaled(&a, &b, &c1, scales_a, scales_b);
        let d2 = def.execute_scaled(&a, &b, &c2, scales_a, scales_b);
        let d3 = def.execute_scaled(&a, &b, &c3, scales_a, scales_b);
        copy_accumulator(&mut c0, &d0, acc_count);
        copy_accumulator(&mut c1, &d1, acc_count);
        copy_accumulator(&mut c2, &d2, acc_count);
        copy_accumulator(&mut c3, &d3, acc_count);
    }

    if ABSOLUTE_POS < PLANE_DIM as usize && (UNIT_POS_PLANE as usize) < output.len() {
        output[UNIT_POS_PLANE as usize] = sum_chains(&c0, &c1, &c2, &c3, acc_count);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_word_encodes_non_zero_finite_patterns_for_matrix_types() {
        assert_eq!(unit_word(ElemType::Float(FloatKind::E2M1x2)), 0x2222_2222);
        assert_eq!(unit_word(ElemType::Float(FloatKind::E2M1)), 0x0808_0808);
        assert_eq!(unit_word(ElemType::Float(FloatKind::E4M3)), 0x3838_3838);
        assert_eq!(unit_word(ElemType::Float(FloatKind::E5M2)), 0x3c3c_3c3c);
        assert_eq!(unit_word(ElemType::Float(FloatKind::UE8M0)), 0x7f7f_7f7f);
        assert_eq!(unit_word(ElemType::Float(FloatKind::F16)), 0x3c00_3c00);
        assert_eq!(unit_word(ElemType::Float(FloatKind::BF16)), 0x3f80_3f80);
        assert_eq!(unit_word(ElemType::Float(FloatKind::F32)), 0x3f80_0000);
        assert_eq!(unit_word(ElemType::Int(IntKind::I8)), 0x0101_0101);
        assert_eq!(unit_word(ElemType::UInt(UIntKind::U8)), 0x0101_0101);
    }

    #[test]
    fn unit_seed_builds_64_bit_patterns_for_all_widths() {
        assert_eq!(
            unit_seed(ElemType::Float(FloatKind::F64)).1,
            1.0_f64.to_bits()
        );
        assert_eq!(unit_seed(ElemType::Int(IntKind::I64)).1, 1);
        assert_eq!(unit_seed(ElemType::UInt(UIntKind::U64)).1, 1);
        assert_eq!(
            unit_seed(ElemType::Float(FloatKind::E4M3)).1,
            0x3838_3838_3838_3838
        );
    }

    #[test]
    fn ops_per_pass_rejects_zero_or_non_multiple_plane_sizes() {
        let dims = CmmaDims { m: 16, n: 8, k: 64 };
        let too_small = LaunchConfig {
            cube_dim: CubeDim::new_1d(16),
            cube_count: 64,
            vector_size: 1,
            plane_size: 32,
        };
        let non_multiple = LaunchConfig {
            cube_dim: CubeDim::new_1d(48),
            ..too_small
        };
        assert_eq!(ops_per_pass(too_small, 0, dims), None);
        assert_eq!(ops_per_pass(too_small, 32, dims), None);
        assert_eq!(ops_per_pass(non_multiple, 32, dims), None);
    }

    #[test]
    fn ops_per_pass_counts_chains_cubes_planes_and_tile_fmas() {
        let config = LaunchConfig {
            cube_dim: CubeDim::new_1d(128),
            cube_count: 64,
            vector_size: 1,
            plane_size: 32,
        };
        let dims = CmmaDims { m: 16, n: 8, k: 64 };
        // 4 chains * 64 cubes * 4 planes/cube * (2 * 16 * 8 * 64)
        assert_eq!(ops_per_pass(config, 32, dims), Some(16_777_216));
    }
}
