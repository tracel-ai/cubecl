use crate::throughput::{KernelSampler, LaunchConfig, verify::verify};
use alloc::{boxed::Box, vec, vec::Vec};
use cubecl::prelude::*;
use cubecl_core as cubecl;
use cubecl_core::ir::{ElemType, FloatKind, IntKind, UIntKind};
use cubecl_runtime::throughput::{CmmaDims, ComputeCmmaConfig, ThroughputError};

/// Independent `(A, B, Accumulator)` chains retired per plane on every loop step, hiding matrix
/// pipeline latency and defeating common-subexpression elimination across chains when cooperative
/// matrix operations are lowered to vector arithmetic.
const CHAINS: usize = 4;

/// Minimum leading-dimension byte alignment required across cooperative matrix load/store
/// backends (`wmma`, `rocwmma`/MFMA, `simdgroup_matrix`, and `KHR_cooperative_matrix`).
const STRIDE_ALIGN_BYTES: usize = 16;

/// Upper bound on the per-plane accumulator sink allocation so the probe stays well below
/// default storage-buffer binding caps (such as WebGPU's 128 MiB limit) even on large GPUs.
const MAX_OUTPUT_BYTES: usize = 64 << 20;

pub fn build_kernel(
    client: &Client,
    dtype: ElemType,
    cmma_config: ComputeCmmaConfig,
    config: LaunchConfig,
) -> Result<KernelSampler, ThroughputError> {
    let cube_elems = config.cube_dim.num_elems() as usize;
    if config.plane_size == 0
        || cube_elems < config.plane_size
        || !cube_elems.is_multiple_of(config.plane_size)
    {
        return Err(ThroughputError::Unsupported);
    }

    let dims = cmma_config.cmma_dims;
    let input_bytes = dtype.size();
    let acc_type = cmma_config.accumulator_type;
    let acc_bytes = acc_type.size();
    if input_bytes == 0 || acc_bytes == 0 {
        return Err(ThroughputError::Unsupported);
    }

    let a_stride = align_stride(dims.k, input_bytes);
    let b_stride = align_stride(dims.k, input_bytes);
    let c_stride = align_stride(dims.n, acc_bytes);

    let a_tile_elems = dims
        .m
        .checked_mul(a_stride)
        .ok_or(ThroughputError::Unsupported)?;
    let b_tile_elems = b_stride
        .checked_mul(dims.n)
        .ok_or(ThroughputError::Unsupported)?;
    let c_tile_elems = dims
        .m
        .checked_mul(c_stride)
        .ok_or(ThroughputError::Unsupported)?;

    // On adapters advertising a subgroup-size range (`plane_size_min < plane_size_max`), the
    // compiled shader may execute with `plane_size_min` lanes per plane, producing more planes
    // per cube than `cube_elems / config.plane_size`. Size the non-aliasing output sink for the
    // narrowest possible plane width so every active plane writes in bounds.
    let min_plane_size =
        (client.properties().hardware.plane_size_min.max(1) as usize).min(config.plane_size);
    let max_planes_per_cube = (cube_elems / min_plane_size).max(1);
    let max_page_bytes = client.properties().memory.max_page_size as usize;
    let cube_count = capped_cube_count(
        config.cube_count,
        max_planes_per_cube,
        c_tile_elems,
        acc_bytes,
        max_page_bytes,
    )
    .ok_or(ThroughputError::Unsupported)?;

    let out_elems = cube_count
        .checked_mul(max_planes_per_cube)
        .and_then(|planes| planes.checked_mul(CHAINS))
        .and_then(|tiles| tiles.checked_mul(c_tile_elems))
        .ok_or(ThroughputError::Unsupported)?;
    let out_bytes = out_elems
        .checked_mul(acc_bytes)
        .ok_or(ThroughputError::Unsupported)?;

    let lhs_elems = CHAINS * a_tile_elems;
    let rhs_elems = CHAINS * b_tile_elems;
    let init_elems = CHAINS * c_tile_elems;

    let client = client.clone();
    let lhs = client.create_from_slice(&input_seed_bytes(dtype, a_tile_elems, CHAINS));
    let rhs = client.create_from_slice(&input_seed_bytes(dtype, b_tile_elems, CHAINS));
    let acc_init =
        client.create_from_slice(&accumulator_seed_bytes(acc_type, c_tile_elems, CHAINS));
    let out = client.empty(out_bytes);
    let plane_dim_buf = client.empty(core::mem::size_of::<u32>());

    let (verifier, written, plane_dim_read) = (client.clone(), out.clone(), plane_dim_buf.clone());
    let sample = Box::new(move |iterations: usize| {
        let start = cubecl_common::profile::Instant::now();
        // SAFETY: `lhs`, `rhs`, and `acc_init` hold `CHAINS` aligned tiles each, `out` holds
        // `cube_count * max_planes_per_cube * CHAINS` aligned accumulator tiles, and
        // `plane_dim_buf` holds one `u32` written only by `ABSOLUTE_POS == 0`.
        unsafe {
            compute_cmma_throughput::launch_unchecked(
                &client,
                CubeCount::Static(cube_count as u32, 1, 1),
                config.cube_dim,
                BufferArg::from_raw_parts(lhs.clone(), lhs_elems),
                BufferArg::from_raw_parts(rhs.clone(), rhs_elems),
                BufferArg::from_raw_parts(acc_init.clone(), init_elems),
                BufferArg::from_raw_parts(out.clone(), out_elems),
                BufferArg::from_raw_parts(plane_dim_buf.clone(), 1),
                iterations,
                dims,
                a_stride,
                b_stride,
                c_stride,
                dtype,
                acc_type,
            )
        };
        // A failure is not this sync's to report: `verify` asked the output.
        let _ = cubecl_core::future::block_on(client.sync());
        start.elapsed()
    });
    verify(&verifier, &sample, &written)?;

    let actual_plane_size = verifier
        .read_one(plane_dim_read)
        .ok()
        .and_then(|bytes| u32::from_bytes(&bytes).first().copied())
        .map(|dim| dim as usize)
        .filter(|&dim| dim > 0 && cube_elems >= dim && cube_elems.is_multiple_of(dim))
        .unwrap_or(config.plane_size);

    let ops_count = ops_per_pass(cube_count, cube_elems, actual_plane_size, dims)
        .ok_or(ThroughputError::Unsupported)?;

    Ok(KernelSampler::new(sample, ops_count, 1))
}

/// Rounds `dim` up to the element multiple required for [`STRIDE_ALIGN_BYTES`] alignment.
fn align_stride(dim: usize, elem_bytes: usize) -> usize {
    let elem_align = (STRIDE_ALIGN_BYTES / elem_bytes.max(1)).max(1);
    dim.next_multiple_of(elem_align)
}

/// Clamps `requested_cubes` so the non-aliasing per-plane output sink never exceeds
/// [`MAX_OUTPUT_BYTES`] or half of `max_page_bytes`.
fn capped_cube_count(
    requested_cubes: usize,
    max_planes_per_cube: usize,
    c_tile_elems: usize,
    acc_bytes: usize,
    max_page_bytes: usize,
) -> Option<usize> {
    if requested_cubes == 0 || max_planes_per_cube == 0 || c_tile_elems == 0 || acc_bytes == 0 {
        return None;
    }
    let bytes_per_cube = max_planes_per_cube
        .checked_mul(CHAINS)?
        .checked_mul(c_tile_elems)?
        .checked_mul(acc_bytes)?;
    let page_cap = if max_page_bytes > 0 {
        max_page_bytes / 2
    } else {
        MAX_OUTPUT_BYTES
    };
    let budget = MAX_OUTPUT_BYTES.min(page_cap).max(bytes_per_cube);
    let max_cubes = (budget / bytes_per_cube).max(1);
    Some(requested_cubes.min(max_cubes).max(1))
}

/// Total multiply-add operations retired across all planes and chains in one loop iteration.
fn ops_per_pass(
    cube_count: usize,
    cube_elems: usize,
    plane_size: usize,
    dims: CmmaDims,
) -> Option<usize> {
    if cube_count == 0
        || plane_size == 0
        || cube_elems < plane_size
        || !cube_elems.is_multiple_of(plane_size)
    {
        return None;
    }
    let planes_per_cube = cube_elems / plane_size;
    let ops_per_cmma = dims.num_elems().checked_mul(2)?;
    CHAINS
        .checked_mul(cube_count)?
        .checked_mul(planes_per_cube)?
        .checked_mul(ops_per_cmma)
}

/// Builds `chains` tiles of finite non-zero `1.0` / `1` bit patterns for `dtype`.
fn input_seed_bytes(dtype: ElemType, tile_elems: usize, chains: usize) -> Vec<u8> {
    let pattern = unit_elem_bytes(dtype);
    let total_bytes = chains * tile_elems * dtype.size();
    repeat_pattern(&pattern, total_bytes)
}

/// Builds `chains` accumulator tiles seeded with distinct small finite values (`0..chains`) so
/// each chain carries an independent accumulator sequence.
fn accumulator_seed_bytes(acc_type: ElemType, tile_elems: usize, chains: usize) -> Vec<u8> {
    let elem_bytes = acc_type.size();
    let tile_bytes = tile_elems * elem_bytes;
    let mut out = Vec::with_capacity(chains * tile_bytes);
    for chain in 0..chains {
        let pattern = chain_acc_bytes(acc_type, chain);
        for i in 0..tile_bytes {
            out.push(pattern[i % pattern.len()]);
        }
    }
    out
}

fn repeat_pattern(pattern: &[u8], total_bytes: usize) -> Vec<u8> {
    if pattern.is_empty() {
        return vec![0; total_bytes];
    }
    let mut out = Vec::with_capacity(total_bytes);
    for i in 0..total_bytes {
        out.push(pattern[i % pattern.len()]);
    }
    out
}

/// Little-endian finite `1.0` / `1` encoding for one element (or packed byte) of `dtype`.
fn unit_elem_bytes(dtype: ElemType) -> Vec<u8> {
    match dtype {
        ElemType::Float(FloatKind::E2M1x2) => vec![0x22],
        ElemType::Float(FloatKind::E2M1 | FloatKind::E2M3) => vec![0x08],
        ElemType::Float(FloatKind::E3M2) => vec![0x0c],
        ElemType::Float(FloatKind::E4M3) => vec![0x38],
        ElemType::Float(FloatKind::E5M2) => vec![0x3c],
        ElemType::Float(FloatKind::UE8M0) => vec![0x7f],
        ElemType::Float(FloatKind::F16) => 0x3c00_u16.to_le_bytes().to_vec(),
        ElemType::Float(FloatKind::BF16) => 0x3f80_u16.to_le_bytes().to_vec(),
        ElemType::Float(FloatKind::F32 | FloatKind::TF32 | FloatKind::Flex32) => {
            1.0_f32.to_le_bytes().to_vec()
        }
        ElemType::Float(FloatKind::F64) => 1.0_f64.to_le_bytes().to_vec(),
        ElemType::Int(IntKind::I8) | ElemType::UInt(UIntKind::U8) => vec![1],
        ElemType::Int(IntKind::I16) | ElemType::UInt(UIntKind::U16) => 1_u16.to_le_bytes().to_vec(),
        ElemType::Int(IntKind::I32) | ElemType::UInt(UIntKind::U32) => 1_u32.to_le_bytes().to_vec(),
        ElemType::Int(IntKind::I64) | ElemType::UInt(UIntKind::U64) => 1_u64.to_le_bytes().to_vec(),
        _ => vec![1; dtype.size().max(1)],
    }
}

/// Little-endian encoding of small integer `chain` (`0..4`) in `acc_type`.
fn chain_acc_bytes(acc_type: ElemType, chain: usize) -> Vec<u8> {
    let idx = chain % 4;
    match acc_type {
        ElemType::Float(FloatKind::F16) => {
            const F16_SEEDS: [u16; 4] = [0x0000, 0x3c00, 0x4000, 0x4200];
            F16_SEEDS[idx].to_le_bytes().to_vec()
        }
        ElemType::Float(FloatKind::BF16) => {
            const BF16_SEEDS: [u16; 4] = [0x0000, 0x3f80, 0x4000, 0x4040];
            BF16_SEEDS[idx].to_le_bytes().to_vec()
        }
        ElemType::Float(FloatKind::F32 | FloatKind::TF32 | FloatKind::Flex32) => {
            (idx as f32).to_le_bytes().to_vec()
        }
        ElemType::Float(FloatKind::F64) => (idx as f64).to_le_bytes().to_vec(),
        ElemType::Int(IntKind::I32) | ElemType::UInt(UIntKind::U32) => {
            (idx as u32).to_le_bytes().to_vec()
        }
        ElemType::Int(IntKind::I16) | ElemType::UInt(UIntKind::U16) => {
            (idx as u16).to_le_bytes().to_vec()
        }
        ElemType::Int(IntKind::I64) | ElemType::UInt(UIntKind::U64) => {
            (idx as u64).to_le_bytes().to_vec()
        }
        _ => vec![idx as u8; acc_type.size().max(1)],
    }
}

/// Every plane loads [`CHAINS`] distinct `(A, B, Accumulator)` cooperative matrix triples from
/// global memory, retires `n_iter` independent multiply-accumulates per chain in registers, and
/// stores all [`CHAINS`] accumulators to its own non-overlapping output slice so pure SSA
/// cooperative matrix instructions cannot be dead-code-eliminated on non-zero planes or
/// common-subexpression-eliminated across chains.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn compute_cmma_throughput<I: Numeric, ACC: Numeric>(
    lhs: &[I],
    rhs: &[I],
    acc_init: &[ACC],
    output: &mut [ACC],
    plane_dim_out: &mut [u32],
    n_iter: usize,
    #[comptime] cmma_dims: CmmaDims,
    #[comptime] a_stride: usize,
    #[comptime] b_stride: usize,
    #[comptime] c_stride: usize,
    #[define(I)] _dtype: ElemType,
    #[define(ACC)] _acc: ElemType,
) {
    let CmmaDims { m, n, k } = cmma_dims;
    let a_tile = comptime!(m * a_stride);
    let b_tile = comptime!(b_stride * n);
    let c_tile = comptime!(m * c_stride);
    let lhs_len = lhs.len();
    let rhs_len = rhs.len();
    let init_len = acc_init.len();
    let out_len = output.len();

    let a0 = cmma::Matrix::<I>::from_slice(
        cmma::MatrixIdent::A,
        m,
        n,
        k,
        cmma::MatrixLayout::RowMajor,
        &lhs[0..lhs_len],
        a_stride as u32,
    );
    let a1 = cmma::Matrix::<I>::from_slice(
        cmma::MatrixIdent::A,
        m,
        n,
        k,
        cmma::MatrixLayout::RowMajor,
        &lhs[a_tile..lhs_len],
        a_stride as u32,
    );
    let a2 = cmma::Matrix::<I>::from_slice(
        cmma::MatrixIdent::A,
        m,
        n,
        k,
        cmma::MatrixLayout::RowMajor,
        &lhs[comptime!(2 * a_tile)..lhs_len],
        a_stride as u32,
    );
    let a3 = cmma::Matrix::<I>::from_slice(
        cmma::MatrixIdent::A,
        m,
        n,
        k,
        cmma::MatrixLayout::RowMajor,
        &lhs[comptime!(3 * a_tile)..lhs_len],
        a_stride as u32,
    );

    let b0 = cmma::Matrix::<I>::from_slice(
        cmma::MatrixIdent::B,
        m,
        n,
        k,
        cmma::MatrixLayout::ColMajor,
        &rhs[0..rhs_len],
        b_stride as u32,
    );
    let b1 = cmma::Matrix::<I>::from_slice(
        cmma::MatrixIdent::B,
        m,
        n,
        k,
        cmma::MatrixLayout::ColMajor,
        &rhs[b_tile..rhs_len],
        b_stride as u32,
    );
    let b2 = cmma::Matrix::<I>::from_slice(
        cmma::MatrixIdent::B,
        m,
        n,
        k,
        cmma::MatrixLayout::ColMajor,
        &rhs[comptime!(2 * b_tile)..rhs_len],
        b_stride as u32,
    );
    let b3 = cmma::Matrix::<I>::from_slice(
        cmma::MatrixIdent::B,
        m,
        n,
        k,
        cmma::MatrixLayout::ColMajor,
        &rhs[comptime!(3 * b_tile)..rhs_len],
        b_stride as u32,
    );

    let mut c0 = unsafe {
        cmma::Matrix::<ACC>::uninitialized(
            cmma::MatrixIdent::Accumulator,
            m,
            n,
            k,
            cmma::MatrixLayout::Undefined,
        )
    };
    let mut c1 = unsafe {
        cmma::Matrix::<ACC>::uninitialized(
            cmma::MatrixIdent::Accumulator,
            m,
            n,
            k,
            cmma::MatrixLayout::Undefined,
        )
    };
    let mut c2 = unsafe {
        cmma::Matrix::<ACC>::uninitialized(
            cmma::MatrixIdent::Accumulator,
            m,
            n,
            k,
            cmma::MatrixLayout::Undefined,
        )
    };
    let mut c3 = unsafe {
        cmma::Matrix::<ACC>::uninitialized(
            cmma::MatrixIdent::Accumulator,
            m,
            n,
            k,
            cmma::MatrixLayout::Undefined,
        )
    };

    cmma::load_with_layout(
        &mut c0,
        &acc_init[0..init_len],
        c_stride as u32,
        cmma::MatrixLayout::RowMajor,
    );
    cmma::load_with_layout(
        &mut c1,
        &acc_init[c_tile..init_len],
        c_stride as u32,
        cmma::MatrixLayout::RowMajor,
    );
    cmma::load_with_layout(
        &mut c2,
        &acc_init[comptime!(2 * c_tile)..init_len],
        c_stride as u32,
        cmma::MatrixLayout::RowMajor,
    );
    cmma::load_with_layout(
        &mut c3,
        &acc_init[comptime!(3 * c_tile)..init_len],
        c_stride as u32,
        cmma::MatrixLayout::RowMajor,
    );

    for _ in 0..n_iter {
        cmma::execute(&a0, &b0, &c0, &c0);
        cmma::execute(&a1, &b1, &c1, &c1);
        cmma::execute(&a2, &b2, &c2, &c2);
        cmma::execute(&a3, &b3, &c3, &c3);
    }

    let planes_per_cube = (CUBE_DIM / PLANE_DIM) as usize;
    let plane_idx = CUBE_POS * planes_per_cube + (PLANE_POS as usize);
    let base = plane_idx * comptime!(CHAINS * c_tile);

    cmma::store(
        &mut output[base..out_len],
        &c0,
        c_stride as u32,
        cmma::MatrixLayout::RowMajor,
    );
    cmma::store(
        &mut output[base + c_tile..out_len],
        &c1,
        c_stride as u32,
        cmma::MatrixLayout::RowMajor,
    );
    cmma::store(
        &mut output[base + comptime!(2 * c_tile)..out_len],
        &c2,
        c_stride as u32,
        cmma::MatrixLayout::RowMajor,
    );
    cmma::store(
        &mut output[base + comptime!(3 * c_tile)..out_len],
        &c3,
        c_stride as u32,
        cmma::MatrixLayout::RowMajor,
    );

    if ABSOLUTE_POS == 0 {
        plane_dim_out[0] = PLANE_DIM;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align_stride_pads_narrow_rows_to_sixteen_bytes() {
        assert_eq!(align_stride(16, 2), 16);
        assert_eq!(align_stride(4, 2), 8);
        assert_eq!(align_stride(8, 1), 16);
        assert_eq!(align_stride(8, 4), 8);
        assert_eq!(align_stride(4, 8), 4);
    }

    #[test]
    fn ops_per_pass_counts_all_four_chains_and_observed_plane_width() {
        let dims = CmmaDims {
            m: 16,
            n: 16,
            k: 16,
        };
        // 704 cubes * (256 / 32 = 8 planes/cube) * 4 chains * (2 * 16 * 16 * 16) = 184_549_376
        assert_eq!(ops_per_pass(704, 256, 32, dims), Some(184_549_376));
        assert_eq!(ops_per_pass(704, 256, 64, dims), Some(92_274_688));
        assert_eq!(ops_per_pass(704, 256, 0, dims), None);
        assert_eq!(ops_per_pass(704, 48, 32, dims), None);
    }

    #[test]
    fn capped_cube_count_respects_page_and_output_budgets() {
        // 8 planes/cube * 4 chains * 256 elems * 4 bytes = 32 KiB/cube.
        // Under a 128 MiB max_page_bytes (64 MiB budget), max_cubes = 2048.
        assert_eq!(capped_cube_count(704, 8, 256, 4, 128 << 20), Some(704));
        assert_eq!(capped_cube_count(4096, 8, 256, 4, 128 << 20), Some(2048));
        // Under a tight 4 MiB max_page_bytes (2 MiB budget), max_cubes = 64.
        assert_eq!(capped_cube_count(704, 8, 256, 4, 4 << 20), Some(64));
    }

    #[test]
    fn seed_buffers_encode_distinct_finite_accumulator_chains() {
        let lhs = input_seed_bytes(ElemType::Float(FloatKind::F16), 256, CHAINS);
        assert_eq!(lhs.len(), CHAINS * 256 * 2);
        assert_eq!(&lhs[0..2], &0x3c00_u16.to_le_bytes());

        let acc = accumulator_seed_bytes(ElemType::Float(FloatKind::F32), 16, CHAINS);
        assert_eq!(acc.len(), CHAINS * 16 * 4);
        assert_eq!(&acc[0..4], &0.0_f32.to_le_bytes());
        assert_eq!(&acc[16 * 4..16 * 4 + 4], &1.0_f32.to_le_bytes());
        assert_eq!(&acc[32 * 4..32 * 4 + 4], &2.0_f32.to_le_bytes());
        assert_eq!(&acc[48 * 4..48 * 4 + 4], &3.0_f32.to_le_bytes());
    }
}
