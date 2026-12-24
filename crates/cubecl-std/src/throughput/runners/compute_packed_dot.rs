use crate::throughput::{KernelSampler, LaunchConfig, verify::verify};
use cubecl::prelude::*;
use cubecl_core as cubecl;
use cubecl_runtime::throughput::ThroughputError;

/// The probe of
/// [`ThroughputMode::ComputePackedDot`](cubecl_runtime::throughput::ThroughputMode::ComputePackedDot):
/// every unit of a grid that fills the device runs chains of packed dot products in its registers.
///
/// # Errors
///
/// [`ThroughputError::Launch`] where the kernel did not run.
pub fn build_kernel(
    client: &Client,
    config: LaunchConfig,
) -> Result<KernelSampler, ThroughputError> {
    let client = client.clone();
    let out = client.empty(size_of::<i32>());

    let (verifier, written) = (client.clone(), out.clone());
    let sample = Box::new(move |iterations: usize| {
        let start = cubecl_common::profile::Instant::now();
        unsafe {
            packed_dot_throughput::launch_unchecked(
                &client,
                CubeCount::Static(config.cube_count as u32, 1, 1),
                config.cube_dim,
                BufferArg::from_raw_parts(out.clone(), 1),
                iterations,
            )
        };
        // A failure is not this sync's to report: `verify` asked the output.
        let _ = cubecl_core::future::block_on(client.sync());
        start.elapsed()
    });
    verify(&verifier, &sample, &written)?;

    let unit_count = config.cube_count * config.cube_dim.num_elems() as usize;
    let ops_count = OPS_PER_DOT * CHAINS * unit_count;

    Ok(KernelSampler::new(sample, ops_count, 1))
}

/// Independent accumulator chains per unit to hide arithmetic latency.
const CHAINS: usize = 4;

/// A multiply and an add for each of the four pairs of integers.
const OPS_PER_DOT: usize = 8;

/// Every unit runs [`CHAINS`] chains of `n_iter` packed dot products. Each reads the sum before it
/// as four integers, so the compiler folds none and hoists none out of the loop.
///
/// - `output`: one word, the sum of the first unit's chains.
/// - `n_iter`: the dot products of one chain.
#[cube(launch_unchecked)]
fn packed_dot_throughput(output: &mut [i32], n_iter: usize) {
    let addend = i32::cast_from(ABSOLUTE_POS);
    let factors = addend + 0x0503_0201;

    let mut s0 = addend;
    let mut s1 = addend + 1;
    let mut s2 = addend + 2;
    let mut s3 = addend + 3;

    for _ in 0..n_iter {
        s0 = dp4a(s0, factors, addend);
        s1 = dp4a(s1, factors, addend);
        s2 = dp4a(s2, factors, addend);
        s3 = dp4a(s3, factors, addend);
    }

    if ABSOLUTE_POS == 0 {
        output[0] = s0 + s1 + s2 + s3;
    }
}
