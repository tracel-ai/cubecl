mod argmax;
mod async_copy;
mod block_scaled;
mod block_scaled_peak;
mod blocked;
mod coarse;
mod conv;
mod conv_dense_stage;
mod depthwise;
mod dequant;
mod destination;
mod distributed;
mod dynamic_contraction;
mod edge_identity;
mod erased;
mod folded;
mod gather;
mod held_sum;
mod imperative;
mod indexed;
mod lane_runs;
mod launch_planes;
mod launch_units;
mod leaf;
mod leaves;
mod matmul;
mod monoid;
mod mul_exp;
mod online_softmax;
mod opened_attention;
mod packed;
mod paged;
mod procedural;
pub(crate) mod quant;
mod quantized_decode;
mod ragged;
mod rebased;
mod recursive;
mod reduce;
mod reduce_scaled;
mod references;
mod register_attention;
mod relay;
mod restricted;
mod routed;
mod row_chunks;
mod scaled;
mod schedule_ir;
mod separable;
mod smem_accumulation;
mod softmax_gradient;
mod split_contraction;
mod stored_window;
mod stream;
mod tensor_core_layout;
mod tiled_bounds;
mod tiled_fragments;
mod tma_folded;
mod tma_store;
mod top_k;
mod top_values;
mod vector_tile;
mod wgmma;
mod wide_window;
mod widened;
mod written_operands;

use cubecl::prelude::*;
use cubecl_tile::{Dimension, Launcher, Partitioning, Space, launch::Grid};

/// Which extents a test's kernel reads at runtime: the test's statement of what a family decides
/// once by building its partitioning over `Space::with_dynamic`.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Form<'a> {
    Static,
    Dynamic,
    DynamicAlong(&'a [Dimension]),
}

pub(crate) fn kernel_form(partitioning: &Partitioning, form: Form<'_>) -> Partitioning {
    let space = partitioning.space().clone();
    let kernel = match form {
        Form::Static => space,
        Form::Dynamic => space.all_dynamic(),
        Form::DynamicAlong(dimensions) => space.with_dynamic(dimensions),
    };
    Partitioning::new(kernel, partitioning.levels().to_vec())
}

/// A launch whose grid the levels imply, over the partitioning's own extents as the concrete ones.
pub(crate) fn implied(client: &Client, partitioning: Partitioning, form: Form<'_>) -> Launcher {
    let concrete = partitioning.space().clone();
    Launcher::new(
        client,
        kernel_form(&partitioning, form),
        &concrete,
        Grid::FromLevels,
    )
    .unwrap()
}

/// A launch of one cube of one unit over `kernel`, cut by no level, its dynamic dimensions sized
/// off `concrete`: what a kernel that reads the space and nothing else is handed.
pub(crate) fn uncut(client: &Client, kernel: &Space, concrete: &Space) -> Launcher {
    Launcher::new(
        client,
        Partitioning::new(kernel.clone(), Vec::new()),
        concrete,
        Grid::Stated {
            cube_count: CubeCount::new_single(),
            cube_dim: CubeDim::new_single(),
        },
    )
    .unwrap()
}
