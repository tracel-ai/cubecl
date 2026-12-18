//! The `mr × nr` register block: seed it from the accumulator, contract into it, commit it back.

use crate::algebra::constant::{Integer, IntegerExpand};
use cubecl::prelude::*;

use crate::algebra::monoid::Monoid;
use crate::algebra::semiring::Semiring;
use crate::operand::packing::Packing;
use crate::ops::line_position::LinePosition;
use crate::tile::accumulator::accumulate_view::AccumulateView;
use crate::tile::factor::FactorReader;
use crate::tile::kind::memory::view::matrix::MatrixView;
use crate::tile::packing::decoder::{DecodeSite, Decoder};

/// Maximum RHS words held per step for 2-line software pipelining (keeps two lines <= 64 words).
const PIPELINE_MAX_WORDS_PER_LINE_COUNT: usize = 32;

/// Maximum `mr * contracted_per_step` scalars for hoisting unscaled LHS widening outside the
/// column loop.
const HOISTED_LHS_MAX_SCALAR_COUNT: usize = 64;

/// The `mr × nr` register block a unit contracts into.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct RegisterBlock {
    /// The block's rows (`mr`), in rows.
    pub mr: usize,
    /// The block's columns (`nr`), in cells.
    pub nr: usize,
    /// The contracted values of a cell one step of the rhs brings, in values.
    pub contracted_per_step: usize,
    /// Whether the block's loops unroll.
    pub unroll: bool,
}

/// The index of the cell at `row`, `col` of a block `col_count` cells wide, its rows laid one
/// after the other.
#[cube(harness)]
pub fn block_cell(row: usize, col: usize, #[comptime] col_count: usize) -> usize {
    row * col_count + col
}

/// `c += lhs · rhs` over the block, one line of the contraction at a time, each factor times its
/// scales. When `rhs_packing` is `Packing::Packed`, `rhs` holds raw stored `u32` words and each
/// column's sub-block is decoded on consumption under `rhs_placed`.
#[cube]
pub fn contract<E: Numeric, EL: Numeric, L: Size, ER: Numeric, V: Size, RL: Size>(
    lhs: &MatrixView<'_, Vector<EL, L>>,
    lhs_scales: &FactorReader,
    rhs: &MatrixView<'_, Vector<ER, RL>>,
    rhs_scales: &FactorReader,
    c: &mut Array<Vector<E, V>>,
    #[comptime] lw: usize,
    #[comptime] along_k: bool,
    #[comptime] columns: usize,
    #[comptime] kc: usize,
    #[comptime] component_fanout: bool,
    #[comptime] block: RegisterBlock,
    #[comptime] semiring: Semiring,
    #[comptime] rhs_packing: Packing,
    #[comptime] rhs_placed: bool,
) {
    let RegisterBlock {
        nr,
        contracted_per_step,
        unroll,
        ..
    } = block;
    comptime!(assert!(
        columns == 1 || along_k,
        "mm: a rhs load holds the runs of {columns} columns along the contraction, and this rhs \
         lines along the accumulator"
    ));
    let mut b = Array::<Vector<E, V>>::new(nr);
    let width = comptime!(if along_k { contracted_per_step } else { lw });
    let LinePosition {
        line: lines,
        component: tail,
    } = comptime!(LinePosition::of(kc, width));
    // Constant units let the backend merge an `mr`-row fan-out's repeated line reads into one.
    let fixed = along_k || (component_fanout && lw > 1) || lw == 1;
    let groups = nr / columns;
    let rl = RL::value();
    let pipeline_two = comptime!(
        along_k
            && lines == 2
            && matches!(rhs_packing, Packing::Packed { .. })
            && unroll
            && groups * rl <= PIPELINE_MAX_WORDS_PER_LINE_COUNT
    );

    if pipeline_two {
        contract_pipelined_two_lines::<E, EL, L, ER, V, RL>(
            lhs,
            lhs_scales,
            rhs,
            rhs_scales,
            c,
            lw,
            columns,
            block,
            semiring,
            rhs_packing,
            rhs_placed,
        );
    } else {
        contract_lines::<E, EL, L, ER, V, RL>(
            lhs,
            lhs_scales,
            rhs,
            rhs_scales,
            c,
            &mut b,
            lines,
            lw,
            fixed,
            along_k,
            columns,
            block,
            semiring,
            rhs_packing,
            rhs_placed,
        );
    }

    // A partial last line, unrolled at comptime.
    #[unroll]
    for unit in 0..tail {
        rank1_update::<E, EL, L, ER, V, RL>(
            lhs,
            lhs_scales,
            rhs,
            rhs_scales,
            c,
            &mut b,
            lines * width + unit,
            comptime!(lines) as u32,
            0usize,
            comptime!(Some(unit)),
            lw,
            along_k,
            columns,
            block,
            semiring,
            rhs_packing,
            rhs_placed,
        );
    }
}

/// Software-pipelined 2-line contraction for packed `u32` RHS words: issues both lines' RHS word
/// and scale loads upfront so step 1's memory latency overlaps step 0's decode and FMA.
#[cube]
fn contract_pipelined_two_lines<
    E: Numeric,
    EL: Numeric,
    L: Size,
    ER: Numeric,
    V: Size,
    RL: Size,
>(
    lhs: &MatrixView<'_, Vector<EL, L>>,
    lhs_scales: &FactorReader,
    rhs: &MatrixView<'_, Vector<ER, RL>>,
    rhs_scales: &FactorReader,
    c: &mut Array<Vector<E, V>>,
    #[comptime] lw: usize,
    #[comptime] columns: usize,
    #[comptime] block: RegisterBlock,
    #[comptime] semiring: Semiring,
    #[comptime] rhs_packing: Packing,
    #[comptime] rhs_placed: bool,
) {
    let groups = block.nr / columns;
    let blocks_per_step = step_blocks(rhs_scales, block.contracted_per_step, rhs_packing);
    let rhs_held_0 = read_rhs_groups::<ER, RL>(rhs, 0u32, groups, block.unroll);
    let rhs_scales_0 =
        preload_rhs_scales(rhs_scales, 0u32, block.nr, blocks_per_step, block.unroll);
    let rhs_held_1 = read_rhs_groups::<ER, RL>(rhs, 1u32, groups, block.unroll);
    let rhs_scales_1 =
        preload_rhs_scales(rhs_scales, 1u32, block.nr, blocks_per_step, block.unroll);
    finish_step_along_k::<E, EL, L, ER, V, RL>(
        lhs,
        lhs_scales,
        &rhs_held_0,
        &rhs_scales_0,
        rhs_scales,
        c,
        0u32,
        lw,
        columns,
        blocks_per_step,
        block,
        semiring,
        rhs_packing,
        rhs_placed,
    );
    finish_step_along_k::<E, EL, L, ER, V, RL>(
        lhs,
        lhs_scales,
        &rhs_held_1,
        &rhs_scales_1,
        rhs_scales,
        c,
        1u32,
        lw,
        columns,
        blocks_per_step,
        block,
        semiring,
        rhs_packing,
        rhs_placed,
    );
}

/// The update of the block off whole line `line`: one step off it where the rhs lines along the
/// contraction (`along_k`), one step for each of its units along the lhs's width otherwise.
#[cube]
fn line_update<E: Numeric, EL: Numeric, L: Size, ER: Numeric, V: Size, RL: Size>(
    lhs: &MatrixView<'_, Vector<EL, L>>,
    lhs_scales: &FactorReader,
    rhs: &MatrixView<'_, Vector<ER, RL>>,
    rhs_scales: &FactorReader,
    c: &mut Array<Vector<E, V>>,
    b: &mut Array<Vector<E, V>>,
    line: usize,
    #[comptime] lw: usize,
    #[comptime] fixed: bool,
    #[comptime] along_k: bool,
    #[comptime] columns: usize,
    #[comptime] block: RegisterBlock,
    #[comptime] semiring: Semiring,
    #[comptime] rhs_packing: Packing,
    #[comptime] rhs_placed: bool,
) {
    if along_k {
        rank1_update::<E, EL, L, ER, V, RL>(
            lhs,
            lhs_scales,
            rhs,
            rhs_scales,
            c,
            b,
            0usize,
            line as u32,
            0usize,
            comptime!(Some(0usize)),
            lw,
            along_k,
            columns,
            block,
            semiring,
            rhs_packing,
            rhs_placed,
        );
    } else {
        units_update::<E, EL, L, ER, V, RL>(
            lhs, lhs_scales, rhs, rhs_scales, c, b, line, lw, fixed, block, semiring,
        );
    }
}

/// One step `c += outer(A[:, k], B[k, :])` off the `k_line`-th line, each line under its scale.
/// `fixed` is the comptime component to extract; `None` takes `unit` at runtime.
///
/// Where a load holds `columns` runs of `contracted_per_step` values along the contraction, each
/// load is read once and split into its columns' runs, and each run's products with a row's line
/// go into that row's cell. A cell as wide as the run keeps one partial a lane, which the commit
/// sums. A one-wide cell, a block that lives across the walk, takes the run's sum each step, so
/// it holds one value however long a run is; under the sum of products each scale block's scale
/// multiplies its block's partial sum, one product a block rather than one a value.
#[cube]
fn rank1_update<E: Numeric, EL: Numeric, L: Size, ER: Numeric, V: Size, RL: Size>(
    lhs: &MatrixView<'_, Vector<EL, L>>,
    lhs_scales: &FactorReader,
    rhs: &MatrixView<'_, Vector<ER, RL>>,
    rhs_scales: &FactorReader,
    c: &mut Array<Vector<E, V>>,
    b: &mut Array<Vector<E, V>>,
    k: usize,
    k_line: u32,
    unit: usize,
    #[comptime] fixed: Option<usize>,
    #[comptime] lw: usize,
    #[comptime] along_k: bool,
    #[comptime] columns: usize,
    #[comptime] block: RegisterBlock,
    #[comptime] semiring: Semiring,
    #[comptime] rhs_packing: Packing,
    #[comptime] rhs_placed: bool,
) {
    if along_k {
        rank1_update_along_k::<E, EL, L, ER, V, RL>(
            lhs,
            lhs_scales,
            rhs,
            rhs_scales,
            c,
            k_line,
            lw,
            columns,
            block,
            semiring,
            rhs_packing,
            rhs_placed,
        );
    } else {
        rank1_update_across_k::<E, EL, L, ER, V, RL>(
            lhs, lhs_scales, rhs, rhs_scales, c, b, k, k_line, unit, fixed, block, semiring,
        );
    }
}

/// [`rank1_update`] of one line of each operand for the units of `line` along the lhs's
/// width: each unit picked at comptime where `fixed`, at runtime otherwise.
#[cube]
fn units_update<E: Numeric, EL: Numeric, L: Size, ER: Numeric, V: Size, RL: Size>(
    lhs: &MatrixView<'_, Vector<EL, L>>,
    lhs_scales: &FactorReader,
    rhs: &MatrixView<'_, Vector<ER, RL>>,
    rhs_scales: &FactorReader,
    c: &mut Array<Vector<E, V>>,
    b: &mut Array<Vector<E, V>>,
    line: usize,
    #[comptime] lw: usize,
    #[comptime] fixed: bool,
    #[comptime] block: RegisterBlock,
    #[comptime] semiring: Semiring,
) {
    if fixed {
        fixed_units_update::<E, EL, L, ER, V, RL>(
            lhs, lhs_scales, rhs, rhs_scales, c, b, line, lw, block, semiring,
        );
    } else {
        dynamic_units_update::<E, EL, L, ER, V, RL>(
            lhs, lhs_scales, rhs, rhs_scales, c, b, line, lw, block, semiring,
        );
    }
}

/// [`units_update`] with each unit picked at comptime.
#[cube]
fn fixed_units_update<E: Numeric, EL: Numeric, L: Size, ER: Numeric, V: Size, RL: Size>(
    lhs: &MatrixView<'_, Vector<EL, L>>,
    lhs_scales: &FactorReader,
    rhs: &MatrixView<'_, Vector<ER, RL>>,
    rhs_scales: &FactorReader,
    c: &mut Array<Vector<E, V>>,
    b: &mut Array<Vector<E, V>>,
    line: usize,
    #[comptime] lw: usize,
    #[comptime] block: RegisterBlock,
    #[comptime] semiring: Semiring,
) {
    #[unroll]
    for unit in 0..lw {
        rank1_update_across_k::<E, EL, L, ER, V, RL>(
            lhs,
            lhs_scales,
            rhs,
            rhs_scales,
            c,
            b,
            line * lw + unit,
            line as u32,
            0usize,
            comptime!(Some(unit)),
            block,
            semiring,
        );
    }
}

/// [`units_update`] with each unit picked at runtime.
#[cube]
fn dynamic_units_update<E: Numeric, EL: Numeric, L: Size, ER: Numeric, V: Size, RL: Size>(
    lhs: &MatrixView<'_, Vector<EL, L>>,
    lhs_scales: &FactorReader,
    rhs: &MatrixView<'_, Vector<ER, RL>>,
    rhs_scales: &FactorReader,
    c: &mut Array<Vector<E, V>>,
    b: &mut Array<Vector<E, V>>,
    line: usize,
    #[comptime] lw: usize,
    #[comptime] block: RegisterBlock,
    #[comptime] semiring: Semiring,
) {
    for unit in 0..lw {
        rank1_update_across_k::<E, EL, L, ER, V, RL>(
            lhs,
            lhs_scales,
            rhs,
            rhs_scales,
            c,
            b,
            line * lw + unit,
            line as u32,
            unit,
            comptime!(None),
            block,
            semiring,
        );
    }
}

/// Sub-blocks per K step along `rhs`: `1` when one scale covers the whole step, or
/// `contracted_per_step / block_len` when a single load spans multiple scale blocks.
#[cube]
fn step_blocks(
    rhs_scales: &FactorReader,
    #[comptime] contracted_per_step: usize,
    #[comptime] rhs_packing: Packing,
) -> comptime_type!(usize) {
    let raw_scale_read = rhs_scales.scale_read();
    comptime!(resolve_step_blocks(
        raw_scale_read,
        contracted_per_step,
        rhs_packing
    ))
}

/// Resolve [`step_blocks`] at expansion: `1` when one scale covers the step, else assert that the
/// scale block is positive, divides `contracted_per_step`, and aligns with any packed word width.
fn resolve_step_blocks(
    raw_scale_read: usize,
    contracted_per_step: usize,
    rhs_packing: Packing,
) -> usize {
    if raw_scale_read >= contracted_per_step {
        return 1;
    }
    let word_aligned = match rhs_packing {
        Packing::Packed { field } => {
            raw_scale_read.is_multiple_of(field.per_word())
                || field.per_word().is_multiple_of(raw_scale_read)
        }
        Packing::Plain | Packing::Words { .. } => true,
    };
    assert!(
        raw_scale_read > 0 && contracted_per_step.is_multiple_of(raw_scale_read) && word_aligned,
        "mm: rhs scale block ({raw_scale_read}) must be positive, divide the step \
         ({contracted_per_step}), and align with the packed word width"
    );
    contracted_per_step / raw_scale_read
}

/// Contract `lines` full lines of `lhs` and `rhs` into `c` sequentially.
#[cube]
#[allow(clippy::too_many_arguments)]
fn contract_lines<E: Numeric, EL: Numeric, L: Size, ER: Numeric, V: Size, RL: Size>(
    lhs: &MatrixView<'_, Vector<EL, L>>,
    lhs_scales: &FactorReader,
    rhs: &MatrixView<'_, Vector<ER, RL>>,
    rhs_scales: &FactorReader,
    c: &mut Array<Vector<E, V>>,
    b: &mut Array<Vector<E, V>>,
    #[comptime] lines: usize,
    #[comptime] lw: usize,
    #[comptime] fixed: bool,
    #[comptime] along_k: bool,
    #[comptime] columns: usize,
    #[comptime] block: RegisterBlock,
    #[comptime] semiring: Semiring,
    #[comptime] rhs_packing: Packing,
    #[comptime] rhs_placed: bool,
) {
    #[unroll(block.unroll)]
    for line in 0..lines {
        line_update::<E, EL, L, ER, V, RL>(
            lhs,
            lhs_scales,
            rhs,
            rhs_scales,
            c,
            b,
            line,
            lw,
            fixed,
            along_k,
            columns,
            block,
            semiring,
            rhs_packing,
            rhs_placed,
        );
    }
}

/// [`rank1_update`] of an rhs lined along the contraction. Issues rhs loads (as raw `u32` words
/// when packed) and rhs scales before reading lhs and contracting, decoding one column sub-block
/// at a time.
#[cube]
fn rank1_update_along_k<E: Numeric, EL: Numeric, L: Size, ER: Numeric, V: Size, RL: Size>(
    lhs: &MatrixView<'_, Vector<EL, L>>,
    lhs_scales: &FactorReader,
    rhs: &MatrixView<'_, Vector<ER, RL>>,
    rhs_scales: &FactorReader,
    c: &mut Array<Vector<E, V>>,
    k_line: u32,
    #[comptime] lw: usize,
    #[comptime] columns: usize,
    #[comptime] block: RegisterBlock,
    #[comptime] semiring: Semiring,
    #[comptime] rhs_packing: Packing,
    #[comptime] rhs_placed: bool,
) {
    let blocks_per_step = step_blocks(rhs_scales, block.contracted_per_step, rhs_packing);
    let rhs_held = read_rhs_groups::<ER, RL>(rhs, k_line, block.nr / columns, block.unroll);
    let rhs_scale_vals =
        preload_rhs_scales(rhs_scales, k_line, block.nr, blocks_per_step, block.unroll);
    finish_step_along_k::<E, EL, L, ER, V, RL>(
        lhs,
        lhs_scales,
        &rhs_held,
        &rhs_scale_vals,
        rhs_scales,
        c,
        k_line,
        lw,
        columns,
        blocks_per_step,
        block,
        semiring,
        rhs_packing,
        rhs_placed,
    );
}

/// Load `lhs` for `k_line` (hoisting narrow-to-`E` widening outside the column loop when within
/// register budget) and contract preloaded `rhs_held` and `rhs_scale_vals` into `c`.
#[cube]
fn finish_step_along_k<E: Numeric, EL: Numeric, L: Size, ER: Numeric, V: Size, RL: Size>(
    lhs: &MatrixView<'_, Vector<EL, L>>,
    lhs_scales: &FactorReader,
    rhs_held: &Array<Vector<ER, RL>>,
    rhs_scale_vals: &Array<f32>,
    rhs_scales: &FactorReader,
    c: &mut Array<Vector<E, V>>,
    k_line: u32,
    #[comptime] lw: usize,
    #[comptime] columns: usize,
    #[comptime] blocks_per_step: usize,
    #[comptime] block: RegisterBlock,
    #[comptime] semiring: Semiring,
    #[comptime] rhs_packing: Packing,
    #[comptime] rhs_placed: bool,
) {
    let contracted_per_step = block.contracted_per_step;
    let cell = V::value();
    comptime!(assert!(
        cell == contracted_per_step || cell == 1,
        "mm: a cell holds a run's {contracted_per_step} partials or their sum, not {cell} values"
    ));
    let summed = comptime!(cell == 1);
    let scale_sum = comptime!(summed && semiring == Semiring::SumProd);
    let lhs_loads_per_step = contracted_per_step / lw;
    if comptime!(lhs_scales.scaled) {
        contract_along_k::<E, E, L, ER, V, RL>(
            &read_lhs_scaled::<E, EL, L>(
                lhs,
                lhs_scales,
                k_line,
                block.mr,
                lhs_loads_per_step,
                block.unroll,
            ),
            rhs_held,
            rhs_scale_vals,
            rhs_scales,
            c,
            lw,
            columns,
            blocks_per_step,
            block,
            summed,
            scale_sum,
            semiring,
            rhs_packing,
            rhs_placed,
        );
    } else {
        finish_unscaled_lhs_along_k::<E, EL, L, ER, V, RL>(
            lhs,
            rhs_held,
            rhs_scale_vals,
            rhs_scales,
            c,
            k_line,
            lw,
            lhs_loads_per_step,
            columns,
            blocks_per_step,
            block,
            summed,
            scale_sum,
            semiring,
            rhs_packing,
            rhs_placed,
        );
    }
}

/// [`finish_step_along_k`] when `lhs` is unscaled: widens `lhs` to `E` once outside the column
/// loop when `nr > 1` and `mr * contracted_per_step <= HOISTED_LHS_MAX_SCALAR_COUNT`.
#[cube]
fn finish_unscaled_lhs_along_k<E: Numeric, EL: Numeric, L: Size, ER: Numeric, V: Size, RL: Size>(
    lhs: &MatrixView<'_, Vector<EL, L>>,
    rhs_held: &Array<Vector<ER, RL>>,
    rhs_scale_vals: &Array<f32>,
    rhs_scales: &FactorReader,
    c: &mut Array<Vector<E, V>>,
    k_line: u32,
    #[comptime] lw: usize,
    #[comptime] lhs_loads_per_step: usize,
    #[comptime] columns: usize,
    #[comptime] blocks_per_step: usize,
    #[comptime] block: RegisterBlock,
    #[comptime] summed: bool,
    #[comptime] scale_sum: bool,
    #[comptime] semiring: Semiring,
    #[comptime] rhs_packing: Packing,
    #[comptime] rhs_placed: bool,
) {
    let widen_lhs = comptime!(
        block.nr > 1 && block.mr * block.contracted_per_step <= HOISTED_LHS_MAX_SCALAR_COUNT
    );
    if widen_lhs {
        contract_along_k::<E, E, L, ER, V, RL>(
            &read_lhs_widened::<E, EL, L>(lhs, k_line, block.mr, lhs_loads_per_step, block.unroll),
            rhs_held,
            rhs_scale_vals,
            rhs_scales,
            c,
            lw,
            columns,
            blocks_per_step,
            block,
            summed,
            scale_sum,
            semiring,
            rhs_packing,
            rhs_placed,
        );
    } else {
        contract_along_k::<E, EL, L, ER, V, RL>(
            &read_lhs_raw::<EL, L>(lhs, k_line, block.mr, lhs_loads_per_step, block.unroll),
            rhs_held,
            rhs_scale_vals,
            rhs_scales,
            c,
            lw,
            columns,
            blocks_per_step,
            block,
            summed,
            scale_sum,
            semiring,
            rhs_packing,
            rhs_placed,
        );
    }
}

/// Preload all `groups` rhs lines for `k_line`.
#[cube]
fn read_rhs_groups<ER: Numeric, RL: Size>(
    rhs: &MatrixView<'_, Vector<ER, RL>>,
    k_line: u32,
    #[comptime] groups: usize,
    #[comptime] unroll: bool,
) -> Array<Vector<ER, RL>> {
    let mut held = Array::<Vector<ER, RL>>::new(groups);
    #[unroll(unroll)]
    for g in 0..groups {
        held[g] = rhs.read((g as u32, k_line));
    }
    held
}

/// Preload `nr * blocks_per_step` rhs scales for `k_line` when scaled, or return an unused
/// placeholder array otherwise.
#[cube]
fn preload_rhs_scales(
    rhs_scales: &FactorReader,
    k_line: u32,
    #[comptime] nr: usize,
    #[comptime] blocks_per_step: usize,
    #[comptime] unroll: bool,
) -> Array<f32> {
    if comptime!(rhs_scales.scaled) {
        read_rhs_scales(rhs_scales, k_line, nr, blocks_per_step, unroll)
    } else {
        Array::<f32>::new(1usize)
    }
}

/// Read `nr * blocks_per_step` rhs scales for `k_line`.
#[cube]
fn read_rhs_scales(
    rhs_scales: &FactorReader,
    k_line: u32,
    #[comptime] nr: usize,
    #[comptime] blocks_per_step: usize,
    #[comptime] unroll: bool,
) -> Array<f32> {
    let mut vals = Array::<f32>::new(nr * blocks_per_step);
    #[unroll(unroll)]
    for n in 0..nr {
        if blocks_per_step == 1 {
            vals[n] = rhs_scales.scale_at_pos((n as u32, k_line));
        } else {
            store_multi_rhs_scales(&mut vals, rhs_scales, n, k_line, blocks_per_step);
        }
    }
    vals
}

/// Read `blocks_per_step` rhs scales for column `n` at `k_line` into `vals`.
#[cube]
fn store_multi_rhs_scales(
    vals: &mut Array<f32>,
    rhs_scales: &FactorReader,
    n: usize,
    k_line: u32,
    #[comptime] blocks_per_step: usize,
) {
    let block_scales = rhs_scales.scales_at_pos((n as u32, k_line), blocks_per_step);
    #[unroll]
    for b in 0..blocks_per_step {
        vals[n * comptime!(blocks_per_step) + b] = block_scales[b];
    }
}

/// The preloaded rhs scale at flat index `idx`, or `1.0` when `rhs_scales` is unscaled.
#[cube]
fn preloaded_rhs_scale(rhs_scale_vals: &Array<f32>, rhs_scales: &FactorReader, idx: usize) -> f32 {
    if comptime!(rhs_scales.scaled) {
        rhs_scale_vals[idx]
    } else {
        1.0f32.runtime()
    }
}

/// Read `mr * lhs_loads_per_step` native-width lhs lines for `k_line` without widening.
#[cube]
fn read_lhs_raw<EL: Numeric, L: Size>(
    lhs: &MatrixView<'_, Vector<EL, L>>,
    k_line: u32,
    #[comptime] mr: usize,
    #[comptime] lhs_loads_per_step: usize,
    #[comptime] unroll: bool,
) -> Array<Vector<EL, L>> {
    let mut a = Array::<Vector<EL, L>>::new(mr * lhs_loads_per_step);
    #[unroll(unroll)]
    for i in 0..mr {
        #[unroll]
        for l in 0..lhs_loads_per_step {
            let col = k_line * comptime!(lhs_loads_per_step as u32) + comptime!(l as u32);
            a[i * comptime!(lhs_loads_per_step) + l] = lhs.read((i as u32, col));
        }
    }
    a
}

/// Read and widen to `E` all `mr * lhs_loads_per_step` unscaled lhs lines for `k_line` once
/// outside the column loop.
#[cube]
fn read_lhs_widened<E: Numeric, EL: Numeric, L: Size>(
    lhs: &MatrixView<'_, Vector<EL, L>>,
    k_line: u32,
    #[comptime] mr: usize,
    #[comptime] lhs_loads_per_step: usize,
    #[comptime] unroll: bool,
) -> Array<Vector<E, L>> {
    let mut a = Array::<Vector<E, L>>::new(mr * lhs_loads_per_step);
    #[unroll(unroll)]
    for i in 0..mr {
        #[unroll]
        for l in 0..lhs_loads_per_step {
            let col = k_line * comptime!(lhs_loads_per_step as u32) + comptime!(l as u32);
            a[i * comptime!(lhs_loads_per_step) + l] =
                Vector::<E, L>::cast_from(lhs.read((i as u32, col)));
        }
    }
    a
}

/// Read, widen to `E`, and scale `mr * lhs_loads_per_step` lhs lines for `k_line`.
#[cube]
fn read_lhs_scaled<E: Numeric, EL: Numeric, L: Size>(
    lhs: &MatrixView<'_, Vector<EL, L>>,
    lhs_scales: &FactorReader,
    k_line: u32,
    #[comptime] mr: usize,
    #[comptime] lhs_loads_per_step: usize,
    #[comptime] unroll: bool,
) -> Array<Vector<E, L>> {
    let mut a = Array::<Vector<E, L>>::new(mr * lhs_loads_per_step);
    #[unroll(unroll)]
    for i in 0..mr {
        #[unroll]
        for l in 0..lhs_loads_per_step {
            let col = k_line * comptime!(lhs_loads_per_step as u32) + comptime!(l as u32);
            let pos = (i as u32, col);
            a[i * comptime!(lhs_loads_per_step) + l] =
                lhs_scales.apply::<E, L>(Vector::<E, L>::cast_from(lhs.read(pos)), pos);
        }
    }
    a
}

/// Contract preloaded `a` (element `EA`) and `rhs_held` into `c` across the register block,
/// decoding one column sub-block at a time when `rhs_packing` is packed.
#[cube]
fn contract_along_k<E: Numeric, EA: Numeric, L: Size, ER: Numeric, V: Size, RL: Size>(
    a: &Array<Vector<EA, L>>,
    rhs_held: &Array<Vector<ER, RL>>,
    rhs_scale_vals: &Array<f32>,
    rhs_scales: &FactorReader,
    c: &mut Array<Vector<E, V>>,
    #[comptime] lw: usize,
    #[comptime] columns: usize,
    #[comptime] blocks_per_step: usize,
    #[comptime] block: RegisterBlock,
    #[comptime] summed: bool,
    #[comptime] scale_sum: bool,
    #[comptime] semiring: Semiring,
    #[comptime] rhs_packing: Packing,
    #[comptime] rhs_placed: bool,
) {
    let block_len = block.contracted_per_step / blocks_per_step;
    let size!(BL) = block_len;
    let decoder = Decoder::new(
        rhs_packing,
        comptime!(DecodeSite::Accumulator { placed: rhs_placed }),
    );
    if summed {
        contract_along_k_summed::<E, EA, L, ER, V, RL, BL>(
            a,
            rhs_held,
            rhs_scale_vals,
            rhs_scales,
            &decoder,
            c,
            lw,
            columns,
            blocks_per_step,
            block_len,
            block,
            scale_sum,
            semiring,
        );
    } else {
        contract_along_k_partials::<E, EA, L, ER, V, RL, BL>(
            a,
            rhs_held,
            rhs_scale_vals,
            rhs_scales,
            &decoder,
            c,
            lw,
            columns,
            blocks_per_step,
            block_len,
            block,
            semiring,
        );
    }
}

/// [`contract_along_k`] when each accumulator cell holds a single summed scalar (`V == 1`).
/// Decodes one `block_len`-wide sub-block of one column at a time so peak decoded RHS stays at
/// `block_len` registers even across multi-block loads.
#[cube]
fn contract_along_k_summed<
    E: Numeric,
    EA: Numeric,
    L: Size,
    ER: Numeric,
    V: Size,
    RL: Size,
    BL: Size,
>(
    a: &Array<Vector<EA, L>>,
    rhs_held: &Array<Vector<ER, RL>>,
    rhs_scale_vals: &Array<f32>,
    rhs_scales: &FactorReader,
    decoder: &Decoder,
    c: &mut Array<Vector<E, V>>,
    #[comptime] lw: usize,
    #[comptime] columns: usize,
    #[comptime] blocks_per_step: usize,
    #[comptime] block_len: usize,
    #[comptime] block: RegisterBlock,
    #[comptime] scale_sum: bool,
    #[comptime] semiring: Semiring,
) {
    let RegisterBlock {
        mr,
        nr,
        contracted_per_step,
        unroll,
    } = block;
    let groups = nr / columns;
    let lhs_loads_per_step = contracted_per_step / lw;
    #[unroll(unroll)]
    for g in 0..groups {
        let held = rhs_held[g];
        #[unroll]
        for j in 0..columns {
            let n = g * columns + j;
            #[unroll]
            for b in 0..blocks_per_step {
                let rhs_scale = preloaded_rhs_scale(
                    rhs_scale_vals,
                    rhs_scales,
                    n * comptime!(blocks_per_step) + b,
                );
                let offset = j * contracted_per_step + b * block_len;
                let values = decoder.decode::<E, ER, RL, BL>(held, offset);
                let values = scaled_value_where::<E, BL>(values, rhs_scales, rhs_scale, !scale_sum);
                #[unroll(unroll)]
                for i in 0..mr {
                    let at = block_cell(i, n, nr);
                    c[at] = summed_run_step_raw::<E, EA, L, BL, V>(
                        c[at],
                        a,
                        i * comptime!(lhs_loads_per_step),
                        b * block_len,
                        lw,
                        values,
                        rhs_scales,
                        rhs_scale,
                        block_len,
                        scale_sum,
                        semiring,
                    );
                }
            }
        }
    }
}

/// [`contract_along_k`] when each accumulator cell holds `contracted_per_step` per-lane partials.
#[cube]
fn contract_along_k_partials<
    E: Numeric,
    EA: Numeric,
    L: Size,
    ER: Numeric,
    V: Size,
    RL: Size,
    BL: Size,
>(
    a: &Array<Vector<EA, L>>,
    rhs_held: &Array<Vector<ER, RL>>,
    rhs_scale_vals: &Array<f32>,
    rhs_scales: &FactorReader,
    decoder: &Decoder,
    c: &mut Array<Vector<E, V>>,
    #[comptime] lw: usize,
    #[comptime] columns: usize,
    #[comptime] blocks_per_step: usize,
    #[comptime] block_len: usize,
    #[comptime] block: RegisterBlock,
    #[comptime] semiring: Semiring,
) {
    let RegisterBlock {
        mr,
        nr,
        contracted_per_step,
        unroll,
    } = block;
    let groups = nr / columns;
    let lhs_loads_per_step = contracted_per_step / lw;
    #[unroll(unroll)]
    for g in 0..groups {
        let held = rhs_held[g];
        #[unroll]
        for j in 0..columns {
            let n = g * columns + j;
            let values = decode_step_values::<E, ER, RL, BL, V>(
                held,
                rhs_scale_vals,
                rhs_scales,
                decoder,
                n,
                j,
                contracted_per_step,
                blocks_per_step,
                block_len,
            );
            #[unroll(unroll)]
            for i in 0..mr {
                let at = block_cell(i, n, nr);
                let a_vec = gather_lhs_step::<E, EA, L, V>(
                    a,
                    i * comptime!(lhs_loads_per_step),
                    lhs_loads_per_step,
                    lw,
                );
                c[at] = semiring.step::<Vector<E, V>>(a_vec, values, c[at]);
            }
        }
    }
}

/// Decode and scale one column's full `V`-wide step vector from `held` across `blocks_per_step`
/// scale sub-blocks.
#[cube]
fn decode_step_values<E: Numeric, ER: Numeric, RL: Size, BL: Size, V: Size>(
    held: Vector<ER, RL>,
    rhs_scale_vals: &Array<f32>,
    rhs_scales: &FactorReader,
    decoder: &Decoder,
    n: usize,
    #[comptime] j: usize,
    #[comptime] contracted_per_step: usize,
    #[comptime] blocks_per_step: usize,
    #[comptime] block_len: usize,
) -> Vector<E, V> {
    if blocks_per_step == 1 {
        decode_single_block_step_values::<E, ER, RL, BL, V>(
            held,
            rhs_scale_vals,
            rhs_scales,
            decoder,
            n,
            j * contracted_per_step,
        )
    } else {
        decode_multi_block_step_values::<E, ER, RL, BL, V>(
            held,
            rhs_scale_vals,
            rhs_scales,
            decoder,
            n,
            j,
            contracted_per_step,
            blocks_per_step,
            block_len,
        )
    }
}

/// Decode and scale one column's step vector when a single scale covers the whole step.
#[cube]
fn decode_single_block_step_values<E: Numeric, ER: Numeric, RL: Size, BL: Size, V: Size>(
    held: Vector<ER, RL>,
    rhs_scale_vals: &Array<f32>,
    rhs_scales: &FactorReader,
    decoder: &Decoder,
    n: usize,
    #[comptime] offset: usize,
) -> Vector<E, V> {
    let rhs_scale = preloaded_rhs_scale(rhs_scale_vals, rhs_scales, n);
    let values = decoder.decode::<E, ER, RL, BL>(held, offset);
    Vector::<E, V>::cast_from(scaled_value_where::<E, BL>(
        values, rhs_scales, rhs_scale, true,
    ))
}

/// Decode and scale one column's step vector across multiple scale sub-blocks.
#[cube]
#[allow(clippy::too_many_arguments)]
fn decode_multi_block_step_values<E: Numeric, ER: Numeric, RL: Size, BL: Size, V: Size>(
    held: Vector<ER, RL>,
    rhs_scale_vals: &Array<f32>,
    rhs_scales: &FactorReader,
    decoder: &Decoder,
    n: usize,
    #[comptime] j: usize,
    #[comptime] contracted_per_step: usize,
    #[comptime] blocks_per_step: usize,
    #[comptime] block_len: usize,
) -> Vector<E, V> {
    let mut out = Vector::<E, V>::empty();
    #[unroll]
    for b in 0..blocks_per_step {
        let rhs_scale = preloaded_rhs_scale(
            rhs_scale_vals,
            rhs_scales,
            n * comptime!(blocks_per_step) + b,
        );
        let offset = j * contracted_per_step + b * block_len;
        let values = decoder.decode::<E, ER, RL, BL>(held, offset);
        let values = scaled_value_where::<E, BL>(values, rhs_scales, rhs_scale, true);
        #[unroll]
        for v in 0..block_len {
            out.insert(b * block_len + v, values.extract(v));
        }
    }
    out
}

/// Assemble a row's full `V`-wide lhs step vector from `lhs_loads_per_step` lines starting at
/// `row_base`.
#[cube]
fn gather_lhs_step<E: Numeric, EA: Numeric, L: Size, V: Size>(
    a: &Array<Vector<EA, L>>,
    row_base: usize,
    #[comptime] lhs_loads_per_step: usize,
    #[comptime] lw: usize,
) -> Vector<E, V> {
    if lhs_loads_per_step == 1 {
        Vector::<E, V>::cast_from(a[row_base])
    } else {
        gather_lhs_step_lines::<E, EA, L, V>(a, row_base, lhs_loads_per_step, lw)
    }
}

/// Assemble a row's full `V`-wide lhs step vector from multiple `L`-wide lines.
#[cube]
fn gather_lhs_step_lines<E: Numeric, EA: Numeric, L: Size, V: Size>(
    a: &Array<Vector<EA, L>>,
    row_base: usize,
    #[comptime] lhs_loads_per_step: usize,
    #[comptime] lw: usize,
) -> Vector<E, V> {
    let mut out = Vector::<E, V>::empty();
    #[unroll]
    for l in 0..lhs_loads_per_step {
        let line = a[row_base + l];
        #[unroll]
        for v in 0..lw {
            out.insert(l * lw + v, E::cast_from(line.extract(v)));
        }
    }
    out
}

/// `values` under preloaded `scale` where `scaled`, as they are otherwise.
#[cube]
fn scaled_value_where<E: Numeric, W: Size>(
    values: Vector<E, W>,
    scales: &FactorReader,
    scale: f32,
    #[comptime] scaled: bool,
) -> Vector<E, W> {
    if scaled {
        scales.apply_scale::<E, W>(values, scale)
    } else {
        values
    }
}

/// Accumulate the dot product of `block_len` elements starting at `k_base` in row `row_base` of
/// `a` with `values` into `cell`, applying `scale` once to the partial sum where `scale_sum`.
/// Uses two independent accumulators under `Semiring::SumProd` to halve the FMA dependency chain.
#[cube]
fn summed_run_step_raw<E: Numeric, EA: Numeric, L: Size, BL: Size, V: Size>(
    cell: Vector<E, V>,
    a: &Array<Vector<EA, L>>,
    row_base: usize,
    #[comptime] k_base: usize,
    #[comptime] lw: usize,
    values: Vector<E, BL>,
    rhs_scales: &FactorReader,
    scale: f32,
    #[comptime] block_len: usize,
    #[comptime] scale_sum: bool,
    #[comptime] semiring: Semiring,
) -> Vector<E, V> {
    let sum = if comptime!(block_len >= 2 && semiring == Semiring::SumProd) {
        dual_sum_step::<E, EA, L, BL, V>(a, row_base, k_base, lw, values, block_len, semiring)
    } else {
        single_sum_step::<E, EA, L, BL, V>(a, row_base, k_base, lw, values, block_len, semiring)
    };
    let sum = scaled_value_where::<E, V>(sum, rhs_scales, scale, scale_sum);
    semiring.add().combine::<Vector<E, V>>(cell, sum)
}

/// Dual-accumulator FMA reduction over `block_len` elements, halving latency chain depth.
#[cube]
fn dual_sum_step<E: Numeric, EA: Numeric, L: Size, BL: Size, V: Size>(
    a: &Array<Vector<EA, L>>,
    row_base: usize,
    #[comptime] k_base: usize,
    #[comptime] lw: usize,
    values: Vector<E, BL>,
    #[comptime] block_len: usize,
    #[comptime] semiring: Semiring,
) -> Vector<E, V> {
    let zero = Vector::<E, V>::cast_from(Monoid::identity::<E>(semiring.add()));
    let mut sum0 = zero;
    let mut sum1 = zero;
    #[unroll]
    for v in 0..(block_len / 2) {
        let v0 = 2 * v;
        let v1 = 2 * v + 1;
        sum0 = semiring.step::<Vector<E, V>>(
            Vector::<E, V>::cast_from(a[row_base + (k_base + v0) / lw].extract((k_base + v0) % lw)),
            Vector::<E, V>::cast_from(values.extract(v0)),
            sum0,
        );
        sum1 = semiring.step::<Vector<E, V>>(
            Vector::<E, V>::cast_from(a[row_base + (k_base + v1) / lw].extract((k_base + v1) % lw)),
            Vector::<E, V>::cast_from(values.extract(v1)),
            sum1,
        );
    }
    let sum = semiring.add().combine::<Vector<E, V>>(sum0, sum1);
    if block_len % 2 == 1 {
        add_tail_elem::<E, EA, L, BL, V>(
            a,
            row_base,
            k_base,
            lw,
            values,
            block_len - 1,
            sum,
            semiring,
        )
    } else {
        sum
    }
}

/// Fold the trailing odd element `last` into `sum`.
#[cube]
fn add_tail_elem<E: Numeric, EA: Numeric, L: Size, BL: Size, V: Size>(
    a: &Array<Vector<EA, L>>,
    row_base: usize,
    #[comptime] k_base: usize,
    #[comptime] lw: usize,
    values: Vector<E, BL>,
    #[comptime] last: usize,
    sum: Vector<E, V>,
    #[comptime] semiring: Semiring,
) -> Vector<E, V> {
    semiring.step::<Vector<E, V>>(
        Vector::<E, V>::cast_from(a[row_base + (k_base + last) / lw].extract((k_base + last) % lw)),
        Vector::<E, V>::cast_from(values.extract(last)),
        sum,
    )
}

/// Single-accumulator reduction over `block_len` elements.
#[cube]
fn single_sum_step<E: Numeric, EA: Numeric, L: Size, BL: Size, V: Size>(
    a: &Array<Vector<EA, L>>,
    row_base: usize,
    #[comptime] k_base: usize,
    #[comptime] lw: usize,
    values: Vector<E, BL>,
    #[comptime] block_len: usize,
    #[comptime] semiring: Semiring,
) -> Vector<E, V> {
    let mut sum = Vector::<E, V>::cast_from(Monoid::identity::<E>(semiring.add()));
    #[unroll]
    for v in 0..block_len {
        sum = semiring.step::<Vector<E, V>>(
            Vector::<E, V>::cast_from(a[row_base + (k_base + v) / lw].extract((k_base + v) % lw)),
            Vector::<E, V>::cast_from(values.extract(v)),
            sum,
        );
    }
    sum
}

/// [`rank1_update`] of an rhs lined along the accumulator: the `k`-th value of each lhs line,
/// `fixed` at comptime or `unit` at runtime, times the rhs's `k`-th row.
#[cube]
fn rank1_update_across_k<E: Numeric, EL: Numeric, L: Size, ER: Numeric, V: Size, RL: Size>(
    lhs: &MatrixView<'_, Vector<EL, L>>,
    lhs_scales: &FactorReader,
    rhs: &MatrixView<'_, Vector<ER, RL>>,
    rhs_scales: &FactorReader,
    c: &mut Array<Vector<E, V>>,
    b: &mut Array<Vector<E, V>>,
    k: usize,
    k_line: u32,
    unit: usize,
    #[comptime] fixed: Option<usize>,
    #[comptime] block: RegisterBlock,
    #[comptime] semiring: Semiring,
) {
    let RegisterBlock { mr, nr, unroll, .. } = block;
    #[unroll(unroll)]
    for n in 0..nr {
        let pos = (k as u32, n as u32);
        b[n] = rhs_scales.apply::<E, V>(Vector::<E, V>::cast_from(rhs.read(pos)), pos);
    }
    #[unroll(unroll)]
    for i in 0..mr {
        let pos = (i as u32, k_line);
        let line = lhs_scales.apply::<E, L>(Vector::<E, L>::cast_from(lhs.read(pos)), pos);
        let a = match fixed {
            Some(fixed) => Vector::<E, V>::cast_from(line.extract(fixed)),
            None => Vector::<E, V>::cast_from(line.extract_dynamic(unit)),
        };
        #[unroll(unroll)]
        for n in 0..nr {
            // A single fma; `+= a * b` would lower to a mul and a dependent add.
            c[block_cell(i, n, nr)] =
                semiring.step::<Vector<E, V>>(a, b[n], c[block_cell(i, n, nr)]);
        }
    }
}

/// Checks shared by [`seed`] and [`commit`] before spreading a block column across sink cells.
fn assert_spread(contracted_per_step: usize, spread: usize, accumulator_width: usize, who: &str) {
    assert!(
        contracted_per_step == 1 || spread == 1,
        "{who}: units cannot hold contracted partials (contracted_per_step {contracted_per_step}) and neighbouring \
         sink cells (spread {spread}) at once"
    );
    assert!(
        spread == 1 || accumulator_width == 1,
        "{who}: a spread block scatters one unit per sink cell, so the accumulator must be \
         scalar (it is {accumulator_width} wide)"
    );
}

/// Whether a spread block's units must be bounds-checked against the sink's `cols`.
pub fn spread_guard(spread: usize, cols: usize) -> bool {
    spread > 1 && !cols.is_multiple_of(spread)
}

/// A register block and how it lands in its accumulator: what [`seed`] and [`commit`] read.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct AccumulatedBlock {
    /// The block, its loops unrolled as its unsplit contraction's are.
    pub block: RegisterBlock,
    /// The sink cells each block column gathers, in cells.
    pub spread: usize,
    /// The accumulator's vector width, in values.
    pub accumulator_width: usize,
    /// The sink's columns, in cells.
    pub cols: usize,
}

impl AccumulatedBlock {
    /// The block an in-bounds contraction of a split runs with: unrolled, since a split is in
    /// register budget.
    pub fn in_bounds_block(self) -> RegisterBlock {
        RegisterBlock {
            unroll: true,
            ..self.block
        }
    }

    /// The block the edge contraction runs with: [`block`](Self::block), or unrolled where a
    /// `split` block is seeded once for both branches because the accumulator `reduces` across
    /// the plane, so that the shared block is never indexed at runtime and stays in registers.
    pub fn edge_block(self, split: bool, reduces: bool) -> RegisterBlock {
        RegisterBlock {
            unroll: self.block.unroll || (split && reduces),
            ..self.block
        }
    }
}

/// `in_bounds` or `edge` contracted into the register block `at` seeds from `acc` and commits
/// back, `in_bounds` where `split` and `inside`, `edge` otherwise.
///
/// # Assumptions
///
/// - `in_bounds` contracts with [`AccumulatedBlock::in_bounds_block`] and `edge` with
///   [`AccumulatedBlock::edge_block`], `split` and whether `acc`'s unit share reduces.
/// - A `split` block is within the register budget.
///
/// # Guarantees
///
/// - Where `acc`'s unit share reduces across the plane, the block is seeded and committed once,
///   outside the runtime branch, so its plane reduction runs on converged lanes.
/// - Otherwise each branch seeds and commits its own block, the in-bounds one unrolled, so the
///   block stays in registers on the in-bounds path.
#[cube]
pub fn accumulate_split<E: Numeric, V: Size, A: Size>(
    acc: &mut AccumulateView<'_, E, A>,
    #[comptime] at: AccumulatedBlock,
    #[comptime] split: bool,
    inside: bool,
    in_bounds: impl FnOnce(&mut Array<Vector<E, V>>),
    edge: impl FnOnce(&mut Array<Vector<E, V>>),
) {
    let unit_share = acc.unit_share();
    let reduces = comptime!(unit_share.reduces());
    if split && !reduces {
        accumulate_per_branch::<E, V, A>(acc, at, inside, in_bounds, edge);
    } else {
        let block = at.edge_block(split, reduces);
        let mut c = seed::<E, V, A>(acc, block, at.spread, at.accumulator_width, at.cols);
        if split {
            run_split(&mut c, inside, in_bounds, edge);
        } else {
            edge(&mut c);
        }
        commit::<E, V, A>(acc, c, block, at.spread, at.accumulator_width, at.cols);
    }
}

/// `in_bounds` where `inside`, `edge` otherwise, each on a block of its own seeded from `acc` and
/// committed back.
#[cube]
fn accumulate_per_branch<E: Numeric, V: Size, A: Size>(
    acc: &mut AccumulateView<'_, E, A>,
    #[comptime] at: AccumulatedBlock,
    inside: bool,
    in_bounds: impl FnOnce(&mut Array<Vector<E, V>>),
    edge: impl FnOnce(&mut Array<Vector<E, V>>),
) {
    if inside {
        accumulate::<E, V, A>(acc, at, at.in_bounds_block(), in_bounds);
    } else {
        accumulate::<E, V, A>(acc, at, at.block, edge);
    }
}

/// `contract` into a block of `block`'s shape seeded from `acc`, then committed back.
#[cube]
fn accumulate<E: Numeric, V: Size, A: Size>(
    acc: &mut AccumulateView<'_, E, A>,
    #[comptime] at: AccumulatedBlock,
    #[comptime] block: RegisterBlock,
    contract: impl FnOnce(&mut Array<Vector<E, V>>),
) {
    let mut c = seed::<E, V, A>(acc, block, at.spread, at.accumulator_width, at.cols);
    contract(&mut c);
    commit::<E, V, A>(acc, c, block, at.spread, at.accumulator_width, at.cols);
}

/// Run `in_bounds` on `c` where `inside`, else `edge`.
#[cube]
fn run_split<E: Numeric, V: Size>(
    c: &mut Array<Vector<E, V>>,
    inside: bool,
    in_bounds: impl FnOnce(&mut Array<Vector<E, V>>),
    edge: impl FnOnce(&mut Array<Vector<E, V>>),
) {
    if inside {
        in_bounds(c);
    } else {
        edge(c);
    }
}

/// Seed the `mr × nr` register block from the accumulator. Summed partials seed unit 0 and start
/// the rest at the identity; at `spread > 1` each block column gathers `spread` sink cells.
#[cube]
pub fn seed<E: Numeric, V: Size, A: Size>(
    acc: &mut AccumulateView<'_, E, A>,
    #[comptime] block: RegisterBlock,
    #[comptime] spread: usize,
    #[comptime] accumulator_width: usize,
    #[comptime] cols: usize,
) -> Array<Vector<E, V>> {
    let RegisterBlock {
        mr,
        nr,
        contracted_per_step,
        unroll,
    } = block;
    comptime!(assert_spread(
        contracted_per_step,
        spread,
        accumulator_width,
        "block::seed"
    ));
    let guard = comptime!(spread_guard(spread, cols));
    let monoid = acc.monoid();
    let mut c = Array::<Vector<E, V>>::new(mr * nr);
    #[unroll(unroll)]
    for i in 0..mr {
        #[unroll(unroll)]
        for n in 0..nr {
            let units = if spread > 1 {
                spread_seed::<E, V, A>(acc, i, n, spread, guard, cols, monoid)
            } else {
                cell_seed::<E, V, A>(acc, i, n, contracted_per_step, monoid)
            };
            c[block_cell(i, n, nr)] = units;
        }
    }
    c
}

/// Whether the sink column `col` is one to read or write: every column unless `guard`, then those
/// inside the sink's `cols`.
#[cube(harness)]
fn live_column(col: u32, #[comptime] guard: bool, #[comptime] cols: usize) -> bool {
    if guard {
        col < comptime!(cols as u32)
    } else {
        true.runtime()
    }
}

/// The block cell at row `i`, column `n` seeded from the `spread` sink cells it gathers.
#[cube]
fn spread_seed<E: Numeric, V: Size, A: Size>(
    acc: &mut AccumulateView<'_, E, A>,
    i: usize,
    n: usize,
    #[comptime] spread: usize,
    #[comptime] guard: bool,
    #[comptime] cols: usize,
    #[comptime] monoid: Monoid,
) -> Vector<E, V> {
    let base = (n as u32).times(comptime!(spread as u32));
    let mut units = Vector::<E, V>::cast_from(Monoid::identity::<E>(monoid));
    #[unroll]
    for l in 0..spread {
        let col = base.plus(comptime!(l as u32));
        let live = live_column(col, guard, cols);
        if live {
            units.insert(l, acc.seed((i as u32, col)).extract(0usize));
        }
    }
    units
}

/// The block cell at row `i`, column `n` seeded from its one sink cell: into its first unit, the
/// rest at the identity, where it holds summed partials.
#[cube]
fn cell_seed<E: Numeric, V: Size, A: Size>(
    acc: &mut AccumulateView<'_, E, A>,
    i: usize,
    n: usize,
    #[comptime] contracted_per_step: usize,
    #[comptime] monoid: Monoid,
) -> Vector<E, V> {
    let cell = acc.seed((i as u32, n as u32));
    if contracted_per_step > 1 {
        partials_seed::<E, V, A>(cell, monoid)
    } else {
        Vector::<E, V>::cast_from(cell)
    }
}

/// Summed partials seeded from `cell`: its value in the first unit, the identity in the rest.
#[cube]
fn partials_seed<E: Numeric, V: Size, A: Size>(
    cell: Vector<E, A>,
    #[comptime] monoid: Monoid,
) -> Vector<E, V> {
    let mut units = Vector::<E, V>::cast_from(Monoid::identity::<E>(monoid));
    units.insert(0usize, cell.extract(0usize));
    units
}

/// Commit the block back through the accumulator, collapsing summed partials or scattering
/// spread units.
#[cube]
pub fn commit<E: Numeric, V: Size, A: Size>(
    acc: &mut AccumulateView<'_, E, A>,
    c: Array<Vector<E, V>>,
    #[comptime] block: RegisterBlock,
    #[comptime] spread: usize,
    #[comptime] accumulator_width: usize,
    #[comptime] cols: usize,
) {
    let RegisterBlock {
        mr,
        nr,
        contracted_per_step,
        unroll,
    } = block;
    comptime!(assert_spread(
        contracted_per_step,
        spread,
        accumulator_width,
        "block::commit"
    ));
    let guard = comptime!(spread_guard(spread, cols));
    let unit_share = acc.unit_share();
    let monoid = acc.monoid();
    comptime!(assert!(
        !guard || !unit_share.reduces(),
        "block::commit: a spread block skips the units overhanging the sink, and a unit-split \
         accumulator ({unit_share:?}) sums across the plane on the way out, which that skip \
         would put under divergent control flow"
    ));
    #[unroll(unroll)]
    for i in 0..mr {
        #[unroll(unroll)]
        for n in 0..nr {
            let cell = c[block_cell(i, n, nr)];
            if spread > 1 {
                spread_commit::<E, V, A>(acc, cell, i, n, spread, guard, cols);
            } else {
                cell_commit::<E, V, A>(acc, cell, i, n, contracted_per_step, monoid);
            }
        }
    }
}

/// The block cell at row `i`, column `n` scattered across the `spread` sink cells it gathered.
#[cube]
fn spread_commit<E: Numeric, V: Size, A: Size>(
    acc: &mut AccumulateView<'_, E, A>,
    cell: Vector<E, V>,
    i: usize,
    n: usize,
    #[comptime] spread: usize,
    #[comptime] guard: bool,
    #[comptime] cols: usize,
) {
    let base = (n as u32).times(comptime!(spread as u32));
    #[unroll]
    for l in 0..spread {
        let col = base.plus(comptime!(l as u32));
        let live = live_column(col, guard, cols);
        if live {
            acc.commit((i as u32, col), Vector::<E, A>::cast_from(cell.extract(l)));
        }
    }
}

/// The block cell at row `i`, column `n` committed to its one sink cell, its summed partials
/// collapsed first.
#[cube]
fn cell_commit<E: Numeric, V: Size, A: Size>(
    acc: &mut AccumulateView<'_, E, A>,
    cell: Vector<E, V>,
    i: usize,
    n: usize,
    #[comptime] contracted_per_step: usize,
    #[comptime] monoid: Monoid,
) {
    let value = if contracted_per_step > 1 {
        Vector::<E, A>::cast_from(Monoid::reduce::<E, V>(cell, contracted_per_step, monoid))
    } else {
        Vector::<E, A>::cast_from(cell)
    };
    acc.commit((i as u32, n as u32), value);
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    #[test]
    fn the_first_cell_lies_at_zero() {
        assert_eq!(block_cell::harness::<TestRuntime>(0, 0, 4), 0);
    }

    #[test]
    fn a_cell_lies_after_the_rows_before_it() {
        assert_eq!(block_cell::harness::<TestRuntime>(2, 3, 4), 11);
    }

    #[test]
    fn an_unguarded_column_is_live_past_the_sink() {
        assert!(live_column::harness::<TestRuntime>(9, false, 8));
    }

    #[test]
    fn a_guarded_column_inside_the_sink_is_live() {
        assert!(live_column::harness::<TestRuntime>(7, true, 8));
    }

    #[test]
    fn a_guarded_column_at_the_sink_edge_is_not_live() {
        assert!(!live_column::harness::<TestRuntime>(8, true, 8));
    }
}
