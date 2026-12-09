//! The `mr × nr` register block: seed it from the accumulator, contract into it, commit it back.

use crate::algebra::constant::{Integer, IntegerExpand};
use crate::tile::packing::view::values_at;
use cubecl::prelude::*;

use crate::algebra::monoid::Monoid;
use crate::algebra::semiring::Semiring;
use crate::operand::packing::Packing;
use crate::ops::line_position::LinePosition;
use crate::tile::accumulator::accumulate_view::AccumulateView;
use crate::tile::factor::FactorReader;
use crate::tile::kind::memory::view::matrix::MatrixView;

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
/// scales.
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

    #[unroll(unroll)]
    for line in 0..lines {
        line_update::<E, EL, L, ER, V, RL>(
            lhs, lhs_scales, rhs, rhs_scales, c, &mut b, line, lw, fixed, along_k, columns, block,
            semiring,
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
            along_k,
            columns,
            block,
            semiring,
        );
    }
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
            along_k,
            columns,
            block,
            semiring,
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
/// it holds one value however long a run is; under the sum of products the run's scale then
/// multiplies that sum, one product a cell rather than one a value, since a run lies inside one
/// scale.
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
    #[comptime] along_k: bool,
    #[comptime] columns: usize,
    #[comptime] block: RegisterBlock,
    #[comptime] semiring: Semiring,
) {
    if along_k {
        rank1_update_along_k::<E, EL, L, ER, V, RL>(
            lhs, lhs_scales, rhs, rhs_scales, c, k_line, columns, block, semiring,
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

/// [`rank1_update`] of an rhs lined along the contraction.
#[cube]
fn rank1_update_along_k<E: Numeric, EL: Numeric, L: Size, ER: Numeric, V: Size, RL: Size>(
    lhs: &MatrixView<'_, Vector<EL, L>>,
    lhs_scales: &FactorReader,
    rhs: &MatrixView<'_, Vector<ER, RL>>,
    rhs_scales: &FactorReader,
    c: &mut Array<Vector<E, V>>,
    k_line: u32,
    #[comptime] columns: usize,
    #[comptime] block: RegisterBlock,
    #[comptime] semiring: Semiring,
) {
    let contracted_per_step = block.contracted_per_step;
    let cell = V::value();
    comptime!(assert!(
        cell == contracted_per_step || cell == 1,
        "mm: a cell holds a run's {contracted_per_step} partials or their sum, not {cell} values"
    ));
    let summed = comptime!(cell == 1);
    let scale_sum = comptime!(summed && semiring == Semiring::SumProd);
    if comptime!(!lhs_scales.scaled) {
        rank1_update_along_k_raw::<E, EL, L, ER, V, RL>(
            lhs, rhs, rhs_scales, c, k_line, columns, block, summed, scale_sum, semiring,
        );
    } else {
        rank1_update_along_k_scaled::<E, EL, L, ER, V, RL>(
            lhs, lhs_scales, rhs, rhs_scales, c, k_line, columns, block, summed, scale_sum,
            semiring,
        );
    }
}

/// [`rank1_update_along_k`] when the lhs carries no scales: issue rhs value loads, rhs scale
/// loads, and native-width lhs loads before widening narrow lhs elements (such as `bf16`) to `E`
/// one element at a time, overlapping memory loads without inflating register pressure.
#[cube]
fn rank1_update_along_k_raw<E: Numeric, EL: Numeric, L: Size, ER: Numeric, V: Size, RL: Size>(
    lhs: &MatrixView<'_, Vector<EL, L>>,
    rhs: &MatrixView<'_, Vector<ER, RL>>,
    rhs_scales: &FactorReader,
    c: &mut Array<Vector<E, V>>,
    k_line: u32,
    #[comptime] columns: usize,
    #[comptime] block: RegisterBlock,
    #[comptime] summed: bool,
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
    let rhs_scaled = comptime!(rhs_scales.scaled);

    let mut rhs_held = Array::<Vector<ER, RL>>::new(groups);
    #[unroll(unroll)]
    for g in 0..groups {
        rhs_held[g] = rhs.read((g as u32, k_line));
    }
    let mut rhs_scale_vals = Array::<f32>::new(nr);
    if rhs_scaled {
        #[unroll(unroll)]
        for n in 0..nr {
            rhs_scale_vals[n] = rhs_scales.scale_at_pos((n as u32, k_line));
        }
    }
    let mut a_raw = Array::<Vector<EL, L>>::new(mr);
    #[unroll(unroll)]
    for i in 0..mr {
        a_raw[i] = lhs.read((i as u32, k_line));
    }
    #[unroll(unroll)]
    for g in 0..groups {
        let held = rhs_held[g];
        #[unroll]
        for j in 0..columns {
            let n = g * columns + j;
            let rhs_scale = if rhs_scaled {
                rhs_scale_vals[n]
            } else {
                1.0f32.runtime()
            };
            let values =
                values_at::<E, ER, RL, L>(held, j * contracted_per_step, comptime!(Packing::Plain));
            let values = scaled_value_where::<E, L>(values, rhs_scales, rhs_scale, !scale_sum);
            #[unroll(unroll)]
            for i in 0..mr {
                let at = block_cell(i, n, nr);
                c[at] = run_step_raw::<E, EL, L, V>(
                    c[at],
                    a_raw[i],
                    values,
                    rhs_scales,
                    rhs_scale,
                    contracted_per_step,
                    summed,
                    scale_sum,
                    semiring,
                );
            }
        }
    }
}

/// [`rank1_update_along_k`] when the lhs carries scales.
#[cube]
fn rank1_update_along_k_scaled<E: Numeric, EL: Numeric, L: Size, ER: Numeric, V: Size, RL: Size>(
    lhs: &MatrixView<'_, Vector<EL, L>>,
    lhs_scales: &FactorReader,
    rhs: &MatrixView<'_, Vector<ER, RL>>,
    rhs_scales: &FactorReader,
    c: &mut Array<Vector<E, V>>,
    k_line: u32,
    #[comptime] columns: usize,
    #[comptime] block: RegisterBlock,
    #[comptime] summed: bool,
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
    let rhs_scaled = comptime!(rhs_scales.scaled);

    let mut rhs_held = Array::<Vector<ER, RL>>::new(groups);
    #[unroll(unroll)]
    for g in 0..groups {
        rhs_held[g] = rhs.read((g as u32, k_line));
    }
    let mut rhs_scale_vals = Array::<f32>::new(nr);
    if rhs_scaled {
        #[unroll(unroll)]
        for n in 0..nr {
            rhs_scale_vals[n] = rhs_scales.scale_at_pos((n as u32, k_line));
        }
    }
    let mut a_wide = Array::<Vector<E, L>>::new(mr);
    #[unroll(unroll)]
    for i in 0..mr {
        let pos = (i as u32, k_line);
        a_wide[i] = lhs_scales.apply::<E, L>(Vector::<E, L>::cast_from(lhs.read(pos)), pos);
    }
    #[unroll(unroll)]
    for g in 0..groups {
        let held = rhs_held[g];
        #[unroll]
        for j in 0..columns {
            let n = g * columns + j;
            let rhs_scale = if rhs_scaled {
                rhs_scale_vals[n]
            } else {
                1.0f32.runtime()
            };
            let values =
                values_at::<E, ER, RL, L>(held, j * contracted_per_step, comptime!(Packing::Plain));
            let values = scaled_value_where::<E, L>(values, rhs_scales, rhs_scale, !scale_sum);
            #[unroll(unroll)]
            for i in 0..mr {
                let at = block_cell(i, n, nr);
                c[at] = run_step_raw::<E, E, L, V>(
                    c[at],
                    a_wide[i],
                    values,
                    rhs_scales,
                    rhs_scale,
                    contracted_per_step,
                    summed,
                    scale_sum,
                    semiring,
                );
            }
        }
    }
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

/// `cell` after one step of the run `a · values`: their sum combined in, under the preloaded rhs
/// `scale` where `scale_sum`, where the cell is `summed`; their products lane by lane otherwise.
/// Keeps `a` in its native element `EA` until each element is consumed so narrow operands do not
/// widen all `mr` rows at once.
#[cube]
fn run_step_raw<E: Numeric, EA: Numeric, L: Size, V: Size>(
    cell: Vector<E, V>,
    a: Vector<EA, L>,
    values: Vector<E, L>,
    rhs_scales: &FactorReader,
    scale: f32,
    #[comptime] contracted_per_step: usize,
    #[comptime] summed: bool,
    #[comptime] scale_sum: bool,
    #[comptime] semiring: Semiring,
) -> Vector<E, V> {
    if summed {
        summed_run_step_raw::<E, EA, L, V>(
            cell,
            a,
            values,
            rhs_scales,
            scale,
            contracted_per_step,
            scale_sum,
            semiring,
        )
    } else {
        semiring.step::<Vector<E, V>>(
            Vector::<E, V>::cast_from(a),
            Vector::<E, V>::cast_from(values),
            cell,
        )
    }
}

/// [`run_step_raw`] into a cell that takes the run's sum.
#[cube]
fn summed_run_step_raw<E: Numeric, EA: Numeric, L: Size, V: Size>(
    cell: Vector<E, V>,
    a: Vector<EA, L>,
    values: Vector<E, L>,
    rhs_scales: &FactorReader,
    scale: f32,
    #[comptime] contracted_per_step: usize,
    #[comptime] scale_sum: bool,
    #[comptime] semiring: Semiring,
) -> Vector<E, V> {
    let mut sum = Vector::<E, V>::cast_from(Monoid::identity::<E>(semiring.add()));
    #[unroll]
    for v in 0..contracted_per_step {
        sum = semiring.step::<Vector<E, V>>(
            Vector::<E, V>::cast_from(a.extract(v)),
            Vector::<E, V>::cast_from(values.extract(v)),
            sum,
        );
    }
    let sum = scaled_value_where::<E, V>(sum, rhs_scales, scale, scale_sum);
    semiring.add().combine::<Vector<E, V>>(cell, sum)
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
