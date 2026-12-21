//! Cell-major gather for expensive procedural filters separable over the contracted dimensions.

use crate::algebra::constant::{Integer, IntegerExpand};
use crate::tile::kind::procedural::normalization::guarded_recip;
use cubecl::prelude::*;

use super::super::super::registers::{self, block_cell};
use crate::algebra::semiring::Semiring;
use crate::layout::projection::in_kernel::{Anchor, ProjectionInKernel};
use crate::ops::matmul::leaf::registers::RegisterBlock;
use crate::ops::matmul::software_matmul::SoftwareMatmul;
use crate::space::coords::Coords;
use crate::tile::base::Tile;
use crate::tile::kind::memory::base::Memory;
use crate::tile::kind::memory::view::projected::Gathered;
use crate::tile::kind::procedural::normalization::{Normalization, TapSupport};

use super::base::{FactorReuse, GatherProblem};
use super::coords::{cell_position, offset_last};
use crate::ops::matmul::leaf::Side;

/// Contract a separable procedural rhs, caching each factor's 1-D tap walk at its maximal reuse
/// level (block, row, column or cell).
#[cube]
pub fn contract<E: Numeric, EL: Numeric, ER: Numeric, V: Size, A: Size>(
    acc: &mut Memory,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] problem: GatherProblem,
    #[comptime] config: SoftwareMatmul,
    #[comptime] semiring: Semiring,
) {
    let mr = problem.block.mr;
    let nr = problem.block.nr;
    let cols = problem.block.cols;
    let spread = problem.block.spread;
    let aw = problem.block.aw;
    let matrices = problem.block.matrices();
    let batch_extents = problem.block.batch_extents();

    let rhs_reader = rhs.nd_split::<ER, V>();
    let rhs_check = comptime!(rhs_reader.view.check());
    let factors = problem
        .factors
        .expect("contract gather: the separable schedule should have a factorized lhs");
    let kc = problem.block.kc;
    let caches_block = comptime!(problem.factor_reuse.contains(&FactorReuse::Block));
    let caches_column = comptime!(problem.factor_reuse.contains(&FactorReuse::Column));
    let factors_span_col = comptime!(
        problem
            .factor_reuse
            .iter()
            .any(|reuse| matches!(reuse, FactorReuse::Column | FactorReuse::Cell))
    );

    for mat in 0..matrices {
        let batch = Coords::constant(batch_extents.clone()).unravel(mat.cast::<u32>());

        let mut acc = acc.matrix_accumulate::<E, A>(
            mat,
            problem.block.acc_dimensions,
            &problem.block.space,
            semiring.add(),
        );
        // Taps unroll on their own budget: each unrolled tap costs a body per cell.
        let acc_check = acc.check();
        let unroll = comptime!(
            problem.block.scalars() * kc <= config.budget_register_count
                && !rhs_check
                && !acc_check
        );
        let unroll_taps = kc <= config.budget_register_count;
        let block = comptime!(RegisterBlock {
            mr,
            nr,
            contracted_per_step: 1,
            unroll,
        });
        let mut c = registers::seed::<E, V, A>(&mut acc, block, spread, aw, comptime!(cols));

        let block_weights = block_weights::<EL>(
            lhs,
            rhs,
            &rhs_reader.map,
            &batch,
            factors,
            caches_block,
            problem.clone(),
        );
        let column_weights = column_weights::<EL>(
            lhs,
            rhs,
            &rhs_reader.map,
            &batch,
            factors,
            caches_column,
            unroll,
            problem.clone(),
        );

        #[unroll(unroll)]
        for i in 0..mr {
            contract_row::<E, EL, ER, V>(
                &mut c,
                lhs,
                rhs,
                &rhs_reader,
                &batch,
                &block_weights,
                &column_weights,
                i,
                factors,
                factors_span_col,
                unroll,
                unroll_taps,
                semiring,
                problem.clone(),
            );
        }
        registers::commit::<E, V, A>(&mut acc, c, block, spread, aw, comptime!(cols));
    }
}

/// The factors' tap walks cached once for the block, where any is.
#[cube]
fn block_weights<EL: Numeric>(
    lhs: &Tile,
    rhs: &Tile,
    rhs_map: &ProjectionInKernel,
    batch: &Coords<u32>,
    #[comptime] factors: usize,
    #[comptime] caches_block: bool,
    #[comptime] problem: GatherProblem,
) -> Array<EL> {
    let mut weights = Array::<EL>::new(problem.taps);
    if caches_block {
        walk_block::<EL>(&mut weights, lhs, rhs, rhs_map, batch, factors, problem);
    }
    weights
}

/// [`block_weights`] walked into `weights`.
#[cube]
fn walk_block<EL: Numeric>(
    weights: &mut Array<EL>,
    lhs: &Tile,
    rhs: &Tile,
    rhs_map: &ProjectionInKernel,
    batch: &Coords<u32>,
    #[comptime] factors: usize,
    #[comptime] problem: GatherProblem,
) {
    let anchor = rhs_anchor(rhs_map, batch, 0u32, 0u32, problem.clone());
    walk_factors_reused_at::<EL>(
        weights,
        0usize,
        lhs,
        rhs,
        rhs_map,
        &anchor,
        batch,
        0u32,
        0u32,
        factors,
        FactorReuse::Block,
        problem,
    );
}

/// The factors' tap walks cached once for each block column, where any is.
#[cube]
fn column_weights<EL: Numeric>(
    lhs: &Tile,
    rhs: &Tile,
    rhs_map: &ProjectionInKernel,
    batch: &Coords<u32>,
    #[comptime] factors: usize,
    #[comptime] caches_column: bool,
    #[comptime] unroll: bool,
    #[comptime] problem: GatherProblem,
) -> Array<EL> {
    let mut weights = Array::<EL>::new(problem.taps * problem.block.nr);
    if caches_column {
        walk_columns::<EL>(
            &mut weights,
            lhs,
            rhs,
            rhs_map,
            batch,
            factors,
            unroll,
            problem,
        );
    }
    weights
}

/// [`column_weights`] walked into `weights`, a column's taps after the one before.
#[cube]
fn walk_columns<EL: Numeric>(
    weights: &mut Array<EL>,
    lhs: &Tile,
    rhs: &Tile,
    rhs_map: &ProjectionInKernel,
    batch: &Coords<u32>,
    #[comptime] factors: usize,
    #[comptime] unroll: bool,
    #[comptime] problem: GatherProblem,
) {
    let taps = problem.taps;
    #[unroll(unroll)]
    for n in 0..problem.block.nr {
        let anchor = rhs_anchor(rhs_map, batch, 0u32, n as u32, problem.clone());
        walk_factors_reused_at::<EL>(
            weights,
            n * comptime!(taps),
            lhs,
            rhs,
            rhs_map,
            &anchor,
            batch,
            0u32,
            n as u32,
            factors,
            FactorReuse::Column,
            problem.clone(),
        );
    }
}

/// The tap walk of every factor cached at `reuse`, walked into `weights` from `at` on, at the
/// accumulator cell `row`, `col`.
#[cube]
fn walk_factors_reused_at<EL: Numeric>(
    weights: &mut Array<EL>,
    at: usize,
    lhs: &Tile,
    rhs: &Tile,
    rhs_map: &ProjectionInKernel,
    anchor: &Anchor,
    batch: &Coords<u32>,
    row: u32,
    col: u32,
    #[comptime] factors: usize,
    #[comptime] reuse: FactorReuse,
    #[comptime] problem: GatherProblem,
) {
    #[unroll]
    for f in 0..factors {
        if comptime!(problem.factor_reuse[f] == reuse) {
            factor_walk::<EL>(
                weights,
                at + comptime!(problem.offsets[f]),
                lhs,
                rhs,
                rhs_map,
                anchor,
                batch,
                row,
                col,
                f,
                problem.clone(),
            );
        }
    }
}

/// Block row `i` contracted: its factors' row walks, then each cell's taps.
#[cube]
fn contract_row<E: Numeric, EL: Numeric, ER: Numeric, V: Size>(
    c: &mut Array<Vector<E, V>>,
    lhs: &Tile,
    rhs: &Tile,
    rhs_reader: &Gathered<'_, ER, V>,
    batch: &Coords<u32>,
    block_weights: &Array<EL>,
    column_weights: &Array<EL>,
    i: usize,
    #[comptime] factors: usize,
    #[comptime] factors_span_col: bool,
    #[comptime] unroll: bool,
    #[comptime] unroll_taps: bool,
    #[comptime] semiring: Semiring,
    #[comptime] problem: GatherProblem,
) {
    let mut row_weights = Array::<EL>::new(problem.taps);
    let row_anchor = rhs_anchor(&rhs_reader.map, batch, i as u32, 0u32, problem.clone());
    walk_factors_reused_at::<EL>(
        &mut row_weights,
        0usize,
        lhs,
        rhs,
        &rhs_reader.map,
        &row_anchor,
        batch,
        i as u32,
        0u32,
        factors,
        FactorReuse::Row,
        problem.clone(),
    );
    if factors_span_col {
        contract_row_by_cell::<E, EL, ER, V>(
            c,
            lhs,
            rhs,
            rhs_reader,
            batch,
            block_weights,
            &row_weights,
            column_weights,
            i,
            factors,
            unroll,
            unroll_taps,
            semiring,
            problem,
        );
    } else {
        contract_row_by_tap::<E, EL, ER, V>(
            c,
            rhs_reader,
            batch,
            block_weights,
            &row_weights,
            &row_anchor,
            i,
            factors,
            unroll,
            unroll_taps,
            semiring,
            problem,
        );
    }
}

/// [`contract_row`] where a factor moves along the columns: each cell its own taps.
#[cube]
fn contract_row_by_cell<E: Numeric, EL: Numeric, ER: Numeric, V: Size>(
    c: &mut Array<Vector<E, V>>,
    lhs: &Tile,
    rhs: &Tile,
    rhs_reader: &Gathered<'_, ER, V>,
    batch: &Coords<u32>,
    block_weights: &Array<EL>,
    row_weights: &Array<EL>,
    column_weights: &Array<EL>,
    i: usize,
    #[comptime] factors: usize,
    #[comptime] unroll: bool,
    #[comptime] unroll_taps: bool,
    #[comptime] semiring: Semiring,
    #[comptime] problem: GatherProblem,
) {
    let nr = problem.block.nr;
    let kc = problem.block.kc;
    let taps = problem.taps;
    // A cell's contracted positions are reached from where they are all zero, a coordinate a count.
    let walk = problem.block.reduce_walk();
    #[unroll(unroll)]
    for n in 0..nr {
        let anchor = rhs_anchor(&rhs_reader.map, batch, i as u32, n as u32, problem.clone());
        let mut cell_weights = Array::<EL>::new(taps);
        walk_factors_reused_at::<EL>(
            &mut cell_weights,
            0usize,
            lhs,
            rhs,
            &rhs_reader.map,
            &anchor,
            batch,
            i as u32,
            n as u32,
            factors,
            FactorReuse::Cell,
            problem.clone(),
        );

        #[unroll(unroll_taps)]
        for p in 0..kc {
            let reduce_coords =
                Coords::constant(problem.block.reduce_extents.clone()).unravel(p.cast::<u32>());
            let weight = tap_weight::<EL>(
                block_weights,
                row_weights,
                column_weights,
                &cell_weights,
                &reduce_coords,
                n,
                comptime!(factors),
                comptime!(taps),
                problem.offsets.clone(),
                problem.factor_reuse.clone(),
            );
            let pos = cell_position(
                batch,
                i as u32,
                n as u32,
                &reduce_coords,
                comptime!(Side::Rhs),
                problem.clone(),
            );
            let base = rhs_reader.map.advance_to(&anchor, &pos, &walk);
            let value = Vector::<E, V>::cast_from(rhs_reader.view.read(base));
            // One semiring step, for the reason [`registers::rank1_update`] gives.
            c[block_cell(i, n, nr)] = semiring.step::<Vector<E, V>>(
                Vector::<E, V>::cast_from(weight),
                value,
                c[block_cell(i, n, nr)],
            );
        }
    }
}

/// [`contract_row`] where only the taps move under the row: the map's floors are taken once for
/// the row, each tap then read along its cells.
#[cube]
fn contract_row_by_tap<E: Numeric, EL: Numeric, ER: Numeric, V: Size>(
    c: &mut Array<Vector<E, V>>,
    rhs_reader: &Gathered<'_, ER, V>,
    batch: &Coords<u32>,
    block_weights: &Array<EL>,
    row_weights: &Array<EL>,
    row_anchor: &Anchor,
    i: usize,
    #[comptime] factors: usize,
    #[comptime] unroll: bool,
    #[comptime] unroll_taps: bool,
    #[comptime] semiring: Semiring,
    #[comptime] problem: GatherProblem,
) {
    let nr = problem.block.nr;
    let kc = problem.block.kc;
    // A cell's contracted positions are reached from where they are all zero, a coordinate a count.
    let walk = problem.block.reduce_walk();
    #[unroll(unroll_taps)]
    for p in 0..kc {
        let reduce_coords =
            Coords::constant(problem.block.reduce_extents.clone()).unravel(p.cast::<u32>());
        let weight = Vector::<E, V>::cast_from(row_cached_tap_weight::<EL>(
            block_weights,
            row_weights,
            &reduce_coords,
            comptime!(factors),
            problem.offsets.clone(),
            problem.factor_reuse.clone(),
        ));

        let pos = cell_position(
            batch,
            i as u32,
            0u32,
            &reduce_coords,
            comptime!(Side::Rhs),
            problem.clone(),
        );
        let base = rhs_reader.map.advance_to(row_anchor, &pos, &walk);

        #[unroll(unroll)]
        for n in 0..nr {
            let value = Vector::<E, V>::cast_from(rhs_reader.view.read(offset_last(
                &base,
                comptime!(rhs_reader.rank),
                n as u32,
            )));
            // One semiring step, for the reason [`registers::rank1_update`] gives.
            c[block_cell(i, n, nr)] =
                semiring.step::<Vector<E, V>>(weight, value, c[block_cell(i, n, nr)]);
        }
    }
}

/// Anchor the rhs projection at one accumulator cell with every contracted coordinate at zero.
#[cube]
fn rhs_anchor(
    rhs_map: &ProjectionInKernel,
    batch: &Coords<u32>,
    row: u32,
    col: u32,
    #[comptime] problem: GatherProblem,
) -> Anchor {
    rhs_map.anchor(
        cell_position(
            batch,
            row,
            col,
            &factor_coords(problem.factors.unwrap(), 0usize, 0usize),
            comptime!(Side::Rhs),
            problem.clone(),
        ),
        &problem.block.reduce_walk(),
    )
}

/// Evaluate one factor's complete 1-D tap walk at the accumulator coordinate where it is cached.
#[cube]
fn factor_walk<EL: Numeric>(
    weights: &mut Array<EL>,
    offset: usize,
    lhs: &Tile,
    rhs: &Tile,
    rhs_map: &ProjectionInKernel,
    anchor: &Anchor,
    batch: &Coords<u32>,
    row: u32,
    col: u32,
    #[comptime] factor: usize,
    #[comptime] problem: GatherProblem,
) {
    match problem.normalization.clone() {
        None => plain_walk::<EL>(weights, offset, lhs, batch, row, col, factor, problem),
        Some(normalization) => normalized_walk::<EL>(
            weights,
            offset,
            lhs,
            rhs,
            rhs_map,
            anchor,
            batch,
            row,
            col,
            factor,
            normalization,
            problem,
        ),
    }
}

/// [`factor_walk`] of a factor read as it is.
#[cube]
fn plain_walk<EL: Numeric>(
    weights: &mut Array<EL>,
    offset: usize,
    lhs: &Tile,
    batch: &Coords<u32>,
    row: u32,
    col: u32,
    #[comptime] factor: usize,
    #[comptime] problem: GatherProblem,
) {
    #[unroll]
    for k in 0..comptime!(problem.block.reduce_extents[factor]) {
        let pos = cell_position(
            batch,
            row,
            col,
            &factor_coords(problem.factors.unwrap(), factor, k),
            comptime!(Side::Lhs),
            problem.clone(),
        );
        weights[offset + comptime!(k)] = lhs.separable_factor::<EL>(pos, factor);
    }
}

/// [`factor_walk`] of a factor under `normalization`: its taps scaled to sum to one.
#[cube]
fn normalized_walk<EL: Numeric>(
    weights: &mut Array<EL>,
    offset: usize,
    lhs: &Tile,
    rhs: &Tile,
    rhs_map: &ProjectionInKernel,
    anchor: &Anchor,
    batch: &Coords<u32>,
    row: u32,
    col: u32,
    #[comptime] factor: usize,
    #[comptime] normalization: Normalization,
    #[comptime] problem: GatherProblem,
) {
    let mut sum = EL::from_int(0);
    #[unroll]
    for k in 0..comptime!(problem.block.reduce_extents[factor]) {
        let reduce_coords = factor_coords(problem.factors.unwrap(), factor, k);
        let lhs_pos = cell_position(
            batch,
            row,
            col,
            &reduce_coords,
            comptime!(Side::Lhs),
            problem.clone(),
        );
        let weight = lhs.separable_factor::<EL>(lhs_pos, factor);
        let weight = match normalization.taps {
            TapSupport::InBounds => in_bounds_weight::<EL>(
                weight,
                rhs,
                rhs_map,
                anchor,
                batch,
                row,
                col,
                &reduce_coords,
                factor,
                problem.clone(),
            ),
            TapSupport::Whole => weight,
        };
        weights[offset + comptime!(k)] = weight;
        sum += weight;
    }

    let reciprocal = guarded_recip::<EL>(sum, normalization.guard);
    #[unroll]
    for k in 0..comptime!(problem.block.reduce_extents[factor]) {
        weights[offset + comptime!(k)] *= reciprocal;
    }
}

/// `weight` where the rhs tap at `reduce_coords` lies in bounds, zero where it does not.
#[cube]
fn in_bounds_weight<EL: Numeric>(
    weight: EL,
    rhs: &Tile,
    rhs_map: &ProjectionInKernel,
    anchor: &Anchor,
    batch: &Coords<u32>,
    row: u32,
    col: u32,
    reduce_coords: &Coords<u32>,
    #[comptime] factor: usize,
    #[comptime] problem: GatherProblem,
) -> EL {
    let rhs_pos = cell_position(
        batch,
        row,
        col,
        reduce_coords,
        comptime!(Side::Rhs),
        problem.clone(),
    );
    let walk = problem.block.reduce_walk();
    let physical_pos = rhs_map.advance_to(anchor, &rhs_pos, &walk);
    select(
        rhs.separable_physical_tap_in_bounds(
            &physical_pos,
            comptime!(problem.block.reduce[factor]),
        ),
        weight,
        EL::from_int(0),
    )
}

/// Multiply one tap's per-factor weights from their maximal cache levels.
#[cube]
fn tap_weight<EL: Numeric>(
    block: &Array<EL>,
    row: &Array<EL>,
    column: &Array<EL>,
    cell: &Array<EL>,
    reduce_coords: &Coords<u32>,
    column_index: usize,
    #[comptime] factors: usize,
    #[comptime] taps: usize,
    #[comptime] offsets: Vec<usize>,
    #[comptime] reuse: Vec<FactorReuse>,
) -> EL {
    let mut weight = factor_weight(
        block,
        row,
        column,
        cell,
        reduce_coords,
        column_index,
        0usize,
        taps,
        comptime!(offsets[0]),
        comptime!(reuse[0]),
    );
    #[unroll]
    for f in 1..factors {
        weight *= factor_weight(
            block,
            row,
            column,
            cell,
            reduce_coords,
            column_index,
            f,
            taps,
            comptime!(offsets[f]),
            comptime!(reuse[f]),
        );
    }
    weight
}

#[cube]
fn factor_weight<EL: Numeric>(
    block: &Array<EL>,
    row: &Array<EL>,
    column: &Array<EL>,
    cell: &Array<EL>,
    reduce_coords: &Coords<u32>,
    column_index: usize,
    #[comptime] factor: usize,
    #[comptime] taps: usize,
    #[comptime] offset: usize,
    #[comptime] reuse: FactorReuse,
) -> EL {
    let tap = factor_tap(reduce_coords, factor, offset);
    match reuse {
        FactorReuse::Block => block[tap],
        FactorReuse::Row => row[tap],
        FactorReuse::Column => column[column_index * comptime!(taps) + tap],
        FactorReuse::Cell => cell[tap],
    }
}

/// The column-free nesting only needs block- and row-cached factors.
#[cube]
fn row_cached_tap_weight<EL: Numeric>(
    block: &Array<EL>,
    row: &Array<EL>,
    reduce_coords: &Coords<u32>,
    #[comptime] factors: usize,
    #[comptime] offsets: Vec<usize>,
    #[comptime] reuse: Vec<FactorReuse>,
) -> EL {
    let first = factor_tap(reduce_coords, 0usize, comptime!(offsets[0]));
    let mut weight = match comptime!(reuse[0]) {
        FactorReuse::Block => block[first],
        FactorReuse::Row => row[first],
        FactorReuse::Column | FactorReuse::Cell => unreachable!(),
    };
    #[unroll]
    for f in 1..factors {
        let tap = factor_tap(reduce_coords, f, comptime!(offsets[f]));
        weight *= match comptime!(reuse[f]) {
            FactorReuse::Block => block[tap],
            FactorReuse::Row => row[tap],
            FactorReuse::Column | FactorReuse::Cell => unreachable!(),
        };
    }
    weight
}

#[cube]
fn factor_tap(
    reduce_coords: &Coords<u32>,
    #[comptime] factor: usize,
    #[comptime] offset: usize,
) -> usize {
    reduce_coords
        .at(factor)
        .plus(comptime!(offset as u32))
        .cast::<usize>()
}

#[cube]
fn factor_coords(
    #[comptime] factors: usize,
    #[comptime] factor: usize,
    #[comptime] tap: usize,
) -> Coords<u32> {
    let mut out = Coords::<u32>::new();

    #[unroll]
    for f in 0..factors {
        out.push(comptime!(if f == factor { tap as u32 } else { 0u32 }));
    }

    out
}
