//! The 2-D contraction nest: its contracted dimensions one edge, no gathered operands.

use cubecl::prelude::*;

use super::super::registers;
use super::super::scale::Side;
use super::base::{can_read_raw_packed_rhs, rhs_step_width};
use super::shape::ContractShape;
use crate::algebra::semiring::Semiring;
use crate::operand::packing::Packing;
use crate::ops::matmul::leaf::registers::RegisterBlock;
use crate::ops::matmul::software_matmul::SoftwareMatmul;
use crate::space::base::Space;
use crate::tile::accumulator::accumulate_view::AccumulateView;
use crate::tile::base::Tile;
use crate::tile::factor::FactorReader;
use crate::tile::kind::memory::base::Memory;
use crate::tile::kind::memory::view::matrix::MatrixView;

/// The 2-D contraction nest: over each batch matrix, the `mr × nr` accumulator block lives in
/// registers.
#[cube]
pub fn contract<E: Numeric, EL: Numeric, ER: Numeric>(
    acc: &mut Memory,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] space: &Space,
    #[comptime] contracted_per_step: usize,
    #[comptime] config: SoftwareMatmul,
    #[comptime] semiring: Semiring,
) {
    let lhs_gathered = lhs.gathered();
    let rhs_gathered = rhs.gathered();
    comptime!(assert!(
        !lhs_gathered && !rhs_gathered,
        "contract: a gathered operand has no 2-D matrix view; it needs the N-D nest"
    ));

    let lw = lhs.vector_size();
    let rhs_load = rhs.vector_tile();
    let rw = comptime!(rhs_step_width(
        &rhs_load,
        &lhs.placement().space,
        &rhs.placement().space,
        space
    ));
    let aw = comptime!(acc.store().vector_size());
    comptime!(assert!(
        rw == aw || contracted_per_step > 1,
        "contract direct: a padded rhs staged wider than its {aw}-wide sink must use the N-D nest"
    ));
    let shape = comptime!(ContractShape::new(
        &lhs.placement().space,
        &rhs.placement().space,
        space.clone(),
        contracted_per_step,
        lw,
        rw,
        aw,
    ));
    comptime!(assert!(
        shape
            .matrix_dimensions(&lhs.placement().space, &rhs.placement().space)
            .is_some(),
        "contract: the 2-D nest reads each operand as one matrix, and no grouping of these dimensions \
         gives one; the N-D nest reads them a cell at a time"
    ));

    // A load holds this many runs along the contraction, each its own column.
    let columns = comptime!(rhs_load.values() / rw);
    let rhs_values = comptime!(rhs_load.values());
    if contracted_per_step > 1 {
        summing_nest::<E, EL, ER>(acc, lhs, rhs, shape, columns, rhs_values, config, semiring);
    } else {
        lined_nest::<E, EL, ER>(acc, lhs, rhs, shape, columns, config, semiring);
    }
}

/// [`nest`] where a step sums a run of `contracted_per_step` values into one accumulator value:
/// both operands lined along the contraction, the accumulator one value wide.
#[cube]
fn summing_nest<E: Numeric, EL: Numeric, ER: Numeric>(
    acc: &mut Memory,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] shape: ContractShape,
    #[comptime] columns: usize,
    #[comptime] rhs_values: usize,
    #[comptime] config: SoftwareMatmul,
    #[comptime] semiring: Semiring,
) {
    let size!(L) = shape.lw;
    let size!(V) = shape.contracted_per_step;
    let size!(A) = 1usize;
    let size!(RL) = rhs_values;
    nest::<E, EL, L, ER, V, A, RL>(acc, lhs, rhs, shape, columns, config, semiring);
}

/// [`nest`] where a step takes one contracted value: the rhs and the block lined as the
/// accumulator.
#[cube]
fn lined_nest<E: Numeric, EL: Numeric, ER: Numeric>(
    acc: &mut Memory,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] shape: ContractShape,
    #[comptime] columns: usize,
    #[comptime] config: SoftwareMatmul,
    #[comptime] semiring: Semiring,
) {
    let size!(W) = shape.lw;
    let size!(A) = shape.aw;
    nest::<E, EL, W, ER, A, A, A>(acc, lhs, rhs, shape, columns, config, semiring);
}

/// The nest at fixed line widths: `L` the lhs's, `V` the rhs's and block's, `A` the accumulator's.
#[cube]
fn nest<E: Numeric, EL: Numeric, L: Size, ER: Numeric, V: Size, A: Size, RL: Size>(
    acc: &mut Memory,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] shape: ContractShape,
    #[comptime] columns: usize,
    #[comptime] config: SoftwareMatmul,
    #[comptime] semiring: Semiring,
) {
    let matrices = shape.matrices();

    let lhs_dimensions = comptime!(shape.lhs_dimensions(&lhs.placement().space));
    let rhs_dimensions = comptime!(shape.rhs_dimensions(&rhs.placement().space));

    let component_fanout = config.component_fanout;

    // Every value this nest reads is read under its factor, so an `e2m1` operand is read placed,
    // its lift carried by the factor.
    let (lhs, rhs) = (lhs.placed(), rhs.placed());
    let rhs_load = rhs.vector_tile();
    let rhs_packing = rhs.packing();
    let rhs_placed = rhs.is_placed();
    let rhs_overhangs = rhs.overhangs();
    let rhs_boundaries = rhs.window_boundaries();
    let raw_packed_rhs = comptime!(can_read_raw_packed_rhs(
        shape.contracted_per_step > 1,
        rhs_packing,
        rhs_overhangs,
        &rhs_boundaries,
    ));
    for mat in 0..matrices {
        let lhs_mat = lhs.matrix_packed::<EL, L>(lhs_dimensions, mat);
        let lhs_scales = lhs.reader(
            lhs_dimensions,
            mat,
            comptime!(Side::Lhs),
            shape.space.clone(),
            shape.acc_dimensions,
        );
        let rhs_scales = rhs.reader(
            rhs_dimensions,
            mat,
            comptime!(Side::Rhs),
            shape.space.clone(),
            shape.acc_dimensions,
        );
        let mut acc_view =
            acc.matrix_accumulate::<E, A>(mat, shape.acc_dimensions, &shape.space, semiring.add());

        if raw_packed_rhs {
            run_matrix_raw_packed_rhs::<E, EL, L, V, A>(
                &mut acc_view,
                &lhs_mat,
                &lhs_scales,
                &rhs,
                &rhs_scales,
                rhs_dimensions,
                mat,
                &shape,
                columns,
                component_fanout,
                config,
                semiring,
                rhs_packing,
                rhs_placed,
                comptime!(rhs_load.values()),
            );
        } else {
            run_matrix_plain_rhs::<E, EL, L, ER, V, A, RL>(
                &mut acc_view,
                &lhs_mat,
                &lhs_scales,
                &rhs,
                &rhs_scales,
                rhs_dimensions,
                mat,
                &shape,
                columns,
                component_fanout,
                config,
                semiring,
            );
        }
    }
}

/// Run [`run_matrix`] reading packed `rhs` values as raw `u32` words to decode in registers.
#[cube]
#[allow(clippy::too_many_arguments)]
fn run_matrix_raw_packed_rhs<E: Numeric, EL: Numeric, L: Size, V: Size, A: Size>(
    acc_view: &mut AccumulateView<'_, E, A>,
    lhs_mat: &MatrixView<'_, Vector<EL, L>>,
    lhs_scales: &FactorReader,
    rhs: &Tile,
    rhs_scales: &FactorReader,
    #[comptime] rhs_dimensions: crate::space::matrix::MatrixDimensions,
    mat: usize,
    #[comptime] shape: &ContractShape,
    #[comptime] columns: usize,
    #[comptime] component_fanout: bool,
    #[comptime] config: SoftwareMatmul,
    #[comptime] semiring: Semiring,
    #[comptime] rhs_packing: Packing,
    #[comptime] rhs_placed: bool,
    #[comptime] rhs_load_values: usize,
) {
    let size!(WP) = comptime!(rhs_packing.physical(rhs_load_values));
    let rhs_words = rhs.matrix_words::<WP>(rhs_dimensions, mat);
    run_matrix::<E, EL, L, u32, V, A, WP>(
        acc_view,
        lhs_mat,
        lhs_scales,
        &rhs_words,
        rhs_scales,
        shape,
        columns,
        component_fanout,
        config,
        semiring,
        rhs_packing,
        rhs_placed,
    );
}

/// Run [`run_matrix`] reading `rhs` as decoded `ER` vectors.
#[cube]
#[allow(clippy::too_many_arguments)]
fn run_matrix_plain_rhs<
    E: Numeric,
    EL: Numeric,
    L: Size,
    ER: Numeric,
    V: Size,
    A: Size,
    RL: Size,
>(
    acc_view: &mut AccumulateView<'_, E, A>,
    lhs_mat: &MatrixView<'_, Vector<EL, L>>,
    lhs_scales: &FactorReader,
    rhs: &Tile,
    rhs_scales: &FactorReader,
    #[comptime] rhs_dimensions: crate::space::matrix::MatrixDimensions,
    mat: usize,
    #[comptime] shape: &ContractShape,
    #[comptime] columns: usize,
    #[comptime] component_fanout: bool,
    #[comptime] config: SoftwareMatmul,
    #[comptime] semiring: Semiring,
) {
    let rhs_mat = rhs.matrix_packed::<ER, RL>(rhs_dimensions, mat);
    run_matrix::<E, EL, L, ER, V, A, RL>(
        acc_view,
        lhs_mat,
        lhs_scales,
        &rhs_mat,
        rhs_scales,
        shape,
        columns,
        component_fanout,
        config,
        semiring,
        comptime!(Packing::Plain),
        false,
    );
}

/// Run the split in-bounds / edge contraction for one batch matrix into `acc_view`.
#[cube]
fn run_matrix<E: Numeric, EL: Numeric, L: Size, ER: Numeric, V: Size, A: Size, RL: Size>(
    acc_view: &mut AccumulateView<'_, E, A>,
    lhs_mat: &MatrixView<'_, Vector<EL, L>>,
    lhs_scales: &FactorReader,
    rhs_mat: &MatrixView<'_, Vector<ER, RL>>,
    rhs_scales: &FactorReader,
    #[comptime] shape: &ContractShape,
    #[comptime] columns: usize,
    #[comptime] component_fanout: bool,
    #[comptime] config: SoftwareMatmul,
    #[comptime] semiring: Semiring,
    #[comptime] rhs_packing: Packing,
    #[comptime] rhs_placed: bool,
) {
    // Split into an in-bounds body kept in registers and a checked edge body.
    let lhs_check = comptime!(lhs_mat.check());
    let rhs_check = comptime!(rhs_mat.check());
    let acc_check = acc_view.check();
    let eligible = shape.scalars() <= config.budget_register_count;
    let split_edge =
        comptime!(eligible && config.split_edge && (lhs_check || rhs_check || acc_check));
    let unroll = comptime!(eligible && !lhs_check && !rhs_check && !acc_check);
    let inside = block_in_bounds(&*acc_view, lhs_mat, rhs_mat, shape, columns, split_edge);
    let at = comptime!(registers::AccumulatedBlock {
        block: RegisterBlock {
            mr: shape.mr,
            nr: shape.nr,
            contracted_per_step: shape.contracted_per_step,
            unroll,
        },
        spread: 1,
        accumulator_width: shape.aw,
        cols: shape.cols,
    });
    let unit_share = acc_view.unit_share();
    let in_bounds_block = at.in_bounds_block();
    let edge_block = comptime!(at.edge_block(split_edge, unit_share.reduces()));
    registers::accumulate_split::<E, V, A>(
        acc_view,
        at,
        split_edge,
        inside,
        |c| {
            contract_block::<E, EL, L, ER, V, RL>(
                lhs_mat,
                lhs_scales,
                rhs_mat,
                rhs_scales,
                c,
                shape,
                columns,
                component_fanout,
                in_bounds_block,
                semiring,
                rhs_packing,
                rhs_placed,
            )
        },
        |c| {
            contract_block::<E, EL, L, ER, V, RL>(
                lhs_mat,
                lhs_scales,
                rhs_mat,
                rhs_scales,
                c,
                shape,
                columns,
                component_fanout,
                edge_block,
                semiring,
                rhs_packing,
                rhs_placed,
            )
        },
    );
}

/// [`registers::contract`] of this matrix's `lhs` and `rhs` into `c`, a block of `block`'s shape.
#[cube]
fn contract_block<E: Numeric, EL: Numeric, L: Size, ER: Numeric, V: Size, RL: Size>(
    lhs: &MatrixView<'_, Vector<EL, L>>,
    lhs_scales: &FactorReader,
    rhs: &MatrixView<'_, Vector<ER, RL>>,
    rhs_scales: &FactorReader,
    c: &mut Array<Vector<E, V>>,
    #[comptime] shape: &ContractShape,
    #[comptime] columns: usize,
    #[comptime] component_fanout: bool,
    #[comptime] block: RegisterBlock,
    #[comptime] semiring: Semiring,
    #[comptime] rhs_packing: Packing,
    #[comptime] rhs_placed: bool,
) {
    registers::contract::<E, EL, L, ER, V, RL>(
        lhs,
        lhs_scales,
        rhs,
        rhs_scales,
        c,
        shape.lw,
        shape.contracted_per_step > 1,
        columns,
        shape.kc,
        component_fanout,
        block,
        semiring,
        rhs_packing,
        rhs_placed,
    );
}

/// Whether this matrix's `lhs`, `rhs` and `acc` blocks all lie in bounds, where the nest is
/// `split` at the edge; `false` otherwise.
#[cube]
fn block_in_bounds<E: Numeric, EL: Numeric, L: Size, ER: Numeric, A: Size, RL: Size>(
    acc: &AccumulateView<'_, E, A>,
    lhs: &MatrixView<'_, Vector<EL, L>>,
    rhs: &MatrixView<'_, Vector<ER, RL>>,
    #[comptime] shape: &ContractShape,
    #[comptime] columns: usize,
    #[comptime] split: bool,
) -> bool {
    if split {
        let mr = shape.mr;
        let nr = shape.nr;
        let kc = shape.kc;
        let contracted_per_step = shape.contracted_per_step;
        let lw = shape.lw;
        let lhs_k_lines = kc.div_ceil(lw);
        let (rhs_rows, rhs_cols) =
            comptime!(rhs_block_extent(contracted_per_step, nr, columns, kc));
        let origin = (0u32.runtime(), 0u32.runtime());
        let lhs_extent = (
            comptime!(mr as u32).runtime(),
            comptime!(lhs_k_lines as u32).runtime(),
        );
        let rhs_extent = (
            comptime!(rhs_rows as u32).runtime(),
            comptime!(rhs_cols as u32).runtime(),
        );
        let acc_extent = (
            comptime!(mr as u32).runtime(),
            comptime!(nr as u32).runtime(),
        );
        lhs.block_in_bounds(origin, lhs_extent)
            && rhs.block_in_bounds(origin, rhs_extent)
            && acc.block_in_bounds(origin, acc_extent)
    } else {
        comptime!(false).runtime()
    }
}

/// The rows and columns of the rhs block one matrix of the nest reads: its columns' runs by the
/// steps of the contraction at a summing step, the contraction by the block's columns otherwise.
fn rhs_block_extent(
    contracted_per_step: usize,
    nr: usize,
    columns: usize,
    kc: usize,
) -> (usize, usize) {
    if contracted_per_step > 1 {
        (nr / columns, kc / contracted_per_step)
    } else {
        (kc, nr)
    }
}
