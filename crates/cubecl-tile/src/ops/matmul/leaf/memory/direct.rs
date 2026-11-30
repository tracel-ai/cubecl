//! The 2-D contraction nest: its contracted dimensions one edge, no gathered operands.

use cubecl::prelude::*;

use super::super::registers;
use super::super::scale::Side;
use super::shape::ContractShape;
use crate::*;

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
    let rw = comptime!(rhs_load.run_length());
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
#[allow(clippy::too_many_arguments)]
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
    let size!(W) = comptime!(shape.contracted_per_step);
    let size!(A) = 1usize;
    let size!(RL) = rhs_values;
    nest::<E, EL, W, ER, W, A, RL>(acc, lhs, rhs, shape, columns, config, semiring);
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
    let size!(W) = comptime!(shape.lw);
    let size!(A) = comptime!(shape.aw);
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
    let mr = shape.mr;
    let nr = shape.nr;
    let cols = shape.cols;
    let kc = shape.kc;
    let contracted_per_step = shape.contracted_per_step;
    let lw = shape.lw;
    let aw = shape.aw;
    let matrices = shape.matrices();

    let lhs_dimensions = comptime!(shape.lhs_dimensions(&lhs.placement().space));
    let rhs_dimensions = comptime!(shape.rhs_dimensions(&rhs.placement().space));

    let component_fanout = config.component_fanout;

    // Every value this nest reads is read under its factor, so an `e2m1` operand is read placed,
    // its lift carried by the factor.
    let (lhs, rhs) = (lhs.placed(), rhs.placed());
    for mat in 0..matrices {
        let lhs_mat = lhs.matrix_packed::<EL, L>(lhs_dimensions, mat);
        let rhs_mat = rhs.matrix_packed::<ER, RL>(rhs_dimensions, mat);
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

        // Split into an in-bounds body kept in registers and a checked edge body.
        let lhs_check = comptime!(lhs_mat.check());
        let rhs_check = comptime!(rhs_mat.check());
        let acc_check = acc_view.check();
        let eligible = shape.scalars() <= config.budget;
        let split_edge =
            comptime!(eligible && config.split_edge && (lhs_check || rhs_check || acc_check));
        let unroll = comptime!(eligible && !lhs_check && !rhs_check && !acc_check);
        if split_edge {
            body_split_at_edge::<E, EL, L, ER, V, A, RL>(
                &mut acc_view,
                &lhs_mat,
                &lhs_scales,
                &rhs_mat,
                &rhs_scales,
                &shape,
                columns,
                component_fanout,
                semiring,
            );
        } else {
            body::<E, EL, L, ER, V, A, RL>(
                &mut acc_view,
                &lhs_mat,
                &lhs_scales,
                &rhs_mat,
                &rhs_scales,
                lw,
                contracted_per_step,
                columns,
                aw,
                mr,
                nr,
                cols,
                kc,
                unroll,
                component_fanout,
                semiring,
            );
        }
    }
}

/// [`body`] split into an in-bounds body kept in registers and a checked edge body, chosen per
/// matrix by whether its whole block lies in bounds.
#[cube]
#[allow(clippy::too_many_arguments)]
fn body_split_at_edge<E: Numeric, EL: Numeric, L: Size, ER: Numeric, V: Size, A: Size, RL: Size>(
    acc: &mut AccumulateView<'_, E, A>,
    lhs: &MatrixView<'_, Vector<EL, L>>,
    lhs_scales: &FactorReader,
    rhs: &MatrixView<'_, Vector<ER, RL>>,
    rhs_scales: &FactorReader,
    #[comptime] shape: &ContractShape,
    #[comptime] columns: usize,
    #[comptime] component_fanout: bool,
    #[comptime] semiring: Semiring,
) {
    let mr = shape.mr;
    let nr = shape.nr;
    let cols = shape.cols;
    let kc = shape.kc;
    let contracted_per_step = shape.contracted_per_step;
    let lw = shape.lw;
    let aw = shape.aw;
    let lhs_k_lines = kc.div_ceil(lw);
    let (rhs_rows, rhs_cols) = comptime!(rhs_block_extent(contracted_per_step, nr, columns, kc));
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
    let in_bounds = lhs.block_in_bounds(origin, lhs_extent)
        && rhs.block_in_bounds(origin, rhs_extent)
        && acc.block_in_bounds(origin, acc_extent);
    if in_bounds {
        body::<E, EL, L, ER, V, A, RL>(
            acc,
            lhs,
            lhs_scales,
            rhs,
            rhs_scales,
            lw,
            contracted_per_step,
            columns,
            aw,
            mr,
            nr,
            cols,
            kc,
            true,
            component_fanout,
            semiring,
        );
    } else {
        body::<E, EL, L, ER, V, A, RL>(
            acc,
            lhs,
            lhs_scales,
            rhs,
            rhs_scales,
            lw,
            contracted_per_step,
            columns,
            aw,
            mr,
            nr,
            cols,
            kc,
            false,
            component_fanout,
            semiring,
        );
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

/// The nest body, either unrolled in registers or the checked edge fallback.
#[cube]
fn body<E: Numeric, EL: Numeric, L: Size, ER: Numeric, V: Size, A: Size, RL: Size>(
    acc: &mut AccumulateView<'_, E, A>,
    lhs: &MatrixView<'_, Vector<EL, L>>,
    lhs_scales: &FactorReader,
    rhs: &MatrixView<'_, Vector<ER, RL>>,
    rhs_scales: &FactorReader,
    #[comptime] lw: usize,
    #[comptime] contracted_per_step: usize,
    #[comptime] columns: usize,
    #[comptime] aw: usize,
    #[comptime] mr: usize,
    #[comptime] nr: usize,
    #[comptime] cols: usize,
    #[comptime] kc: usize,
    #[comptime] unroll: bool,
    #[comptime] component_fanout: bool,
    #[comptime] semiring: Semiring,
) {
    let mut c =
        registers::seed::<E, V, A>(acc, contracted_per_step, 1usize, aw, mr, nr, cols, unroll);
    registers::contract::<E, EL, L, ER, V, RL>(
        lhs,
        lhs_scales,
        rhs,
        rhs_scales,
        &mut c,
        lw,
        contracted_per_step,
        contracted_per_step > 1,
        columns,
        mr,
        nr,
        kc,
        unroll,
        component_fanout,
        semiring,
    );
    registers::commit::<E, V, A>(
        acc,
        c,
        contracted_per_step,
        1usize,
        aw,
        mr,
        nr,
        cols,
        unroll,
    );
}
