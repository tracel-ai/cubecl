//! The promoted accumulator form of the register nest: the `mr × nr` block is the accumulator,
//! kept in `T` across calls and drained once.

use crate::tile::kind::plane::registers::{RA, assert_whole_cells, register_line_width};
use cubecl::prelude::*;

use super::memory::{can_read_raw_packed_rhs, rhs_step_width};
use super::registers::{self, block_cell};
use super::scale::Side;
use crate::algebra::semiring::Semiring;
use crate::operand::packing::Packing;
use crate::ops::matmul::base::contracted_matrix;
use crate::ops::matmul::leaf::registers::RegisterBlock;
use crate::space::base::Space;
use crate::space::matrix::MatrixDimensions;
use crate::tile::base::Tile;
use crate::tile::factor::FactorReader;
use crate::tile::kind::memory::view::matrix::MatrixView;
use crate::tile::kind::plane::registers::RegisterData;

/// [`RegisterData::mma`]: `this += lhs · rhs` over the block.
#[cube]
pub fn mma<T: Numeric, EL: Numeric, ER: Numeric>(
    this: &mut RegisterData,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] out: &Space,
) {
    let semiring = comptime!(this.accumulation().semiring("RegisterData::mma"));
    register_line_width(this.vector_size());
    // A load stored across several columns reads as their runs along the contraction.
    let rhs_load = rhs.vector_tile();
    let lined_along_k = comptime!(
        lhs.placement().space.contains(
            rhs.placement()
                .space
                .dimension_at(rhs.placement().space.rank() - 1)
        )
    );
    let vw = comptime!(rhs_step_width(
        &rhs_load,
        &lhs.placement().space,
        &rhs.placement().space,
        out
    ));
    let lw = lhs.vector_size();
    let contracted_per_step = comptime!(this.contracted_per_step());
    // A packed rhs is served at its packing factor, so this checks the block was opened by it:
    // its lines are the rhs's, or one-wide cells that take the sum of each of the rhs's runs,
    // or cells as wide as a run that keep its products a lane each.
    comptime!(assert!(
        (contracted_per_step == 1 && vw == this.vector_size())
            || (contracted_per_step == vw && (this.vector_size() == 1 || this.vector_size() == vw)),
        "RegisterData::mma: the block's lines are {} wide summing {contracted_per_step} values a step, but the \
             rhs serves runs of {vw}; a packed rhs serves its packing factor, so open the block \
             against the rhs it contracts",
        this.vector_size()
    ));
    comptime!(assert_partials_follow_rhs(
        contracted_per_step,
        vw,
        lined_along_k
    ));
    comptime!({
        let contracted = Space::contracted(&[&lhs.placement().space, &rhs.placement().space], out);
        let lhs_step = lhs
            .placement()
            .space
            .shape()
            .contracted_per_step(&contracted, lw);
        assert!(
            contracted_per_step == 1
                || lw == 1
                || (lhs_step > 1 && contracted_per_step.is_multiple_of(lhs_step)),
            "RegisterData::mma: a step consumes {contracted_per_step} contracted values, so the lhs must line \
             along the contraction at a width that divides it (it is {lw} wide)"
        );
    });
    let size!(L) = lw;

    let operands = comptime!(Space::merge(&[
        &lhs.placement().space,
        &rhs.placement().space
    ]));
    let kc = operands.shape().contracted_extent(out.shape());
    let (mr, nr) = comptime!((this.mr(), this.nr()));

    // Read the column edge off the operands so a split column group stays one edge.
    let acc_dimensions = comptime!(MatrixDimensions::accumulator(out, &lhs.placement().space));
    let cols = acc_dimensions.cols(out);
    let lhs_dimensions = comptime!(
        MatrixDimensions::new(&lhs.placement().space, mr, kc).unwrap_or_else(|e| panic!("{e}"))
    );
    let rhs_dimensions = comptime!(
        contracted_matrix(&rhs.placement().space, kc, cols, !lined_along_k)
            .unwrap_or_else(|e| panic!("{e}"))
    );

    let size!(RL) = comptime!(rhs_load.values());

    let config = comptime!(this.config());
    // The scalars the block holds: a line a cell, one value where a cell sums a run, a run's
    // partials where it keeps them.
    let unroll = comptime!(mr * nr * this.vector_size() <= config.budget_register_count);
    let component_fanout = config.component_fanout;

    // Every value this block reads is read under its factor, so an `e2m1` operand is read
    // placed, its lift carried by the factor: one multiply a scale, not one a value.
    let (lhs, rhs) = (lhs.placed(), rhs.placed());
    let lhs_mat = lhs.matrix_packed::<EL, L>(lhs_dimensions, 0usize);
    let lhs_scales = lhs.reader(
        lhs_dimensions,
        0usize,
        comptime!(Side::Lhs),
        out.clone(),
        comptime!(acc_dimensions),
    );
    let rhs_scales = rhs.reader(
        rhs_dimensions,
        0usize,
        comptime!(Side::Rhs),
        out.clone(),
        comptime!(acc_dimensions),
    );
    let block = comptime!(RegisterBlock {
        mr,
        nr,
        contracted_per_step,
        unroll,
    });
    let columns = comptime!(rhs_load.values() / vw);
    let rhs_packing = rhs.packing();
    let rhs_placed = rhs.is_placed();
    let rhs_overhangs = rhs.overhangs();
    let rhs_boundaries = rhs.window_boundaries();
    let raw_packed_rhs = comptime!(can_read_raw_packed_rhs(
        lined_along_k,
        rhs_packing,
        rhs_overhangs,
        &rhs_boundaries,
    ));

    let data = this.lines_mut::<T>();
    if raw_packed_rhs {
        contract_raw_packed_rhs::<T, EL, L>(
            &lhs_mat,
            &lhs_scales,
            &rhs,
            &rhs_scales,
            data,
            rhs_dimensions,
            lw,
            lined_along_k,
            columns,
            kc,
            component_fanout,
            block,
            semiring,
            rhs_packing,
            rhs_placed,
            comptime!(rhs_load.values()),
        );
    } else {
        contract_plain_rhs::<T, EL, L, ER, RL>(
            &lhs_mat,
            &lhs_scales,
            &rhs,
            &rhs_scales,
            data,
            rhs_dimensions,
            lw,
            lined_along_k,
            columns,
            kc,
            component_fanout,
            block,
            semiring,
        );
    }
}

/// Run [`registers::contract`] reading packed `rhs` values as raw `u32` words to decode in
/// registers.
#[cube]
#[allow(clippy::too_many_arguments)]
fn contract_raw_packed_rhs<T: Numeric, EL: Numeric, L: Size>(
    lhs_mat: &MatrixView<'_, Vector<EL, L>>,
    lhs_scales: &FactorReader,
    rhs: &Tile,
    rhs_scales: &FactorReader,
    data: &mut Array<Vector<T, RA>>,
    #[comptime] rhs_dimensions: MatrixDimensions,
    #[comptime] lw: usize,
    #[comptime] lined_along_k: bool,
    #[comptime] columns: usize,
    #[comptime] kc: usize,
    #[comptime] component_fanout: bool,
    #[comptime] block: RegisterBlock,
    #[comptime] semiring: Semiring,
    #[comptime] rhs_packing: Packing,
    #[comptime] rhs_placed: bool,
    #[comptime] rhs_load_values: usize,
) {
    let size!(WP) = comptime!(rhs_packing.physical(rhs_load_values));
    let rhs_words = rhs.matrix_words::<WP>(rhs_dimensions, 0usize);
    registers::contract::<T, EL, L, u32, RA, WP>(
        lhs_mat,
        lhs_scales,
        &rhs_words,
        rhs_scales,
        data,
        lw,
        lined_along_k,
        columns,
        kc,
        component_fanout,
        block,
        semiring,
        rhs_packing,
        rhs_placed,
    );
}

/// Run [`registers::contract`] reading `rhs` as decoded `ER` vectors.
#[cube]
#[allow(clippy::too_many_arguments)]
fn contract_plain_rhs<T: Numeric, EL: Numeric, L: Size, ER: Numeric, RL: Size>(
    lhs_mat: &MatrixView<'_, Vector<EL, L>>,
    lhs_scales: &FactorReader,
    rhs: &Tile,
    rhs_scales: &FactorReader,
    data: &mut Array<Vector<T, RA>>,
    #[comptime] rhs_dimensions: MatrixDimensions,
    #[comptime] lw: usize,
    #[comptime] lined_along_k: bool,
    #[comptime] columns: usize,
    #[comptime] kc: usize,
    #[comptime] component_fanout: bool,
    #[comptime] block: RegisterBlock,
    #[comptime] semiring: Semiring,
) {
    let rhs_mat = rhs.matrix_packed::<ER, RL>(rhs_dimensions, 0usize);
    registers::contract::<T, EL, L, ER, RA, RL>(
        lhs_mat,
        lhs_scales,
        &rhs_mat,
        rhs_scales,
        data,
        lw,
        lined_along_k,
        columns,
        kc,
        component_fanout,
        block,
        semiring,
        comptime!(Packing::Plain),
        false,
    );
}

/// [`RegisterData::mma_block`]: `this += lhs · rhs` with `lhs` a register block over the same
/// rows.
#[cube]
pub fn mma_block<T: Numeric, EL: Numeric, ER: Numeric>(
    this: &mut RegisterData,
    lhs: &RegisterData,
    rhs: &Tile,
) {
    let scaled = rhs.carried_scales().scaled();
    if comptime!(scaled) {
        panic!(
            "RegisterData::mma_block: the rhs carries scales this contraction would read \
                 without; take them out (`Tile::factor`) and apply them to the sum (`Tile::scaled`)"
        )
    }
    let semiring = comptime!(this.accumulation().semiring("RegisterData::mma_block"));
    register_line_width(this.vector_size());
    comptime!(assert!(
        this.contracted_per_step() == 1,
        "RegisterData::mma_block: this block's lines are neighbours along the rhs's columns, \
             not runs of its contraction"
    ));
    comptime!(assert_whole_cells(
        lhs.contracted_per_step(),
        lhs.vector_size(),
        "RegisterData::mma_block"
    ));
    comptime!(assert!(
        lhs.mr() == this.mr(),
        "RegisterData::mma_block: the lhs block has {} rows and this one {}; they are \
             the same rows",
        lhs.mr(),
        this.mr()
    ));
    let vw = rhs.vector_size();
    comptime!(assert!(
        vw == this.vector_size(),
        "RegisterData::mma_block: the block's lines are {} wide but the rhs serves {vw}",
        this.vector_size()
    ));
    let (mr, nr, lw) = (this.mr(), this.nr(), lhs.vector_size());
    let this_width = this.vector_size();
    let kc = comptime!(lhs.nr() * lw);
    // A block over budget walks its columns at runtime: unrolled, every cell's read and step
    // is spelled out once per step of the contraction.
    let unroll = comptime!(mr * nr * this.vector_size() <= this.config().budget_register_count);
    let data = this.lines_mut::<T>();
    let rhs_dimensions = comptime!(
        MatrixDimensions::new(&rhs.placement().space, kc, nr * vw)
            .unwrap_or_else(|e| panic!("{e}"))
    );
    let rhs_mat = rhs.matrix_packed::<ER, RA>(rhs_dimensions, 0usize);
    let mut b = Array::<Vector<T, RA>>::new(nr);
    #[unroll]
    for k in 0..kc {
        #[unroll(unroll)]
        for n in 0..nr {
            b[n] = Vector::<T, RA>::cast_from(rhs_mat.read(((k as u32).runtime(), n as u32)));
        }
        #[unroll]
        for i in 0..mr {
            let line = lhs.lines::<EL>()[i * lhs.nr() + k / lw];
            let scalar = line.extract(comptime!(k % lw));
            register_line_width(this_width);
            let a = Vector::<T, RA>::cast_from(scalar);
            #[unroll(unroll)]
            for n in 0..nr {
                let at = block_cell(i, n, nr);
                data[at] = semiring.step::<Vector<T, RA>>(a, b[n], data[at]);
            }
        }
    }
}

/// Asserts that a block's cells hold as many partials as the rhs serves along the contraction:
/// a run where it lines along it, one where it lines along the accumulator.
fn assert_partials_follow_rhs(contracted_per_step: usize, vw: usize, lined_along_k: bool) {
    let (partials, along) = if lined_along_k {
        (vw, "the contraction")
    } else {
        (1, "the accumulator")
    };
    assert!(
        contracted_per_step == partials,
        "RegisterData::mma: the block's lines hold {contracted_per_step} partials of a cell but the rhs lines \
         along {along}; open the block against the operands it contracts"
    );
}
