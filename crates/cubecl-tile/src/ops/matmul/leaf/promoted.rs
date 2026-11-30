//! The promoted accumulator form of the register nest: the `mr × nr` block is the accumulator,
//! kept in `T` across calls and drained once.

use cubecl::prelude::*;

use super::registers;
use super::scale::Side;
use crate::ops::matmul::base::contracted_matrix;
use crate::*;

#[cube]
impl RegisterData {
    /// `self += lhs · rhs` over the block, one rank-1 update per `K` step, with scales multiplied
    /// in. The block must be opened against the rhs it contracts (width and values a step).
    #[allow(clippy::too_many_arguments)]
    pub fn mma<T: Numeric, EL: Numeric, ER: Numeric>(
        &mut self,
        lhs: &Tile,
        rhs: &Tile,
        #[comptime] out: &Space,
    ) {
        let data = self.data.at_mut::<T>();
        let semiring = comptime!(self.accumulation.semiring("RegisterData::mma"));
        register_line_width(self.vector_size);
        // A load stored across several columns reads as their runs along the contraction.
        let rhs_load = rhs.vector_tile();
        let vw = comptime!(rhs_load.run_length());
        let lw = lhs.vector_size();
        let contracted_per_step = comptime!(self.contracted_per_step);
        // A packed rhs is served at its packing factor, so this checks the block was opened by it:
        // its lines are the rhs's, or one-wide cells that take the sum of each of the rhs's runs,
        // or cells as wide as a run that keep its products a lane each.
        comptime!(assert!(
            (contracted_per_step == 1 && vw == self.vector_size)
                || (contracted_per_step == vw && (self.vector_size == 1 || self.vector_size == vw)),
            "RegisterData::mma: the block's lines are {} wide summing {contracted_per_step} values a step, but the \
             rhs serves runs of {vw}; a packed rhs serves its packing factor, so open the block \
             against the rhs it contracts",
            self.vector_size
        ));
        let lined_along_k = comptime!(
            lhs.placement().space.contains(
                rhs.placement()
                    .space
                    .dimension_at(rhs.placement().space.rank() - 1)
            )
        );
        comptime!(assert_partials_follow_rhs(
            contracted_per_step,
            vw,
            lined_along_k
        ));
        comptime!(assert!(
            contracted_per_step == 1 || lw == contracted_per_step,
            "RegisterData::mma: a step consumes {contracted_per_step} contracted values, so the lhs must line \
             along the contraction at that width (it is {lw} wide)"
        ));
        let size!(L) = lw;

        let operands = comptime!(Space::merge(&[
            &lhs.placement().space,
            &rhs.placement().space
        ]));
        let kc = operands.contracted_extent(out);
        let (mr, nr) = comptime!((self.mr, self.nr));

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

        let config = comptime!(self.config);
        // The scalars the block holds: a line a cell, one value where a cell sums a run, a run's
        // partials where it keeps them.
        let unroll = comptime!(mr * nr * self.vector_size <= config.budget);
        let component_fanout = config.component_fanout;

        // Every value this block reads is read under its factor, so an `e2m1` operand is read
        // placed, its lift carried by the factor: one multiply a scale, not one a value.
        let (lhs, rhs) = (lhs.placed(), rhs.placed());
        let lhs_mat = lhs.matrix_packed::<EL, L>(lhs_dimensions, 0usize);
        let rhs_mat = rhs.matrix_packed::<ER, RL>(rhs_dimensions, 0usize);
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

        registers::contract::<T, EL, L, ER, RA, RL>(
            &lhs_mat,
            &lhs_scales,
            &rhs_mat,
            &rhs_scales,
            data,
            lw,
            contracted_per_step,
            lined_along_k,
            comptime!(rhs_load.values() / vw),
            mr,
            nr,
            kc,
            unroll,
            component_fanout,
            semiring,
        );
    }
}

#[cube]
impl RegisterData {
    /// `self += lhs · rhs` where `lhs` is a register block over the same rows as this one: each
    /// of its cells is a factor read in registers, and `rhs` is read one step of the contraction
    /// at a time. What an attention's unit does with the probabilities it just computed,
    /// contracting them with the values without leaving registers.
    ///
    /// Every cell of `lhs` is a whole value, whatever it summed: a block that summed runs of its
    /// contraction into its cells is one value wide. This block's lines are neighbours along the
    /// columns `rhs` is lined along. `rhs` is read as its values lie: values under scales are
    /// refused, since the contraction would read them without.
    pub fn mma_block<T: Numeric, EL: Numeric, ER: Numeric>(
        &mut self,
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
        let data = self.data.at_mut::<T>();
        let semiring = comptime!(self.accumulation.semiring("RegisterData::mma_block"));
        register_line_width(self.vector_size);
        comptime!(assert!(
            self.contracted_per_step == 1,
            "RegisterData::mma_block: this block's lines are neighbours along the rhs's columns, \
             not runs of its contraction"
        ));
        comptime!(assert_whole_cells(
            lhs.contracted_per_step,
            lhs.vector_size,
            "RegisterData::mma_block"
        ));
        comptime!(assert!(
            lhs.mr == self.mr,
            "RegisterData::mma_block: the lhs block has {} rows and this one {}; they are \
             the same rows",
            lhs.mr,
            self.mr
        ));
        let vw = rhs.vector_size();
        comptime!(assert!(
            vw == self.vector_size,
            "RegisterData::mma_block: the block's lines are {} wide but the rhs serves {vw}",
            self.vector_size
        ));
        let (mr, nr, lw) = (self.mr, self.nr, lhs.vector_size);
        let kc = comptime!(lhs.nr * lw);
        // A block over budget walks its columns at runtime: unrolled, every cell's read and step
        // is spelled out once per step of the contraction.
        let unroll = comptime!(mr * nr * self.vector_size <= self.config.budget);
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
                let line = lhs.data.at::<EL>()[i * lhs.nr + k / lw];
                let a = Vector::<T, RA>::cast_from(line.extract(comptime!(k % lw)));
                #[unroll(unroll)]
                for n in 0..nr {
                    let at = i * nr + n;
                    data[at] = semiring.step::<Vector<T, RA>>(a, b[n], data[at]);
                }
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
