//! The contraction nest's entry point: routes to the 2-D or the N-D nest.

use cubecl::ir::types::Fp8Format;
use cubecl::prelude::*;

use super::direct;
use super::gather;
use super::shape::ContractShape;
use crate::algebra::monoid::Monoid;
use crate::algebra::semiring::Semiring;
use crate::layout::storage::vector_tile::VectorTile;
use crate::operand::boundary::Boundary;
use crate::operand::packing::{Field, Packing};
use crate::ops::matmul::software_matmul::SoftwareMatmul;
use crate::space::base::Space;
use crate::space::dimension::Dimension;
use crate::tile::base::Tile;
use crate::tile::kind::memory::base::Memory;

/// Run the register instruction over each batch matrix. A scaled factor requires the 2-D nest.
#[cube]
pub fn contract<E: Numeric, EL: Numeric, ER: Numeric>(
    acc: &mut Memory,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] space: &Space,
    #[comptime] config: SoftwareMatmul,
    #[comptime] semiring: Semiring,
) {
    let lhs_scaled = lhs.quantized();
    let rhs_scaled = rhs.quantized();
    let scaled = comptime!(lhs_scaled || rhs_scaled);

    let gathers = gather::needs_gather(lhs, rhs);
    let lw = lhs.vector_size();
    // One column's run of a rhs load: all contracted dimensions spanned by the load when lined
    // along the contraction, else the load's run along the accumulator.
    let rhs_load = rhs.vector_tile();
    let rw = comptime!(rhs_step_width(
        &rhs_load,
        &lhs.placement().space,
        &rhs.placement().space,
        space
    ));
    let aw = comptime!(acc.store().vector_size());
    let contracted_per_step = comptime!(contracted_per_step(
        &lhs.placement().space,
        &rhs.placement().space,
        space,
        lw,
        rw,
        aw
    ));
    // One value at a time along the contraction, the rhs reads as no matrix: the N-D nest
    // addresses it at the cell.
    let rhs_along_k = comptime!(
        lhs.placement().space.contains(
            rhs.placement()
                .space
                .dimension_at(rhs.placement().space.rank() - 1)
        )
    );
    // Several contracted dimensions still form one `k` edge when an operand carries them as one
    // run.
    let shape = comptime!(ContractShape::new(
        &lhs.placement().space,
        &rhs.placement().space,
        space.clone(),
        contracted_per_step,
        lw,
        rw,
        aw
    ));
    let flat = comptime!(
        shape
            .matrix_dimensions(&lhs.placement().space, &rhs.placement().space)
            .is_some()
    );
    let nd = comptime!(
        !flat
            || gathers
            || (contracted_per_step == 1 && rw != aw)
            || (contracted_per_step == 1 && rhs_along_k)
    );
    comptime!(assert!(
        !(nd && scaled),
        "mm: a scaled factor reads as one matrix. This contraction needs the N-D nest, which \
         addresses every operand at the cell instead"
    ));

    if nd {
        gather::contract::<E, EL, ER>(acc, lhs, rhs, space, contracted_per_step, config, semiring);
    } else {
        direct::contract::<E, EL, ER>(acc, lhs, rhs, space, contracted_per_step, config, semiring);
    }
}

/// Whether a packed `rhs` lined along the contraction can be read as raw `u32` words and decoded
/// in registers: requires `lined_along_k`, `Packing::Packed`, and — when `rhs_overhangs` is true —
/// only sum-identity boundaries and a field whose zero bits decode to `0.0`.
pub(crate) fn can_read_raw_packed_rhs(
    lined_along_k: bool,
    rhs_packing: Packing,
    rhs_overhangs: bool,
    rhs_boundaries: &[Option<Boundary>],
) -> bool {
    let Packing::Packed { field } = rhs_packing else {
        return false;
    };
    let zero_bits_are_zero = field != Field::Fp8(Fp8Format::UE8M0);
    let zero_fill_ok = !rhs_overhangs
        || (zero_bits_are_zero
            && !rhs_boundaries
                .iter()
                .any(|b| matches!(b, Some(Boundary::Identity(m)) if *m != Monoid::Sum)));
    lined_along_k && zero_fill_ok
}

/// Values one column's run of `rhs_load` carries: the product of every contracted dimension the
/// load spans when `rhs` lines along the contraction, or its innermost run along the accumulator
/// otherwise.
pub fn rhs_step_width(rhs_load: &VectorTile, lhs: &Space, rhs: &Space, out: &Space) -> usize {
    let lined = rhs.dimension_at(rhs.rank() - 1);
    let along_k = lhs.contains(lined) && !out.contains(lined);
    if along_k {
        rhs_load
            .extents()
            .iter()
            .filter(|&&(d, _)| lhs.contains(d) && !out.contains(d))
            .map(|&(_, e)| e)
            .product()
    } else {
        rhs_load.as_stated().run_length()
    }
}

/// How many contracted values one step consumes, reconciled across both operands and the
/// accumulator.
pub fn contracted_per_step(
    lhs: &Space,
    rhs: &Space,
    acc: &Space,
    lw: usize,
    rw: usize,
    aw: usize,
) -> usize {
    let contracted = Space::contracted(&[lhs, rhs], acc);
    let k = contracted[contracted.len() - 1];
    let lined = rhs.dimension_at(rhs.rank() - 1);
    if lined != k {
        step_along_accumulator(lined, rw, aw)
    } else {
        step_along_contraction(lhs, rhs, &contracted, k, lw, rw, aw)
    }
}

/// [`contracted_per_step`] where the rhs lines along `lined`, a dimension of the accumulator: one
/// contracted value a step.
fn step_along_accumulator(lined: Dimension, rw: usize, aw: usize) -> usize {
    assert!(
        rw == aw || aw == 1,
        "contract: the rhs lines along {lined:?} together with the accumulator, so both must \
         be served at one width unless the accumulator is scalar and the rhs is a padded \
         stage (rhs {rw}, accumulator {aw})"
    );
    1
}

/// [`contracted_per_step`] where the rhs lines along `k`, the last of the `contracted`
/// dimensions: a whole line a step.
fn step_along_contraction(
    lhs: &Space,
    rhs: &Space,
    contracted: &[Dimension],
    k: Dimension,
    lw: usize,
    rw: usize,
    aw: usize,
) -> usize {
    // A one-wide line has no direction: it is a step of one contracted value.
    let contracted_per_step = rhs.shape().contracted_per_step(contracted, rw);
    assert!(
        contracted_per_step > 1 || rw == 1,
        "contract: the rhs lines along the contracted dimension {k:?}, which is served in whole lines; \
         its width {rw} must divide the dimension's extent {:?}",
        rhs.shape().extent_raw(k)
    );
    let lhs_step = lhs.shape().contracted_per_step(contracted, lw);
    assert!(
        lhs_step == contracted_per_step
            || (lhs_step > 1 && contracted_per_step.is_multiple_of(lhs_step)),
        "contract: the rhs serves {contracted_per_step} contracted values a step; line the lhs along {k:?} at \
         a width that divides it (it is {lw} wide)"
    );
    assert_eq!(
        aw, 1,
        "contract: a step serving {contracted_per_step} contracted values holds partials of one cell in the \
         block's units, so the accumulator cannot also be served in {aw}-wide lines"
    );
    contracted_per_step
}

#[cfg(test)]
mod tests {
    use super::*;

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);
    const K: Dimension = Dimension(2);

    fn spaces(lhs: &[Dimension], rhs: &[Dimension]) -> (Space, Space, Space) {
        let extents = [(M, 4usize), (N, 4), (K, 8)];
        let pick = |dimensions: &[Dimension]| {
            Space::new(
                &dimensions
                    .iter()
                    .map(|&a| (a, extents.iter().find(|e| e.0 == a).unwrap().1))
                    .collect::<Vec<_>>(),
            )
        };
        (pick(lhs), pick(rhs), pick(&[M, N]))
    }

    /// An rhs lined along the accumulator serves one value a step.
    #[test]
    fn an_rhs_lined_along_the_accumulator_serves_one_value_a_step() {
        let (lhs, rhs, acc) = spaces(&[M, K], &[K, N]);
        assert_eq!(contracted_per_step(&lhs, &rhs, &acc, 4, 2, 2), 1);
    }

    /// Both operands lined along the contracted dimension serve a line.
    #[test]
    fn both_operands_lined_along_the_contracted_dimension_serve_a_line() {
        let (lhs, rhs, acc) = spaces(&[M, K], &[N, K]);
        assert_eq!(contracted_per_step(&lhs, &rhs, &acc, 4, 4, 1), 4);
    }

    /// A dynamic contracted dimension serves a line.
    #[test]
    fn a_dynamic_contracted_dimension_serves_a_line() {
        let (lhs, rhs, acc) = spaces(&[M, K], &[N, K]);
        let (lhs, rhs) = (lhs.with_dynamic(&[K]), rhs.with_dynamic(&[K]));
        assert_eq!(contracted_per_step(&lhs, &rhs, &acc, 4, 4, 1), 4);
    }

    /// A width that does not divide the contracted extent is refused.
    #[test]
    #[should_panic(expected = "served in whole lines")]
    fn a_width_that_misdivides_the_contracted_dimension_is_refused() {
        let (lhs, rhs, acc) = spaces(&[M, K], &[N, K]);
        contracted_per_step(&lhs, &rhs, &acc, 3, 3, 1);
    }

    /// A summing step needs both operands lined.
    #[test]
    #[should_panic(expected = "line the lhs along")]
    fn a_summing_step_needs_both_operands_lined() {
        let (lhs, rhs, acc) = spaces(&[M, K], &[N, K]);
        contracted_per_step(&lhs, &rhs, &acc, 1, 4, 1);
    }

    /// A summing step needs a scalar accumulator.
    #[test]
    #[should_panic(expected = "cannot also be served")]
    fn a_summing_step_needs_a_scalar_accumulator() {
        let (lhs, rhs, acc) = spaces(&[M, K], &[N, K]);
        contracted_per_step(&lhs, &rhs, &acc, 4, 4, 2);
    }

    /// The rhs shares the accumulator's width.
    #[test]
    #[should_panic(expected = "served at one width")]
    fn an_rhs_lined_along_the_accumulator_shares_its_width() {
        let (lhs, rhs, acc) = spaces(&[M, K], &[K, N]);
        contracted_per_step(&lhs, &rhs, &acc, 4, 1, 2);
    }

    /// A multi-load lhs width that divides the rhs step is accepted along `k`.
    #[test]
    fn a_narrower_lhs_width_dividing_rhs_step_is_accepted() {
        let lhs = Space::new(&[(M, 4), (K, 64)]);
        let rhs = Space::new(&[(N, 8), (K, 64)]);
        let acc = Space::new(&[(M, 4), (N, 8)]);
        assert_eq!(contracted_per_step(&lhs, &rhs, &acc, 8, 32, 1), 32);
        assert_eq!(contracted_per_step(&lhs, &rhs, &acc, 16, 32, 1), 32);
    }

    /// A multi-dim block-quantized rhs load spanning two blocks along `k` pairs with a narrower
    /// lhs load along the inner block dimension.
    #[test]
    fn multi_dim_rhs_step_pairs_with_narrower_lhs() {
        let kb = Dimension(10);
        let ki = Dimension(11);
        let lhs = Space::new(&[(M, 4), (kb, 4), (ki, 16)]);
        let rhs = Space::new(&[(N, 8), (kb, 4), (ki, 16)]);
        let acc = Space::new(&[(M, 4), (N, 8)]);
        let rhs_load = VectorTile::new(&[(ki, 16), (kb, 2)], ki, 32)
            .expect("32-value load should span ki and two blocks of kb");
        let rw = rhs_step_width(&rhs_load, &lhs, &rhs, &acc);
        assert_eq!(rw, 32);
        assert_eq!(contracted_per_step(&lhs, &rhs, &acc, 8, rw, 1), 32);
    }
}
