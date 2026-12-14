//! Row-wise slice operations on a manual-mma accumulator where its units hold it ([`MmaSlicer`]).
//!
//! Each register vector runs along one row of the fragment, and a row's cells lie across the units
//! [`MmaDefinition::position_of_nth`] says share it. Slot `first + i` of the arrays these take or
//! return is the row of the unit's register vector `i`, so each unit keeps the state of its own
//! rows and no others.

use cubecl::{
    cmma::{MatrixIdent, MmaDefinition},
    ir::ElementPositions,
    prelude::*,
};

use super::base::MmaFragmentSpec;
use super::widths::NA;
use crate::algebra::monoid::Monoid;
use crate::space::base::Space;
use crate::tile::kind::memory::base::Memory;
use crate::tile::kind::procedural::kind::Procedural;
use crate::tile::kind::raw::{Raw, Registers};
use crate::tile::slices::{Broadcast, DimensionSlices};

/// Runs row-wise slice transforms and reductions over a manual-mma accumulator's registers.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct MmaSlicer {
    registers: Raw<Registers<NA>>,
    #[cube(comptime)]
    spec: MmaFragmentSpec,
}

#[cube]
impl MmaSlicer {
    /// Transforms and reduces rows through `registers` in place without copying the underlying
    /// array.
    pub fn new(registers: Raw<Registers<NA>>, #[comptime] spec: MmaFragmentSpec) -> MmaSlicer {
        MmaSlicer { registers, spec }
    }

    /// Rows of this accumulator one unit holds cells of, one per register vector.
    pub fn slice_rows<E: Numeric>(&self) -> comptime_type!(usize) {
        let def = self.definition::<E>();
        def.vectors_per_lane(MatrixIdent::Accumulator)
    }

    /// `self[r, c] = self[r, c] · scale + bias[r, c]`, `bias` read at the cell's coordinates in
    /// the window over `space`, this fragment's first cell at `origin` of it.
    pub fn scale_add_along<E: Numeric>(
        &mut self,
        scale: E,
        bias: &Procedural,
        #[comptime] space: &Space,
        #[comptime] origin: (usize, usize),
    ) {
        let def = self.definition::<E>();
        let vector_size = def.vector_size(MatrixIdent::Accumulator);
        let acc = self.registers.at_mut::<E>();
        #[unroll]
        for i in 0..acc.len() {
            let mut vector = acc[i];
            #[unroll]
            for e in 0..vector_size {
                let (row, col) = held_cell(&def, comptime!(i * vector_size + e), origin);
                let cell = bias.value_at::<E>(row, col, space);
                vector.insert(e, vector.extract(e) * scale + cell);
            }
            acc[i] = vector;
        }
    }

    pub(crate) fn apply_procedural<E: Numeric>(
        &mut self,
        rhs: &Procedural,
        #[comptime] space: &Space,
        #[comptime] origin: (usize, usize),
        #[comptime] op: crate::tile::kind::procedural::kind::ProceduralBinaryOp,
    ) {
        let def = self.definition::<E>();
        let vector_size = def.vector_size(MatrixIdent::Accumulator);
        let acc = self.registers.at_mut::<E>();
        #[unroll]
        for i in 0..acc.len() {
            let mut vector = acc[i];
            #[unroll]
            for e in 0..vector_size {
                let (row, col) = held_cell(&def, comptime!(i * vector_size + e), origin);
                let cell = rhs.value_at::<E>(row, col, space);
                vector.insert(
                    e,
                    crate::tile::kind::procedural::kind::combine_procedural::<E>(
                        vector.extract(e),
                        cell,
                        op,
                    ),
                );
            }
            acc[i] = vector;
        }
    }

    /// `self[r, c] = self[r, c] · exp(bias[r, c])` over this fragment, which lies at `origin` of a
    /// tile over `space` ([`DimensionSlices::mul_exp`]).
    pub fn mul_exp_along<E: Float>(
        &mut self,
        bias: &Procedural,
        #[comptime] space: &Space,
        #[comptime] origin: (usize, usize),
    ) {
        let def = self.definition::<E>();
        let vector_size = def.vector_size(MatrixIdent::Accumulator);
        let acc = self.registers.at_mut::<E>();
        #[unroll]
        for i in 0..acc.len() {
            let mut vector = acc[i];
            #[unroll]
            for e in 0..vector_size {
                let (row, col) = held_cell(&def, comptime!(i * vector_size + e), origin);
                let cell = bias.value_at::<E>(row, col, space);
                vector.insert(
                    e,
                    DimensionSlices::mul_exp_cell::<E>(vector.extract(e), cell),
                );
            }
            acc[i] = vector;
        }
    }

    /// `self[r, c] = exp(self[r, c] · scale + bias[r, c] − logsumexp[r, c])` over this fragment,
    /// which lies at `origin` of a tile over `space`: each cell reads `logsumexp` where `broadcast`
    /// puts it, a row's value or a column's ([`DimensionSlices::probabilities`]).
    pub fn probabilities_along<E: Float>(
        &mut self,
        scale: E,
        bias: &Procedural,
        logsumexp: &Memory,
        #[comptime] space: &Space,
        #[comptime] broadcast: Broadcast,
        #[comptime] origin: (usize, usize),
    ) {
        let def = self.definition::<E>();
        let vector_size = def.vector_size(MatrixIdent::Accumulator);
        let (first, per_row, per_col) = broadcast.strides();
        let size!(W) = 1usize;
        let read = logsumexp.flat::<E, W>();
        let acc = self.registers.at_mut::<E>();
        #[unroll]
        for i in 0..acc.len() {
            let mut vector = acc[i];
            #[unroll]
            for e in 0..vector_size {
                let (row, col) = held_cell(&def, comptime!(i * vector_size + e), origin);
                let score = vector.extract(e) * scale + bias.value_at::<E>(row, col, space);
                let at = broadcast_cell(first, row, per_row, col, per_col);
                let held = read.read(at).extract(0usize);
                vector.insert(e, DimensionSlices::exp_minus_cell::<E>(score, held));
            }
            acc[i] = vector;
        }
    }

    /// `self[r, c] = probabilities[r, c] · (self[r, c] − delta[r, c])` over this fragment and
    /// `probabilities`, a fragment laid as this one is, at `origin` of a tile over `space`: each
    /// cell reads `delta` where `broadcast` puts it ([`DimensionSlices::softmax_gradient`]).
    pub fn softmax_gradient_along<E: Float>(
        &mut self,
        probabilities: &MmaSlicer,
        delta: &Memory,
        #[comptime] broadcast: Broadcast,
        #[comptime] origin: (usize, usize),
    ) {
        let def = self.definition::<E>();
        let vector_size = def.vector_size(MatrixIdent::Accumulator);
        let (first, per_row, per_col) = broadcast.strides();
        let size!(W) = 1usize;
        let read = delta.flat::<E, W>();
        let held = probabilities.registers.at::<E>();
        let acc = self.registers.at_mut::<E>();
        #[unroll]
        for i in 0..acc.len() {
            let mut vector = acc[i];
            let probability = held[i];
            #[unroll]
            for e in 0..vector_size {
                let (row, col) = held_cell(&def, comptime!(i * vector_size + e), origin);
                let at = broadcast_cell(first, row, per_row, col, per_col);
                let gradient = vector.extract(e) - read.read(at).extract(0usize);
                vector.insert(e, probability.extract(e) * gradient);
            }
            acc[i] = vector;
        }
    }

    /// `values[first + r]` written at cell `origin + r` of `window` for every row `r` this unit
    /// holds cells of, by the one unit holding the row's first column: each of the fragment's rows
    /// written once.
    pub fn store_along<E: Float>(
        &self,
        values: &Array<E>,
        window: &mut Memory,
        #[comptime] first: usize,
        #[comptime] origin: usize,
    ) {
        let def = self.definition::<E>();
        let vector_size = def.vector_size(MatrixIdent::Accumulator);
        let size!(W) = 1usize;
        let mut view = window.flat_mut::<E, W>();
        #[unroll]
        for i in 0..self.slice_rows::<E>() {
            let (row, column) = def.position_of_nth(
                UNIT_POS_PLANE,
                comptime!((i * vector_size) as u32),
                MatrixIdent::Accumulator,
            );
            if column == 0 {
                view.write(
                    comptime!(origin) + row as usize,
                    Vector::cast_from(values[first + i]),
                );
            }
        }
    }

    /// `self[r, :] *= factors[first + r]` for every row `r` this unit holds cells of.
    pub fn mul_along<E: Numeric>(&mut self, factors: &Array<E>, #[comptime] first: usize) {
        let acc = self.registers.at_mut::<E>();
        #[unroll]
        for i in 0..acc.len() {
            acc[i] *= Vector::cast_from(factors[first + i]);
        }
    }

    /// `factors[first + r]` for each row `r` this unit holds cells of, in the order
    /// [`Self::mul_along`] reads them, from `factors` holding every row of the fragment. Each row
    /// is picked by select among the rows its element can sit in on any lane, rather than read at
    /// an index the unit computes, so `factors` stays in registers.
    #[allow(clippy::needless_range_loop)] // `#[unroll]` requires a range loop.
    pub fn held_rows<E: Numeric>(&self, factors: &Array<E>, #[comptime] first: usize) -> Array<E> {
        let def = self.definition::<E>();
        let vector_size = def.vector_size(MatrixIdent::Accumulator);
        let elems = def.num_elems(MatrixIdent::Accumulator);
        let elems_per_lane = def.elems_per_lane(MatrixIdent::Accumulator);
        let positions = def.element_positions(MatrixIdent::Accumulator);
        let positions = comptime!(
            positions.expect("a device with a manual mma should state its lanes' positions")
        );
        let rows = self.slice_rows::<E>();
        let mut held = Array::<E>::new(rows);
        #[unroll]
        for i in 0..rows {
            let nth = comptime!(i * vector_size);
            let (row, _) =
                def.position_of_nth(UNIT_POS_PLANE, nth as u32, MatrixIdent::Accumulator);
            // The rows any lane's element can sit in, a few of the fragment's rows: the factor is
            // picked among them with selects, kept in registers with no branch.
            let candidates = comptime!(rows_of_nth(&positions, elems / elems_per_lane, nth));
            let mut factor = factors[comptime!(first + candidates[0])];
            #[unroll]
            for c in 1..candidates.len() {
                let candidate = comptime!(candidates[c]);
                factor = select(
                    row == comptime!(candidate as u32),
                    factors[first + candidate],
                    factor,
                );
            }
            held[i] = factor;
        }
        held
    }

    /// `slots[first + i]` combined under `monoid` with this unit's cells on the row of its vector
    /// `i`: the unit's own part of each row, which [`Self::reduce_across_units`] completes. A unit
    /// may hold one row in several vectors (RDNA4 holds a row a cell a vector), so each vector's
    /// slot takes every vector on its row.
    ///
    /// Whether two vectors share a row is read at lane 0, where both positions are constants the
    /// compiler evaluates, as in `reduce_across_units`.
    pub fn reduce_own_cells<E: Numeric>(
        &self,
        slots: &mut Array<E>,
        #[comptime] first: usize,
        #[comptime] monoid: Monoid,
    ) {
        let def = self.definition::<E>();
        let vector_size = def.vector_size(MatrixIdent::Accumulator);
        let acc = self.registers.at::<E>();
        #[unroll]
        for i in 0..acc.len() {
            let nth = comptime!((i * vector_size) as u32);
            let (row, _) = def.position_of_nth(0u32, nth, MatrixIdent::Accumulator);
            let mut slot = slots[first + i];
            #[unroll]
            for j in 0..acc.len() {
                let other = comptime!((j * vector_size) as u32);
                let (other_row, _) = def.position_of_nth(0u32, other, MatrixIdent::Accumulator);
                if other_row == row {
                    slot = combined_with::<E>(slot, acc[j], vector_size, monoid);
                }
            }
            slots[first + i] = slot;
        }
    }

    /// Each row's slot, from `first` on, combined under `monoid` over the units that share the
    /// row: a butterfly over the lane bits that leave the row in place.
    ///
    /// Whether a lane bit moves a row is read at lane 0, where both positions are constants the
    /// compiler evaluates, so a bit that moves it costs no shuffle. That holds for a layout whose
    /// row is a function of some of the lane's bits, as the manual-mma layouts are; the register
    /// attention's component test checks it on every lane.
    pub fn reduce_across_units<E: Numeric>(
        &self,
        slots: &mut Array<E>,
        #[comptime] first: usize,
        #[comptime] monoid: Monoid,
    ) {
        let def = self.definition::<E>();
        let vector_size = def.vector_size(MatrixIdent::Accumulator);
        let rows = def.vectors_per_lane(MatrixIdent::Accumulator);
        let width = mma_plane_width();
        let lane_bits = comptime!(width.trailing_zeros() as usize);
        #[unroll]
        for i in 0..rows {
            let nth = comptime!((i * vector_size) as u32);
            let (row, _) = def.position_of_nth(0u32, nth, MatrixIdent::Accumulator);
            let mut value = slots[first + i];
            #[unroll]
            for bit in 0..lane_bits {
                let mask = 1u32 << bit;
                let (other_row, _) = def.position_of_nth(mask, nth, MatrixIdent::Accumulator);
                if other_row == row {
                    value = monoid.combine::<E>(value, plane_shuffle_xor(value, mask));
                }
            }
            slots[first + i] = value;
        }
    }

    /// Each row's max, starting from `seed`'s, over the units that share it.
    pub fn maxima_along<E: Float>(&self, seed: &Array<E>) -> Array<E> {
        let rows = self.slice_rows::<E>();
        let mut maxima = Array::<E>::new(rows);
        #[unroll]
        for i in 0..rows {
            maxima[i] = seed[i];
        }
        self.reduce_own_cells(&mut maxima, 0usize, Monoid::Max);
        self.reduce_across_units(&mut maxima, 0usize, Monoid::Max);
        maxima
    }

    /// Each row's sum over the units that share it.
    pub fn sums_along<E: Float>(&self) -> Array<E> {
        let rows = self.slice_rows::<E>();
        let mut sums = Array::<E>::new(rows);
        #[unroll]
        for i in 0..rows {
            sums[i] = E::from_int(0);
        }
        self.reduce_own_cells(&mut sums, 0usize, Monoid::Sum);
        self.reduce_across_units(&mut sums, 0usize, Monoid::Sum);
        sums
    }

    /// `self[r, c] = 2^(self[r, c] · scale − offsets[first + r])`
    /// ([`DimensionSlices::exp2_scaled_minus_cell`]).
    pub fn exp2_scaled_minus_along<E: Float>(
        &mut self,
        scale: E,
        offsets: &Array<E>,
        #[comptime] first: usize,
    ) {
        let def = self.definition::<E>();
        let vector_size = def.vector_size(MatrixIdent::Accumulator);
        let acc = self.registers.at_mut::<E>();
        #[unroll]
        for i in 0..acc.len() {
            let mut vector = acc[i];
            #[unroll]
            for e in 0..vector_size {
                let value = DimensionSlices::exp2_scaled_minus_cell::<E>(
                    vector.extract(e),
                    scale,
                    offsets[first + i],
                );
                vector.insert(e, value);
            }
            acc[i] = vector;
        }
    }
}

#[cube]
impl MmaSlicer {
    /// The instruction this accumulator's `m × n × k` names, at `E` in every role.
    fn definition<E: Numeric>(&self) -> MmaDefinition<E, E, E> {
        MmaDefinition::<E, E, E>::new(self.spec.shape.m, self.spec.shape.n, self.spec.shape.k)
    }
}

/// The plane width the manual-mma layouts are stated for, read off the target at expansion.
#[cube]
fn mma_plane_width() -> comptime_type!(u32) {
    intrinsic!(|scope| scope.state().target_properties.mma.const_plane_lane_count)
}

/// Where the `nth` cell of an accumulator this unit holds lies, in the tile the accumulator is at
/// `origin` of.
#[cube]
fn held_cell<A: Numeric, B: Numeric, CD: Numeric>(
    def: &MmaDefinition<A, B, CD>,
    #[comptime] nth: usize,
    #[comptime] origin: (usize, usize),
) -> (u32, u32) {
    let (row, col) = def.position_of_nth(UNIT_POS_PLANE, nth as u32, MatrixIdent::Accumulator);
    (
        row + comptime!(origin.0 as u32),
        col + comptime!(origin.1 as u32),
    )
}

/// `slot` combined under `monoid` with each of the `vector_size` cells of `vector`.
#[cube]
fn combined_with<E: Numeric>(
    slot: E,
    vector: Vector<E, NA>,
    #[comptime] vector_size: usize,
    #[comptime] monoid: Monoid,
) -> E {
    let mut slot = slot;
    #[unroll]
    for e in 0..vector_size {
        slot = monoid.combine::<E>(slot, vector.extract(e));
    }
    slot
}

/// The rows, ascending, that the `nth` element of any of `lanes` lanes sits in.
fn rows_of_nth(positions: &ElementPositions, lanes: usize, nth: usize) -> Vec<usize> {
    let mut rows: Vec<usize> = (0..lanes)
        .map(|lane| positions.of_nth(lane, nth).0)
        .collect();
    rows.sort_unstable();
    rows.dedup();
    rows
}

/// The cell of a broadcast tile that `(row, col)` reads, starting at `first` and stepping by
/// `per_row` along rows and `per_col` along columns.
#[cube(harness)]
fn broadcast_cell(
    #[comptime] first: usize,
    row: u32,
    #[comptime] per_row: usize,
    col: u32,
    #[comptime] per_col: usize,
) -> usize {
    first + row as usize * per_row + col as usize * per_col
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{CoordinatePart, ElementIndex};

    /// Two rows per lane group of 16, as RDNA3's accumulator: row `2 · nth + lane / 16`.
    fn two_lane_groups() -> ElementPositions {
        ElementPositions {
            row: vec![
                CoordinatePart::of(ElementIndex::Nth).spaced_by(2),
                CoordinatePart::of(ElementIndex::Lane).in_runs_of(16),
            ],
            col: vec![CoordinatePart::of(ElementIndex::Lane).counted_over(16)],
        }
    }

    #[test]
    fn rows_of_nth_lists_each_row_once() {
        assert_eq!(rows_of_nth(&two_lane_groups(), 32, 3), vec![6, 7]);
    }

    #[test]
    fn broadcast_cell_steps_by_row_and_column_strides() {
        extern crate cubecl as cubecl_runtime;
        use cubecl_runtime::TestRuntime;

        assert_eq!(broadcast_cell::harness::<TestRuntime>(5, 2, 16, 3, 4), 49);
    }
}
