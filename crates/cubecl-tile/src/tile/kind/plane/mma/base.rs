//! The manual-mma encoding of a plane tile ([`MmaData`]) and its fragment↔memory transports.

use cubecl::{
    cmma::{LdMatrixForm, MatrixIdent, MatrixLayout, MmaDefinition},
    ir::{AccumulatorAsA, ElementPositions},
    prelude::*,
};

use super::block_scaled::*;
use super::widths::*;
use crate::ops::matmul::leaf::mma as mma_leaf;
use crate::ops::matmul::mma_io::LaneVectors;
use crate::tile::kind::plane::load_matrix::{
    LDMATRIX_ROW_BYTES, PairAxis, along_k, col_major, load_ldmatrix, load_ldmatrix_b8_pair,
    load_ldmatrix_pair, window_cell, window_view,
};
use crate::*;

/// One manual-mma fragment: a role's registers plus the shape and transport it dispatches on.
/// `Clone` duplicates the handle, not the registers.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct MmaData {
    fragment: MmaFragment,
    #[cube(comptime)]
    spec: MmaFragmentSpec,
}

/// What a manual-mma fragment is beside its role and its registers.
#[derive(Copy, Clone, Debug, Hash, PartialEq, Eq)]
pub struct MmaFragmentSpec {
    /// The shape the fragment covers.
    pub shape: MmaShape,
    /// The layout the fragment's window lies in.
    pub layout: MatrixLayout,
    /// The transports the fragment's cells travel by.
    pub io: MmaIo,
    /// The form of the instruction's operands.
    pub operands: MmaOperands,
}

/// How a contraction loads its factors' fragments, which sets the order their registers hold `k`
/// in. A contraction pairs the registers of its two factors, so both load the same way: lane runs
/// where the contraction loads both out of memory and one holds packed codes; lane runs where one
/// lies in global memory, deeper than its instruction; a step at a time everywhere else
/// ([`MmaData::mma`]).
#[derive(Copy, Clone, Debug, Hash, PartialEq, Eq)]
pub enum DeepLoad {
    /// A step at a time, each in the instruction's own order: what `ldmatrix` reads out of shared
    /// memory, and what a fragment loaded on its own, or an accumulator reread, holds
    /// ([`load_in_steps`]).
    Steps,
    /// Each unit's slots one contiguous run of `k`, which it reads in whole loads
    /// ([`load_lane_runs`]).
    LaneRuns,
    /// [`LaneRuns`](Self::LaneRuns), and one instruction deep too where the target's run is the
    /// instruction's own order and the window admits it ([`loads_one_deep_run`]): a factor of
    /// packed codes decodes only in a lane run.
    CodeRuns,
}

/// One role's register array, each role at its own width (`NL`/`NR`/`NA`), at the element the
/// fragment holds. Every role's registers are a [`Raw`] handle: a mutable binding of a bare
/// [`Array`] copies it, so a grid's fragment loaded through a handle to it
/// ([`PlanePartition::fill_from`]) would fill the copy and leave the fragment's own registers
/// unwritten.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub enum MmaFragment {
    Lhs(Raw<Registers<NL>>),
    Rhs(Raw<Registers<NR>>),
    Acc(Raw<Registers<NA>>),
    /// A block-scaled `A`: its codes as the instruction takes them (`e2m1` two a byte for an
    /// `e2m1x2` register), held at [`LhsCodes`], and the scales of the row this unit's scale
    /// register serves, the one register an array of one holds, at [`BlockScale`]. Its elements
    /// are the instruction's form's ([`BlockScaledOperands`](crate::BlockScaledOperands)).
    LhsBlockScaled(Raw<Registers<NLB>>, Raw<Registers<NSB>>),
    /// A block-scaled `B`, as [`LhsBlockScaled`](Self::LhsBlockScaled) is an `A`, its codes at
    /// [`RhsCodes`].
    RhsBlockScaled(Raw<Registers<NRB>>, Raw<Registers<NSB>>),
}

#[cube]
impl MmaData {
    /// This fragment's registers, in its role.
    pub fn fragment(&self) -> &MmaFragment {
        &self.fragment
    }

    /// This fragment's registers, in its role, to write.
    pub fn fragment_mut(&mut self) -> &mut MmaFragment {
        &mut self.fragment
    }

    /// The instruction's `m`.
    pub fn m(&self) -> comptime_type!(usize) {
        comptime!(self.spec.shape.m)
    }

    /// The instruction's `n`.
    pub fn n(&self) -> comptime_type!(usize) {
        comptime!(self.spec.shape.n)
    }

    /// The fragment's depth along `k`.
    pub fn k(&self) -> comptime_type!(usize) {
        comptime!(self.spec.shape.k)
    }

    /// How the fragment's cells travel between memory and its registers.
    pub fn io(&self) -> comptime_type!(MmaIo) {
        comptime!(self.spec.io)
    }

    /// The form of the instruction's operands.
    pub fn operands(&self) -> comptime_type!(MmaOperands) {
        comptime!(self.spec.operands)
    }

    /// What this fragment is beside its role and its registers.
    pub fn spec(&self) -> comptime_type!(MmaFragmentSpec) {
        comptime!(self.spec)
    }

    /// The instruction this fragment contracts through.
    pub fn instruction(&self) -> comptime_type!(Instruction) {
        comptime!(Instruction::Mma {
            io: self.spec.io,
            operands: self.spec.operands,
        })
    }

    /// `self += lhs · rhs`, `k` deep: the leaf this accumulator was opened at, or the run of
    /// accumulators its left factor holds ([`PlaneTile::mma`]), its fragments loaded out of
    /// shared memory as `fragments` says.
    pub fn mma<A: Numeric, L: Numeric, R: Numeric>(
        &mut self,
        lhs: &Tile,
        rhs: &Tile,
        #[comptime] k: usize,
        #[comptime] fragments: FragmentLoads,
    ) {
        mma_leaf::mma::<A, L, R>(self, lhs, rhs, k, fragments)
    }

    /// Allocate an accumulator fragment.
    pub fn acc<T: Numeric>(#[comptime] spec: MmaFragmentSpec) -> MmaData {
        let MmaShape { m, n, .. } = spec.shape;
        let depth = instruction_depth::<T>(spec.shape);
        let def = MmaDefinition::<T, T, T>::new(m, n, depth);
        register_acc_size::<T>(&def);
        let count = def.vectors_per_lane(MatrixIdent::Accumulator);
        MmaData {
            fragment: MmaFragment::new_Acc(Raw::<Registers<NA>>::of::<T>(Array::new(count))),
            spec,
        }
    }

    /// Allocate an operand fragment in role `ident`, of the form `spec.operands` names.
    pub fn operand<T: Numeric>(
        #[comptime] ident: MatrixIdent,
        #[comptime] spec: MmaFragmentSpec,
    ) -> MmaData {
        match comptime!((ident, spec.operands)) {
            (_, MmaOperands::BlockScaled(_)) => MmaData::block_scaled(ident, spec),
            (MatrixIdent::A, MmaOperands::Plain) => MmaData::lhs::<T>(spec),
            (MatrixIdent::B, MmaOperands::Plain) => MmaData::rhs::<T>(spec),
            (MatrixIdent::Accumulator, MmaOperands::Plain) => {
                panic!("MmaData::operand: an accumulator is not an operand")
            }
        }
    }

    /// Zero the fragment, whatever the role.
    pub fn zero<T: Numeric>(&mut self) {
        match &mut self.fragment {
            MmaFragment::Lhs(f) => fill_registers(f.at_mut::<T>(), T::from_int(0)),
            MmaFragment::Rhs(f) => fill_registers(f.at_mut::<T>(), T::from_int(0)),
            MmaFragment::Acc(f) => fill_registers(f.at_mut::<T>(), T::from_int(0)),
            MmaFragment::LhsBlockScaled(..) | MmaFragment::RhsBlockScaled(..) => {
                panic!("MmaData::zero: a block-scaled operand is loaded, never zeroed")
            }
        }
    }

    /// This (accumulator) fragment, whose first cell lies at `origin` of the sum's window, with
    /// each cell under its `scales`, in the register that holds it.
    pub fn scale<T: Numeric>(
        &mut self,
        scales: &mut CellScales,
        #[comptime] origin: (usize, usize),
    ) {
        let MmaShape { m, n, k } = comptime!(self.spec.shape);
        let def = MmaDefinition::<T, T, T>::new(m, n, k);
        let layout = comptime!(self.spec.layout);
        let vector_size = def.vector_size(MatrixIdent::Accumulator);
        let positions = def.element_positions(MatrixIdent::Accumulator);
        let positions = comptime!(
            positions.expect("a device with a manual mma should state its lanes' positions")
        );
        let acc = self.acc_registers_mut::<T>();
        #[unroll]
        for i in 0..acc.len() {
            let mut cells = Sequence::<HeldCell>::new();
            #[unroll]
            for e in 0..vector_size {
                let nth = comptime!(i * vector_size + e);
                let (row, col) =
                    def.position_of_nth(UNIT_POS_PLANE, nth as u32, MatrixIdent::Accumulator);
                let (row, col) = laid_out(row, col, layout);
                cells.push(HeldCell {
                    row: row + comptime!(origin.0 as u32),
                    col: col + comptime!(origin.1 as u32),
                    first_unit: comptime!({
                        let (row, col) = match (positions.of_nth(0, nth), layout) {
                            ((row, col), MatrixLayout::RowMajor) => (row, col),
                            ((row, col), _) => (col, row),
                        };
                        Some((row + origin.0, col + origin.1))
                    }),
                });
            }
            acc[i] = scales.applied::<T, NA>(acc[i], &cells);
        }
    }

    /// Fill this fragment from `src`'s window by the role's transport, a fragment deeper than its
    /// instruction as `load` says.
    pub fn load_window<T: Numeric>(&mut self, src: &Tile, #[comptime] load: DeepLoad) {
        let spec = comptime!(self.spec);
        let MmaShape { m, n, k } = spec.shape;
        let layout = spec.layout;
        let io = spec.io;
        let form = spec.operands.block_scaled();
        let def = MmaDefinition::<T, T, T>::new(m, n, k);
        match &mut self.fragment {
            MmaFragment::Lhs(f) => load_operand(
                src,
                f.at_mut::<T>(),
                &def,
                MatrixIdent::A,
                spec,
                (m, k),
                load,
            ),
            MmaFragment::Rhs(f) => load_operand(
                src,
                f.at_mut::<T>(),
                &def,
                MatrixIdent::B,
                spec,
                (k, n),
                load,
            ),
            MmaFragment::Acc(f) => load_fragment(
                src,
                f.at_mut::<T>(),
                &def,
                comptime!(FragmentWindow {
                    ident: MatrixIdent::Accumulator,
                    layout,
                    edges: (m, n),
                    k_offset: 0,
                }),
                io,
            ),
            MmaFragment::LhsBlockScaled(values, scales) => load_block_scaled(
                src,
                values.at_mut::<LhsCodes>(),
                scales.at_mut::<BlockScale>(),
                form.expect("a block-scaled fragment should be held under its form"),
                MatrixIdent::A,
                spec,
            ),
            MmaFragment::RhsBlockScaled(values, scales) => load_block_scaled(
                src,
                values.at_mut::<RhsCodes>(),
                scales.at_mut::<BlockScale>(),
                form.expect("a block-scaled fragment should be held under its form"),
                MatrixIdent::B,
                spec,
            ),
        }
    }

    /// Whether this fragment loads out of `src`, its window, beside its neighbour along `along`
    /// in one `ldmatrix` ([`load_pair_window`](Self::load_pair_window)): a plain `B` one
    /// instruction deep, which the instruction loads by `ldmatrix`, holds two of the four
    /// matrices one reads. An 8-bit `B` pairs only along its columns.
    pub fn pairs_from<T: Numeric>(
        &self,
        src: &Tile,
        #[comptime] along: PairAxis,
    ) -> comptime_type!(bool) {
        let MmaShape { n, k, .. } = comptime!(self.spec.shape);
        let io = comptime!(self.spec.io);
        let steps = lane_run_steps::<T>(comptime!(self.spec.shape));
        let layout = comptime!(self.spec.layout);
        let engine_16 = fragment_engine::<T>(src, MatrixIdent::B, (k, n));
        let serves_8 = transposing_ldmatrix_b8_serves::<T>(src, (k, n), layout);
        let serves =
            comptime!(engine_16 == CopyEngine::LoadMatrix || (serves_8 && along == PairAxis::Cols));
        let rhs = match &self.fragment {
            MmaFragment::Rhs(_) => comptime!(true),
            MmaFragment::Lhs(_)
            | MmaFragment::Acc(_)
            | MmaFragment::LhsBlockScaled(..)
            | MmaFragment::RhsBlockScaled(..) => comptime!(false),
        };
        comptime!(
            rhs && steps == 1 && serves && io.load_method(MatrixIdent::B) == LoadMethod::LoadMatrix
        )
    }

    /// This fragment and `second`, its neighbour along `along` in `src`, a window over both,
    /// loaded by one `ldmatrix` ([`load_ldmatrix_pair`]), where [`pairs_from`](Self::pairs_from)
    /// admits them.
    pub fn load_pair_window<T: Numeric>(
        &mut self,
        second: &mut MmaData,
        src: &Tile,
        #[comptime] along: PairAxis,
    ) {
        let MmaShape { m, n, k } = comptime!(self.spec.shape);
        let layout = comptime!(self.spec.layout);
        let keys = comptime!(self.spec.io.rhs_keys);
        let def = MmaDefinition::<T, T, T>::new(m, n, k);
        let size!(W) = src.vector_size();
        let bytes = T::size().comptime();
        let (first, other) = (
            self.rhs_registers_mut::<T>(),
            second.rhs_registers_mut::<T>(),
        );
        comptime!(assert!(
            bytes != 1 || along == PairAxis::Cols,
            "MmaData::load_pair_window: 8-bit `B`s pair along their columns"
        ));
        if bytes == 1 {
            load_ldmatrix_b8_pair::<T, W, NR, T, T, T>(src, first, other, &def, (k, n), keys)
        } else {
            load_ldmatrix_pair::<T, W, NR, T, T, T>(
                src,
                first,
                other,
                &def,
                MatrixIdent::B,
                layout,
                (k, n),
                along,
            )
        }
    }

    /// Drain this (accumulator) fragment into `mem`'s window, `space` being the window's.
    pub fn store_window<T: Numeric>(&self, mem: &mut Memory, #[comptime] space: &Space) {
        self.store_cast_window::<T, T>(mem, space)
    }

    /// Drain this (accumulator) fragment into `mem`'s window, casting down to the sink element.
    pub fn store_cast_window<T: Numeric, Out: Numeric>(
        &self,
        mem: &mut Memory,
        #[comptime] space: &Space,
    ) {
        let MmaShape { m, n, k } = comptime!(self.spec.shape);
        let layout = comptime!(self.spec.layout);
        let def = MmaDefinition::<T, T, T>::new(m, n, k);
        match &self.fragment {
            MmaFragment::Acc(f) => {
                store_cells::<T, Out, T, T, T>(mem, f.at::<T>(), &def, layout, space)
            }
            MmaFragment::Lhs(_)
            | MmaFragment::Rhs(_)
            | MmaFragment::LhsBlockScaled(..)
            | MmaFragment::RhsBlockScaled(..) => {
                panic!("MmaData::store: only an accumulator fragment drains to memory")
            }
        }
    }
}

/// An accumulator read where its units hold it: each register vector runs along one row of the
/// fragment, and a row's cells lie across the units [`MmaDefinition::position_of_nth`] says share
/// it. Slot `first + i` of the arrays these take or return is the row of the unit's register
/// vector `i`, so each unit keeps the state of its own rows and no others.
#[cube]
impl MmaData {
    /// Rows of this accumulator one unit holds cells of, one per register vector.
    pub fn rows_per_unit<E: Numeric>(&self) -> comptime_type!(usize) {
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
        let acc = self.acc_registers_mut::<E>();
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
        let acc = self.acc_registers_mut::<E>();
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
        let acc = self.acc_registers_mut::<E>();
        #[unroll]
        for i in 0..acc.len() {
            let mut vector = acc[i];
            #[unroll]
            for e in 0..vector_size {
                let (row, col) = held_cell(&def, comptime!(i * vector_size + e), origin);
                let score = vector.extract(e) * scale + bias.value_at::<E>(row, col, space);
                let at = first + row as usize * per_row + col as usize * per_col;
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
        probabilities: &MmaData,
        delta: &Memory,
        #[comptime] broadcast: Broadcast,
        #[comptime] origin: (usize, usize),
    ) {
        let def = self.definition::<E>();
        let vector_size = def.vector_size(MatrixIdent::Accumulator);
        let (first, per_row, per_col) = broadcast.strides();
        let size!(W) = 1usize;
        let read = delta.flat::<E, W>();
        let held = probabilities.acc_registers::<E>();
        let acc = self.acc_registers_mut::<E>();
        #[unroll]
        for i in 0..acc.len() {
            let mut vector = acc[i];
            let probability = held[i];
            #[unroll]
            for e in 0..vector_size {
                let (row, col) = held_cell(&def, comptime!(i * vector_size + e), origin);
                let at = first + row as usize * per_row + col as usize * per_col;
                let gradient = vector.extract(e) - read.read(at).extract(0usize);
                vector.insert(e, probability.extract(e) * gradient);
            }
            acc[i] = vector;
        }
    }

    /// `values[first + r]` written at cell `origin + r` of `window` for every row `r` this unit
    /// holds cells of, by the one unit holding the row's first column: each of the fragment's
    /// rows written once.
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
        for i in 0..self.rows_per_unit::<E>() {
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
        let acc = self.acc_registers_mut::<E>();
        #[unroll]
        for i in 0..acc.len() {
            acc[i] *= Vector::cast_from(factors[first + i]);
        }
    }

    /// `factors[first + r]` for each row `r` this unit holds cells of, in the order
    /// [`mul_along`](Self::mul_along) reads them, from `factors` holding every row of the
    /// fragment. Each row is picked by select among the rows its element can sit in on any lane,
    /// rather than read at an index the unit computes, so `factors` stays in registers.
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
        let rows = self.rows_per_unit::<E>();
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
    /// `i`: the unit's own part of each row, which
    /// [`reduce_across_units`](Self::reduce_across_units) completes. A unit may hold one row in
    /// several vectors (RDNA4 holds a row a cell a vector), so each vector's slot takes every
    /// vector on its row.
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
        let acc = self.acc_registers::<E>();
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
}

#[cube]
impl MmaData {
    /// Whether the `A` a contraction rereads this accumulator's cells of `E` as, holds them in
    /// another order than they lie here: an 8-bit `A` vector two accumulator vectors long, whose
    /// halves lie a row of vectors apart ([`accumulators_as_a`]). An `A` vector as long as the
    /// accumulator's, as RDNA4's 8-bit one is, holds its columns as they lie.
    pub fn reorders_as_a<E: Numeric>(&self) -> comptime_type!(bool) {
        let def =
            MmaDefinition::<E, E, E>::new(self.spec.shape.m, self.spec.shape.n, self.spec.shape.n);
        let acc_width = def.vector_size(MatrixIdent::Accumulator);
        let a_width = def.vector_size(MatrixIdent::A);
        let bytes = E::size().comptime();
        comptime!(bytes == 1 && a_width != acc_width)
    }

    /// This accumulator with each cell cast to `E` in the register that holds it.
    pub fn cast<A: Numeric, E: Numeric>(&self) -> MmaData {
        let acc = self.acc_registers::<A>();
        let mut cast = MmaData::acc::<E>(comptime!(self.spec));
        let registers = cast.acc_registers_mut::<E>();
        #[unroll]
        for i in 0..acc.len() {
            registers[i] = Vector::cast_from(acc[i]);
        }
        cast
    }
}

#[cube]
impl MmaData {
    /// Fill this fragment, an `A`, from `src`'s window of values of `R`, each cast as it is read: a
    /// unit's run of `k` a line at a time, or out of the line that holds it, read as the window guards its bounds, so the window may
    /// run past the problem's edge. A fragment deeper than its instruction fills a step at a time,
    /// its registers in the order [`load_in_steps`] leaves them.
    pub fn load_cast_window<T: Numeric, R: Numeric>(&mut self, src: &Tile) {
        let MmaShape { m, n, k } = comptime!(self.spec.shape);
        let layout = comptime!(self.spec.layout);
        let depth = instruction_depth::<T>(comptime!(self.spec.shape));
        let def = MmaDefinition::<T, T, T>::new(m, n, depth);
        let per_step = def.vectors_per_lane(MatrixIdent::A);
        let vector_size = def.vector_size(MatrixIdent::A);
        let vector_layout = def.vector_layout(MatrixIdent::A);
        let served = src.vector_size();
        let width = comptime!(served);
        let (rows, cols) = comptime!(covered_edges(
            &src.placement().space,
            MatrixIdent::A,
            (m, k)
        ));
        comptime!(assert!(
            layout == MatrixLayout::RowMajor
                && vector_layout == layout
                && (vector_size.is_multiple_of(width) || width.is_multiple_of(vector_size)),
            "MmaData::load_cast_window: a run of {vector_size} cells along the contraction neither \
             holds whole {width}-wide lines along it nor sits inside one"
        ));
        // Cells of a run one line holds: all of them, where it lies within a line.
        let run = comptime!(width.min(vector_size));
        let short = comptime!((rows, cols) != (m, k));
        let size!(W) = served;
        let view = src.fragment_matrix_packed::<R, W>(rows, cols);
        let fragment = self.lhs_registers_mut::<T>();
        #[unroll]
        for s in 0..comptime!(k / depth) {
            #[unroll]
            for i in 0..per_step {
                let (row, col) = def.position_of_nth(
                    UNIT_POS_PLANE,
                    comptime!(i * vector_size) as u32,
                    MatrixIdent::A,
                );
                let col = col + comptime!((s * depth) as u32);
                let mut vector = Vector::<T, NL>::cast_from(T::from_int(0));
                if !short || (row < comptime!(rows as u32) && col < comptime!(cols as u32)) {
                    vector =
                        read_cast_run::<T, R, W>(vector, &view, row, col, vector_size, run, width);
                }
                fragment[comptime!(s * per_step + i)] = vector;
            }
        }
    }

    /// Each row's max, starting from `seed`'s, over the units that share it.
    pub fn maxima_along<E: Float>(&self, seed: &Array<E>) -> Array<E> {
        let rows = self.rows_per_unit::<E>();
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
        let rows = self.rows_per_unit::<E>();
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
        let acc = self.acc_registers_mut::<E>();
        #[unroll]
        for i in 0..acc.len() {
            let mut vector = acc[i];
            #[unroll]
            for e in 0..vector_size {
                vector.insert(
                    e,
                    DimensionSlices::exp2_scaled_minus_cell::<E>(
                        vector.extract(e),
                        scale,
                        offsets[first + i],
                    ),
                );
            }
            acc[i] = vector;
        }
    }
}

#[cube]
impl MmaData {
    /// Allocate an `A`-role (lhs) operand fragment.
    fn lhs<T: Numeric>(#[comptime] spec: MmaFragmentSpec) -> MmaData {
        let MmaShape { m, n, k } = spec.shape;
        // A fragment deeper than its instruction holds each of its instructions' registers.
        let depth = instruction_depth::<T>(spec.shape);
        let def = MmaDefinition::<T, T, T>::new(m, n, depth);
        register_lhs_size::<T>(&def);
        let per_step = def.vectors_per_lane(MatrixIdent::A);
        let count = comptime!(per_step * (k / depth));
        MmaData {
            fragment: MmaFragment::new_Lhs(Raw::<Registers<NL>>::of::<T>(Array::new(count))),
            spec,
        }
    }

    /// Allocate a `B`-role (rhs) operand fragment.
    fn rhs<T: Numeric>(#[comptime] spec: MmaFragmentSpec) -> MmaData {
        let MmaShape { m, n, k } = spec.shape;
        let depth = instruction_depth::<T>(spec.shape);
        let def = MmaDefinition::<T, T, T>::new(m, n, depth);
        register_rhs_size::<T>(&def);
        let per_step = def.vectors_per_lane(MatrixIdent::B);
        let count = comptime!(per_step * (k / depth));
        MmaData {
            fragment: MmaFragment::new_Rhs(Raw::<Registers<NR>>::of::<T>(Array::new(count))),
            spec,
        }
    }

    /// Allocate a block-scaled operand fragment in role `ident`: codes under a scale every block of
    /// them along `k`, as the form `spec.operands` states, the device's block-scaled instruction
    /// of `spec.shape` ([`MmaOperands::BlockScaled`]).
    fn block_scaled(#[comptime] ident: MatrixIdent, #[comptime] spec: MmaFragmentSpec) -> MmaData {
        let form = spec.operands.block_scaled().expect(
            "MmaData::block_scaled: a block-scaled fragment should be allocated under a block-scaled form",
        );
        register_scaled_elements(form);
        let def = block_scaled_definition::<f32>(form, spec.shape);
        register_scaled_sizes(&def, ident);
        let fragment = match ident {
            MatrixIdent::A => MmaFragment::new_LhsBlockScaled(
                Raw::<Registers<NLB>>::of::<LhsCodes>(Array::new(
                    def.vectors_per_lane(MatrixIdent::A),
                )),
                Raw::<Registers<NSB>>::of::<BlockScale>(Array::new(1usize)),
            ),
            MatrixIdent::B => MmaFragment::new_RhsBlockScaled(
                Raw::<Registers<NRB>>::of::<RhsCodes>(Array::new(
                    def.vectors_per_lane(MatrixIdent::B),
                )),
                Raw::<Registers<NSB>>::of::<BlockScale>(Array::new(1usize)),
            ),
            MatrixIdent::Accumulator => {
                panic!("MmaData::block_scaled: an accumulator carries no scales")
            }
        };
        MmaData { fragment, spec }
    }

    /// The instruction this fragment's `m × n × k` names, at `E` in every role.
    fn definition<E: Numeric>(&self) -> MmaDefinition<E, E, E> {
        MmaDefinition::<E, E, E>::new(self.spec.shape.m, self.spec.shape.n, self.spec.shape.k)
    }

    /// A `B` fragment's registers, which only a `B` holds.
    fn rhs_registers_mut<T: Numeric>(&mut self) -> &mut Array<Vector<T, NR>> {
        match &mut self.fragment {
            MmaFragment::Rhs(fragment) => fragment.at_mut::<T>(),
            MmaFragment::Lhs(_)
            | MmaFragment::Acc(_)
            | MmaFragment::LhsBlockScaled(..)
            | MmaFragment::RhsBlockScaled(..) => {
                panic!("MmaData::load_pair_window: only a `B` loads in pairs, beside a `B`")
            }
        }
    }

    fn acc_registers<E: Numeric>(&self) -> &Array<Vector<E, NA>> {
        match &self.fragment {
            MmaFragment::Acc(f) => f.at::<E>(),
            MmaFragment::Lhs(_)
            | MmaFragment::Rhs(_)
            | MmaFragment::LhsBlockScaled(..)
            | MmaFragment::RhsBlockScaled(..) => {
                panic!("MmaData: an operand fragment's cells are contracted, not read by rows")
            }
        }
    }

    fn acc_registers_mut<E: Numeric>(&mut self) -> &mut Array<Vector<E, NA>> {
        match &mut self.fragment {
            MmaFragment::Acc(f) => f.at_mut::<E>(),
            MmaFragment::Lhs(_)
            | MmaFragment::Rhs(_)
            | MmaFragment::LhsBlockScaled(..)
            | MmaFragment::RhsBlockScaled(..) => {
                panic!("MmaData: an operand fragment's cells are contracted, not read by rows")
            }
        }
    }

    /// An `A` fragment's registers, which only an `A` holds cast.
    fn lhs_registers_mut<T: Numeric>(&mut self) -> &mut Array<Vector<T, NL>> {
        match &mut self.fragment {
            MmaFragment::Lhs(fragment) => fragment.at_mut::<T>(),
            MmaFragment::Rhs(_)
            | MmaFragment::Acc(_)
            | MmaFragment::LhsBlockScaled(..)
            | MmaFragment::RhsBlockScaled(..) => {
                panic!("MmaData::load_cast_window: an `A` fragment is held cast")
            }
        }
    }
}

/// The plane width the manual-mma layouts are stated for, read off the target at expansion.
#[cube]
fn mma_plane_width() -> comptime_type!(u32) {
    intrinsic!(|scope| scope.state().target_properties.mma.const_plane_lane_count)
}

#[cube]
pub fn register_acc_size<A: Numeric>(def: &MmaDefinition<A, A, A>) {
    let va = def.vector_size(MatrixIdent::Accumulator);
    intrinsic!(|scope| {
        scope.register_size::<NA>(va);
    });
}

#[cube]
pub fn register_lhs_size<L: Numeric>(def: &MmaDefinition<L, L, L>) {
    let vl = def.vector_size(MatrixIdent::A);
    intrinsic!(|scope| {
        scope.register_size::<NL>(vl);
    });
}

#[cube]
pub fn register_rhs_size<R: Numeric>(def: &MmaDefinition<R, R, R>) {
    let vr = def.vector_size(MatrixIdent::B);
    intrinsic!(|scope| {
        scope.register_size::<NR>(vr);
    });
}

/// Fill every register slot with `value`.
#[cube]
fn fill_registers<E: Numeric, N: Size>(fragment: &mut Array<Vector<E, N>>, value: E) {
    let num_vectors = fragment.len();
    let v = Vector::<E, N>::cast_from(value);
    #[unroll]
    for i in 0..num_vectors {
        fragment[i] = v;
    }
}

/// The window one fragment load reads.
#[derive(Copy, Clone, Debug, Hash, PartialEq, Eq)]
pub struct FragmentWindow {
    /// The fragment's role.
    pub ident: MatrixIdent,
    /// The layout the window lies in.
    pub layout: MatrixLayout,
    /// The fragment's `rows × cols`, in cells.
    pub edges: (usize, usize),
    /// How far along `k` into a window deeper than one instruction the load starts, in cells.
    pub k_offset: usize,
}

/// How [`load_manual`] reads its window's cells.
#[derive(Copy, Clone, Debug, Hash, PartialEq, Eq)]
struct ManualRead {
    /// Whether the window is short of the fragment, read as zero past its rows or columns.
    pub short: bool,
    /// Whether the window lies transposed, read in its own order.
    pub transposed: bool,
    /// Whether the window's lines hold its cells as stored, sliced out of them rather than
    /// picked out.
    pub as_stored: bool,
    /// The order a `B`'s rows are read in.
    pub keys: KeyOrder,
    /// The cells each of the window's lines holds, in cells.
    pub width: usize,
}

/// Load `fragment` from the row-major `window`, through the transports `io` lets it take.
#[cube]
pub fn load_fragment<T: Numeric, N: Size, A: Numeric, B: Numeric, CD: Numeric>(
    src: &Tile,
    fragment: &mut Array<Vector<T, N>>,
    def: &MmaDefinition<A, B, CD>,
    #[comptime] window: FragmentWindow,
    #[comptime] io: MmaIo,
) {
    let FragmentWindow { ident, edges, .. } = window;
    // Any window `ldmatrix` does not read, or device that lacks it, takes the units' reads.
    let chosen = fragment_engine::<T>(src, ident, edges);
    let engine = comptime!(engine_under_io(chosen, io, ident));
    // A whole stage window whose rows step by one stride reads its cells at offsets the unit
    // finds once; any other window reads each cell through its view.
    let gathered = src.gathered();
    let shared = src.is_shared();
    let element = src.stage_element();
    let holds_served_values = comptime!(element.holds_values());
    let whole = comptime!(covered_edges(&src.placement().space, ident, edges) == edges);
    let stepped = src.rows_step_by_stride();
    let strided = comptime!(shared && !gathered && holds_served_values && whole && stepped);
    // Only a `B` reads its rows in another order than they lie.
    let keys = comptime!(match ident {
        MatrixIdent::B => io.rhs_keys,
        MatrixIdent::A | MatrixIdent::Accumulator => KeyOrder::AsLaid,
    });
    let size!(W) = src.vector_size();
    match engine {
        CopyEngine::Units => {
            load_by_units::<T, W, N, A, B, CD>(src, fragment, def, window, keys, strided)
        }
        CopyEngine::LoadMatrix => load_ldmatrix::<T, W, N, A, B, CD>(src, fragment, def, window),
        CopyEngine::AsyncCopy | CopyEngine::Tma => comptime!(panic!(
            "load_fragment: a fragment should be loaded by the units or by `ldmatrix`"
        )),
    }
}

/// `chosen`, the engine the Lowering loads an `ident` fragment with, where `io` lets the role
/// load through `ldmatrix`; the units' reads where it keeps the role manual.
pub fn engine_under_io(chosen: CopyEngine, io: MmaIo, ident: MatrixIdent) -> CopyEngine {
    match io.load_method(ident) {
        LoadMethod::LoadMatrix => chosen,
        LoadMethod::Manual => CopyEngine::Units,
    }
}

/// [`load_fragment`]'s manual load: at offsets each unit finds once where the window is
/// `strided`, each cell through the window's view otherwise.
#[cube]
fn load_by_units<T: Numeric, W: Size, N: Size, A: Numeric, B: Numeric, CD: Numeric>(
    src: &Tile,
    fragment: &mut Array<Vector<T, N>>,
    def: &MmaDefinition<A, B, CD>,
    #[comptime] window: FragmentWindow,
    #[comptime] keys: KeyOrder,
    #[comptime] strided: bool,
) {
    if strided {
        load_strided::<T, W, N, A, B, CD>(src, fragment, def, window, keys)
    } else {
        load_manual::<T, W, N, A, B, CD>(src, fragment, def, window, keys)
    }
}

/// The engine the Lowering loads an `ident` fragment of `edges` with out of `src`
/// ([`CopyEngine::for_move`]): `ldmatrix` where it reads the window, the units' reads otherwise.
/// The window's lines move as they lie where it holds the values it serves, and are picked out of
/// its words otherwise; a window covering fewer rows than the fragment reads zero past them.
#[cube]
fn fragment_engine<T: Numeric>(
    src: &Tile,
    #[comptime] ident: MatrixIdent,
    #[comptime] edges: (usize, usize),
) -> comptime_type!(CopyEngine) {
    let gathered = src.gathered();
    let shared = src.is_shared();
    let element = src.stage_element();
    let served = src.vector_size();
    let target = comptime::target_properties().comptime();
    // An element read at expansion, where the launch has registered it: inside `comptime!` it
    // would be the generic placeholder's.
    let values = elem_type_of::<T>();
    let whole = comptime!(covered_edges(&src.placement().space, ident, edges) == edges);
    let source = comptime!(MoveSource {
        memory: memory_of_window(shared),
        fill: if element.holds_values() {
            MoveFill::AsStored
        } else {
            MoveFill::Decoded {
                value_bits: values.size_bits(),
            }
        },
        line_bits: served * values.size_bits(),
        edge: if whole { None } else { Some(Boundary::Zero) },
        lies_in_order: !gathered,
        tensor_map: None,
    });
    let destination = comptime!(MoveDestination {
        memory: memory_of_fragment(ident),
        space: src.placement().space.clone(),
        line_bits: target.mma.register_size_bits as usize,
        element: values,
    });
    fragment_move_engine(source, destination)
}

/// The memory a window shared or not lies in, as a fragment load reads it.
pub fn memory_of_window(shared: bool) -> MemoryKind {
    if shared {
        MemoryKind::Shared
    } else {
        MemoryKind::Global
    }
}

/// The memory a fragment of role `ident` lies in.
fn memory_of_fragment(ident: MatrixIdent) -> MemoryKind {
    match ident {
        MatrixIdent::A | MatrixIdent::B => MemoryKind::OperandFragment,
        MatrixIdent::Accumulator => MemoryKind::AccumulatorFragment,
    }
}

/// The engine [`CopyEngine::for_move`] moves `source` into the fragment `destination` with, on
/// the device the kernel expands for; the units' reads where it expands for none.
#[cube]
pub fn fragment_move_engine(
    #[comptime] source: MoveSource,
    #[comptime] destination: MoveDestination,
) -> comptime_type!(CopyEngine) {
    intrinsic!(|scope| scope.state().device_properties.as_ref().map_or(
        CopyEngine::Units,
        |device| CopyEngine::for_move(device, &source, &destination)
    ))
}

/// Whether the transposing 8-bit `ldmatrix` (`m16n16.trans.b8`) reads a `B` fragment of `edges`
/// out of `src`, a window over its rows of `k` each holding its columns: a 32 by 8 fragment, one
/// instruction of `m16n8k32` deep, of 16-byte rows of 8-bit values from shared memory, the window
/// covering every row, on a device that offers the form.
/// Each of its 16×16 matrices lands transposed, a unit's four cells a register running along `k`
/// as the `B` holds them.
#[cube]
fn transposing_ldmatrix_b8_serves<T: Numeric>(
    src: &Tile,
    #[comptime] edges: (usize, usize),
    #[comptime] layout: MatrixLayout,
) -> comptime_type!(bool) {
    let offered = offers_ldmatrix_form(LdMatrixForm::M16N16B8);
    let gathered = src.gathered();
    let shared = src.is_shared();
    let element = src.stage_element();
    let holds_served_values = comptime!(element.holds_values());
    let served = src.vector_size();
    let elem_size = T::size().comptime();
    let whole = comptime!(covered_edges(&src.placement().space, MatrixIdent::B, edges) == edges);
    let (k, n) = comptime!(edges);
    comptime!(
        offered
            && shared
            && !gathered
            && holds_served_values
            && elem_size == 1
            && layout == MatrixLayout::RowMajor
            && k == 32
            && n == 8
            && LDMATRIX_ROW_BYTES.is_multiple_of(served)
            && whole
    )
}

/// Whether the device offers `ldmatrix` in `form`, read off its properties at expansion.
#[cube]
fn offers_ldmatrix_form(#[comptime] form: LdMatrixForm) -> comptime_type!(bool) {
    intrinsic!(|scope| {
        scope
            .state()
            .device_properties
            .as_ref()
            .is_some_and(|properties| properties.features.matmul.ldmatrix_forms.contains(&form))
    })
}

/// Operand `ident` of a fragment of `spec`, its window `edges`, out of `src`: as `load` says
/// where the fragment is deeper than its instruction or loads one lane run
/// ([`loads_one_deep_run`], [`load_deep`]), else as one fragment ([`load_fragment`]).
#[cube]
fn load_operand<T: Numeric, N: Size>(
    src: &Tile,
    fragment: &mut Array<Vector<T, N>>,
    def: &MmaDefinition<T, T, T>,
    #[comptime] ident: MatrixIdent,
    #[comptime] spec: MmaFragmentSpec,
    #[comptime] edges: (usize, usize),
    #[comptime] load: DeepLoad,
) {
    let steps = lane_run_steps::<T>(spec.shape);
    let one_deep_run = loads_one_deep_run::<T>(src, ident, spec.layout, spec.shape, load);
    if comptime!(steps > 1 || one_deep_run) {
        load_deep(src, fragment, ident, spec, load)
    } else {
        // One fragment at a time, under the scales the decode keeps of the sum's split.
        load_fragment(
            &src.kept_by_decode(),
            fragment,
            def,
            comptime!(FragmentWindow {
                ident,
                layout: spec.layout,
                edges,
                k_offset: 0,
            }),
            spec.io,
        )
    }
}

/// A fragment deeper than its instruction, or one lane run, out of `src`, as `load` says ([`load_in_steps`],
/// [`load_lane_runs`]).
#[cube]
fn load_deep<T: Numeric, N: Size>(
    src: &Tile,
    fragment: &mut Array<Vector<T, N>>,
    #[comptime] ident: MatrixIdent,
    #[comptime] spec: MmaFragmentSpec,
    #[comptime] load: DeepLoad,
) {
    match load {
        DeepLoad::Steps => load_in_steps(src, fragment, ident, spec),
        DeepLoad::LaneRuns | DeepLoad::CodeRuns => {
            load_lane_runs(src, fragment, ident, spec.layout, spec.shape, load)
        }
    }
}

/// Manual load out of a window whose rows step by one stride ([`Tile::rows_step_by_stride`]): the
/// view places the step's first cell, the window's offset along `k` into a window deeper than one
/// instruction, and each unit reads its cells at their row times the stride plus their column past
/// it. Those offsets depend on the unit alone, so every step of a deep fragment shares them, where
/// a read through the view works each cell's place out again.
#[cube]
fn load_strided<T: Numeric, W: Size, N: Size, A: Numeric, B: Numeric, CD: Numeric>(
    src: &Tile,
    fragment: &mut Array<Vector<T, N>>,
    def: &MmaDefinition<A, B, CD>,
    #[comptime] window: FragmentWindow,
    #[comptime] keys: KeyOrder,
) {
    let FragmentWindow {
        ident,
        layout,
        edges,
        k_offset,
    } = window;
    let num_vectors = def.vectors_per_lane(ident);
    let vector_size = def.vector_size(ident);
    let vector_layout = def.vector_layout(ident);
    let unit_id = UNIT_POS_PLANE;
    let served = src.vector_size();
    let width = comptime!(served as u32);
    let rank = comptime!(src.placement().space.rank());
    let (rows, cols) = comptime!(edges);
    let transposed = comptime!(col_major(layout, "a manual fragment load"));
    let stride = memory_row_stride(src, rank);
    let row_cells = stride.constant();
    // A register vector along the lines starts at a multiple of its size: it is one load where
    // every row does too. Rows read in a run's order are not consecutive, so each is read on its
    // own.
    let whole_vectors = comptime!({
        let rows_start_whole = served.is_multiple_of(vector_size)
            || vector_size.is_multiple_of(served)
                && row_cells.is_some_and(|row| row.is_multiple_of(vector_size as u64));
        vector_layout == layout && keys == KeyOrder::AsLaid && rows_start_whole
    });
    let view = window_view::<T, W>(src, rows, cols, transposed);
    let (first_row, first_col) = along_k(0u32, 0u32, ident, k_offset);
    let (first_line_row, first_cell) = window_cell(first_row, first_col, transposed);
    let step = view.line_slice(
        (first_line_row, first_cell / width),
        (1u32.runtime(), 1u32.runtime()),
    );

    #[unroll]
    for i in 0..num_vectors {
        let vector = if whole_vectors {
            strided_vector::<T, W, N, A, B, CD>(step, def, unit_id, stride, i, ident, transposed)
        } else {
            strided_cells::<T, W, N, A, B, CD>(
                step, def, unit_id, stride, i, ident, transposed, keys,
            )
        };
        fragment[i] = vector;
    }
}

/// The physical row stride of the memory window `src`, of `rank` dimensions, a strided load
/// steps its rows by.
#[cube]
fn memory_row_stride(src: &Tile, #[comptime] rank: usize) -> u32 {
    match &src.kind() {
        TileKind::Memory(m) => m.row_stride_at(rank - 2),
        TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => {
            panic!("MmaData::load: a strided load reads a memory window")
        }
    }
}

/// [`load_strided`]'s register vector `i` of an `ident` fragment, read whole out of `step`, the
/// window's lines from the step's first cell, its rows `stride` cells apart.
#[cube]
fn strided_vector<T: Numeric, W: Size, N: Size, A: Numeric, B: Numeric, CD: Numeric>(
    step: &[Vector<T, W>],
    def: &MmaDefinition<A, B, CD>,
    unit_id: u32,
    stride: u32,
    #[comptime] i: usize,
    #[comptime] ident: MatrixIdent,
    #[comptime] transposed: bool,
) -> Vector<T, N> {
    let vector_size = def.vector_size(ident);
    let vectors = step.with_vector_size::<N>();
    let (row, col) = def.position_of_nth(unit_id, comptime!(i * vector_size) as u32, ident);
    vectors[(strided_cell(row, col, stride, transposed) / comptime!(vector_size as u32)) as usize]
}

/// [`load_strided`]'s register vector `i` of an `ident` fragment, read a cell at a time out of
/// `step`, its rows in the order `keys` reads them.
#[cube]
fn strided_cells<T: Numeric, W: Size, N: Size, A: Numeric, B: Numeric, CD: Numeric>(
    step: &[Vector<T, W>],
    def: &MmaDefinition<A, B, CD>,
    unit_id: u32,
    stride: u32,
    #[comptime] i: usize,
    #[comptime] ident: MatrixIdent,
    #[comptime] transposed: bool,
    #[comptime] keys: KeyOrder,
) -> Vector<T, N> {
    let vector_size = def.vector_size(ident);
    let mut vector = Vector::empty();
    let cells = step.with_vector_size::<Const<1>>();
    #[unroll]
    for e in 0..vector_size {
        let (row, col) =
            def.position_of_nth(unit_id, comptime!((i * vector_size + e) as u32), ident);
        let row = key_row(row, keys);
        vector.insert(
            e,
            cells[strided_cell(row, col, stride, transposed) as usize].extract(0usize),
        );
    }
    vector
}

/// The cell at `(row, col)` of a fragment in a window whose rows lie `stride` cells apart, counted
/// from the window's first cell: the window holds the fragment transposed where it is
/// `transposed`.
#[cube(harness)]
fn strided_cell(row: u32, col: u32, stride: u32, #[comptime] transposed: bool) -> u32 {
    let (line_row, cell) = window_cell(row, col, transposed);
    line_row * stride + cell
}

/// The row a `B` fragment reads for its cell at `row` under `keys`: the row itself, or, where its
/// `A` is a run of 8-bit accumulators ([`accumulators_as_a`]), the accumulator column the `A` holds
/// at that `k`. Each `A` vector there holds two accumulators' vectors side by side, so `k` within a
/// 16-wide half reads as `(unit's group) · 4 + (accumulator parity) · 2 + cell`, and the column is
/// `accumulator · 8 + group · 2 + cell`.
#[cube(harness)]
pub fn key_row(row: u32, #[comptime] keys: KeyOrder) -> u32 {
    match keys {
        KeyOrder::AsLaid => row,
        KeyOrder::AccumulatorRun => accumulator_run_row(row),
    }
}

/// [`key_row`] under [`KeyOrder::AccumulatorRun`].
#[cube]
fn accumulator_run_row(row: u32) -> u32 {
    let within = row % 16u32;
    (row - within) + ((within >> 1u32) & 1u32) * 8u32 + (within >> 2u32) * 2u32 + (within & 1u32)
}

/// Manual load: each unit reads its own cells of `src` through the matrix view, the window's
/// offset along `k` into a window deeper than one instruction.
#[cube]
fn load_manual<T: Numeric, W: Size, N: Size, A: Numeric, B: Numeric, CD: Numeric>(
    src: &Tile,
    fragment: &mut Array<Vector<T, N>>,
    def: &MmaDefinition<A, B, CD>,
    #[comptime] window: FragmentWindow,
    #[comptime] keys: KeyOrder,
) {
    let FragmentWindow {
        ident,
        layout,
        edges,
        ..
    } = window;
    let num_vectors = def.vectors_per_lane(ident);
    let vector_size = def.vector_size(ident);
    let vector_layout = def.vector_layout(ident);
    let unit_id = UNIT_POS_PLANE;
    let served = src.vector_size();
    let width = comptime!(served);
    // A window may cover fewer of the fragment's rows (an `A`) or columns (a `B`) than the
    // fragment does, a decode's rows staged as they are: the units on cells past it read zeros
    // rather than past its buffer.
    let (rows, cols) = comptime!(covered_edges(&src.placement().space, ident, edges));
    let short = comptime!((rows, cols) != edges);
    let transposed = comptime!(col_major(layout, "a manual fragment load"));
    // The window's edge along its lines must hold whole lines, or a line index rounds down.
    let line_edge = comptime!(line_edge(rows, cols, transposed));
    comptime!(assert!(
        line_edge.is_multiple_of(width),
        "MmaData::load: a {width}-wide line runs past the fragment's {line_edge}-cell edge along \
         it, which a manual fragment load cannot read from inside the line; serve the operand at \
         most {line_edge} wide"
    ));
    let view = window_view::<T, W>(src, rows, cols, transposed);
    // Rows read in a run's order are not consecutive: each cell is read on its own.
    let along_lines = comptime!(vector_layout == layout && keys == KeyOrder::AsLaid);
    // A window that serves its cells as they lie is read where they lie, at the register's width
    // or a lone cell; one that decodes them as it reads them (packed words, or values under
    // scales) has no cells to slice, and is read a line at a time, its cells picked out of it.
    let (quantized, packing) = (src.quantized(), src.packing());
    // So is a window the problem's edge cuts short: a read through the view is zero past it.
    let whole = view.reads_unmasked();
    let as_stored = comptime!(!quantized && packing == Packing::Plain && whole);
    comptime!(assert!(
        !along_lines || vector_size.is_multiple_of(width) || width.is_multiple_of(vector_size),
        "MmaData::load: a {vector_size}-cell register vector neither holds whole {width}-wide \
         lines nor sits inside one"
    ));

    // The cells the window covers, which a short window reads zeros past.
    let covered = comptime!(FragmentWindow {
        edges: (rows, cols),
        ..window
    });
    let read = comptime!(ManualRead {
        short,
        transposed,
        as_stored,
        keys,
        width,
    });

    #[unroll]
    for i in 0..num_vectors {
        let vector = if along_lines {
            manual_vector::<T, W, N, A, B, CD>(&view, def, unit_id, i, covered, read)
        } else {
            manual_cells::<T, W, N, A, B, CD>(&view, def, unit_id, i, covered, read)
        };
        fragment[i] = vector;
    }
}

/// [`load_manual`]'s register vector `i` of a fragment, lying along the lines of `covered`, the
/// cells the window covers: zeros where a short window does not cover its row or column, else
/// read out of `view` a line at a time.
#[cube]
fn manual_vector<T: Numeric, W: Size, N: Size, A: Numeric, B: Numeric, CD: Numeric>(
    view: &MatrixView<'_, Vector<T, W>>,
    def: &MmaDefinition<A, B, CD>,
    unit_id: u32,
    #[comptime] i: usize,
    #[comptime] covered: FragmentWindow,
    #[comptime] read: ManualRead,
) -> Vector<T, N> {
    let FragmentWindow {
        ident,
        edges: (rows, cols),
        k_offset,
        ..
    } = covered;
    let ManualRead {
        short,
        transposed,
        as_stored,
        width,
        ..
    } = read;
    let vector_size = def.vector_size(ident);
    let mut vector = Vector::empty();
    let (row, col) = def.position_of_nth(unit_id, comptime!(i * vector_size) as u32, ident);
    let (row, col) = along_k(row, col, ident, k_offset);
    let (line_row, cell) = window_cell(row, col, transposed);
    // A register vector lies along the lines, so its cells share the row or column a short window
    // cuts.
    let covered = !short || (row < comptime!(rows as u32) && col < comptime!(cols as u32));
    if !covered {
        zero_cells::<T, N>(&mut vector, vector_size);
    } else {
        vector =
            covered_vector::<T, W, N>(vector, view, line_row, cell, vector_size, as_stored, width);
    }
    vector
}

/// The edge of a `rows × cols` window that runs along its lines: its rows where it lies
/// `transposed`, its columns otherwise.
fn line_edge(rows: usize, cols: usize, transposed: bool) -> usize {
    if transposed { rows } else { cols }
}

/// Every cell of `vector`, `vector_size` long, zero.
#[cube]
fn zero_cells<T: Numeric, N: Size>(vector: &mut Vector<T, N>, #[comptime] vector_size: usize) {
    #[unroll]
    for e in 0..vector_size {
        vector.insert(e, T::from_int(0));
    }
}

/// `vector`, `vector_size` cells from `cell` of line-row `line_row` of `view`, read as the window
/// serves them: picked out of a wider line where it decodes them, sliced out of it at the
/// register's width where they lie as stored, or read a line at a time where the vector is wider.
#[cube]
fn covered_vector<T: Numeric, W: Size, N: Size>(
    vector: Vector<T, N>,
    view: &MatrixView<'_, Vector<T, W>>,
    line_row: u32,
    cell: u32,
    #[comptime] vector_size: usize,
    #[comptime] as_stored: bool,
    #[comptime] width: usize,
) -> Vector<T, N> {
    if width > vector_size {
        inside_line_vector::<T, W, N>(vector, view, line_row, cell, vector_size, as_stored, width)
    } else {
        lined_vector::<T, W, N>(vector, view, line_row, cell, vector_size, width)
    }
}

/// [`covered_vector`] inside the one line that holds it: sliced out of it where its cells lie
/// `as_stored`, picked out of it otherwise.
#[cube]
fn inside_line_vector<T: Numeric, W: Size, N: Size>(
    vector: Vector<T, N>,
    view: &MatrixView<'_, Vector<T, W>>,
    line_row: u32,
    cell: u32,
    #[comptime] vector_size: usize,
    #[comptime] as_stored: bool,
    #[comptime] width: usize,
) -> Vector<T, N> {
    if as_stored {
        sliced_vector::<T, W, N>(view, line_row, cell, vector_size, width)
    } else {
        picked_vector::<T, W, N>(vector, view, line_row, cell, vector_size, width)
    }
}

/// [`covered_vector`] picked out of the one line that holds it: a register vector starts at a
/// multiple of its size, so it stays within the line.
#[cube]
fn picked_vector<T: Numeric, W: Size, N: Size>(
    vector: Vector<T, N>,
    view: &MatrixView<'_, Vector<T, W>>,
    line_row: u32,
    cell: u32,
    #[comptime] vector_size: usize,
    #[comptime] width: usize,
) -> Vector<T, N> {
    let mut vector = vector;
    let line = view.read((line_row, cell / comptime!(width as u32)));
    let start = cell % comptime!(width as u32);
    // R24 spike: cells narrower than a word, the line and the vector whole words, are picked a
    // word at a time: one select a word, where a cell at a time takes each byte apart and puts it
    // back. The element is read at expansion, as `load_fragment` reads it.
    let values = elem_type_of::<T>();
    let value_bits = comptime!(values.size_bits());
    let by_words = comptime!(
        value_bits < 32
            && (width * value_bits).is_multiple_of(32)
            && (vector_size * value_bits).is_multiple_of(32)
    );
    if by_words {
        vector = picked_words::<T, W, N>(line, start, vector_size, width, value_bits);
    } else {
        #[unroll]
        for e in 0..vector_size {
            vector.insert(e, line.extract_dynamic((start + e as u32).cast::<usize>()));
        }
    }
    vector
}

/// R24 spike: [`picked_vector`]'s `vector_size` cells from `start` of `line`, picked as the words
/// that hold them.
#[cube]
fn picked_words<T: Numeric, W: Size, N: Size>(
    line: Vector<T, W>,
    start: u32,
    #[comptime] vector_size: usize,
    #[comptime] width: usize,
    #[comptime] value_bits: usize,
) -> Vector<T, N> {
    let size!(LW) = comptime!(width * value_bits / 32);
    let size!(VW) = comptime!(vector_size * value_bits / 32);
    let words = Vector::<u32, LW>::reinterpret(line);
    let first = start / comptime!((32 / value_bits) as u32);
    let mut picked = Vector::<u32, VW>::empty();
    #[unroll]
    for w in 0..comptime!(vector_size * value_bits / 32) {
        picked.insert(w, words.extract_dynamic((first + w as u32).cast::<usize>()));
    }
    Vector::<T, N>::reinterpret(picked)
}

/// [`covered_vector`] read whole at the register's width: a register vector starts at a multiple
/// of its size, so it stays within the line, which holds it whole, one load at the unit's offset.
/// Picking its cells out of the whole line instead indexes the line's cells by the unit, which a
/// register vector cannot be, and lowers to a store of the line to local memory and a load of
/// every cell back.
#[cube]
fn sliced_vector<T: Numeric, W: Size, N: Size>(
    view: &MatrixView<'_, Vector<T, W>>,
    line_row: u32,
    cell: u32,
    #[comptime] vector_size: usize,
    #[comptime] width: usize,
) -> Vector<T, N> {
    let line = view
        .line_slice(
            (line_row, cell / comptime!(width as u32)),
            (1u32.runtime(), 1u32.runtime()),
        )
        .with_vector_size::<N>();
    line[((cell % comptime!(width as u32)) / comptime!(vector_size as u32)) as usize]
}

/// [`covered_vector`] wider than a line, read a line at a time.
#[cube]
fn lined_vector<T: Numeric, W: Size, N: Size>(
    vector: Vector<T, N>,
    view: &MatrixView<'_, Vector<T, W>>,
    line_row: u32,
    cell: u32,
    #[comptime] vector_size: usize,
    #[comptime] width: usize,
) -> Vector<T, N> {
    let mut vector = vector;
    #[unroll]
    for l in 0..vector_size / width {
        let line = view.read((
            line_row,
            cell / comptime!(width as u32) + comptime!(l as u32),
        ));
        #[unroll]
        for e in 0..width {
            vector.insert(l * width + e, line.extract(e));
        }
    }
    vector
}

/// [`load_manual`]'s register vector `i` of a fragment, read a cell at a time out of `covered`,
/// the cells the window covers: zero where a short window does not cover a cell.
#[cube]
fn manual_cells<T: Numeric, W: Size, N: Size, A: Numeric, B: Numeric, CD: Numeric>(
    view: &MatrixView<'_, Vector<T, W>>,
    def: &MmaDefinition<A, B, CD>,
    unit_id: u32,
    #[comptime] i: usize,
    #[comptime] covered: FragmentWindow,
    #[comptime] read: ManualRead,
) -> Vector<T, N> {
    let FragmentWindow {
        ident,
        edges: (rows, cols),
        k_offset,
        ..
    } = covered;
    let ManualRead {
        short,
        transposed,
        as_stored,
        keys,
        width,
    } = read;
    let vector_size = def.vector_size(ident);
    let mut vector = Vector::empty();
    #[unroll]
    for e in 0..vector_size {
        let elem_idx = i * vector_size + e;
        let (row, col) = def.position_of_nth(unit_id, elem_idx as u32, ident);
        let (row, col) = along_k(key_row(row, keys), col, ident, k_offset);
        let (line_row, cell) = window_cell(row, col, transposed);
        vector.insert(e, T::from_int(0));
        let covered = !short || (row < comptime!(rows as u32) && col < comptime!(cols as u32));
        if covered {
            vector.insert(
                e,
                covered_cell::<T, W>(view, line_row, cell, as_stored, width),
            );
        }
    }
    vector
}

/// The cell at `cell` of line-row `line_row` of `view`: picked out of its line where the window
/// decodes it, else read alone, at its offset in its line, rather than picked out of the whole
/// line by the unit's index, which lowers through local memory.
#[cube]
fn covered_cell<T: Numeric, W: Size>(
    view: &MatrixView<'_, Vector<T, W>>,
    line_row: u32,
    cell: u32,
    #[comptime] as_stored: bool,
    #[comptime] width: usize,
) -> T {
    if as_stored {
        cell_alone::<T, W>(view, line_row, cell, width)
    } else {
        view.read((line_row, cell / comptime!(width as u32)))
            .extract_dynamic((cell % comptime!(width as u32)).cast::<usize>())
    }
}

/// [`covered_cell`] read alone, at its offset in its line.
#[cube]
fn cell_alone<T: Numeric, W: Size>(
    view: &MatrixView<'_, Vector<T, W>>,
    line_row: u32,
    cell: u32,
    #[comptime] width: usize,
) -> T {
    let cells = view
        .line_slice(
            (line_row, cell / comptime!(width as u32)),
            (1u32.runtime(), 1u32.runtime()),
        )
        .with_vector_size::<Const<1>>();
    cells[(cell % comptime!(width as u32)) as usize].extract(0usize)
}

/// The `rows x cols` of a fragment's `edges` that `space`, the window it loads from, covers: all
/// of them, or, where the window is shorter than the fragment off `k`, the rows of an `A` or the
/// columns of a `B` it has.
fn covered_edges(space: &Space, ident: MatrixIdent, edges: (usize, usize)) -> (usize, usize) {
    let cells: usize = space
        .dimensions()
        .map(|dimension| space.extent(dimension))
        .product();
    let (rows, cols) = edges;
    match ident {
        MatrixIdent::A if cells.is_multiple_of(cols) && cells / cols < rows => (cells / cols, cols),
        MatrixIdent::B if cells.is_multiple_of(rows) && cells / rows < cols => (rows, cells / rows),
        MatrixIdent::A | MatrixIdent::B | MatrixIdent::Accumulator => edges,
    }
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

/// A run of accumulators along `k`, `accs`, regrouped as the `A` operand of an `m × n × k`
/// contraction, each of them `m` high and an equal share of `k` wide: for 16-bit operands the
/// manual-mma layouts put an accumulator's cell `e` where the operand's cell `e` of the same
/// columns is, and the operand holds its columns' shares one after another, so a product
/// contracting its own output reads it without moving a cell between units, whatever widths the
/// two group their cells in (RDNA4 holds an accumulator's row a cell a vector, its `A` the same
/// row in one vector). A run of one is an accumulator as deep as it is wide; a longer run is
/// what lets the product contract on an instruction deeper than the accumulators are wide.
///
/// An 8-bit `A` holds twice an accumulator vector's cells in each of its vectors, along one row
/// as the accumulator's are: each holds two accumulators' vectors of the same row side by side,
/// so no cell moves between units, but the columns it holds at each `k` are not the instruction's.
/// The `B` it is contracted with reads its rows in that order ([`KeyOrder::AccumulatorRun`]). A
/// wider operand's `A` lays its cells otherwise (a `tf32` one along the columns first), and is
/// refused.
///
/// Where each half of the plane holds a row's columns of one parity and the `A` the whole row in
/// both ([`AccumulatorAsA::HalvesByParity`], RDNA3), each lane takes the other parity's cells from
/// the lane half a plane away, one exchange a cell.
///
/// The `A` lies row-major, as the accumulators hold their rows, whatever layout `spec` states.
///
/// # Assumptions
///
/// - The target reads an accumulator as the next product's `A` in registers
///   ([`MmaProperties::accumulator_as_a`](cubecl::ir::MmaProperties::accumulator_as_a) is
///   `Some`).
/// - Each accumulator is one instruction deep: `spec`'s `k` is its instruction's depth.
#[cube]
pub fn accumulators_as_a<L: Numeric>(
    accs: &Sequence<PlaneTile>,
    #[comptime] spec: MmaFragmentSpec,
) -> MmaData {
    let target = comptime::target_properties().comptime();
    match target.mma.accumulator_as_a() {
        Some(AccumulatorAsA::HalvesByParity) => {
            accumulators_across_halves_as_a::<L>(accs, spec, target.mma.const_plane_lane_count)
        }
        Some(AccumulatorAsA::AsHeld) => accumulators_held_as_a::<L>(accs, spec),
        None => panic!(
            "accumulators_as_a: the target should read an accumulator as the A operand in registers"
        ),
    }
}

/// Accumulator `j` of `accs`, the registers [`accumulators_as_a`] rereads.
#[cube]
fn accumulator_at<L: Numeric>(
    accs: &Sequence<PlaneTile>,
    #[comptime] j: usize,
) -> &Array<Vector<L, NA>> {
    match accs.index(j) {
        PlaneTile::Mma(data) => match &data.fragment {
            MmaFragment::Acc(acc) => acc.at::<L>(),
            MmaFragment::Lhs(_)
            | MmaFragment::Rhs(_)
            | MmaFragment::LhsBlockScaled(..)
            | MmaFragment::RhsBlockScaled(..) => {
                panic!("accumulators_as_a: only an accumulator is reread as the A operand")
            }
        },
        PlaneTile::Cmma(_) | PlaneTile::Registers(_) | PlaneTile::Wgmma(_) => {
            panic!("accumulators_as_a: only a manual-mma accumulator is reread as an operand")
        }
    }
}

/// [`accumulators_as_a`] where a lane holds its accumulators' cells as it holds them of the `A`.
#[cube]
fn accumulators_held_as_a<L: Numeric>(
    accs: &Sequence<PlaneTile>,
    #[comptime] spec: MmaFragmentSpec,
) -> MmaData {
    let MmaShape { m, n, k } = spec.shape;
    let depth = instruction_depth::<L>(spec.shape);
    comptime!(assert!(
        depth == k,
        "accumulators_as_a: accumulators read as the A operand are one instruction deep; a \
         {k}-deep contraction of them would hold `k` in lane runs, which their cells do not lie in"
    ));
    let count = comptime!(accs.len());
    comptime!(assert!(
        k.is_multiple_of(count),
        "accumulators_as_a: {count} accumulators share the {k} columns of the A operand unevenly"
    ));
    let width = k / count;
    let acc_def = MmaDefinition::<L, L, L>::new(m, width, width);
    let a_def = MmaDefinition::<L, L, L>::new(m, n, k);
    register_lhs_size::<L>(&a_def);
    let acc_regs = acc_def.vectors_per_lane(MatrixIdent::Accumulator);
    let acc_width = acc_def.vector_size(MatrixIdent::Accumulator);
    let a_regs = a_def.vectors_per_lane(MatrixIdent::A);
    let a_width = a_def.vector_size(MatrixIdent::A);
    let bytes = L::size().comptime();
    let order = comptime!(KeyOrder::rereading(
        bytes,
        LaneVectors {
            width: acc_width,
            count: acc_regs
        },
        LaneVectors {
            width: a_width,
            count: a_regs
        },
    ));
    comptime!(assert!(
        order.is_some(),
        "accumulators_as_a: a {bytes}-byte A of {a_regs} vectors of {a_width} lays its cells \
         otherwise than accumulators of {acc_regs} vectors of {acc_width}"
    ));
    // Accumulator vectors one `A` vector holds side by side, on the same row.
    let side_by_side = comptime!(a_width / acc_width);
    let acc_cells = comptime!(acc_regs * acc_width);
    comptime!(assert!(
        count * acc_cells == a_regs * a_width,
        "accumulators_as_a: {count} accumulators of {m}x{width} hold {} cells a unit, and the A \
         operand of an {m}x{n}x{k} contraction {}",
        count * acc_cells,
        a_regs * a_width
    ));
    let mut registers = Array::<Vector<L, NL>>::new(a_regs);
    #[unroll]
    for j in 0..count {
        let acc = accumulator_at::<L>(accs, j);
        #[unroll]
        for i in 0..acc_regs {
            #[unroll]
            for e in 0..acc_width {
                let (register, slot) = comptime!(match order {
                    Some(KeyOrder::AsLaid) =>
                        register_slot((j * acc_regs + i) * acc_width + e, a_width),
                    _ => (
                        i + acc_regs * (j / side_by_side),
                        acc_width * (j % side_by_side) + e,
                    ),
                });
                let mut vector = registers[register];
                vector.insert(slot, acc[i].extract(e));
                registers[register] = vector;
            }
        }
    }
    MmaData {
        fragment: MmaFragment::new_Lhs(Raw::<Registers<NL>>::of::<L>(registers)),
        spec: comptime!(MmaFragmentSpec {
            layout: MatrixLayout::RowMajor,
            ..spec
        }),
    }
}

/// [`accumulators_as_a`] across the halves of a plane of `lanes` lanes: the `n`th cell of
/// accumulator `j` a lane holds is its row's column `2n` in the first half and `2n + 1` in the
/// second, which is the `A`'s cell `j · width + 2n` or `+ 1`; each lane sends its cell to the lane
/// half a plane away and keeps the one it gets for the other parity.
#[cube]
fn accumulators_across_halves_as_a<L: Numeric>(
    accs: &Sequence<PlaneTile>,
    #[comptime] spec: MmaFragmentSpec,
    #[comptime] lanes: u32,
) -> MmaData {
    let MmaShape { m, n, k } = spec.shape;
    let depth = instruction_depth::<L>(spec.shape);
    comptime!(assert!(
        depth == k,
        "accumulators_as_a: accumulators read as the A operand are one instruction deep; a \
         {k}-deep contraction of them would hold `k` in lane runs, which their cells do not lie in"
    ));
    let count = comptime!(accs.len());
    comptime!(assert!(
        k.is_multiple_of(count),
        "accumulators_as_a: {count} accumulators share the {k} columns of the A operand unevenly"
    ));
    let width = k / count;
    let acc_def = MmaDefinition::<L, L, L>::new(m, width, width);
    let a_def = MmaDefinition::<L, L, L>::new(m, n, k);
    register_lhs_size::<L>(&a_def);
    let acc_regs = acc_def.vectors_per_lane(MatrixIdent::Accumulator);
    let acc_width = acc_def.vector_size(MatrixIdent::Accumulator);
    let a_regs = a_def.vectors_per_lane(MatrixIdent::A);
    let a_width = a_def.vector_size(MatrixIdent::A);
    let acc_cells = comptime!(acc_regs * acc_width);
    comptime!(assert!(
        2 * acc_cells == width && count * width == a_regs * a_width,
        "accumulators_as_a: {count} accumulators of {m}x{width} hold {acc_cells} cells a lane, \
         half of each row, and the A operand of an {m}x{n}x{k} contraction {}",
        a_regs * a_width
    ));
    let half = lanes / 2;
    let second_half = UNIT_POS_PLANE >= half;
    let mut registers = Array::<Vector<L, NL>>::new(a_regs);
    #[unroll]
    for j in 0..count {
        let acc = accumulator_at::<L>(accs, j);
        #[unroll]
        for i in 0..acc_regs {
            #[unroll]
            for e in 0..acc_width {
                let held = acc[i].extract(e);
                let sent = plane_shuffle_xor(held, half);
                let even = select(second_half, sent, held);
                let odd = select(second_half, held, sent);
                let column = comptime!(even_column_across_halves(j, width, i * acc_width + e));
                let (register, slot) = comptime!(register_slot(column, a_width));
                let mut vector = registers[register];
                vector.insert(slot, even);
                registers[register] = vector;
                let (register, slot) = comptime!(register_slot(column + 1, a_width));
                let mut vector = registers[register];
                vector.insert(slot, odd);
                registers[register] = vector;
            }
        }
    }
    MmaData {
        fragment: MmaFragment::new_Lhs(Raw::<Registers<NL>>::of::<L>(registers)),
        spec: comptime!(MmaFragmentSpec {
            layout: MatrixLayout::RowMajor,
            ..spec
        }),
    }
}

/// `acc += lhs · rhs` over three role fragments via `MmaDefinition::execute`: one instruction,
/// or, where the fragments are deeper than it, each of theirs in turn ([`lane_runs`]).
#[cube]
pub fn mma_execute<L: Numeric, R: Numeric, A: Numeric>(
    lhs: &Array<Vector<L, NL>>,
    rhs: &Array<Vector<R, NR>>,
    acc: &mut Array<Vector<A, NA>>,
    #[comptime] shape: MmaShape,
) {
    let depth = instruction_depth::<L>(shape);
    if comptime!(depth < shape.k) {
        mma_execute_steps::<L, R, A>(lhs, rhs, acc, shape, depth);
    } else {
        mma_execute_once::<L, R, A>(lhs, rhs, acc, shape);
    }
}

/// [`mma_execute`] of fragments deeper than their `depth`-deep instruction, each of its steps in
/// turn.
#[cube]
fn mma_execute_steps<L: Numeric, R: Numeric, A: Numeric>(
    lhs: &Array<Vector<L, NL>>,
    rhs: &Array<Vector<R, NR>>,
    acc: &mut Array<Vector<A, NA>>,
    #[comptime] shape: MmaShape,
    #[comptime] depth: usize,
) {
    let MmaShape { m, n, k } = shape;
    let def = MmaDefinition::<L, R, A>::new(m, n, depth);
    mma_execute_lane_runs::<L, R, A>(&def, lhs, rhs, acc, k / depth);
}

/// [`mma_execute`] of fragments one instruction deep.
#[cube]
fn mma_execute_once<L: Numeric, R: Numeric, A: Numeric>(
    lhs: &Array<Vector<L, NL>>,
    rhs: &Array<Vector<R, NR>>,
    acc: &mut Array<Vector<A, NA>>,
    #[comptime] shape: MmaShape,
) {
    let MmaShape { m, n, k } = shape;
    let def = MmaDefinition::<L, R, A>::new(m, n, k);
    let out = def.execute(lhs, rhs, &*acc);
    let num = def.vectors_per_lane(MatrixIdent::Accumulator);
    #[unroll]
    for i in 0..num {
        acc[i] = out[i];
    }
}

/// The column of the `A` that the first half of the plane's `cell` of accumulator `accumulator`
/// lands in, each accumulator `width` columns wide and each half holding every other column of a
/// row: the second half's same cell lands a column after it.
fn even_column_across_halves(accumulator: usize, width: usize, cell: usize) -> usize {
    accumulator * width + 2 * cell
}

/// The register and slot of an `A` vector `a_width` long that the operand's `cell` lands in.
fn register_slot(cell: usize, a_width: usize) -> (usize, usize) {
    (cell / a_width, cell % a_width)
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

/// [`MmaData::load_cast_window`]'s run of `vector_size` cells of `R` from `cell` of row `row` of
/// `view`, `run` cells a line, cast into `vector`.
#[cube]
fn read_cast_run<T: Numeric, R: Numeric, W: Size>(
    vector: Vector<T, NL>,
    view: &MatrixView<'_, Vector<R, W>>,
    row: u32,
    col: u32,
    #[comptime] vector_size: usize,
    #[comptime] run: usize,
    #[comptime] width: usize,
) -> Vector<T, NL> {
    let mut vector = vector;
    #[unroll]
    for l in 0..vector_size / run {
        let cell = col + comptime!((l * run) as u32);
        let line = view.read((row, cell / comptime!(width as u32)));
        let start = cell % comptime!(width as u32);
        #[unroll]
        for e in 0..run {
            let value = run_cell(line, start, e, run, width);
            vector.insert(l * run + e, T::cast_from(value));
        }
    }
    vector
}

/// Cell `e` of a run starting at cell `start` of `line`, `width` cells wide, `run` cells a line.
#[cube]
fn run_cell<R: Numeric, W: Size>(
    line: Vector<R, W>,
    start: u32,
    #[comptime] e: usize,
    #[comptime] run: usize,
    #[comptime] width: usize,
) -> R {
    if width > run {
        line.extract_dynamic((start + e as u32).cast::<usize>())
    } else {
        line.extract(e)
    }
}

impl MmaDataExpand {
    /// The instruction's `m`, readable as the kernel expands.
    pub fn m(&self) -> usize {
        self.spec.shape.m
    }

    /// The instruction's `n`, readable as the kernel expands.
    pub fn n(&self) -> usize {
        self.spec.shape.n
    }

    /// The fragment's depth along `k`, readable as the kernel expands.
    pub fn k(&self) -> usize {
        self.spec.shape.k
    }

    /// How the fragment's cells travel, readable as the kernel expands.
    pub fn io(&self) -> MmaIo {
        self.spec.io
    }

    /// The form of the instruction's operands, readable as the kernel expands.
    pub fn operands(&self) -> MmaOperands {
        self.spec.operands
    }

    /// What this fragment is beside its role and its registers, readable as the kernel expands.
    pub fn spec(&self) -> MmaFragmentSpec {
        self.spec
    }

    /// The instruction this fragment contracts through, readable as the kernel expands.
    pub fn instruction(&self) -> Instruction {
        Instruction::Mma {
            io: self.spec.io,
            operands: self.spec.operands,
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{CoordinatePart, ElementIndex};
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    /// The `16 × 16` cells of the reread test, a side of the accumulator and of its `A`.
    const SIDE: usize = 16;

    /// Each unit's cells of the `A` that an accumulator of `SIDE × SIDE` `f16` cells is reread as,
    /// written as `(value, row, col)` triples, the accumulator's cell at `(row, col)` holding
    /// `SIDE · row + col`.
    #[cube(launch_unchecked)]
    fn reread_cells(out: &mut [f32]) {
        let spec = comptime!(MmaFragmentSpec {
            shape: MmaShape {
                m: SIDE,
                n: SIDE,
                k: SIDE,
            },
            layout: MatrixLayout::RowMajor,
            io: MmaIo::default(),
            operands: MmaOperands::Plain,
        });
        let def = MmaDefinition::<half::f16, half::f16, half::f16>::new(SIDE, SIDE, SIDE);
        register_acc_size::<half::f16>(&def);
        let acc_regs = def.vectors_per_lane(MatrixIdent::Accumulator);
        let acc_width = def.vector_size(MatrixIdent::Accumulator);
        let mut cells = Array::<Vector<half::f16, NA>>::new(acc_regs);
        #[unroll]
        for i in 0..acc_regs {
            let mut vector = Vector::<half::f16, NA>::empty();
            #[unroll]
            for e in 0..acc_width {
                let nth = comptime!((i * acc_width + e) as u32);
                let (row, col) = def.position_of_nth(UNIT_POS_PLANE, nth, MatrixIdent::Accumulator);
                vector.insert(e, half::f16::cast_from(row * comptime!(SIDE as u32) + col));
            }
            cells[i] = vector;
        }
        let mut run = Sequence::<PlaneTile>::new();
        run.push(PlaneTile::new_Mma(MmaData {
            fragment: MmaFragment::new_Acc(Raw::<Registers<NA>>::of::<half::f16>(cells)),
            spec,
        }));
        let a = accumulators_as_a::<half::f16>(&run, spec);
        let a_regs = def.vectors_per_lane(MatrixIdent::A);
        let a_width = def.vector_size(MatrixIdent::A);
        let a_cells = comptime!(a_regs * a_width);
        match &a.fragment {
            MmaFragment::Lhs(raw) => {
                let registers = raw.at::<half::f16>();
                #[unroll]
                for i in 0..a_regs {
                    #[unroll]
                    for e in 0..a_width {
                        let nth = comptime!(i * a_width + e);
                        let (row, col) =
                            def.position_of_nth(UNIT_POS_PLANE, nth as u32, MatrixIdent::A);
                        let at = (UNIT_POS_PLANE as usize * a_cells + nth) * 3;
                        out[at] = f32::cast_from(registers[i].extract(e));
                        out[at + 1] = f32::cast_from(row);
                        out[at + 2] = f32::cast_from(col);
                    }
                }
            }
            MmaFragment::Acc(_)
            | MmaFragment::Rhs(_)
            | MmaFragment::LhsBlockScaled(..)
            | MmaFragment::RhsBlockScaled(..) => {
                panic!("reread_cells: an accumulator should be reread as an A fragment")
            }
        }
    }

    /// Every cell of the `A` an accumulator is reread as holds the accumulator's cell at the same
    /// row and column, on a device that contracts `16 × 16 × 16` `f16` sums in the manual mma and
    /// reads its accumulator as the next `A` in registers: as it lies, or across the halves of
    /// the plane on RDNA3. Elsewhere there is nothing to reread, and the test says so.
    #[test]
    fn an_accumulator_reread_as_a_holds_its_cells_where_a_does() {
        use cubecl::ir::FloatKind;
        use cubecl::ir::features::MmaConfig;

        let client = cubecl_runtime::test_device().client();
        let f16 = ElemType::Float(FloatKind::F16);
        let offered = client.features().matmul.mma.contains(&MmaConfig {
            a_type: f16,
            b_type: f16,
            cd_type: f16,
            m: SIDE as u32,
            n: SIDE as u32,
            k: SIDE as u32,
        });
        let mma = &client.target_properties().mma;
        if !offered || mma.accumulator_as_a().is_none() {
            std::eprintln!(
                "skipped: the device rereads no 16x16x16 f16 manual-mma accumulator as an A"
            );
            return;
        }
        let lanes = mma.const_plane_lane_count as usize;
        let a_cells = mma.elems_per_lane(MatrixIdent::A, SIDE * SIDE);
        let count = lanes * a_cells * 3;
        let output = client.empty(count * size_of::<f32>());
        unsafe {
            reread_cells::launch_unchecked(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(lanes as u32),
                BufferArg::from_raw_parts(output.clone(), count),
            );
        }
        let got = f32::from_bytes(&client.read_one_unchecked(output)).to_vec();
        for (lane, cells) in got.chunks(a_cells * 3).enumerate() {
            for (nth, cell) in cells.chunks(3).enumerate() {
                let (value, row, col) = (cell[0], cell[1], cell[2]);
                assert_eq!(
                    value,
                    row * SIDE as f32 + col,
                    "lane {lane}, A cell {nth} at ({row}, {col})"
                );
            }
        }
    }

    /// Across the halves of a plane, an accumulator's cell `n` is its row's column `2n`, after the
    /// columns of the accumulators before it.
    #[test]
    fn a_cell_across_halves_lands_at_twice_its_place_in_its_accumulator() {
        let columns: Vec<usize> = (0..8)
            .map(|cell| even_column_across_halves(0, 16, cell))
            .collect();
        assert_eq!(columns, [0, 2, 4, 6, 8, 10, 12, 14]);
        assert_eq!(even_column_across_halves(1, 8, 3), 14);
    }

    /// Read as laid, a `B` reads each row where it lies.
    #[test]
    fn rows_read_as_laid_are_the_rows_themselves() {
        for row in [0u32, 5, 37] {
            assert_eq!(key_row::harness::<TestRuntime>(row, KeyOrder::AsLaid), row);
        }
    }

    /// Under a run of 8-bit accumulators, each `k` of a 16-wide half reads the accumulator column
    /// the `A` holds there: `k = group · 4 + parity · 2 + cell` reads `parity · 8 + group · 2 +
    /// cell`.
    #[test]
    fn a_run_of_accumulators_reads_the_column_its_a_holds() {
        let want = [0u32, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15];
        let got: Vec<u32> = (0..16u32)
            .map(|row| key_row::harness::<TestRuntime>(row, KeyOrder::AccumulatorRun))
            .collect();
        assert_eq!(got, want);
    }

    /// Past the first half, a run's rows keep their half's base.
    #[test]
    fn a_run_of_accumulators_keeps_the_half_it_reads_in() {
        assert_eq!(
            key_row::harness::<TestRuntime>(18, KeyOrder::AccumulatorRun),
            24
        );
    }

    /// A cell lies its row's stride on from the window's first cell, then its column on.
    #[test]
    fn a_strided_cell_lies_rows_of_stride_then_its_column_on() {
        assert_eq!(strided_cell::harness::<TestRuntime>(2, 3, 16, false), 35);
    }

    /// In a window holding the fragment transposed, the cell's column counts the window's rows.
    #[test]
    fn a_transposed_strided_cell_steps_rows_by_its_column() {
        assert_eq!(strided_cell::harness::<TestRuntime>(2, 3, 16, true), 50);
    }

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
}
