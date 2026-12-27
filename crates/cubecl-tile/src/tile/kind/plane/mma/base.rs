//! The manual-mma encoding of a plane tile ([`MmaData`]) and its fragment↔memory transports.

use crate::algebra::constant::{Integer, IntegerExpand};
use crate::tile::kind::base::TileKindExpand;
use crate::tile::kind::plane::mma::lane_runs::{
    instruction_depth, lane_run_steps, load_lane_runs, loads_one_deep_run, mma_execute_lane_runs,
};
use crate::tile::kind::plane::mma::steps::load_in_steps;
use cubecl::{
    cmma::{LdMatrixForm, MatrixIdent, MatrixLayout, MmaDefinition},
    prelude::*,
};

use super::block_scaled::*;
use super::drain::MmaDrainer;
use super::slices::MmaSlicer;
use super::widths::*;
use crate::algebra::monoid::Monoid;
use crate::operand::boundary::Boundary;
use crate::operand::copy_engine::{CopyEngine, MemoryKind, MoveDestination, MoveFill, MoveSource};
use crate::operand::packing::Packing;
use crate::ops::matmul::instruction::{Instruction, MmaOperands, MmaShape};
use crate::ops::matmul::leaf::mma as mma_leaf;
use crate::ops::matmul::mma_io::{KeyOrder, LoadMethod, MmaIo};
use crate::space::base::Space;
use crate::stage::pipeline::pipelining::FragmentLoads;
use crate::tile::base::Tile;
use crate::tile::cell_scales::CellScales;
use crate::tile::kind::base::TileKind;
use crate::tile::kind::memory::base::Memory;
use crate::tile::kind::memory::view::matrix::MatrixView;
use crate::tile::kind::plane::load_matrix::{
    LDMATRIX_ROW_BYTES, PairAxis, along_k, col_major, load_ldmatrix, load_ldmatrix_b8_pair,
    load_ldmatrix_pair, window_cell, window_view,
};
use crate::tile::kind::procedural::kind::Procedural;
use crate::tile::kind::raw::{Raw, Registers};
use crate::tile::slices::Broadcast;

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
    /// accumulators its left factor holds ([`plane_tile_mma`](crate::ops::matmul::base::plane_tile_mma)), its fragments loaded out of
    /// shared memory as `fragments` says.
    pub fn mma<A: Numeric, L: Numeric, R: Numeric>(
        &mut self,
        lhs: &Tile,
        rhs: &Tile,
        #[comptime] k: usize,
        #[comptime] fragments: FragmentLoads,
        #[comptime] load: DeepLoad,
    ) {
        mma_leaf::mma::<A, L, R>(self, lhs, rhs, k, fragments, load)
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

    /// [`MmaDrainer::scale`] on this accumulator fragment.
    pub fn scale<T: Numeric>(
        &mut self,
        scales: &mut CellScales,
        #[comptime] origin: (usize, usize),
    ) {
        let mut drainer = self.drainer();
        drainer.scale::<T>(scales, origin)
    }

    /// [`MmaDrainer::add_scaled`] on this accumulator fragment.
    pub fn add_scaled<T: Numeric>(
        &mut self,
        partial: &MmaData,
        scales: &mut CellScales,
        #[comptime] origin: (usize, usize),
    ) {
        let mut drainer = self.drainer();
        let partial = partial.drainer();
        drainer.add_scaled::<T>(&partial, scales, origin)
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
    /// matrices one reads. A row-major 8-bit `B` pairs only along its columns.
    pub fn pairs_from<T: Numeric>(
        &self,
        src: &Tile,
        #[comptime] along: PairAxis,
    ) -> comptime_type!(bool) {
        let io = comptime!(self.spec.io);
        let steps = lane_run_steps::<T>(comptime!(self.spec.shape));
        let rhs = match &self.fragment {
            MmaFragment::Rhs(_) => comptime!(true),
            MmaFragment::Lhs(_)
            | MmaFragment::Acc(_)
            | MmaFragment::LhsBlockScaled(..)
            | MmaFragment::RhsBlockScaled(..) => comptime!(false),
        };
        if comptime!(!rhs || steps != 1 || io.load_method(MatrixIdent::B) != LoadMethod::LoadMatrix)
        {
            comptime!(false)
        } else {
            rhs_pairs_from::<T>(src, comptime!(self.spec), along)
        }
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
        let transposing_8 = comptime!(bytes == 1 && layout == MatrixLayout::RowMajor);
        comptime!(assert!(
            !transposing_8 || along == PairAxis::Cols,
            "MmaData::load_pair_window: transposing 8-bit `B`s pair along their columns"
        ));
        if transposing_8 {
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

    /// [`MmaDrainer::drain_cast_window`] on this accumulator fragment.
    pub fn store_cast_window<T: Numeric, Out: Numeric>(
        &self,
        mem: &mut Memory,
        #[comptime] space: &Space,
    ) {
        self.drainer().drain_cast_window::<T, Out>(mem, space)
    }

    /// [`MmaSlicer::slice_rows`] on this accumulator fragment.
    pub fn rows_per_unit<E: Numeric>(&self) -> comptime_type!(usize) {
        self.slicer().slice_rows::<E>()
    }

    /// [`MmaSlicer::scale_add_along`] on this accumulator fragment.
    pub fn scale_add_along<E: Numeric>(
        &mut self,
        scale: E,
        bias: &Procedural,
        #[comptime] space: &Space,
        #[comptime] origin: (usize, usize),
    ) {
        let mut slicer = self.slicer();
        slicer.scale_add_along::<E>(scale, bias, space, origin)
    }

    /// [`MmaSlicer::mul_exp_along`] on this accumulator fragment.
    pub fn mul_exp_along<E: Float>(
        &mut self,
        bias: &Procedural,
        #[comptime] space: &Space,
        #[comptime] origin: (usize, usize),
    ) {
        let mut slicer = self.slicer();
        slicer.mul_exp_along::<E>(bias, space, origin)
    }

    /// [`MmaSlicer::probabilities_along`] on this accumulator fragment.
    pub fn probabilities_along<E: Float>(
        &mut self,
        scale: E,
        bias: &Procedural,
        logsumexp: &Memory,
        #[comptime] space: &Space,
        #[comptime] broadcast: Broadcast,
        #[comptime] origin: (usize, usize),
    ) {
        let mut slicer = self.slicer();
        slicer.probabilities_along::<E>(scale, bias, logsumexp, space, broadcast, origin)
    }

    /// [`MmaSlicer::softmax_gradient_along`] on this accumulator fragment and `probabilities`.
    pub fn softmax_gradient_along<E: Float>(
        &mut self,
        probabilities: &MmaData,
        delta: &Memory,
        #[comptime] broadcast: Broadcast,
        #[comptime] origin: (usize, usize),
    ) {
        let (mut slicer, probabilities) = self.slicer_pair(probabilities);
        slicer.softmax_gradient_along::<E>(&probabilities, delta, broadcast, origin)
    }

    /// [`MmaSlicer::store_along`] on this accumulator fragment.
    pub fn store_along<E: Float>(
        &self,
        values: &Array<E>,
        window: &mut Memory,
        #[comptime] first: usize,
        #[comptime] origin: usize,
    ) {
        self.slicer()
            .store_along::<E>(values, window, first, origin)
    }

    /// [`MmaSlicer::mul_along`] on this accumulator fragment.
    pub fn mul_along<E: Numeric>(&mut self, factors: &Array<E>, #[comptime] first: usize) {
        let mut slicer = self.slicer();
        slicer.mul_along::<E>(factors, first)
    }

    /// [`MmaSlicer::held_rows`] on this accumulator fragment.
    pub fn held_rows<E: Numeric>(&self, factors: &Array<E>, #[comptime] first: usize) -> Array<E> {
        self.slicer().held_rows::<E>(factors, first)
    }

    /// [`MmaSlicer::reduce_own_cells`] on this accumulator fragment.
    pub fn reduce_own_cells<E: Numeric>(
        &self,
        slots: &mut Array<E>,
        #[comptime] first: usize,
        #[comptime] monoid: Monoid,
    ) {
        self.slicer().reduce_own_cells::<E>(slots, first, monoid)
    }

    /// [`MmaSlicer::reduce_across_units`] on this accumulator fragment.
    pub fn reduce_across_units<E: Numeric>(
        &self,
        slots: &mut Array<E>,
        #[comptime] first: usize,
        #[comptime] monoid: Monoid,
    ) {
        self.slicer().reduce_across_units::<E>(slots, first, monoid)
    }

    /// [`MmaDrainer::reorders_as_a`] on this accumulator fragment.
    pub fn reorders_as_a<E: Numeric>(&self) -> comptime_type!(bool) {
        self.drainer().reorders_as_a::<E>()
    }

    /// [`MmaDrainer::cast`] on this accumulator fragment, preserving its spec.
    pub fn cast<A: Numeric, E: Numeric>(&self) -> MmaData {
        MmaData {
            fragment: MmaFragment::new_Acc(self.drainer().cast::<A, E>()),
            spec: comptime!(self.spec),
        }
    }

    /// Regroup a run of accumulators along `k` as the row-major `A` operand of an `m × n × k`
    /// contraction ([`MmaDrainer::reread_as_a`]).
    pub fn from_accumulators_as_a<L: Numeric>(
        accs: &Sequence<MmaData>,
        #[comptime] spec: MmaFragmentSpec,
    ) -> MmaData {
        let mut drainers = Sequence::<MmaDrainer>::new();
        #[unroll]
        for j in 0..comptime!(accs.len()) {
            drainers.push(accs.index(j).drainer());
        }
        MmaData {
            fragment: MmaFragment::new_Lhs(MmaDrainer::reread_as_a::<L>(&drainers, spec)),
            spec: comptime!(MmaFragmentSpec {
                layout: MatrixLayout::RowMajor,
                ..spec
            }),
        }
    }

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

    /// [`MmaSlicer::maxima_along`] on this accumulator fragment.
    pub fn maxima_along<E: Float>(&self, seed: &Array<E>) -> Array<E> {
        self.slicer().maxima_along::<E>(seed)
    }

    /// [`MmaSlicer::sums_along`] on this accumulator fragment.
    pub fn sums_along<E: Float>(&self) -> Array<E> {
        self.slicer().sums_along::<E>()
    }

    /// [`MmaSlicer::exp2_scaled_minus_along`] on this accumulator fragment.
    pub fn exp2_scaled_minus_along<E: Float>(
        &mut self,
        scale: E,
        offsets: &Array<E>,
        #[comptime] first: usize,
    ) {
        let mut slicer = self.slicer();
        slicer.exp2_scaled_minus_along::<E>(scale, offsets, first)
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

    /// An accumulator fragment's register handle, panicking on an operand fragment.
    fn acc_registers_handle(&self) -> Raw<Registers<NA>> {
        match &self.fragment {
            MmaFragment::Acc(registers) => registers.clone(),
            MmaFragment::Lhs(_)
            | MmaFragment::Rhs(_)
            | MmaFragment::LhsBlockScaled(..)
            | MmaFragment::RhsBlockScaled(..) => {
                panic!(
                    "MmaData: only an accumulator fragment supports drain, cast, reread, or slice \
                     operations"
                )
            }
        }
    }

    /// The drainer operating on this accumulator fragment's registers.
    fn drainer(&self) -> MmaDrainer {
        MmaDrainer::new(self.acc_registers_handle(), self.spec)
    }

    /// The slicer operating on this accumulator fragment's registers.
    fn slicer(&self) -> MmaSlicer {
        MmaSlicer::new(self.acc_registers_handle(), self.spec)
    }

    /// Slicers for both this accumulator fragment and `other`.
    fn slicer_pair(&self, other: &MmaData) -> (MmaSlicer, MmaSlicer) {
        (self.slicer(), other.slicer())
    }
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
    let FragmentWindow {
        ident,
        layout,
        edges,
        ..
    } = window;
    // Only a `B` reads its rows in another order than they lie.
    let keys = comptime!(match ident {
        MatrixIdent::B => io.rhs_keys,
        MatrixIdent::A | MatrixIdent::Accumulator => KeyOrder::AsLaid,
    });
    // Any window `ldmatrix` does not read, or device that lacks it, takes the units' reads.
    let chosen = fragment_engine::<T>(src, ident, edges);
    let plain_8 = plain_ldmatrix_b8_serves::<T, A, B, CD>(src, def, ident, edges, layout, keys);
    let chosen = comptime!(if plain_8 {
        CopyEngine::LoadMatrix
    } else {
        chosen
    });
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
    let load = src.vector_tile();
    let (one_dim, served) = comptime!((load.extents().len() == 1, load.values()));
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
        lies_in_order: !gathered && one_dim,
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

/// Whether a single-step plain `B` fragment of `spec` pairs along `along` out of `src` through
/// `ldmatrix`: 16-bit `B` and non-transposing 8-bit `ColMajor` `B` pair along either axis via
/// `m8n8.b16`; transposing 8-bit `RowMajor` `B` pairs along its columns via `m16n16.trans.b8`.
#[cube]
fn rhs_pairs_from<T: Numeric>(
    src: &Tile,
    #[comptime] spec: MmaFragmentSpec,
    #[comptime] along: PairAxis,
) -> comptime_type!(bool) {
    let MmaShape { m, n, k } = spec.shape;
    let layout = spec.layout;
    let keys = spec.io.rhs_keys;
    let def = MmaDefinition::<T, T, T>::new(m, n, k);
    let engine_16 = fragment_engine::<T>(src, MatrixIdent::B, (k, n));
    let plain_8 =
        plain_ldmatrix_b8_serves::<T, T, T, T>(src, &def, MatrixIdent::B, (k, n), layout, keys);
    let num_regs = def.vectors_per_lane(MatrixIdent::B);
    let pair_fits = comptime!(2 * num_regs <= 4);
    let trans_8 = transposing_ldmatrix_b8_serves::<T>(src, (k, n), layout);
    let pair_edges = comptime!(match (along, layout) {
        (PairAxis::Rows, MatrixLayout::ColMajor) | (PairAxis::Cols, MatrixLayout::RowMajor) => {
            (k, 2 * n)
        }
        _ => (2 * k, n),
    });
    let covers_pair = comptime!(
        covered_edges(&src.placement().space, MatrixIdent::B, pair_edges) == pair_edges
            && src
                .placement()
                .space
                .dimensions()
                .map(|dimension| src.placement().space.extent(dimension))
                .product::<usize>()
                >= pair_edges.0 * pair_edges.1
    );
    comptime!(
        covers_pair
            && (engine_16 == CopyEngine::LoadMatrix
                || (plain_8 && pair_fits)
                || (trans_8 && along == PairAxis::Cols))
    )
}

/// Whether non-transposing `ldmatrix` (`m8n8.b16`) reads an 8-bit `ident` fragment of `edges` out
/// of `src`, a shared-memory window whose lines run along the fragment's register vectors
/// (`layout == vector_layout`, in storage order): each 8×8 matrix of 16-bit cells is 8×16 bytes of
/// 8-bit cells, placing four consecutive bytes in each lane's 32-bit register without transposing
/// them.
#[cube]
fn plain_ldmatrix_b8_serves<T: Numeric, A: Numeric, B: Numeric, CD: Numeric>(
    src: &Tile,
    def: &MmaDefinition<A, B, CD>,
    #[comptime] ident: MatrixIdent,
    #[comptime] edges: (usize, usize),
    #[comptime] layout: MatrixLayout,
    #[comptime] keys: KeyOrder,
) -> comptime_type!(bool) {
    let offered = offers_ldmatrix_form(LdMatrixForm::M8N8B16);
    let gathered = src.gathered();
    let shared = src.is_shared();
    let element = src.stage_element();
    let holds_served_values = comptime!(element.holds_values());
    let load = src.vector_tile();
    let (one_dim, served) = comptime!((load.extents().len() == 1, load.values()));
    let elem_size = T::size().comptime();
    let num_regs = def.vectors_per_lane(ident);
    let vector_size = def.vector_size(ident);
    let vector_layout = def.vector_layout(ident);
    let whole = comptime!(covered_edges(&src.placement().space, ident, edges) == edges);
    let row_aligned = comptime!(
        layout != MatrixLayout::Undefined
            && line_edge(edges.0, edges.1, layout == MatrixLayout::ColMajor)
                .is_multiple_of(LDMATRIX_ROW_BYTES)
    );
    comptime!(
        offered
            && shared
            && !gathered
            && holds_served_values
            && one_dim
            && elem_size == 1
            && ident != MatrixIdent::Accumulator
            && layout == vector_layout
            && keys == KeyOrder::AsLaid
            && vector_size == 4
            && LdMatrixForm::M8N8B16.admits_matrix_count(num_regs)
            && LDMATRIX_ROW_BYTES.is_multiple_of(served)
            && row_aligned
            && whole
    )
}

/// Whether the transposing 8-bit `ldmatrix` (`m16n16.trans.b8`) reads a column-neighbour pair of
/// `B` fragments of `edges` each out of `src`, a pair window over their rows of `k` holding both
/// fragments' columns (`k × 2n`): 32 by 16 of 8-bit values from shared memory, covering every
/// column of the pair, on a device that offers the form.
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
    let load = src.vector_tile();
    let (one_dim, served) = comptime!((load.extents().len() == 1, load.values()));
    let elem_size = T::size().comptime();
    let (k, n) = comptime!(edges);
    let pair_edges = comptime!((k, 2 * n));
    let whole =
        comptime!(covered_edges(&src.placement().space, MatrixIdent::B, pair_edges) == pair_edges);
    comptime!(
        offered
            && shared
            && !gathered
            && holds_served_values
            && one_dim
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
/// view places the line holding the step's first cell, the window's offset along `k` into a window
/// deeper than one instruction, and each unit reads its cells at their row times the stride plus
/// their column past it. Those offsets depend on the unit alone, so every step of a deep fragment
/// shares them, where a read through the view works each cell's place out again.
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
    // The step's first line starts at or before its offset along `k`: a line wider than an
    // instruction's depth holds several steps.
    let skew = comptime!(k_cells_along_lines(ident, transposed, k_offset) % served);
    // A register vector along the lines starts at a multiple of its size: it is one load where
    // every row does too. Rows read in a run's order are not consecutive, so each is read on its
    // own.
    let whole_vectors = comptime!({
        let rows_start_whole = served.is_multiple_of(vector_size)
            || vector_size.is_multiple_of(served)
                && row_cells.is_some_and(|row| row.is_multiple_of(vector_size as u64));
        vector_layout == layout
            && keys == KeyOrder::AsLaid
            && rows_start_whole
            && skew.is_multiple_of(vector_size)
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
            strided_vector::<T, W, N, A, B, CD>(
                step, def, unit_id, stride, i, ident, transposed, skew,
            )
        } else {
            strided_cells::<T, W, N, A, B, CD>(
                step, def, unit_id, stride, i, ident, transposed, keys, skew,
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
/// window's lines from the line holding the step's first cell, `skew` cells into it, its rows
/// `stride` cells apart.
#[cube]
fn strided_vector<T: Numeric, W: Size, N: Size, A: Numeric, B: Numeric, CD: Numeric>(
    step: &[Vector<T, W>],
    def: &MmaDefinition<A, B, CD>,
    unit_id: u32,
    stride: u32,
    #[comptime] i: usize,
    #[comptime] ident: MatrixIdent,
    #[comptime] transposed: bool,
    #[comptime] skew: usize,
) -> Vector<T, N> {
    let vector_size = def.vector_size(ident);
    let vectors = step.with_vector_size::<N>();
    let (row, col) = def.position_of_nth(unit_id, comptime!(i * vector_size) as u32, ident);
    vectors[(strided_cell(row, col, stride, transposed, skew) / comptime!(vector_size as u32))
        as usize]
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
    #[comptime] skew: usize,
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
            cells[strided_cell(row, col, stride, transposed, skew) as usize].extract(0usize),
        );
    }
    vector
}

/// The cell at `(row, col)` of a fragment in a window whose rows lie `stride` cells apart, counted
/// from `skew` cells before the window's first cell: the window holds the fragment transposed
/// where it is `transposed`.
#[cube(harness)]
fn strided_cell(
    row: u32,
    col: u32,
    stride: u32,
    #[comptime] transposed: bool,
    #[comptime] skew: usize,
) -> u32 {
    let (line_row, cell) = window_cell(row, col, transposed);
    let at = line_row * stride + cell;
    if skew == 0 {
        at
    } else {
        at + comptime!(skew as u32)
    }
}

/// The cells along the window's lines that a step `k_offset` into an `ident` fragment starts
/// past: its offset where `k` runs along the lines, none where `k` counts the window's rows.
fn k_cells_along_lines(ident: MatrixIdent, transposed: bool, k_offset: usize) -> usize {
    match (ident, transposed) {
        (MatrixIdent::A, false) | (MatrixIdent::B, true) => k_offset,
        (MatrixIdent::A, true) | (MatrixIdent::B, false) | (MatrixIdent::Accumulator, _) => 0,
    }
}

/// The row a `B` fragment reads for its cell at `row` under `keys`: the row itself, or, where its
/// `A` is a run of 8-bit accumulators ([`MmaData::from_accumulators_as_a`]), the accumulator column the `A` holds
/// at that `k`. Each `A` vector there holds two accumulators' vectors side by side, so `k` within a
/// 16-wide half reads as `(unit's group) · 4 + (accumulator parity) · 2 + cell`, and the column is
/// `accumulator · 8 + group · 2 + cell`.
#[cube(harness)]
pub fn key_row(row: u32, #[comptime] keys: KeyOrder) -> u32 {
    match keys {
        KeyOrder::AsLaid => row,
        KeyOrder::AccumulatorRun => crate::ops::matmul::mma_io::accumulator_run_row(row),
    }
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
    #[unroll]
    for e in 0..vector_size {
        vector.insert(e, line.extract_dynamic((start + e as u32).cast::<usize>()));
    }
    vector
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
    def.execute_inplace(lhs, rhs, acc);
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

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::e4m3;
    use half::f16;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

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
        assert_eq!(strided_cell::harness::<TestRuntime>(2, 3, 16, false, 0), 35);
    }

    /// In a window holding the fragment transposed, the cell's column counts the window's rows.
    #[test]
    fn a_transposed_strided_cell_steps_rows_by_its_column() {
        assert_eq!(strided_cell::harness::<TestRuntime>(2, 3, 16, true, 0), 50);
    }

    /// A step starting inside a line counts its cells from that line's start.
    #[test]
    fn a_skewed_strided_cell_counts_from_its_lines_start() {
        assert_eq!(strided_cell::harness::<TestRuntime>(2, 3, 16, true, 8), 58);
    }

    /// `k` runs along the lines of a row-major `A` and of a col-major `B`, and counts the rows of
    /// the others.
    #[test]
    fn a_step_starts_along_the_lines_only_where_k_runs_along_them() {
        assert_eq!(k_cells_along_lines(MatrixIdent::A, false, 8), 8);
        assert_eq!(k_cells_along_lines(MatrixIdent::B, true, 8), 8);
        assert_eq!(k_cells_along_lines(MatrixIdent::A, true, 8), 0);
        assert_eq!(k_cells_along_lines(MatrixIdent::B, false, 8), 0);
    }

    fn cuda_e4m3_properties() -> std::sync::Arc<cubecl::ir::DeviceProperties> {
        use cubecl::ir::{
            DeviceIdentity, DeviceProperties, HardwareProperties, MemoryDeviceProperties,
            features::{Features, MmaConfig},
        };
        let mut features = Features::default();
        let e4m3_ty = e4m3::elem_type_native();
        let f16_ty = f16::elem_type_native();
        let f32_ty = f32::elem_type_native();
        features.matmul.mma.insert(MmaConfig {
            a_type: e4m3_ty,
            b_type: e4m3_ty,
            cd_type: f32_ty,
            m: 16,
            n: 8,
            k: 32,
        });
        features.matmul.mma.insert(MmaConfig {
            a_type: f16_ty,
            b_type: f16_ty,
            cd_type: f32_ty,
            m: 16,
            n: 8,
            k: 16,
        });
        features.matmul.ldmatrix.insert(f16_ty);
        features.matmul.ldmatrix_forms.insert(LdMatrixForm::M8N8B16);
        std::sync::Arc::new(DeviceProperties::new(
            features,
            MemoryDeviceProperties::new(u64::MAX, 256),
            HardwareProperties {
                load_width: 128,
                vector_register_count: None,
                max_unit_register_count: None,
                plane_size_min: 32,
                plane_size_max: 32,
                max_bindings: 32,
                max_shared_memory_size: 65536,
                max_cube_count: (u32::MAX, u16::MAX as u32, u16::MAX as u32),
                max_units_per_cube: 1024,
                max_cube_dim: (1024, 1024, 1024),
                num_streaming_multiprocessors: None,
                num_tensor_cores: None,
                min_tensor_cores_dim: None,
                num_cpu_cores: None,
                num_cpu_physical_cores: None,
                last_level_cache_size: None,
                max_vector_size: VectorSize::MAX,
                cube_mma_reserved_shared_memory: 0,
            },
            cubecl::profile::TimingMethod::Device,
            DeviceIdentity {
                name: "cuda-e4m3-stub".to_string(),
                fingerprint: "cuda-e4m3-stub".to_string(),
                physical: None,
            },
        ))
    }

    fn cuda_mma_target() -> std::sync::Arc<cubecl::ir::TargetProperties> {
        use cubecl::ir::{MmaLanes, MmaProperties, TargetProperties};
        std::sync::Arc::new(TargetProperties {
            mma: MmaProperties {
                lanes: MmaLanes::MmaSync,
                ..MmaProperties::default()
            },
        })
    }

    #[cube(launch, create_dummy_kernel)]
    fn check_two_dim_vector_tile_guards<E8: Numeric>(
        input: &crate::TileTensor<'_>,
        space: crate::Partitioning,
        #[define(E8)] _e8: ElemType,
    ) {
        let tile = input.tile(&space);
        let engine = fragment_engine::<f16>(&tile, MatrixIdent::B, (16usize, 8usize));
        comptime!(assert_eq!(engine, CopyEngine::Units));
        let trans_8 =
            transposing_ldmatrix_b8_serves::<E8>(&tile, (32usize, 8usize), MatrixLayout::RowMajor);
        comptime!(assert!(!trans_8));

        let spec_manual = comptime!(MmaFragmentSpec {
            shape: MmaShape { m: 16, n: 8, k: 16 },
            layout: MatrixLayout::ColMajor,
            io: MmaIo {
                lhs_load_method: LoadMethod::LoadMatrix,
                rhs_load_method: LoadMethod::Manual,
                rhs_keys: KeyOrder::AsLaid,
            },
            operands: MmaOperands::Plain,
        });
        let spec_deep = comptime!(MmaFragmentSpec {
            shape: MmaShape { m: 16, n: 8, k: 32 },
            layout: MatrixLayout::ColMajor,
            io: MmaIo::default(),
            operands: MmaOperands::Plain,
        });
        let spec_ldm = comptime!(MmaFragmentSpec {
            shape: MmaShape { m: 16, n: 8, k: 16 },
            layout: MatrixLayout::ColMajor,
            io: MmaIo::default(),
            operands: MmaOperands::Plain,
        });
        let rhs_manual = MmaData::operand::<f16>(MatrixIdent::B, spec_manual);
        let rhs_deep = MmaData::operand::<f16>(MatrixIdent::B, spec_deep);
        let rhs_ldm = MmaData::operand::<f16>(MatrixIdent::B, spec_ldm);
        let lhs = MmaData::operand::<f16>(MatrixIdent::A, spec_ldm);

        let p1 = rhs_manual.pairs_from::<f16>(&tile, PairAxis::Cols);
        let p2 = rhs_deep.pairs_from::<f16>(&tile, PairAxis::Cols);
        let p3 = rhs_ldm.pairs_from::<f16>(&tile, PairAxis::Cols);
        let p4 = lhs.pairs_from::<f16>(&tile, PairAxis::Cols);
        comptime!(assert!(!p1 && !p2 && !p3 && !p4));
    }

    #[test]
    fn two_dim_vector_tile_does_not_panic_in_pairs_from_or_engine_checks() {
        use crate::{
            Dimension, Grid, Launcher, Levels, Partitioning, Space, TileSpec, TileTensorLaunch,
        };
        const N: Dimension = Dimension(0);
        const KB: Dimension = Dimension(1);
        const KI: Dimension = Dimension(2);

        let client = cubecl_runtime::test_device().client();
        let space = Space::new(&[(N, 8), (KB, 2), (KI, 16)]);
        let levels = Levels::leaf(&[(N, 8), (KB, 2), (KI, 16)])
            .walk_every(&[N])
            .build();
        let partitioning = Partitioning::new(space.clone(), levels);
        let grid = Grid::Stated {
            cube_count: partitioning.cube_count(),
            cube_dim: CubeDim::new_1d(1),
        };
        let launcher = Launcher::new(&client, partitioning, &space, grid).unwrap();
        let handle = client.empty(8 * 2 * 16 * core::mem::size_of::<f16>());
        let shape = cubecl::zspace::Shape::new([8, 2, 16]);
        let strides = cubecl::zspace::Strides::new(&[32, 16, 1]);
        let spec = TileSpec::direct(&[N, KB, KI]).stored(&[(KI, 16), (KB, 2)]);
        let input = TileTensorLaunch::new(
            unsafe { TensorArg::from_raw_parts(handle, strides, shape) },
            f16::elem_type_native(),
            32,
            spec,
        );
        let kernel = check_two_dim_vector_tile_guards::create_dummy_kernel(
            cuda_e4m3_properties(),
            cuda_mma_target(),
            launcher.cube_count(),
            CubeDim::new_1d(32),
            input,
            launcher.partitioning_arg(),
            e4m3::elem_type_native(),
        );
        let _ = kernel.define();
    }

    #[cube(launch, create_dummy_kernel)]
    fn check_plain_ldmatrix_b8<E: Numeric>(
        #[comptime] ident: MatrixIdent,
        #[comptime] layout: MatrixLayout,
        #[comptime] keys: KeyOrder,
        #[comptime] pair_along: Option<PairAxis>,
        #[comptime] expect_ldmatrix: bool,
        #[define(E)] _dtype: ElemType,
    ) {
        use crate::space::dimension::Dimension;
        use crate::stage::base::StageStorage;
        use crate::tile::kind::memory::base::Memory;

        const R: Dimension = Dimension(0);
        const C: Dimension = Dimension(1);

        let (rows, cols) = comptime!(match (ident, layout, pair_along) {
            (MatrixIdent::A, MatrixLayout::RowMajor, None) => (16usize, 32usize),
            (MatrixIdent::B, MatrixLayout::ColMajor, None) => (8usize, 32usize),
            (MatrixIdent::B, MatrixLayout::ColMajor, Some(PairAxis::Rows)) => (16usize, 32usize),
            (MatrixIdent::B, MatrixLayout::ColMajor, Some(PairAxis::Cols)) => (8usize, 64usize),
            (MatrixIdent::B, MatrixLayout::RowMajor, None) => (32usize, 8usize),
            _ => panic!("unsupported test case"),
        });
        let stage_space = comptime!(Space::new(&[(R, rows), (C, cols)]));
        let width = cols.min(16usize);
        let stage = Memory::smem::<E>(&stage_space, width, StageStorage::STRIDED, 32usize);
        let spec = comptime!(MmaFragmentSpec {
            shape: MmaShape { m: 16, n: 8, k: 32 },
            layout,
            io: MmaIo {
                rhs_keys: keys,
                ..MmaIo::default()
            },
            operands: MmaOperands::Plain,
        });
        let mut first = MmaData::operand::<E>(ident, spec);
        match pair_along {
            Some(along) => {
                let pairs = first.pairs_from::<E>(&stage, along);
                comptime!(assert_eq!(pairs, expect_ldmatrix));
                if comptime!(pairs) {
                    let mut second = MmaData::operand::<E>(ident, spec);
                    first.load_pair_window::<E>(&mut second, &stage, along);
                }
            }
            None => {
                let pairs = first.pairs_from::<E>(&stage, PairAxis::Rows);
                comptime!(assert!(!pairs));
                first.load_window::<E>(&stage, DeepLoad::Steps);
            }
        }
    }

    #[test]
    fn plain_ldmatrix_b8_serves_non_transposing_e4m3_fragments_and_pairs() {
        let expand = |ident, layout, keys, pair_along, expect_ldmatrix| {
            let kernel = check_plain_ldmatrix_b8::create_dummy_kernel(
                cuda_e4m3_properties(),
                cuda_mma_target(),
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(32),
                ident,
                layout,
                keys,
                pair_along,
                expect_ldmatrix,
                e4m3::elem_type_native(),
            );
            kernel.define().body.to_string()
        };

        // ColMajor E4M3 B (single): non-transposing ldmatrix.m8n8.x2.b16.
        let b_single = expand(
            MatrixIdent::B,
            MatrixLayout::ColMajor,
            KeyOrder::AsLaid,
            None,
            true,
        );
        assert!(b_single.contains("matrix.ldmatrix"), "{b_single}");
        assert!(b_single.contains("M8N8B16"), "{b_single}");
        assert!(b_single.contains("factor: cube.index 2"), "{b_single}");
        assert!(
            b_single.contains("matrix_ldmatrix_transpose: cube.bool false"),
            "{b_single}"
        );

        // ColMajor E4M3 B paired along Rows (16x32) and Cols (8x64): ldmatrix.m8n8.x4.b16.
        for along in [PairAxis::Rows, PairAxis::Cols] {
            let b_pair = expand(
                MatrixIdent::B,
                MatrixLayout::ColMajor,
                KeyOrder::AsLaid,
                Some(along),
                true,
            );
            assert!(b_pair.contains("matrix.ldmatrix"), "{b_pair}");
            assert!(b_pair.contains("M8N8B16"), "{b_pair}");
            assert!(b_pair.contains("factor: cube.index 4"), "{b_pair}");
            assert!(
                b_pair.contains("matrix_ldmatrix_transpose: cube.bool false"),
                "{b_pair}"
            );
        }

        // RowMajor E4M3 A (single): non-transposing ldmatrix.m8n8.x4.b16.
        let a_single = expand(
            MatrixIdent::A,
            MatrixLayout::RowMajor,
            KeyOrder::AsLaid,
            None,
            true,
        );
        assert!(a_single.contains("matrix.ldmatrix"), "{a_single}");
        assert!(a_single.contains("M8N8B16"), "{a_single}");
        assert!(a_single.contains("factor: cube.index 4"), "{a_single}");
        assert!(
            a_single.contains("matrix_ldmatrix_transpose: cube.bool false"),
            "{a_single}"
        );

        // AccumulatorRun keys must NOT use plain non-transposing m8n8.b16.
        let b_acc_run = expand(
            MatrixIdent::B,
            MatrixLayout::ColMajor,
            KeyOrder::AccumulatorRun,
            None,
            false,
        );
        assert!(!b_acc_run.contains("matrix.ldmatrix"), "{b_acc_run}");

        // RowMajor E4M3 B without M16N16B8 must NOT use m8n8.trans.b16.
        let b_row_major = expand(
            MatrixIdent::B,
            MatrixLayout::RowMajor,
            KeyOrder::AsLaid,
            None,
            false,
        );
        assert!(!b_row_major.contains("matrix.ldmatrix"), "{b_row_major}");
    }

    #[cube(launch, create_dummy_kernel)]
    fn check_wide_transposing_ldmatrix_b8_partition<E: Numeric>(
        #[comptime] cols: usize,
        #[comptime] width: usize,
        #[comptime] expect_pair: bool,
        #[define(E)] _dtype: ElemType,
    ) {
        use crate::space::dimension::Dimension;
        use crate::stage::base::StageStorage;
        use crate::tile::kind::memory::base::Memory;
        use crate::tile::kind::plane::base::PlanePartition;

        const K: Dimension = Dimension(0);
        const N: Dimension = Dimension(1);

        let stage_space = comptime!(Space::new(&[(K, 64usize), (N, cols)]));
        let stage = Memory::smem::<E>(&stage_space, width, StageStorage::STRIDED, 32usize);
        let spec = comptime!(MmaFragmentSpec {
            shape: MmaShape { m: 16, n: 8, k: 32 },
            layout: MatrixLayout::RowMajor,
            io: MmaIo::default(),
            operands: MmaOperands::Plain,
        });
        if expect_pair {
            let partition = PlanePartition::mma_operands::<E>(
                MatrixIdent::B,
                spec,
                comptime!((2usize, cols / 8usize)),
                comptime!((32usize, 8usize)),
            );
            partition.fill_from::<E>(&stage, DeepLoad::Steps);
        } else {
            let single_space = comptime!(Space::new(&[(K, 32usize), (N, cols)]));
            let single = Memory::smem::<E>(&single_space, width, StageStorage::STRIDED, 32usize);
            let frag = MmaData::operand::<E>(MatrixIdent::B, spec);
            let pairs = frag.pairs_from::<E>(&single, PairAxis::Cols);
            comptime!(assert!(!pairs));
        }
    }

    #[test]
    fn fill_mma_from_probes_pair_level_for_16_wide_e4m3_row_major_b() {
        let mut props = (*cuda_e4m3_properties()).clone();
        props
            .features
            .matmul
            .ldmatrix_forms
            .insert(LdMatrixForm::M16N16B8);
        let props = std::sync::Arc::new(props);

        // 16-wide (128-bit) RowMajor E4M3 stage `(64, 128)` loaded as paired `(32, 16)` tiles:
        // must probe the pair level without slicing single-fragment `edge = 8`, and emit
        // `ldmatrix.m16n16.x2.trans.b8`.
        let wide_kernel = check_wide_transposing_ldmatrix_b8_partition::create_dummy_kernel(
            props.clone(),
            cuda_mma_target(),
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(32),
            128usize,
            16usize,
            true,
            e4m3::elem_type_native(),
        );
        let ir = wide_kernel.define().body.to_string();
        assert!(ir.contains("matrix.ldmatrix"), "{ir}");
        assert!(ir.contains("M16N16B8"), "{ir}");
        assert!(ir.contains("factor: cube.index 2"), "{ir}");
        assert!(
            ir.contains("matrix_ldmatrix_transpose: cube.bool true"),
            "{ir}"
        );

        // A single-fragment `(32, 8)` or short `(32, 12)` window cannot supply a `(32, 16)` pair.
        for (cols, width) in [(8usize, 8usize), (12usize, 4usize)] {
            let short_kernel = check_wide_transposing_ldmatrix_b8_partition::create_dummy_kernel(
                props.clone(),
                cuda_mma_target(),
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(32),
                cols,
                width,
                false,
                e4m3::elem_type_native(),
            );
            let _ = short_kernel.define();
        }
    }
}
