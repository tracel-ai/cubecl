//! The register-resident accumulator ([`RegisterData`]), the software leaf's counterpart to
//! a cmma fragment.

use cubecl::prelude::*;

use crate::algebra::monoid::Monoid;
use crate::algebra::semiring::Semiring;
use crate::algebra::unit_share::UnitShare;
use crate::ops::matmul::leaf::promoted;
use crate::ops::matmul::software_matmul::SoftwareMatmul;
use crate::space::base::Space;
use crate::space::matrix::MatrixDimensions;
use crate::tile::accumulator::drain::Drain;
use crate::tile::base::Tile;
use crate::tile::cell_scales::{CellScales, HeldCell};
use crate::tile::kind::memory::base::Memory;
use crate::tile::kind::memory::view::matrix::MatrixViewMut;
use crate::tile::kind::procedural::kind::Procedural;
use crate::tile::kind::raw::{Raw, Registers};
use crate::tile::slices::{Broadcast, DimensionSlices};

// The block's line width, bound by `alloc` via `register_size`. Allocated at the vector
// element: the CPU backend refuses a scalar array re-viewed as lines.
define_size!(pub RA);

/// What a register block accumulates: products of two operands under a semiring, or one
/// operand's values under a monoid.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Accumulation {
    Contraction(Semiring),
    Reduction(Monoid),
}

impl Accumulation {
    /// The `⊕` partials merge under, and the identity a block opens at.
    pub fn monoid(self) -> Monoid {
        match self {
            Accumulation::Contraction(semiring) => semiring.add(),
            Accumulation::Reduction(monoid) => monoid,
        }
    }

    /// The semiring a contraction runs under; a reduction runs none.
    pub fn semiring(self, site: &str) -> Semiring {
        match self {
            Accumulation::Contraction(semiring) => semiring,
            Accumulation::Reduction(monoid) => {
                panic!("{site}: a block opened to reduce under {monoid:?} contracts nothing")
            }
        }
    }
}

/// An `mr × nr` block of `RA`-wide register accumulators, the software [`PlaneTile`].
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct RegisterData {
    /// `mr * nr` lines, each `RA` wide at the element the block holds (width registered in
    /// [`alloc`](Self::alloc)).
    data: Raw<Registers<RA>>,
    /// Physical line width, the numeric twin of `RA`; comptime, for the line arithmetic.
    #[cube(comptime)]
    vector_size: usize,
    /// Contracted values one step of the rhs brings for one cell: `1` for an rhs lined along the
    /// block's columns, else the run a load holds of a column, which each step sums into its
    /// cell, so the block is one value wide, or, [opened for partials](SoftwareMatmul::partials),
    /// keeps a lane each of, so a line is one cell `contracted_per_step` wide.
    #[cube(comptime)]
    contracted_per_step: usize,
    /// Rows in the block.
    #[cube(comptime)]
    mr: usize,
    /// Lines per row: `n / vector_size`, or `n` where a line holds one cell's partials.
    #[cube(comptime)]
    nr: usize,
    #[cube(comptime)]
    dimensions: MatrixDimensions,
    /// Execution configuration for this register leaf.
    #[cube(comptime)]
    config: SoftwareMatmul,
    /// What this block accumulates, and so the `⊕` its partials merge under.
    #[cube(comptime)]
    accumulation: Accumulation,
}

/// Whether a block of `vector_size`-wide lines contracting `contracted_per_step` values a step
/// holds each run's products a lane each, one cell a line, rather than whole cells.
pub fn holds_partials(contracted_per_step: usize, vector_size: usize) -> bool {
    contracted_per_step > 1 && vector_size > 1
}

/// The cells one `vector_size`-wide line holds: one where it holds a cell's partials.
fn cells_per_line(contracted_per_step: usize, vector_size: usize) -> usize {
    if holds_partials(contracted_per_step, vector_size) {
        1
    } else {
        vector_size
    }
}

/// Panics where a block of `vector_size`-wide lines contracting `contracted_per_step` values a
/// step holds a cell's partials: its cells are whole only at the drain, and `site` reads them
/// before.
pub fn assert_whole_cells(contracted_per_step: usize, vector_size: usize, site: &str) {
    assert!(
        !holds_partials(contracted_per_step, vector_size),
        "{site}: the block holds each cell as {vector_size} partials, summed only at its drain; \
         open it without `SoftwareMatmul::partials` to read its cells"
    );
}

/// Bind the block width `RA` for what follows. A kernel may hold blocks of several widths, as an
/// attention unit holds a score one value a cell beside its output's lines, so a block binds its own
/// before it reads or writes a whole line of its registers.
#[cube]
pub fn register_line_width(#[comptime] vector_size: usize) {
    intrinsic!(|scope| {
        scope.register_size::<RA>(vector_size);
    });
}

#[cube]
impl RegisterData {
    /// An uninitialized `m × n` block of `vector_size`-wide lines, contracting an rhs that brings
    /// `contracted_per_step` values of a cell a step. `n` must be a whole number of lines; a line
    /// `contracted_per_step` wide holds one cell's partials, so then `n` is any width.
    #[allow(clippy::too_many_arguments)]
    pub fn alloc<T: Numeric>(
        #[comptime] m: usize,
        #[comptime] n: usize,
        #[comptime] dimensions: MatrixDimensions,
        #[comptime] vector_size: usize,
        #[comptime] contracted_per_step: usize,
        #[comptime] config: SoftwareMatmul,
        #[comptime] accumulation: Accumulation,
    ) -> RegisterData {
        comptime!(assert!(
            contracted_per_step == 1 || vector_size == 1 || vector_size == contracted_per_step,
            "RegisterData::alloc: a block contracting {contracted_per_step} values of a cell a step sums them into \
             the cell, one value wide, or keeps them a lane each, {contracted_per_step} wide; not {vector_size}"
        ));
        let cells = comptime!(cells_per_line(contracted_per_step, vector_size));
        comptime!(assert!(
            vector_size > 0 && n.is_multiple_of(cells),
            "RegisterData::alloc: n ({n}) must be a whole number of {vector_size}-wide lines"
        ));
        register_line_width(vector_size);
        let nr = n / cells;
        RegisterData {
            data: Raw::<Registers<RA>>::of::<T>(Array::<Vector<T, RA>>::new(m * nr)),
            vector_size,
            contracted_per_step,
            mr: m,
            nr,
            dimensions,
            config,
            accumulation,
        }
    }

    /// The sink's matrix this block was sized against.
    pub fn dimensions(&self) -> comptime_type!(MatrixDimensions) {
        comptime!(self.dimensions)
    }

    /// The block's `mr * nr` lines, at the element `T` it holds.
    pub fn lines<T: Numeric>(&self) -> &Array<Vector<T, RA>> {
        register_line_width(self.vector_size);
        self.data.at::<T>()
    }

    /// The block's `mr * nr` lines, at the element `T` it holds, to write.
    pub fn lines_mut<T: Numeric>(&mut self) -> &mut Array<Vector<T, RA>> {
        register_line_width(self.vector_size);
        self.data.at_mut::<T>()
    }

    /// The width of a line, the numeric twin of `RA`.
    pub fn vector_size(&self) -> comptime_type!(usize) {
        comptime!(self.vector_size)
    }

    /// Contracted values one step of the rhs brings for one cell.
    pub fn contracted_per_step(&self) -> comptime_type!(usize) {
        comptime!(self.contracted_per_step)
    }

    /// Rows in the block.
    pub fn mr(&self) -> comptime_type!(usize) {
        comptime!(self.mr)
    }

    /// Lines per row.
    pub fn nr(&self) -> comptime_type!(usize) {
        comptime!(self.nr)
    }

    /// How the block's contraction runs.
    pub fn config(&self) -> comptime_type!(SoftwareMatmul) {
        comptime!(self.config)
    }

    /// What the block accumulates.
    pub fn accumulation(&self) -> comptime_type!(Accumulation) {
        comptime!(self.accumulation)
    }

    /// `self += lhs · rhs` over the block, one rank-1 update per `K` step, with scales multiplied
    /// in. The block must be opened against the rhs it contracts (width and values a step).
    pub fn mma<T: Numeric, EL: Numeric, ER: Numeric>(
        &mut self,
        lhs: &Tile,
        rhs: &Tile,
        #[comptime] out: &Space,
    ) {
        promoted::mma::<T, EL, ER>(self, lhs, rhs, out)
    }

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
        promoted::mma_block::<T, EL, ER>(self, lhs, rhs)
    }

    pub fn zero<T: Numeric>(&mut self) {
        self.init::<T>(T::from_int(0));
    }

    /// Every cell at `val`. A cell held as partials takes it in its first lane and the identity
    /// in the rest, so its lanes sum to `val`.
    pub fn init<T: Numeric>(&mut self, val: T) {
        register_line_width(self.vector_size);
        let data = self.data.at_mut::<T>();
        let count = comptime!(self.mr * self.nr);
        let mut line = Vector::<T, RA>::cast_from(val);
        if comptime!(holds_partials(self.contracted_per_step, self.vector_size)) {
            line = partials_line::<T>(val, comptime!(self.accumulation.monoid()));
        }
        #[allow(clippy::needless_range_loop)]
        #[unroll]
        for i in 0..count {
            data[i] = line;
        }
    }

    /// `self[i, :] *= factors[first + i]` for every slice `i` along the block's columns, in the
    /// registers that hold it.
    pub fn mul_along<T: Numeric>(&mut self, factors: &Array<T>, #[comptime] first: usize) {
        register_line_width(self.vector_size);
        let data = self.data.at_mut::<T>();
        #[unroll]
        for r in 0..self.mr {
            let factor = Vector::<T, RA>::cast_from(factors[first + r]);
            #[unroll]
            for n in 0..self.nr {
                data[self.line_index(r, n)] *= factor;
            }
        }
    }

    /// This block, whose first cell lies at `origin` of the sum's window, with each cell under its
    /// `scales`: every partial of it, where a line holds partials of one.
    pub fn scale<T: Numeric>(
        &mut self,
        scales: &mut CellScales,
        #[comptime] origin: (usize, usize),
    ) {
        register_line_width(self.vector_size);
        let per_line = comptime!(cells_per_line(self.contracted_per_step, self.vector_size));
        let data = self.data.at_mut::<T>();
        #[unroll]
        for r in 0..self.mr {
            #[unroll]
            for n in 0..self.nr {
                let mut cells = Sequence::<HeldCell>::new();
                #[unroll]
                for e in 0..per_line {
                    let (row, col) = comptime!((origin.0 + r, origin.1 + n * per_line + e));
                    cells.push(HeldCell {
                        row: (row as u32).runtime(),
                        col: (col as u32).runtime(),
                        first_unit: comptime!(Some((row, col))),
                    });
                }
                let at = self.line_index(r, n);
                data[at] = scales.applied::<T, RA>(data[at], &cells);
            }
        }
    }
}

#[cube]
impl RegisterData {
    /// Write the block into `mem`'s window, casting down to its element. A block of partials sums
    /// each line's lanes into its cell on the way out, into a sink one value a cell.
    pub fn store_cast_window<T: Numeric, Out: Numeric>(
        &self,
        mem: &mut Memory,
        #[comptime] space: &Space,
    ) {
        register_line_width(self.vector_size);
        let size!(A) = comptime!(cells_per_line(self.contracted_per_step, self.vector_size));
        self.drain::<T, Out, A>(mem, space);
    }
}

/// The block cut into slices along its columns, each a unit holds whole: the verbs
/// [`DimensionSlices`] runs on a register block. The block holds whole cells, never a line of
/// partials of one ([`assert_whole_cells`]).
#[cube]
impl RegisterData {
    /// Combine every cell in registers with `rhs` via `op`, read at the cell of a tile over
    /// `space` that the block holds.
    pub(crate) fn apply_procedural<T: Numeric>(
        &mut self,
        rhs: &Procedural,
        #[comptime] space: &Space,
        #[comptime] op: crate::tile::kind::procedural::kind::ProceduralBinaryOp,
    ) {
        register_line_width(self.vector_size);
        let data = self.data.at_mut::<T>();
        #[unroll]
        for r in 0..self.mr {
            #[unroll]
            for n in 0..self.nr {
                let at = self.line_index(r, n);
                let mut line = data[at];
                #[unroll]
                for j in 0..self.vector_size {
                    let column = self.column_index(n, j);
                    let cell = rhs.value_at::<T>(r as u32, column as u32, space);
                    line.insert(
                        j,
                        crate::tile::kind::procedural::kind::combine_procedural::<T>(
                            line.extract(j),
                            cell,
                            op,
                        ),
                    );
                }
                data[at] = line;
            }
        }
    }

    /// `self[i, s] = self[i, s] · scale + bias[i, s]` at every cell, the bias read at the cell of
    /// a tile over `space` that the block holds.
    pub fn scale_add_along<E: Float>(
        &mut self,
        scale: E,
        bias: &Procedural,
        #[comptime] space: &Space,
    ) {
        register_line_width(self.vector_size);
        let data = self.data.at_mut::<E>();
        #[unroll]
        for r in 0..self.mr {
            #[unroll]
            for n in 0..self.nr {
                let at = self.line_index(r, n);
                let mut line = data[at];
                #[unroll]
                for j in 0..self.vector_size {
                    let column = self.column_index(n, j);
                    let cell = bias.value_at::<E>(r as u32, column as u32, space);
                    line.insert(j, line.extract(j) * scale + cell);
                }
                data[at] = line;
            }
        }
    }

    /// `self[i, s] = self[i, s] · exp(bias[i, s])` at every cell, the bias read at the cell of a
    /// tile over `space` that the block holds ([`DimensionSlices::mul_exp`]).
    pub fn mul_exp_along<E: Float>(&mut self, bias: &Procedural, #[comptime] space: &Space) {
        register_line_width(self.vector_size);
        let data = self.data.at_mut::<E>();
        #[unroll]
        for r in 0..self.mr {
            #[unroll]
            for n in 0..self.nr {
                let at = self.line_index(r, n);
                let mut line = data[at];
                #[unroll]
                for j in 0..self.vector_size {
                    let column = self.column_index(n, j);
                    let cell = bias.value_at::<E>(r as u32, column as u32, space);
                    line.insert(j, DimensionSlices::mul_exp_cell::<E>(line.extract(j), cell));
                }
                data[at] = line;
            }
        }
    }

    /// Each slice's max, starting from `seed`'s.
    pub fn maxima_along<E: Float>(&self, seed: &Array<E>) -> Array<E> {
        register_line_width(self.vector_size);
        let data = self.data.at::<E>();
        let mut maxima = Array::<E>::new(self.mr);
        #[unroll]
        for r in 0..self.mr {
            let mut slice = seed[r];
            #[unroll]
            for n in 0..self.nr {
                let line = data[self.line_index(r, n)];
                #[unroll]
                for j in 0..self.vector_size {
                    slice = max(slice, line.extract(j));
                }
            }
            maxima[r] = slice;
        }
        maxima
    }

    /// `self[i, s] = 2^(self[i, s] · scale − offsets[i])`
    /// ([`DimensionSlices::exp2_scaled_minus_cell`]).
    pub fn exp2_scaled_minus_along<E: Float>(&mut self, scale: E, offsets: &Array<E>) {
        register_line_width(self.vector_size);
        let data = self.data.at_mut::<E>();
        #[unroll]
        for r in 0..self.mr {
            #[unroll]
            for n in 0..self.nr {
                let at = self.line_index(r, n);
                let mut line = data[at];
                #[unroll]
                for j in 0..self.vector_size {
                    line.insert(
                        j,
                        DimensionSlices::exp2_scaled_minus_cell::<E>(
                            line.extract(j),
                            scale,
                            offsets[r],
                        ),
                    );
                }
                data[at] = line;
            }
        }
    }

    /// `self[c] = exp(self[c] · scale + bias[c] − logsumexp[c])` at every cell, the bias read at
    /// the cell of a tile over `space` that the block holds, `logsumexp` the cells of a tile it
    /// broadcasts over ([`DimensionSlices::probabilities`]).
    pub fn probabilities_along<E: Float>(
        &mut self,
        scale: E,
        bias: &Procedural,
        logsumexp: &Array<E>,
        #[comptime] space: &Space,
        #[comptime] broadcast: Broadcast,
    ) {
        register_line_width(self.vector_size);
        let data = self.data.at_mut::<E>();
        #[unroll]
        for r in 0..self.mr {
            #[unroll]
            for n in 0..self.nr {
                let at = self.line_index(r, n);
                let mut line = data[at];
                #[unroll]
                for j in 0..self.vector_size {
                    let column = self.column_index(n, j);
                    let score = line.extract(j) * scale
                        + bias.value_at::<E>(r as u32, column as u32, space);
                    let slot = comptime!(broadcast.at(r, column));
                    line.insert(
                        j,
                        DimensionSlices::exp_minus_cell::<E>(score, logsumexp[slot]),
                    );
                }
                data[at] = line;
            }
        }
    }

    /// `self[c] = probabilities[c] · (self[c] − delta[c])` ([`DimensionSlices::softmax_gradient`]),
    /// `probabilities` a block of this one's shape, `delta` the cells of a tile both broadcast
    /// over.
    pub fn softmax_gradient_along<E: Float>(
        &mut self,
        probabilities: &RegisterData,
        delta: &Array<E>,
        #[comptime] broadcast: Broadcast,
    ) {
        comptime!(assert!(
            self.mr == probabilities.mr
                && self.nr == probabilities.nr
                && self.vector_size == probabilities.vector_size,
            "RegisterData::softmax_gradient_along: the probabilities' block is {}×{} lines of {}, \
             the gradient's {}×{} lines of {}",
            probabilities.mr,
            probabilities.nr,
            probabilities.vector_size,
            self.mr,
            self.nr,
            self.vector_size
        ));
        register_line_width(self.vector_size);
        let read = probabilities.data.at::<E>();
        let data = self.data.at_mut::<E>();
        #[unroll]
        for r in 0..self.mr {
            #[unroll]
            for n in 0..self.nr {
                let at = self.line_index(r, n);
                let mut line = data[at];
                let probability = read[at];
                #[unroll]
                for j in 0..self.vector_size {
                    let column = self.column_index(n, j);
                    let slot = comptime!(broadcast.at(r, column));
                    line.insert(j, probability.extract(j) * (line.extract(j) - delta[slot]));
                }
                data[at] = line;
            }
        }
    }

    /// Each slice's sum.
    pub fn sums_along<E: Float>(&self) -> Array<E> {
        register_line_width(self.vector_size);
        let data = self.data.at::<E>();
        let mut sums = Array::<E>::new(self.mr);
        #[unroll]
        for r in 0..self.mr {
            let mut slice = E::from_int(0);
            #[unroll]
            for n in 0..self.nr {
                let line = data[self.line_index(r, n)];
                #[unroll]
                for j in 0..self.vector_size {
                    slice += line.extract(j);
                }
            }
            sums[r] = slice;
        }
        sums
    }
}

#[cube]
impl RegisterData {
    /// The line that holds column-line `n` of row `r` of the block.
    fn line_index(&self, #[comptime] r: usize, #[comptime] n: usize) -> comptime_type!(usize) {
        comptime!(r * self.nr + n)
    }

    /// The column of the block that lane `j` of column-line `n` holds.
    fn column_index(&self, #[comptime] n: usize, #[comptime] j: usize) -> comptime_type!(usize) {
        comptime!(n * self.vector_size + j)
    }

    /// The cell a line drains to: the line, or the sum of its partials.
    fn drained<T: Numeric, Out: Numeric, A: Size>(&self, line: Vector<T, RA>) -> Vector<Out, A> {
        if comptime!(holds_partials(self.contracted_per_step, self.vector_size)) {
            Vector::<Out, A>::cast_from(Monoid::reduce::<T, RA>(
                line,
                self.vector_size,
                comptime!(self.accumulation.monoid()),
            ))
        } else {
            Vector::<Out, A>::cast_from(line)
        }
    }

    /// [`store_cast_window`](Self::store_cast_window) into a sink of `A`-wide cells.
    fn drain<T: Numeric, Out: Numeric, A: Size>(
        &self,
        mem: &mut Memory,
        #[comptime] space: &Space,
    ) {
        let data = self.data.at::<T>();
        let mem_write = comptime!(mem.access().write);
        let unit_share = comptime!(mem.unit_share());
        let monoid = comptime!(self.accumulation.monoid());
        let a_val = A::value();
        let mem_vec = mem.store().vector_size();
        let scalar_sink = comptime!(mem_vec == 1 && a_val > 1);

        if comptime!(scalar_sink) {
            let mut sink =
                mem.matrix_mut::<Out, Const<1>>(0usize, comptime!(self.dimensions), space);
            match comptime!(Drain::of(unit_share, mem_write)) {
                Drain::EachUnit => self.drain_each_unit_scalar::<T, Out, A>(data, &mut sink),
                Drain::UnitZero => self.drain_from_unit_zero_scalar::<T, Out, A>(data, &mut sink),
                Drain::PlaneReduce => {
                    self.drain_plane_reduced_scalar::<T, Out, A>(data, &mut sink, monoid)
                }
                Drain::GroupReduce { unit_bits } => {
                    self.drain_group_reduced_scalar::<T, Out, A>(data, &mut sink, monoid, unit_bits)
                }
            }
        } else {
            let mut sink = mem.matrix_mut::<Out, A>(0usize, comptime!(self.dimensions), space);

            // Split at comptime: a per-line `match` plus a unit guard breaks the CPU backend.
            match comptime!(Drain::of(unit_share, mem_write)) {
                Drain::EachUnit => self.drain_each_unit::<T, Out, A>(data, &mut sink),
                Drain::UnitZero => self.drain_from_unit_zero::<T, Out, A>(data, &mut sink),
                Drain::PlaneReduce => {
                    self.drain_plane_reduced::<T, Out, A>(data, &mut sink, monoid)
                }
                Drain::GroupReduce { unit_bits } => {
                    self.drain_group_reduced::<T, Out, A>(data, &mut sink, monoid, unit_bits)
                }
            }
        }
    }

    fn write_scalar_lanes<Out: Numeric, A: Size>(
        sink: &mut MatrixViewMut<'_, Vector<Out, Const<1>>>,
        #[comptime] row: usize,
        #[comptime] line_col: usize,
        cell: Vector<Out, A>,
    ) {
        let a_val = A::value();
        #[unroll]
        for j in 0..a_val {
            let col = comptime!(line_col * a_val + j);
            sink.write(
                ((row as u32).runtime(), (col as u32).runtime()),
                Vector::<Out, Const<1>>::new(cell.extract(j)),
            );
        }
    }

    fn drain_each_unit_scalar<T: Numeric, Out: Numeric, A: Size>(
        &self,
        data: &Array<Vector<T, RA>>,
        sink: &mut MatrixViewMut<'_, Vector<Out, Const<1>>>,
    ) {
        #[unroll]
        for i in 0..comptime!(self.mr) {
            #[unroll]
            for n in 0..comptime!(self.nr) {
                let cell = self.drained::<T, Out, A>(data[self.line_index(i, n)]);
                Self::write_scalar_lanes::<Out, A>(sink, i, n, cell);
            }
        }
    }

    fn drain_from_unit_zero_scalar<T: Numeric, Out: Numeric, A: Size>(
        &self,
        data: &Array<Vector<T, RA>>,
        sink: &mut MatrixViewMut<'_, Vector<Out, Const<1>>>,
    ) {
        #[unroll]
        for i in 0..comptime!(self.mr) {
            #[unroll]
            for n in 0..comptime!(self.nr) {
                let cell = self.drained::<T, Out, A>(data[self.line_index(i, n)]);
                if UNIT_POS_X == 0 {
                    Self::write_scalar_lanes::<Out, A>(sink, i, n, cell);
                }
            }
        }
    }

    fn drain_plane_reduced_scalar<T: Numeric, Out: Numeric, A: Size>(
        &self,
        data: &Array<Vector<T, RA>>,
        sink: &mut MatrixViewMut<'_, Vector<Out, Const<1>>>,
        #[comptime] monoid: Monoid,
    ) {
        #[unroll]
        for i in 0..comptime!(self.mr) {
            #[unroll]
            for n in 0..comptime!(self.nr) {
                let combined =
                    UnitShare::Plane.reduce::<Vector<T, RA>>(data[self.line_index(i, n)], monoid);
                let cell = self.drained::<T, Out, A>(combined);
                if UNIT_POS_X == 0 {
                    Self::write_scalar_lanes::<Out, A>(sink, i, n, cell);
                }
            }
        }
    }

    fn drain_group_reduced_scalar<T: Numeric, Out: Numeric, A: Size>(
        &self,
        data: &Array<Vector<T, RA>>,
        sink: &mut MatrixViewMut<'_, Vector<Out, Const<1>>>,
        #[comptime] monoid: Monoid,
        #[comptime] unit_bits: usize,
    ) {
        #[unroll]
        for i in 0..comptime!(self.mr) {
            #[unroll]
            for n in 0..comptime!(self.nr) {
                let combined = comptime!(UnitShare::Group { unit_bits })
                    .reduce::<Vector<T, RA>>(data[self.line_index(i, n)], monoid);
                let cell = self.drained::<T, Out, A>(combined);
                let unit_in_group = UNIT_POS_X & comptime!(unit_bits as u32);
                if unit_in_group == 0 {
                    Self::write_scalar_lanes::<Out, A>(sink, i, n, cell);
                }
            }
        }
    }

    /// [`drain`](Self::drain) where every unit writes its own block.
    fn drain_each_unit<T: Numeric, Out: Numeric, A: Size>(
        &self,
        data: &Array<Vector<T, RA>>,
        sink: &mut MatrixViewMut<'_, Vector<Out, A>>,
    ) {
        #[unroll]
        for i in 0..comptime!(self.mr) {
            #[unroll]
            for n in 0..comptime!(self.nr) {
                let cell = self.drained::<T, Out, A>(data[self.line_index(i, n)]);
                sink.write(((i as u32).runtime(), (n as u32).runtime()), cell);
            }
        }
    }

    /// [`drain`](Self::drain) where the units hold the same block and the first one writes it.
    fn drain_from_unit_zero<T: Numeric, Out: Numeric, A: Size>(
        &self,
        data: &Array<Vector<T, RA>>,
        sink: &mut MatrixViewMut<'_, Vector<Out, A>>,
    ) {
        #[unroll]
        for i in 0..comptime!(self.mr) {
            #[unroll]
            for n in 0..comptime!(self.nr) {
                let cell = self.drained::<T, Out, A>(data[self.line_index(i, n)]);
                if UNIT_POS_X == 0 {
                    sink.write(((i as u32).runtime(), (n as u32).runtime()), cell);
                }
            }
        }
    }

    /// [`drain`](Self::drain) where the plane's units hold parts of one block, combined under
    /// `monoid` and written by the first unit.
    fn drain_plane_reduced<T: Numeric, Out: Numeric, A: Size>(
        &self,
        data: &Array<Vector<T, RA>>,
        sink: &mut MatrixViewMut<'_, Vector<Out, A>>,
        #[comptime] monoid: Monoid,
    ) {
        #[unroll]
        for i in 0..comptime!(self.mr) {
            #[unroll]
            for n in 0..comptime!(self.nr) {
                let combined =
                    UnitShare::Plane.reduce::<Vector<T, RA>>(data[self.line_index(i, n)], monoid);
                let cell = self.drained::<T, Out, A>(combined);
                if UNIT_POS_X == 0 {
                    sink.write(((i as u32).runtime(), (n as u32).runtime()), cell);
                }
            }
        }
    }

    /// [`drain`](Self::drain) where each group of units `unit_bits` spans holds parts of one
    /// block, combined under `monoid` and written by the group's first unit.
    fn drain_group_reduced<T: Numeric, Out: Numeric, A: Size>(
        &self,
        data: &Array<Vector<T, RA>>,
        sink: &mut MatrixViewMut<'_, Vector<Out, A>>,
        #[comptime] monoid: Monoid,
        #[comptime] unit_bits: usize,
    ) {
        #[unroll]
        for i in 0..comptime!(self.mr) {
            #[unroll]
            for n in 0..comptime!(self.nr) {
                let combined = comptime!(UnitShare::Group { unit_bits })
                    .reduce::<Vector<T, RA>>(data[self.line_index(i, n)], monoid);
                let cell = self.drained::<T, Out, A>(combined);
                let unit_in_group = UNIT_POS_X & comptime!(unit_bits as u32);
                if unit_in_group == 0 {
                    sink.write(((i as u32).runtime(), (n as u32).runtime()), cell);
                }
            }
        }
    }
}

/// A line holding a cell's partials, `val` in its first lane and the identity of `monoid` in the
/// rest, so its lanes sum to `val`.
#[cube]
fn partials_line<T: Numeric>(val: T, #[comptime] monoid: Monoid) -> Vector<T, RA> {
    let mut line = Vector::<T, RA>::cast_from(Monoid::identity::<T>(monoid));
    line.insert(0usize, val);
    line
}

impl RegisterDataExpand {
    /// The width of a line, readable as the kernel expands.
    pub fn vector_size(&self) -> usize {
        self.vector_size
    }

    /// Contracted values one step of the rhs brings for one cell, readable as the kernel expands.
    pub fn contracted_per_step(&self) -> usize {
        self.contracted_per_step
    }

    /// Rows in the block, readable as the kernel expands.
    pub fn mr(&self) -> usize {
        self.mr
    }

    /// Lines per row, readable as the kernel expands.
    pub fn nr(&self) -> usize {
        self.nr
    }

    /// How the block's contraction runs, readable as the kernel expands.
    pub fn config(&self) -> SoftwareMatmul {
        self.config
    }

    /// What the block accumulates, readable as the kernel expands.
    pub fn accumulation(&self) -> Accumulation {
        self.accumulation
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::space::dimension::Dimension;
    use crate::test_scope::test_scope;

    /// A block of `2 × 4` cells in lines `vector_size` wide.
    fn block(scope: &Scope, vector_size: usize) -> RegisterDataExpand {
        let space = Space::new(&[(Dimension(0), 2), (Dimension(1), 4)]);
        RegisterData::__expand_alloc::<f32>(
            scope,
            2,
            4,
            MatrixDimensions::trailing(&space),
            vector_size,
            1,
            SoftwareMatmul::with_register_budget(16),
            Accumulation::Contraction(Semiring::SumProd),
        )
    }

    /// Two blocks of one kernel in lines of different widths: each access to one binds the width
    /// `RA` its lines are named at to its own, whichever block was allocated or read last.
    #[test]
    fn each_access_binds_its_own_line_width() {
        let scope = test_scope();
        let mut narrow = block(&scope, 1);
        let wide = block(&scope, 4);
        let bound = || RA::__expand_value(&scope);
        let seed = Array::<f32>::__expand_new(&scope, 2usize);

        narrow.__expand_lines_method::<f32>(&scope);
        assert_eq!(bound(), 1);
        wide.__expand_lines_method::<f32>(&scope);
        narrow.__expand_lines_mut_method::<f32>(&scope);
        assert_eq!(bound(), 1);
        wide.__expand_lines_method::<f32>(&scope);
        narrow.__expand_maxima_along_method::<f32>(&scope, &seed);
        assert_eq!(bound(), 1);
        wide.__expand_lines_method::<f32>(&scope);
        narrow.__expand_sums_along_method::<f32>(&scope);
        assert_eq!(bound(), 1);
        wide.__expand_lines_method::<f32>(&scope);
        narrow.__expand_exp2_scaled_minus_along_method::<f32>(
            &scope,
            1.0f32.into_expand(&scope),
            &seed,
        );
        assert_eq!(bound(), 1);
        wide.__expand_sums_along_method::<f32>(&scope);
        assert_eq!(bound(), 4);
    }
}
