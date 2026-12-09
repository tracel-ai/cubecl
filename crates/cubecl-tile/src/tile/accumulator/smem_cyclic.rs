//! A shared-memory destination the planes of a cube write exclusively, on the cyclic schedule, and
//! a tile that reads the sum back.
//!
//! [`SmemAccumulation`](super::smem_accumulation::SmemAccumulation)'s writers add into every cell
//! at once through atomics, in whatever order they arrive, into a buffer zeroed first. Here each
//! writer's fragments are dealt into as many chunks as there are writers, by their place in the
//! fragment grid, and the drain runs in as many rounds: in round `r`, writer `w` lands its
//! fragments of chunk `(w + r) mod writers` alone, replacing their cells in round zero and adding
//! into them after, with a plain read and write. Every writer works every round, on cells no other
//! writer touches, a cube barrier between rounds, and drains each fragment once: no atomics, no
//! zeroing, and each cell takes its partials in a fixed order, so the sum is the same bits from run
//! to run.

use crate::tile::accumulator::base::line_cell;
use crate::tile::kind::memory::base::Overhang;
use core::marker::PhantomData;

use cubecl::ir::{ExpandValue, VectorSize};
use cubecl::prelude::*;
use cubecl_std::tensor::{
    ErasedTensor, ErasedTensorExpand, ErasedTensorOperationsExpand, ReadsLines, WriteOnly,
    WritesLines,
};

use crate::layout::projection::runtime_map::RuntimeMap;
use crate::layout::row_arrangement::base::LineBytes;
use crate::operand::packing::Packing;
use crate::operand::storage::{Schedule, Write};
use crate::space::partition::level::Level;
use crate::space::region::Region;
use crate::stage::base::StageStorage;
use crate::tile::base::Tile;
use crate::tile::kind::memory::base::{Backing, Memory};
use crate::tile::kind::memory::stage::StageForm;
use crate::tile::kind::raw::RawCall;

/// A cube's shared-memory accumulator over one box, summing in `A` and read back at the element
/// of the tile it was opened over, that `writers` writers reach exclusively, on the
/// [`Cyclic`](Schedule::Cyclic) schedule.
///
/// A writer drains its partial with [`drain_at`](SmemCyclicAccumulation::drain_at) (or
/// [`drain_at`](SmemCyclicAccumulation::drain_at) for a partial over one window), which runs every
/// round and synchronizes the cube after each; once every writer has, [`source`] holds the sum.
/// Every unit of the cube reaches the drain, each plane with the partial and window it holds.
///
/// [`source`]: SmemCyclicAccumulation::source
#[derive(CubeType)]
pub struct SmemCyclicAccumulation<A: Numeric> {
    /// The box's cells, each read and written by its index.
    values: Shared<[A]>,
    /// The box the accumulator was opened over, which every round's sink is shaped like.
    like: Tile,
    /// Reads the sum back at the opened tile's element; valid only once every writer has drained.
    source: Tile,
    #[cube(comptime)]
    writers: usize,
}

#[cube]
pub fn smem_cyclic_accumulation<A: Numeric>(
    this: &Tile,
    #[comptime] writers: usize,
) -> SmemCyclicAccumulation<A> {
    let define!(Served) = this.element();
    let space = comptime!(this.placement().space.clone());
    let width = this.vector_size();
    let form = comptime!(StageForm::dense(
        &space,
        width,
        StageStorage::STRIDED,
        LineBytes(A::size().comptime() * width)
    ));
    // The previous open from this call site may still be read; let it finish first. Met
    // before the declaration, the barrier lets the accumulator take the bytes of shared memory
    // freed before it, which the compiler reuses only past a barrier ahead of the first use.
    sync_cube();
    let values = Shared::<[A]>::new_slice(comptime!(form.cells() * width));

    let units = this.units();
    let source = Memory::smem_backed::<Served>(
        &space,
        width,
        comptime!(Level::copied_by_cube(units)),
        Backing::new_ReadCall(RawCall::of::<Served>(smem_plain_load_source::<A, Served>(
            &values, width,
        ))),
        comptime!(Packing::Plain),
        form.clone(),
        RuntimeMap::integral(form.physical_rank()),
        ComptimeOption::new_None(),
        comptime!(Write::Replace),
        comptime!(Overhang::Never),
    );
    SmemCyclicAccumulation::<A> {
        values,
        like: this.clone(),
        source: source.nested_like(this),
        writers,
    }
}

#[cube]
impl<A: Numeric> SmemCyclicAccumulation<A> {
    /// Drain `partial`, an accumulator over one `window` of the box, as a kernel that walks its
    /// planes itself holds one, every round of the schedule, the cube synchronized after each: each
    /// unit lands its plane's fragments of the round's chunk as `writer`, its plane's place among
    /// the writers. Once every writer of the cube has, the sum is in
    /// [`source`](SmemCyclicAccumulation::source).
    #[doc(hidden)] // Public for its test only.
    pub fn drain_at(&self, partial: &Tile, window: &Region, writer: usize) {
        let define!(Served) = partial.element();
        let partial = partial.with_scales_applied();
        #[unroll]
        for round in 0..self.writers {
            let turn = (writer + round) % comptime!(self.writers);
            partial.drained_chunk_into::<Served, A>(
                &self.sink_of_round(round).at(window),
                turn,
                comptime!(self.writers),
            );
            sync_cube();
        }
    }
}

#[cube]
impl<A: Numeric> SmemCyclicAccumulation<A> {
    /// The tile the sum is read from once every writer has written.
    pub fn source(&self) -> &Tile {
        &self.source
    }
}

#[cube]
impl<A: Numeric> SmemCyclicAccumulation<A> {
    /// The sink every writer drains into in `round`: it replaces each cell it is handed in round
    /// zero and adds into it after.
    fn sink_of_round(&self, round: usize) -> Tile {
        let space = comptime!(self.like.placement().space.clone());
        let width = self.like.vector_size();
        let form = comptime!(StageForm::dense(
            &space,
            width,
            StageStorage::STRIDED,
            LineBytes(A::size().comptime() * width)
        ));
        let units = self.like.units();
        let sink = Memory::smem_backed::<A>(
            &space,
            width,
            comptime!(Level::copied_by_cube(units)),
            Backing::new_WriteCall(RawCall::of::<A>(smem_cyclic_sink::<A>(
                &self.values,
                round == 0,
                width,
            ))),
            comptime!(Packing::Plain),
            form.clone(),
            RuntimeMap::integral(form.physical_rank()),
            ComptimeOption::new_None(),
            comptime!(Write::Exclusive(Schedule::Cyclic)),
            comptime!(Overhang::Masked),
        );
        sink.nested_like(&self.like)
    }
}

// The line width a cyclic backing reads or writes at, re-bound before every access so
// accumulators of distinct widths in one kernel never alias each other's scope slot.
define_size!(CyclicWidth);

/// The sink that writes into `values`, a shared buffer of plain values, in lines `width` scalars
/// wide, replacing each cell where `first` and adding into it otherwise.
#[cube]
fn smem_cyclic_sink<E: Numeric>(
    values: &Shared<[E]>,
    first: bool,
    #[comptime] width: VectorSize,
) -> ErasedTensor<E, WriteOnly> {
    intrinsic!(|_| ErasedTensorExpand::new(SmemCyclic::<E> {
        values: ExpandTypeClone::clone_unchecked(values),
        first,
        width,
        _e: PhantomData,
    }))
}

/// The source that loads `values`, a shared buffer of plain `A`, cast to `T`, in lines `width`
/// scalars wide.
#[cube]
fn smem_plain_load_source<A: Numeric, T: Numeric>(
    values: &Shared<[A]>,
    #[comptime] width: VectorSize,
) -> ErasedTensor<T, ReadOnly> {
    intrinsic!(|_| ErasedTensorExpand::new(SmemPlainLoad::<A, T> {
        values: ExpandTypeClone::clone_unchecked(values),
        width,
        _t: PhantomData,
    }))
}

/// A backing that replaces each cell it is handed, or adds into it, in a shared buffer read in
/// lines `width` scalars wide: a read and a write, not an atomic, so it declares [`WritesLines`]
/// alone. The rounds keep one writer at a cell at a time.
struct SmemCyclic<E: Numeric> {
    values: <Shared<[E]> as CubeType>::ExpandType,
    first: NativeExpand<bool>,
    width: VectorSize,
    _e: PhantomData<E>,
}

impl<E: Numeric> ErasedTensorOperationsExpand<E> for SmemCyclic<E> {
    fn __expand_vector_size_method(&self, _scope: &Scope) -> VectorSize {
        self.width
    }

    fn __expand_lines_method(&self, scope: &Scope) -> NativeExpand<usize> {
        scope.register_size::<CyclicWidth>(self.width);
        lines_of::expand::<E, CyclicWidth>(scope, &self.values)
    }

    fn __expand_write_line_method(
        &mut self,
        scope: &Scope,
        index: NativeExpand<usize>,
        value: ExpandValue,
    ) {
        scope.register_size::<CyclicWidth>(self.width);
        cyclic_line::expand::<E, CyclicWidth>(
            scope,
            &mut self.values,
            index,
            value.into(),
            self.first,
        );
    }
}

impl<E: Numeric> WritesLines<E> for SmemCyclic<E> {}

/// A backing that loads out of a shared buffer of plain `A` in lines `width` scalars wide,
/// casting to `T`.
struct SmemPlainLoad<A: Numeric, T: Numeric> {
    values: <Shared<[A]> as CubeType>::ExpandType,
    width: VectorSize,
    _t: PhantomData<T>,
}

impl<A: Numeric, T: Numeric> ErasedTensorOperationsExpand<T> for SmemPlainLoad<A, T> {
    fn __expand_vector_size_method(&self, _scope: &Scope) -> VectorSize {
        self.width
    }

    fn __expand_lines_method(&self, scope: &Scope) -> NativeExpand<usize> {
        scope.register_size::<CyclicWidth>(self.width);
        lines_of::expand::<A, CyclicWidth>(scope, &self.values)
    }

    fn __expand_read_line_method(&self, scope: &Scope, index: NativeExpand<usize>) -> ExpandValue {
        scope.register_size::<CyclicWidth>(self.width);
        load_plain_line::expand::<A, T, CyclicWidth>(scope, &self.values, index).expand
    }
}

impl<A: Numeric, T: Numeric> ReadsLines<T> for SmemPlainLoad<A, T> {}

/// The lines `W` scalars wide `values` holds.
#[cube]
fn lines_of<E: Numeric, W: Size>(values: &Shared<[E]>) -> usize {
    values.len() / W::value()
}

/// Land line `index`: each of its cells the value where `first`, the cell plus the value
/// otherwise.
#[cube]
fn cyclic_line<E: Numeric, W: Size>(
    values: &mut Shared<[E]>,
    index: usize,
    value: Vector<E, W>,
    first: bool,
) {
    #[unroll]
    for j in 0..W::value() {
        let cell = line_cell(index, W::value(), j);
        if first {
            values[cell] = value.extract(j);
        } else {
            values[cell] += value.extract(j);
        }
    }
}

/// Load line `index`, cast to `T`.
#[cube]
fn load_plain_line<A: Numeric, T: Numeric, W: Size>(
    values: &Shared<[A]>,
    index: usize,
) -> Vector<T, W> {
    let mut line = Vector::<T, W>::empty();
    #[unroll]
    for j in 0..W::value() {
        line.insert(j, T::cast_from(values[line_cell(index, W::value(), j)]));
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_scope::test_scope;

    /// The width of the line one read of `source` at `index` produces.
    fn read_width(
        scope: &Scope,
        source: &impl ErasedTensorOperationsExpand<f32>,
        index: usize,
    ) -> usize {
        let index: NativeExpand<usize> = index.into_expand(scope);
        let line: NativeExpand<f32> = source.__expand_read_line_method(scope, index).into();
        line.__expand_vector_size_method(scope)
    }

    /// Two sources of one kernel read at their own widths, however their reads interleave: each
    /// read binds its width, rather than the last source built.
    #[test]
    fn interleaved_reads_keep_their_own_width() {
        let scope = test_scope();
        let values = Shared::<[f32]>::__expand_new_slice(&scope, 16usize);
        let source = |width| SmemPlainLoad::<f32, f32> {
            values: ExpandTypeClone::clone_unchecked(&values),
            width,
            _t: PhantomData,
        };
        let (wide, narrow) = (source(4), source(1));
        assert_eq!(read_width(&scope, &wide, 0), 4);
        assert_eq!(read_width(&scope, &narrow, 0), 1);
        assert_eq!(read_width(&scope, &wide, 1), 4);
    }
}
