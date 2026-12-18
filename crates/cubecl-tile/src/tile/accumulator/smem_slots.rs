//! A shared-memory destination where each writer of a cube lands its partial in a slot of its own,
//! and a tile that reads the slots' sum back.
//!
//! Every writer replaces its own copy of the box at once, one cube barrier follows, and a read adds
//! the copies cell by cell, in writer order. No rounds, no atomics, no zeroing, and each cell takes
//! its partials in a fixed order, so the sum is the same bits from run to run. It holds a copy of
//! the box a writer: little where the box is, as a decode's output is, against the rounds a
//! [`SmemCyclicAccumulation`] synchronizes, which a box of fewer fragments than writers lands one
//! writer at a time.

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
use crate::operand::storage::Write;
use crate::space::partition::level::Level;
use crate::stage::base::StageStorage;
use crate::tile::base::Tile;
use crate::tile::kind::memory::base::{Backing, Memory};
use crate::tile::kind::memory::stage::StageForm;
use crate::tile::kind::raw::RawCall;

/// A cube's shared-memory accumulator over one box, summing in `A` and read back as `T`, with a
/// slot of its own for each of `writers` writers.
///
/// A writer drains its partial with [`drain`](SmemSlotsAccumulation::drain), which synchronizes
/// the cube once; once every writer has, [`source`] reads the sum. Every unit of the cube reaches
/// the drain, each plane with the partial it holds.
///
/// [`source`]: SmemSlotsAccumulation::source
#[derive(CubeType)]
pub struct SmemSlotsAccumulation<A: Numeric> {
    /// Every writer's slot, one after the other, each cell read and written by its index.
    values: Shared<[A]>,
    /// The box the accumulator was opened over, which every writer's sink is shaped like.
    like: Tile,
    /// Reads the sum of the slots back at the opened tile's element; valid only once every
    /// writer has drained.
    source: Tile,
}

#[cube]
pub fn smem_slots_accumulation<A: Numeric>(
    this: &Tile,
    #[comptime] writers: usize,
    #[comptime] reused: bool,
) -> SmemSlotsAccumulation<A> {
    let define!(Served) = this.element();
    let space = comptime!(this.placement().space.clone());
    let width = this.vector_size();
    let form = comptime!(StageForm::dense(
        &space,
        width,
        StageStorage::STRIDED,
        LineBytes(A::size().comptime() * width)
    ));
    // Where the slots are opened in a loop or alias shared memory freed earlier in the cube,
    // wait for prior readers to finish before taking those bytes. Met before the declaration,
    // the barrier lets the accumulator reuse freed bytes. A single fresh open in a cube with no
    // prior shared memory has nothing to wait on.
    if comptime!(reused) {
        sync_cube();
    }
    let values = Shared::<[A]>::new_slice(comptime!(form.cells() * width * writers));

    let units = this.units();
    let source = Memory::smem_backed::<Served>(
        &space,
        width,
        comptime!(Level::copied_by_cube(units)),
        Backing::new_ReadCall(RawCall::of::<Served>(smem_slots_sum_source::<A, Served>(
            &values, writers, width,
        ))),
        comptime!(Packing::Plain),
        form.clone(),
        RuntimeMap::integral(form.physical_rank()),
        ComptimeOption::new_None(),
        comptime!(Write::Replace),
        comptime!(Overhang::Never),
    );
    SmemSlotsAccumulation::<A> {
        values,
        like: this.clone(),
        source: source.nested_like(this),
    }
}

#[cube]
impl<A: Numeric> SmemSlotsAccumulation<A> {
    /// Drain `partial`, an accumulator over the whole box, into `writer`'s slot, the cube
    /// synchronized after. Once every writer of the cube has, the sum is in
    /// [`source`](SmemSlotsAccumulation::source).
    pub fn drain(&self, partial: &Tile, writer: usize) {
        partial.drained_into(&self.sink_of_writer(writer));
        sync_cube();
    }
}

#[cube]
impl<A: Numeric> SmemSlotsAccumulation<A> {
    /// The tile the slots' sum is read from once every writer has written.
    pub fn source(&self) -> &Tile {
        &self.source
    }
}

#[cube]
impl<A: Numeric> SmemSlotsAccumulation<A> {
    /// The sink `writer` drains into: its own slot, each cell it is handed replaced.
    fn sink_of_writer(&self, writer: usize) -> Tile {
        let space = comptime!(self.like.placement().space.clone());
        let width = self.like.vector_size();
        let form = comptime!(StageForm::dense(
            &space,
            width,
            StageStorage::STRIDED,
            LineBytes(A::size().comptime() * width)
        ));
        let slot = comptime!(form.cells() * width);
        let units = self.like.units();
        let sink = Memory::smem_backed::<A>(
            &space,
            width,
            comptime!(Level::copied_by_cube(units)),
            Backing::new_WriteCall(RawCall::of::<A>(smem_slot_sink::<A>(
                &self.values,
                writer * slot,
                slot,
                width,
            ))),
            comptime!(Packing::Plain),
            form.clone(),
            RuntimeMap::integral(form.physical_rank()),
            ComptimeOption::new_None(),
            comptime!(Write::Replace),
            comptime!(Overhang::Masked),
        );
        sink.nested_like(&self.like)
    }

    /// Replace line `index` of the slot starting at `start` with `value`.
    #[allow(dead_code)] // Reached through its expand, from [`SmemSlot`].
    fn store_line<W: Size>(
        values: &mut Shared<[A]>,
        start: usize,
        index: usize,
        value: Vector<A, W>,
    ) {
        #[unroll]
        for j in 0..W::value() {
            values[start + index * W::value() + j] = value.extract(j);
        }
    }

    /// Line `index` summed over the `writers` slots, in writer order, cast to `T`.
    #[allow(dead_code)] // Reached through its expand, from [`SmemSlotsSum`].
    fn sum_line<T: Numeric, W: Size>(
        values: &Shared<[A]>,
        #[comptime] writers: usize,
        index: usize,
    ) -> Vector<T, W> {
        let slot = values.len() / writers;
        let mut line = Vector::<T, W>::empty();
        #[unroll]
        for j in 0..W::value() {
            let cell = line_cell(index, W::value(), j);
            let mut sum = values[cell];
            #[unroll]
            for writer in 1..writers {
                sum += values[writer * slot + cell];
            }
            line.insert(j, T::cast_from(sum));
        }
        line
    }
}

// The line width a slot backing reads or writes at, re-bound before every access so accumulators
// of distinct widths in one kernel never alias each other's scope slot.
define_size!(SlotWidth);

/// The sink that replaces cells of the slot `len` scalars long starting at `start` in `values`, in
/// lines `width` scalars wide.
#[cube]
fn smem_slot_sink<E: Numeric>(
    values: &Shared<[E]>,
    start: usize,
    #[comptime] len: usize,
    #[comptime] width: VectorSize,
) -> ErasedTensor<E, WriteOnly> {
    intrinsic!(|_| ErasedTensorExpand::new(SmemSlot::<E> {
        values: ExpandTypeClone::clone_unchecked(values),
        start,
        len,
        width,
        _e: PhantomData,
    }))
}

/// The source that sums the `writers` slots of `values`, a shared buffer of plain `A`, cast to
/// `T`, in lines `width` scalars wide.
#[cube]
fn smem_slots_sum_source<A: Numeric, T: Numeric>(
    values: &Shared<[A]>,
    #[comptime] writers: usize,
    #[comptime] width: VectorSize,
) -> ErasedTensor<T, ReadOnly> {
    intrinsic!(|_| ErasedTensorExpand::new(SmemSlotsSum::<A, T> {
        values: ExpandTypeClone::clone_unchecked(values),
        writers,
        width,
        _t: PhantomData,
    }))
}

/// A backing that replaces cells of one slot of a shared buffer, in lines `width` scalars wide.
struct SmemSlot<E: Numeric> {
    values: <Shared<[E]> as CubeType>::ExpandType,
    start: NativeExpand<usize>,
    /// Scalars a slot holds.
    len: usize,
    width: VectorSize,
    _e: PhantomData<E>,
}

impl<E: Numeric> ErasedTensorOperationsExpand<E> for SmemSlot<E> {
    fn __expand_vector_size_method(&self, _scope: &Scope) -> VectorSize {
        self.width
    }

    fn __expand_lines_method(&self, scope: &Scope) -> NativeExpand<usize> {
        (self.len / self.width).__expand_runtime_method(scope)
    }

    fn __expand_write_line_method(
        &mut self,
        scope: &Scope,
        index: NativeExpand<usize>,
        value: ExpandValue,
    ) {
        scope.register_size::<SlotWidth>(self.width);
        SmemSlotsAccumulation::<E>::__expand_store_line::<SlotWidth>(
            scope,
            &mut self.values,
            self.start,
            index,
            value.into(),
        );
    }
}

impl<E: Numeric> WritesLines<E> for SmemSlot<E> {}

/// A backing that sums the slots of a shared buffer of plain `A` in lines `width` scalars wide,
/// casting to `T`.
struct SmemSlotsSum<A: Numeric, T: Numeric> {
    values: <Shared<[A]> as CubeType>::ExpandType,
    writers: usize,
    width: VectorSize,
    _t: PhantomData<T>,
}

impl<A: Numeric, T: Numeric> ErasedTensorOperationsExpand<T> for SmemSlotsSum<A, T> {
    fn __expand_vector_size_method(&self, _scope: &Scope) -> VectorSize {
        self.width
    }

    fn __expand_lines_method(&self, scope: &Scope) -> NativeExpand<usize> {
        let scalars = self.values.__expand_len_method(scope);
        let per_line = (self.writers * self.width).__expand_runtime_method(scope);
        scalars.__expand_div_method(scope, per_line)
    }

    fn __expand_read_line_method(&self, scope: &Scope, index: NativeExpand<usize>) -> ExpandValue {
        scope.register_size::<SlotWidth>(self.width);
        SmemSlotsAccumulation::<A>::__expand_sum_line::<T, SlotWidth>(
            scope,
            &self.values,
            self.writers,
            index,
        )
        .expand
    }
}

impl<A: Numeric, T: Numeric> ReadsLines<T> for SmemSlotsSum<A, T> {}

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
        let source = |width| SmemSlotsSum::<f32, f32> {
            values: ExpandTypeClone::clone_unchecked(&values),
            writers: 2,
            width,
            _t: PhantomData,
        };
        let (wide, narrow) = (source(4), source(1));
        assert_eq!(read_width(&scope, &wide, 0), 4);
        assert_eq!(read_width(&scope, &narrow, 0), 1);
        assert_eq!(read_width(&scope, &wide, 1), 4);
    }

    #[cube]
    fn open_slots_for_test(#[comptime] reused: bool) {
        let space = comptime!(crate::space::base::Space::new(&[
            (crate::space::dimension::Dimension(0), 4),
            (crate::space::dimension::Dimension(1), 4),
        ]));
        let form = comptime!(StageForm::dense(
            &space,
            1,
            StageStorage::STRIDED,
            LineBytes(4),
        ));
        let shared = Shared::<[f32]>::new_slice(16usize);
        let tile = Memory::smem_backed::<f32>(
            &space,
            1usize,
            comptime!(Level::copied_by_cube(32)),
            Backing::new_ReadCall(RawCall::of::<f32>(smem_slots_sum_source::<f32, f32>(
                &shared, 2usize, 1usize,
            ))),
            comptime!(Packing::Plain),
            form.clone(),
            RuntimeMap::integral(form.physical_rank()),
            ComptimeOption::new_None(),
            comptime!(Write::Replace),
            comptime!(Overhang::Never),
        );
        let _acc = tile.smem_slots_accumulation_reused::<f32>(2usize, reused);
    }

    #[test]
    fn smem_slots_entry_barrier_is_gated_on_reused() {
        use cubecl::ir::dialect::synchronization::SyncOp;
        use cubecl::ir::pliron::op::Op;
        use cubecl::ir::rewrite::visit_all_ops_of_type;

        let count_syncs = |reused: bool| {
            let scope = test_scope();
            open_slots_for_test::expand(&scope, reused);
            let mut syncs = 0usize;
            let module = scope.state().module.get_operation();
            visit_all_ops_of_type::<SyncOp, _>(scope.ctx(), &mut syncs, module, |_, n, _| {
                *n += 1;
            });
            syncs
        };

        assert_eq!(count_syncs(true), 1);
        assert_eq!(count_syncs(false), 0);
    }
}
