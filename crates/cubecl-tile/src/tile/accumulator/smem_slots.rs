//! A shared-memory destination where each writer of a cube lands its partial in a slot of its own,
//! and a tile that reads the slots' sum back.
//!
//! Every writer replaces its own copy of the box at once, one cube barrier follows, and a read adds
//! the copies cell by cell in a fixed balanced binary tree over writer indices. No rounds, no
//! atomics, no zeroing, and each cell combines its partials in a fixed order, so the sum is the
//! same bits from run to run. Each writer's slot is stored lane-major (all lines of lane `0`, then
//! lane `1`, and so on) so threads accessing consecutive lines hit consecutive shared-memory banks
//! at any vector width with zero padding bytes. It holds a copy of the box a writer: little where
//! the box is, as a decode's output is, against the rounds a
//! [`SmemCyclicAccumulation`](super::smem_cyclic::SmemCyclicAccumulation)
//! synchronizes, which a box of fewer fragments than writers lands one writer at a time.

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
    /// Line width writers drain into each slot at (dividing `like.vector_size()`).
    #[cube(comptime)]
    sink_width: VectorSize,
}

#[cube]
pub fn smem_slots_accumulation<A: Numeric>(
    this: &Tile,
    #[comptime] writers: usize,
    #[comptime] reused: bool,
) -> SmemSlotsAccumulation<A> {
    smem_slots_accumulation_with_sink_width::<A>(this, writers, this.vector_size(), reused)
}

#[cube]
pub fn smem_slots_accumulation_with_sink_width<A: Numeric>(
    this: &Tile,
    #[comptime] writers: usize,
    #[comptime] sink_width: VectorSize,
    #[comptime] reused: bool,
) -> SmemSlotsAccumulation<A> {
    comptime!(assert!(
        writers > 0,
        "SmemSlotsAccumulation: writers should be at least 1"
    ));
    let define!(Served) = this.element();
    let space = comptime!(this.placement().space.clone());
    let width = this.vector_size();
    comptime!(assert!(
        sink_width > 0 && width.is_multiple_of(sink_width),
        "SmemSlotsAccumulation: sink_width ({sink_width}) should divide source width ({width})"
    ));
    let form = comptime!(StageForm::dense(
        &space,
        width,
        StageStorage::STRIDED,
        LineBytes(A::size().comptime() * width)
    ));
    let lines = form.cells();
    // Where the slots are opened in a loop or alias shared memory freed earlier in the cube,
    // wait for prior readers to finish before taking those bytes. Met before the declaration,
    // the barrier lets the accumulator reuse freed bytes. A single fresh open in a cube with no
    // prior shared memory has nothing to wait on.
    if reused {
        sync_cube();
    }
    let values = Shared::<[A]>::new_slice(comptime!(lines * width * writers));

    let units = this.units();
    let source = Memory::smem_backed::<Served>(
        &space,
        width,
        comptime!(Level::copied_by_cube(units)),
        Backing::new_ReadCall(RawCall::of::<Served>(smem_slots_sum_source::<A, Served>(
            &values, writers, lines, width,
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
        sink_width,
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

    /// A sink tile over the box at the accumulator's drain width (`sink_width`), suitable for
    /// opening a register or fragment accumulator that drains into [`drain`](Self::drain) without
    /// allocating an intermediate staging buffer.
    pub fn sink_tile(&self) -> Tile {
        self.sink_of_writer(0usize)
    }
}

#[cube]
impl<A: Numeric> SmemSlotsAccumulation<A> {
    /// The sink `writer` drains into: its own slot, each cell it is handed replaced.
    fn sink_of_writer(&self, writer: usize) -> Tile {
        let space = comptime!(self.like.placement().space.clone());
        let read_width = self.like.vector_size();
        let sink_width = self.sink_width;
        let read_form = comptime!(StageForm::dense(
            &space,
            read_width,
            StageStorage::STRIDED,
            LineBytes(A::size().comptime() * read_width)
        ));
        let read_lines = read_form.cells();
        let sink_form = comptime!(StageForm::dense(
            &space,
            sink_width,
            StageStorage::STRIDED,
            LineBytes(A::size().comptime() * sink_width)
        ));
        let ratio = comptime!(read_width / sink_width);
        let slot = comptime!(read_lines * read_width);
        let units = self.like.units();
        let sink = Memory::smem_backed::<A>(
            &space,
            sink_width,
            comptime!(Level::copied_by_cube(units)),
            Backing::new_WriteCall(RawCall::of::<A>(smem_slot_sink::<A>(
                &self.values,
                writer * slot,
                read_lines,
                sink_width,
                ratio,
            ))),
            comptime!(Packing::Plain),
            sink_form.clone(),
            RuntimeMap::integral(sink_form.physical_rank()),
            ComptimeOption::new_None(),
            comptime!(Write::Replace),
            comptime!(Overhang::Masked),
        );
        sink.nested_like(&self.like)
    }

    /// Replace line `index` of the lane-major slot starting at `start` with `value`.
    #[allow(dead_code)] // Reached through its expand, from [`SmemSlot`].
    fn store_line<W: Size>(
        values: &mut Shared<[A]>,
        start: usize,
        #[comptime] read_lines: usize,
        #[comptime] ratio: usize,
        index: usize,
        value: Vector<A, W>,
    ) {
        if ratio == 1 {
            #[unroll]
            for j in 0..W::value() {
                values[writer_lane_cell(start, read_lines, j, index)] = value.extract(j);
            }
        } else {
            let read_line = index / ratio;
            let lane_base = (index % ratio) * W::value();
            #[unroll]
            for j in 0..W::value() {
                values[writer_lane_cell_at(start, read_lines, lane_base + j, read_line)] =
                    value.extract(j);
            }
        }
    }

    /// Line `index` summed over the `writers` slots in a balanced binary tree, cast to `T`.
    #[allow(dead_code)] // Reached through its expand, from [`SmemSlotsSum`].
    fn sum_line<T: Numeric, W: Size>(
        values: &Shared<[A]>,
        #[comptime] writers: usize,
        #[comptime] lines: usize,
        index: usize,
    ) -> Vector<T, W> {
        let mut line = Vector::<T, W>::empty();
        #[unroll]
        for j in 0..W::value() {
            let sum = sum_writers::<A>(values, 0usize, writers, W::value(), lines, j, index);
            line.insert(j, T::cast_from(sum));
        }
        line
    }
}

/// The cell lane `lane` of `line` occupies in a writer's lane-major slot starting at `slot_start`.
#[cube(harness)]
fn writer_lane_cell(
    slot_start: usize,
    #[comptime] lines: usize,
    #[comptime] lane: usize,
    line: usize,
) -> usize {
    slot_start + line + lane * lines
}

/// The cell runtime `lane` of `line` occupies in a writer's lane-major slot starting at
/// `slot_start` (used when writers drain at a narrower width than readers sum).
#[cube(harness)]
fn writer_lane_cell_at(
    slot_start: usize,
    #[comptime] lines: usize,
    lane: usize,
    line: usize,
) -> usize {
    slot_start + line + lane * lines
}

/// The cell lane `lane` of `line` occupies in `writer`'s lane-major slot of a buffer holding
/// `lines` lines `width` cells wide per writer.
#[cube(harness)]
fn slot_lane_cell(
    #[comptime] writer: usize,
    #[comptime] width: usize,
    #[comptime] lines: usize,
    #[comptime] lane: usize,
    line: usize,
) -> usize {
    (writer * width + lane) * lines + line
}

/// Sum `count` writer slots starting at `first` for lane `lane` of line `index`, in a fixed
/// balanced binary tree so the reduction depth is `ceil(log2(count))` and bit-exact across runs.
#[cube]
fn sum_writers<A: Numeric>(
    values: &Shared<[A]>,
    #[comptime] first: usize,
    #[comptime] count: usize,
    #[comptime] width: usize,
    #[comptime] lines: usize,
    #[comptime] lane: usize,
    index: usize,
) -> A {
    if count == 1 {
        values[slot_lane_cell(first, width, lines, lane, index)]
    } else {
        sum_writers_split::<A>(values, first, count, width, lines, lane, index)
    }
}

/// Split `count > 1` writers into two balanced halves and add their sums.
#[cube]
fn sum_writers_split<A: Numeric>(
    values: &Shared<[A]>,
    #[comptime] first: usize,
    #[comptime] count: usize,
    #[comptime] width: usize,
    #[comptime] lines: usize,
    #[comptime] lane: usize,
    index: usize,
) -> A {
    let left = count / 2;
    let a = sum_writers::<A>(values, first, left, width, lines, lane, index);
    let b = sum_writers::<A>(
        values,
        first + left,
        count - left,
        width,
        lines,
        lane,
        index,
    );
    a + b
}

// The line width a slot backing reads or writes at, re-bound before every access so accumulators
// of distinct widths in one kernel never alias each other's scope slot.
define_size!(SlotWidth);

/// The sink that replaces cells of the slot holding `read_lines * ratio` lines `sink_width`
/// scalars wide starting at `start` in `values`, writing directly into the reader's lane-major
/// layout of `read_lines` lines `sink_width * ratio` scalars wide.
#[cube]
fn smem_slot_sink<E: Numeric>(
    values: &Shared<[E]>,
    start: usize,
    #[comptime] read_lines: usize,
    #[comptime] sink_width: VectorSize,
    #[comptime] ratio: usize,
) -> ErasedTensor<E, WriteOnly> {
    intrinsic!(|_| ErasedTensorExpand::new(SmemSlot::<E> {
        values: ExpandTypeClone::clone_unchecked(values),
        start,
        read_lines,
        width: sink_width,
        ratio,
        _e: PhantomData,
    }))
}

/// The source that sums the `writers` slots of `values`, a lane-major shared buffer of plain `A`
/// holding `lines` lines `width` scalars wide per writer, cast to `T`.
#[cube]
fn smem_slots_sum_source<A: Numeric, T: Numeric>(
    values: &Shared<[A]>,
    #[comptime] writers: usize,
    #[comptime] lines: usize,
    #[comptime] width: VectorSize,
) -> ErasedTensor<T, ReadOnly> {
    intrinsic!(|_| ErasedTensorExpand::new(SmemSlotsSum::<A, T> {
        values: ExpandTypeClone::clone_unchecked(values),
        writers,
        lines,
        width,
        _t: PhantomData,
    }))
}

/// A backing that replaces cells of one lane-major slot of a shared buffer, in lines `width`
/// scalars wide, laid out for readers summing `read_lines` lines `width * ratio` scalars wide.
struct SmemSlot<E: Numeric> {
    values: <Shared<[E]> as CubeType>::ExpandType,
    start: NativeExpand<usize>,
    /// Reader lines a slot holds.
    read_lines: usize,
    width: VectorSize,
    /// Reader width divided by writer width (`>= 1`).
    ratio: usize,
    _e: PhantomData<E>,
}

impl<E: Numeric> ErasedTensorOperationsExpand<E> for SmemSlot<E> {
    fn __expand_vector_size_method(&self, _scope: &Scope) -> VectorSize {
        self.width
    }

    fn __expand_lines_method(&self, scope: &Scope) -> NativeExpand<usize> {
        (self.read_lines * self.ratio).__expand_runtime_method(scope)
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
            self.read_lines,
            self.ratio,
            index,
            value.into(),
        );
    }
}

impl<E: Numeric> WritesLines<E> for SmemSlot<E> {}

/// A backing that sums the lane-major slots of a shared buffer of plain `A` in lines `width`
/// scalars wide, casting to `T`.
struct SmemSlotsSum<A: Numeric, T: Numeric> {
    values: <Shared<[A]> as CubeType>::ExpandType,
    writers: usize,
    lines: usize,
    width: VectorSize,
    _t: PhantomData<T>,
}

impl<A: Numeric, T: Numeric> ErasedTensorOperationsExpand<T> for SmemSlotsSum<A, T> {
    fn __expand_vector_size_method(&self, _scope: &Scope) -> VectorSize {
        self.width
    }

    fn __expand_lines_method(&self, scope: &Scope) -> NativeExpand<usize> {
        self.lines.__expand_runtime_method(scope)
    }

    fn __expand_read_line_method(&self, scope: &Scope, index: NativeExpand<usize>) -> ExpandValue {
        scope.register_size::<SlotWidth>(self.width);
        SmemSlotsAccumulation::<A>::__expand_sum_line::<T, SlotWidth>(
            scope,
            &self.values,
            self.writers,
            self.lines,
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
            lines: 16 / (2 * width),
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
                &shared, 2usize, 8usize, 1usize,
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

    /// Writer and reader lane-major slot indices agree for every `(writer, line, lane)`, form a
    /// bijection over the unpadded shared-memory slice, and advance by 1 across consecutive lines
    /// so threads accessing consecutive lines hit distinct banks regardless of vector width.
    #[test]
    fn lane_major_slot_layout_is_bijective_and_unit_stride_across_lines() {
        for (writers, lines, width) in [(1, 8, 1), (4, 16, 4), (8, 32, 8), (3, 7, 2)] {
            let total = writers * lines * width;
            let mut seen = vec![false; total];
            for writer in 0..writers {
                let slot_start = writer * lines * width;
                for lane in 0..width {
                    let mut prev = None;
                    for line in 0..lines {
                        let w_idx = writer_lane_cell(slot_start, lines, lane, line);
                        let r_idx = slot_lane_cell(writer, width, lines, lane, line);
                        assert_eq!(w_idx, r_idx);
                        assert!(w_idx < total);
                        assert!(!seen[w_idx], "duplicate slot cell {w_idx}");
                        seen[w_idx] = true;
                        if let Some(p) = prev {
                            assert_eq!(w_idx, p + 1);
                        }
                        prev = Some(w_idx);
                    }
                }
            }
            assert!(seen.into_iter().all(|v| v));
        }
    }

    /// Summing `writers` slots emits `writers - 1` additions per lane in a balanced binary tree of
    /// depth `ceil(log2(writers))`, cutting serial addition latency versus a linear chain.
    #[test]
    fn sum_line_reduces_writers_in_balanced_binary_tree() {
        use cubecl::ir::dialect::math::FAddOp;
        use cubecl::ir::pliron::{
            builtin::op_interfaces::OneResultInterface, context::Ptr, op::Op, operation::Operation,
            value::Value,
        };
        use cubecl::ir::rewrite::visit_all_ops_of_type;
        use std::collections::HashMap;

        fn add_depth(
            ctx: &cubecl::ir::pliron::context::Context,
            val: Value,
            memo: &mut HashMap<Ptr<Operation>, usize>,
        ) -> usize {
            let Some(op) = val.defining_op() else {
                return 0;
            };
            if let Some(&d) = memo.get(&op) {
                return d;
            }
            let Some(add) = Operation::get_op::<FAddOp>(op, ctx) else {
                return 0;
            };
            let lhs = add_depth(ctx, add.lhs(ctx), memo);
            let rhs = add_depth(ctx, add.rhs(ctx), memo);
            let depth = 1 + lhs.max(rhs);
            memo.insert(op, depth);
            depth
        }

        for (writers, expected_depth) in [(1, 0), (2, 1), (3, 2), (4, 2), (8, 3)] {
            let width = 4usize;
            let lines = 8usize;
            let scope = test_scope();
            let values = Shared::<[f32]>::__expand_new_slice(&scope, writers * lines * width);
            let source = SmemSlotsSum::<f32, f32> {
                values: ExpandTypeClone::clone_unchecked(&values),
                writers,
                lines,
                width,
                _t: PhantomData,
            };
            let index: NativeExpand<usize> = 0usize.into_expand(&scope);
            let _ = source.__expand_read_line_method(&scope, index);

            let mut adds = Vec::new();
            let module = scope.state().module.get_operation();
            visit_all_ops_of_type::<FAddOp, _>(scope.ctx(), &mut adds, module, |_, out, op| {
                out.push(op);
            });
            assert_eq!(adds.len(), (writers - 1) * width, "writers={writers}");

            let mut memo = HashMap::new();
            let max_depth = adds
                .iter()
                .map(|add| add_depth(scope.ctx(), add.get_result(scope.ctx()), &mut memo))
                .max()
                .unwrap_or(0);
            assert_eq!(max_depth, expected_depth, "writers={writers}");
        }
    }

    /// Scalar writers (`sink_width = 1`) draining into a vectorized (`read_width > 1`) slots
    /// accumulator map every `(writer, scalar_index)` onto the exact same lane-major cell that
    /// `SmemSlotsSum` reads at `(writer, scalar_index / read_width, scalar_index % read_width)`.
    #[test]
    fn scalar_sink_lane_major_slot_layout_matches_vectorized_reader() {
        for (writers, read_lines, read_width) in [(1, 8, 1), (4, 16, 4), (8, 32, 8), (3, 7, 2)] {
            let total = writers * read_lines * read_width;
            let mut seen = vec![false; total];
            for writer in 0..writers {
                let slot_start = writer * read_lines * read_width;
                for scalar_idx in 0..(read_lines * read_width) {
                    let read_line = scalar_idx / read_width;
                    let lane = scalar_idx % read_width;
                    let w_idx = writer_lane_cell_at(slot_start, read_lines, lane, read_line);
                    let r_idx = slot_lane_cell(writer, read_width, read_lines, lane, read_line);
                    assert_eq!(w_idx, r_idx);
                    assert!(w_idx < total);
                    assert!(!seen[w_idx], "duplicate slot cell {w_idx}");
                    seen[w_idx] = true;
                }
            }
            assert!(seen.into_iter().all(|v| v));
        }
    }

    #[cube]
    fn open_scalar_slots_for_test(#[comptime] read_width: usize, #[comptime] reused: bool) {
        let space = comptime!(crate::space::base::Space::new(&[
            (crate::space::dimension::Dimension(0), 4),
            (crate::space::dimension::Dimension(1), 8),
        ]));
        let form = comptime!(StageForm::dense(
            &space,
            read_width,
            StageStorage::STRIDED,
            LineBytes(4 * read_width),
        ));
        let lines = form.cells();
        let shared = Shared::<[f32]>::new_slice(comptime!(lines * read_width * 2));
        let tile = Memory::smem_backed::<f32>(
            &space,
            read_width,
            comptime!(Level::copied_by_cube(32)),
            Backing::new_ReadCall(RawCall::of::<f32>(smem_slots_sum_source::<f32, f32>(
                &shared, 2usize, lines, read_width,
            ))),
            comptime!(Packing::Plain),
            form.clone(),
            RuntimeMap::integral(form.physical_rank()),
            ComptimeOption::new_None(),
            comptime!(Write::Replace),
            comptime!(Overhang::Never),
        );
        let acc = tile.smem_slots_accumulation_scalar_reused::<f32>(2usize, reused);
        let sink = acc.sink_tile();
        let sink_w = sink.vector_size();
        let src_w = acc.source().vector_size();
        comptime!(assert_eq!(sink_w, 1));
        comptime!(assert_eq!(src_w, read_width));
    }

    #[test]
    fn smem_slots_scalar_sink_drains_scalar_and_reads_vectorized() {
        use cubecl::ir::dialect::synchronization::SyncOp;
        use cubecl::ir::pliron::op::Op;
        use cubecl::ir::rewrite::visit_all_ops_of_type;

        for (read_width, reused, expected_syncs) in [(4, false, 0), (8, true, 1)] {
            let scope = test_scope();
            open_scalar_slots_for_test::expand(&scope, read_width, reused);
            let mut syncs = 0usize;
            let module = scope.state().module.get_operation();
            visit_all_ops_of_type::<SyncOp, _>(scope.ctx(), &mut syncs, module, |_, n, _| {
                *n += 1;
            });
            assert_eq!(syncs, expected_syncs);
        }
    }
}
