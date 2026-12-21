//! A shared-memory destination planes add into atomically, and a tile that reads the sum back.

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

/// A cube's shared-memory accumulator over one box, summing in the element it was opened with,
/// read back at the element of the tile it was opened over.
#[derive(CubeType)]
pub struct SmemAccumulation {
    /// Writes add into the cell atomically.
    sink: Tile,
    /// Reads the sum back at the opened tile's element; valid only once every plane has drained
    /// and the cube has synced.
    source: Tile,
}

#[cube]
impl SmemAccumulation {
    /// The tile a writer adds its partial into.
    pub fn sink(&self) -> &Tile {
        &self.sink
    }

    /// The tile a writer adds its partial into, to write through: a copy into it
    /// ([`Tile::copy_from`], [`Tile::dequantize_from`]) adds into each cell atomically.
    pub fn sink_mut(&mut self) -> &mut Tile {
        &mut self.sink
    }

    /// The tile the sum is read from once every writer has added in.
    pub fn source(&self) -> &Tile {
        &self.source
    }
}

#[cube]
pub fn smem_accumulation<A: Numeric>(this: &Tile) -> SmemAccumulation {
    let define!(Served) = this.element();
    let space = comptime!(this.placement().space.clone());
    let elem_bytes = A::size().comptime();
    let form = comptime!(StageForm::dense(
        &space,
        1,
        StageStorage::STRIDED,
        LineBytes(elem_bytes)
    ));
    let cells = form.cells();
    // The previous open from this call site may still be read; let it finish first. Met
    // before the declaration, the barrier lets the accumulator take the bytes of shared memory
    // freed before it, which the compiler reuses only past a barrier ahead of the first use.
    sync_cube();
    let values = Shared::<[Atomic<A>]>::new_slice(cells);
    let mut cell = UNIT_POS as usize;
    while cell < cells {
        values[cell].store(A::from_int(0));
        cell += CUBE_DIM as usize;
    }
    sync_cube();

    let units = this.units();
    let sink = Memory::smem_backed::<A>(
        &space,
        1usize,
        comptime!(Level::copied_by_cube(units)),
        Backing::new_WriteCall(RawCall::of::<A>(smem_accumulate_sink::<A>(&values))),
        comptime!(Packing::Plain),
        form.clone(),
        RuntimeMap::integral(form.physical_rank()),
        ComptimeOption::new_None(),
        comptime!(Write::Accumulate),
        comptime!(Overhang::Masked),
    );
    let source = Memory::smem_backed::<Served>(
        &space,
        1usize,
        comptime!(Level::copied_by_cube(units)),
        Backing::new_ReadCall(RawCall::of::<Served>(smem_load_source::<A, Served>(
            &values,
        ))),
        comptime!(Packing::Plain),
        form.clone(),
        RuntimeMap::integral(form.physical_rank()),
        ComptimeOption::new_None(),
        comptime!(Write::Replace),
        comptime!(Overhang::Never),
    );
    SmemAccumulation {
        sink: sink.nested_like(this),
        source: source.nested_like(this),
    }
}

/// The sink that adds into `values`, a shared buffer of atomics, one scalar per line.
#[cube]
fn smem_accumulate_sink<E: Numeric>(values: &Shared<[Atomic<E>]>) -> ErasedTensor<E, WriteOnly> {
    intrinsic!(|_| ErasedTensorExpand::new(SmemAccumulate::<E> {
        values: ExpandTypeClone::clone_unchecked(values),
        _e: PhantomData,
    }))
}

/// The source that loads `values`, a shared buffer of atomics summing in `A`, cast to `T`, one
/// scalar per line.
#[cube]
fn smem_load_source<A: Numeric, T: Numeric>(
    values: &Shared<[Atomic<A>]>,
) -> ErasedTensor<T, ReadOnly> {
    intrinsic!(|_| ErasedTensorExpand::new(SmemLoad::<A, T> {
        values: ExpandTypeClone::clone_unchecked(values),
        _t: PhantomData,
    }))
}

/// A backing that adds into a shared buffer of `Atomic<E>`. Writes and never reads.
struct SmemAccumulate<E: Numeric> {
    values: <Shared<[Atomic<E>]> as CubeType>::ExpandType,
    _e: PhantomData<E>,
}

impl<E: Numeric> ErasedTensorOperationsExpand<E> for SmemAccumulate<E> {
    fn __expand_vector_size_method(&self, _scope: &Scope) -> VectorSize {
        1
    }

    fn __expand_lines_method(&self, scope: &Scope) -> NativeExpand<usize> {
        self.values.__expand_len_method(scope)
    }

    fn __expand_write_line_method(
        &mut self,
        scope: &Scope,
        index: NativeExpand<usize>,
        value: ExpandValue,
    ) {
        accumulate_cell::expand::<E>(scope, &self.values, index, value.into());
    }
}

impl<E: Numeric> WritesLines<E> for SmemAccumulate<E> {}

/// A backing that loads out of a shared buffer of `Atomic<A>`, casting to `T`.
struct SmemLoad<A: Numeric, T: Numeric> {
    values: <Shared<[Atomic<A>]> as CubeType>::ExpandType,
    _t: PhantomData<T>,
}

impl<A: Numeric, T: Numeric> ErasedTensorOperationsExpand<T> for SmemLoad<A, T> {
    fn __expand_vector_size_method(&self, _scope: &Scope) -> VectorSize {
        1
    }

    fn __expand_lines_method(&self, scope: &Scope) -> NativeExpand<usize> {
        self.values.__expand_len_method(scope)
    }

    fn __expand_read_line_method(&self, scope: &Scope, index: NativeExpand<usize>) -> ExpandValue {
        load_cell::expand::<A, T>(scope, &self.values, index).expand
    }
}

impl<A: Numeric, T: Numeric> ReadsLines<T> for SmemLoad<A, T> {}

/// Add one line, one scalar wide, into its cell.
#[cube]
fn accumulate_cell<E: Numeric>(
    values: &Shared<[Atomic<E>]>,
    index: usize,
    value: Vector<E, Const<1>>,
) {
    values[index].fetch_add(value.extract(0usize));
}

/// Load one cell as a line one scalar wide, cast to `T`.
#[cube]
fn load_cell<A: Numeric, T: Numeric>(
    values: &Shared<[Atomic<A>]>,
    index: usize,
) -> Vector<T, Const<1>> {
    Vector::new(T::cast_from(values[index].load()))
}
