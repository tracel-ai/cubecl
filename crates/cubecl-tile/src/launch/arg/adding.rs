//! A tile whose writes replace each line on a first turn and add into it after: the carry a
//! [`Relay`](crate::launch::Relay)'s turns pass on and a
//! [`LastArrival`](crate::launch::LastArrival)'s slot share it.

use core::marker::PhantomData;

use cubecl::ir::{ExpandValue, VectorSize};
use cubecl::prelude::*;
use cubecl::unexpanded;
use cubecl_std::tensor::{
    ErasedTensor, ErasedTensorExpand, ErasedTensorOperationsExpand, WriteOnly, WritesLines,
};

use crate::algebra::monoid::Monoid;
use crate::kind::Write;
use crate::launch::arg::tensor::TileTensor;
use crate::layout::storage::runtime_geometry::RuntimeGeometry;
use crate::operand::storage::Schedule;
use crate::space::partition::base::Partitioning;
use crate::tile::base::Tile;
use crate::tile::kind::memory::global::GlobalOperand;

/// `arg` under `partitioning` as a tile whose writes replace each line where `first` and combine
/// into it under `monoid` otherwise.
#[cube]
pub fn combining_tile<E: Numeric, V: Size>(
    arg: &mut TileTensor<'_>,
    partitioning: &Partitioning,
    first: bool,
    #[comptime] monoid: Monoid,
) -> Tile {
    let space = comptime!(partitioning.clone());
    let lines = arg.lines::<E, V>();
    let geometry = RuntimeGeometry::of_tensor::<Vector<E, V>>(
        lines,
        comptime!(arg.spec().projection().physical_rank()),
    );
    GlobalOperand::sink(
        combining_sink::<E, V>(lines, first, monoid),
        geometry,
        V::value(),
        space.space().clone(),
        comptime!(arg.spec().clone()),
        comptime!(Write::Exclusive(Schedule::Sequential)),
    )
    .tile::<E>(space.levels().to_vec())
}

/// `arg` under `partitioning` as a tile whose writes replace each line where `first` and add into
/// it otherwise: a relay's carry, which its first turn replaces and every later one adds into, and
/// a [`LastArrival`](crate::launch::LastArrival)'s slot, which the last run to arrive adds the
/// others' parts into.
#[cube]
pub fn adding_tile<E: Numeric, V: Size>(
    arg: &mut TileTensor<'_>,
    partitioning: &Partitioning,
    first: bool,
) -> Tile {
    combining_tile::<E, V>(arg, partitioning, first, Monoid::Sum)
}

/// The erased tensor over the carry that replaces each line written on the `first` turn and
/// combines into it under `monoid` on every other.
///
/// A constructor here rather than beside cubecl-std's erased tensors, as the atomic sink's is:
/// what a write *means* is the tile's statement, and cubecl-std's own backings all replace.
// `N` is read by the expansion, which is where a `Size` has a value.
#[allow(clippy::extra_unused_type_parameters)]
fn combining_sink<E: Numeric, N: Size>(
    _values: &Tensor<Vector<E, N>>,
    _first: bool,
    _monoid: Monoid,
) -> ErasedTensor<E, WriteOnly> {
    unexpanded!()
}

mod combining_sink {
    use super::*;

    pub fn expand<E: Numeric, N: Size>(
        _scope: &Scope,
        values: &<Tensor<Vector<E, N>> as CubeType>::ExpandType,
        first: NativeExpand<bool>,
        monoid: Monoid,
    ) -> ErasedTensorExpand<E, WriteOnly> {
        ErasedTensorExpand::new(CombiningSink::<E, N> {
            values: ExpandTypeClone::clone_unchecked(values),
            first,
            monoid,
            _n: PhantomData,
        })
    }
}

/// A backing that writes each line on the first turn and combines into it under `monoid` on the
/// rest: a read and a write, not an atomic, so it declares [`WritesLines`] alone.
struct CombiningSink<E: Numeric, N: Size> {
    values: <Tensor<Vector<E, N>> as CubeType>::ExpandType,
    first: NativeExpand<bool>,
    monoid: Monoid,
    _n: PhantomData<N>,
}

impl<E: Numeric, N: Size> ErasedTensorOperationsExpand<E> for CombiningSink<E, N> {
    fn __expand_vector_size_method(&self, scope: &Scope) -> VectorSize {
        <N as Size>::__expand_value(scope)
    }

    /// The buffer's lines, not the tensor's: a pitched buffer holds lines past its shape's
    /// product, and the rows a layout addresses there are written like any other.
    fn __expand_lines_method(&self, scope: &Scope) -> NativeExpand<usize> {
        self.values.__expand_buffer_len_method(scope)
    }

    fn __expand_write_line_method(
        &mut self,
        scope: &Scope,
        index: NativeExpand<usize>,
        value: ExpandValue,
    ) {
        combining_line::expand::<E, N>(
            scope,
            &mut self.values,
            index,
            value.into(),
            self.first,
            self.monoid,
        );
    }
}

impl<E: Numeric, N: Size> WritesLines<E> for CombiningSink<E, N> {}

/// One line of the carry: `value` on the first turn, combined under `monoid` after.
#[cube]
fn combining_line<E: Numeric, N: Size>(
    values: &mut Tensor<Vector<E, N>>,
    index: usize,
    value: Vector<E, N>,
    first: bool,
    #[comptime] monoid: Monoid,
) {
    if first {
        values[index] = value;
    } else {
        let existing = values[index];
        values[index] = monoid.combine::<Vector<E, N>>(existing, value);
    }
}
