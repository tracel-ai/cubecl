//! An output several instances accumulate into, as a single launch argument.

use cubecl::define_size;
use cubecl::ir::{ExpandValue, VectorSize, features::AtomicUsage};
use cubecl::prelude::*;
use cubecl::unexpanded;
use cubecl_std::tensor::{
    ErasedTensor, ErasedTensorExpand, ErasedTensorOperationsExpand, WriteOnly, WritesLines,
};

use crate::layout::storage::runtime_geometry::RuntimeGeometry;
use crate::operand::storage::Write;
use crate::space::partition::base::Partitioning;
use crate::spec::base::TileSpec;
use crate::tile::base::Tile;
use crate::tile::kind::memory::global::GlobalOperand;

/// An output several instances accumulate into, as a single launch argument, in lines of
/// `vector_value_count` values.
///
/// # Assumptions
///
/// The buffer arrives holding zero: the atomic only ever adds.
#[derive(CubeType, CubeLaunch)]
pub struct AccumulateArg<'a, E: Numeric> {
    pub tensor: &'a Tensor<Atomic<E>>,
    /// The width a line is added in: the buffer's own elements are scalar.
    #[cube(comptime)]
    pub vector_value_count: usize,
    #[cube(comptime)]
    pub spec: TileSpec,
}

#[cube]
impl<'a, E: Numeric> AccumulateArg<'a, E> {
    /// Serve the output as a [`Tile`] that accumulates into it in lines of its width.
    pub fn tile_mut(&mut self, partitioning: &Partitioning) -> Tile {
        let space = comptime!(partitioning.clone());
        // An atomic element is scalar, so these strides are already in scalars.
        let geometry = RuntimeGeometry::of_tensor::<Atomic<E>>(
            self.tensor,
            comptime!(self.spec.projection().physical_rank()),
        );
        let sink = atomic_sink::<E>(self.tensor, comptime!(self.vector_value_count));
        GlobalOperand::sink(
            sink,
            geometry,
            comptime!(self.vector_value_count),
            space.space().clone(),
            comptime!(self.spec.clone()),
            Write::Accumulate,
        )
        .tile::<E>(space.levels().to_vec())
    }
}

/// The erased tensor over an atomic buffer, accumulating in lines of `width`.
fn atomic_sink<E: Numeric>(
    _values: &Tensor<Atomic<E>>,
    _width: usize,
) -> ErasedTensor<E, WriteOnly> {
    unexpanded!()
}

mod atomic_sink {
    use super::*;

    pub fn expand<E: Numeric>(
        _scope: &Scope,
        values: &<Tensor<Atomic<E>> as CubeType>::ExpandType,
        width: usize,
    ) -> ErasedTensorExpand<E, WriteOnly> {
        ErasedTensorExpand::new(AtomicErasedTensorOperationsExpand::<E> {
            values: ExpandTypeClone::clone_unchecked(values),
            width,
        })
    }
}

/// A write-only backing that accumulates into an `Atomic<E>` buffer in lines of `width`.
struct AtomicErasedTensorOperationsExpand<E: Numeric> {
    values: <Tensor<Atomic<E>> as CubeType>::ExpandType,
    width: usize,
}

// The line a write hands over, typed at the width it is added in: registered where the write
// expands and read nowhere after.
define_size!(Line);

impl<E: Numeric> ErasedTensorOperationsExpand<E> for AtomicErasedTensorOperationsExpand<E> {
    fn __expand_vector_size_method(&self, _scope: &Scope) -> VectorSize {
        self.width
    }

    /// In lines of `width`, as the trait counts them, off a buffer whose own elements are scalar:
    /// the buffer's, not the tensor's, since a pitched buffer holds cells past its shape's product.
    fn __expand_lines_method(&self, scope: &Scope) -> NativeExpand<usize> {
        let scalars = self.values.__expand_buffer_len_method(scope);
        let width = self.width.__expand_runtime_method(scope);
        scalars.__expand_div_method(scope, width)
    }

    fn __expand_write_line_method(
        &mut self,
        scope: &Scope,
        index: NativeExpand<usize>,
        value: ExpandValue,
    ) {
        scope.register_size::<Line>(self.width);
        accumulate_line::expand::<E, Line>(scope, &self.values, index, value.into());
    }
}

impl<E: Numeric> WritesLines<E> for AtomicErasedTensorOperationsExpand<E> {}

/// Accumulate one line into the buffer, at the line's own offset: one add of the whole line where
/// the device adds a vector of `E` atomically at that width, `N` scalar adds otherwise.
#[cube]
fn accumulate_line<E: Numeric, N: Size>(
    values: &Tensor<Atomic<E>>,
    index: usize,
    value: Vector<E, N>,
) {
    let (width, adds) = (N::value(), adds_lines::<E, N>());
    if comptime!(width > 1 && adds) {
        add_whole_line::<E, N>(values, index, value);
    } else {
        add_line_by_values::<E, N>(values, index, value);
    }
}

/// Accumulate one line into the buffer with one atomic add of the whole line.
#[cube]
fn add_whole_line<E: Numeric, N: Size>(
    values: &Tensor<Atomic<E>>,
    index: usize,
    value: Vector<E, N>,
) {
    let lines = values.as_slice().with_vector_size::<N>();
    lines[index].fetch_add(value);
}

/// Accumulate one line into the buffer with an atomic add of each of its `N` values.
#[cube]
fn add_line_by_values<E: Numeric, N: Size>(
    values: &Tensor<Atomic<E>>,
    index: usize,
    value: Vector<E, N>,
) {
    let base = index * N::value();
    #[unroll]
    for k in 0..N::value() {
        values[base + k].fetch_add(value.extract(k));
    }
}

/// Whether the device adds a vector of `N` `E`s atomically, read off its properties at expansion.
// `E` and `N` are read by the expansion, which is where a type has its element and size.
#[allow(clippy::extra_unused_type_parameters)]
#[cube]
fn adds_lines<E: Numeric, N: Size>() -> comptime_type!(bool) {
    intrinsic!(|scope| {
        let line = Type::atomic(E::elem_type(scope).with_vector_size(N::__expand_value(scope)));
        scope
            .state()
            .device_properties
            .as_ref()
            .is_some_and(|properties| {
                properties
                    .atomic_type_usage(line)
                    .contains(AtomicUsage::Add)
            })
    })
}
