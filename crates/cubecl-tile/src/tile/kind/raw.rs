//! Values a tile holds apart from the element their type names, each named again where it is
//! used: a value of a type naming one element ([`Raw`]: a slice, registers, a tensor map) and an
//! erased call ([`RawCall`]). A cmma fragment and a plane group accumulator need neither: they are
//! kept at [`Held`] and named again with their own `downcast`.
use std::marker::PhantomData;

use cubecl::define_size;
use cubecl::frontend::{
    AsMutExpand, AsRefExpand, CubeDebug, ExpandTypeClone, IntoExpand, PlaceExpand,
};
use cubecl::ir::{ElemType, ExpandValue, Scope, VectorSize};
use cubecl::prelude::*;
use cubecl_std::tensor::{
    ErasedIo, ErasedTensor, ErasedTensorExpand, ErasedTensorOperationsExpand, ReadsLines,
    WriteOnly, WritesLines,
};

use crate::tile::held::Held;

/// Which type a [`Raw`] value is, at whatever element it holds.
pub trait RawKind: 'static {
    /// The type at element `T`.
    type At<T: Numeric>: CubeType<ExpandType = NativeExpand<Self::At<T>>>;
}

/// A slice of a buffer.
pub struct Slice;
/// A slice of shared memory.
pub struct SharedSlice;
/// A unit's registers, in lines of `W`.
pub struct Registers<W: Size>(PhantomData<W>);
/// A TMA tensor map of tiled boxes.
pub struct TiledMap;

impl RawKind for Slice {
    type At<T: Numeric> = Box<[T]>;
}

impl RawKind for SharedSlice {
    type At<T: Numeric> = Shared<[T]>;
}

impl<W: Size> RawKind for Registers<W> {
    type At<T: Numeric> = Array<Vector<T, W>>;
}

impl RawKind for TiledMap {
    type At<T: Numeric> = TensorMap<T, Tiled>;
}

/// A value of the type `K` names, held as the value and the element it holds.
pub struct Raw<K: RawKind> {
    _kind: PhantomData<K>,
}

pub struct RawExpand<K: RawKind> {
    value: ExpandValue,
    held: ElemType,
    _kind: PhantomData<K>,
}

#[cube]
impl<K: RawKind> Raw<K> {
    /// `value`, its element kept beside it.
    pub fn of<T: Numeric>(value: K::At<T>) -> Raw<K> {
        intrinsic!(|scope| RawExpand {
            value: value.expand,
            held: T::elem_type(scope),
            _kind: PhantomData
        })
    }

    /// The value, named at `T`, the element it holds.
    pub fn at<'a, T: Numeric>(&self) -> &'a K::At<T> {
        intrinsic!(|scope| scope.create_kernel_ref(self.typed::<T>(scope)))
    }

    /// The mutable twin of [`at`](Self::at).
    pub fn at_mut<'a, T: Numeric>(&mut self) -> &'a mut K::At<T> {
        intrinsic!(|scope| scope.create_kernel_ref(self.typed::<T>(scope)))
    }
}

#[cube]
impl Raw<Slice> {
    /// Free the shared memory this slice is a window of, which the allocation traces back to its
    /// declaration.
    pub fn free(&self) {
        intrinsic!(|scope| {
            // The list a slice is a window of is the same whatever element the slice is named at.
            let slice: NativeExpand<Box<[u32]>> = self.value.into();
            let list = slice.__extract_list(scope);
            scope.register(&cubecl::ir::dialect::general::FreeOp::new(
                scope.ctx_mut(),
                list,
            ));
        })
    }

    /// The bytes of the shared memory this slice is a window of, as its declaration states them:
    /// every line its layout spans, padding included, and every plane's copy of a stage each
    /// plane owns.
    pub fn declared_bytes(&self) -> comptime_type!(usize) {
        intrinsic!(|scope| declared_bytes(scope, self.value.value(scope)))
    }
}

impl RawExpand<Slice> {
    /// Static offset, length, declared array length, element vector size, and shared-memory
    /// alignment of this slice, read directly from its IR representation.
    pub fn slice_geometry(&self, scope: &Scope) -> SliceGeometry {
        slice_geometry(scope, self.value)
    }
}

/// Static slice offset, length, array extent, vector size, and shared-memory alignment read from a
/// [`Raw<Slice>`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SliceGeometry {
    /// Static slice start offset in lines, when constant at expansion.
    pub offset_lines: Option<usize>,
    /// Static slice length in lines, when constant at expansion.
    pub length_lines: Option<usize>,
    /// Declared length of the backing array in lines, when statically sized.
    pub array_lines: Option<usize>,
    /// Vector width of each line in the backing pointer type, when statically typed.
    pub vector_width_values: Option<usize>,
    /// Declared byte alignment of the backing shared-memory allocation, when backed by one with
    /// zero pointer offset.
    pub alignment_bytes: Option<usize>,
}

impl<K: RawKind> RawExpand<K> {
    /// The value named at `T`, which must be the element it holds.
    fn typed<T: Numeric>(&self, scope: &Scope) -> NativeExpand<K::At<T>> {
        let named = T::elem_type(scope);
        assert_eq!(
            self.held, named,
            "Raw: the value holds {:?}, not {named:?}",
            self.held
        );
        self.value.into()
    }
}

/// An erased call, read from or written to, held apart from its element.
pub struct RawCall<IO> {
    _io: PhantomData<IO>,
}

pub struct RawCallExpand<IO> {
    call: ErasedTensorExpand<Held, IO>,
    held: ElemType,
}

impl<IO> Clone for RawCall<IO> {
    fn clone(&self) -> Self {
        RawCall { _io: PhantomData }
    }
}

impl<IO> Clone for RawCallExpand<IO> {
    fn clone(&self) -> Self {
        RawCallExpand {
            call: self.call.clone(),
            held: self.held,
        }
    }
}

#[cube]
impl<IO: RenamedIo> RawCall<IO> {
    /// `call`, its element kept beside it.
    pub fn of<T: Numeric>(call: ErasedTensor<T, IO>) -> RawCall<IO> {
        intrinsic!(|scope| RawCallExpand {
            call: IO::renamed(call),
            held: T::elem_type(scope)
        })
    }

    /// The call, named at `T`, the element it holds.
    pub fn call_mut<'a, T: Numeric>(&mut self) -> &'a mut ErasedTensor<T, IO> {
        intrinsic!(|scope| scope.create_kernel_ref(self.named::<T>(scope)))
    }

    /// The read-only twin of [`call_mut`](Self::call_mut).
    pub fn call<'a, T: Numeric>(&self) -> &'a ErasedTensor<T, IO> {
        intrinsic!(|scope| scope.create_kernel_ref(self.named::<T>(scope)))
    }
}

impl<IO: RenamedIo> RawCallExpand<IO> {
    /// The call named at `T`, which must be the element it holds.
    fn named<T: Numeric>(&self, scope: &Scope) -> ErasedTensorExpand<T, IO> {
        let named = T::elem_type(scope);
        assert_eq!(
            self.held, named,
            "RawCall: the call holds {:?}, not {named:?}",
            self.held
        );
        IO::renamed(self.call.clone())
    }
}

/// The visibilities a [`RawCall`] is read or written at, each renaming a call through the half
/// of the interface it offers.
pub trait RenamedIo: ErasedIo {
    /// `call`'s lines, served at `O`: the lines cross untyped, so only the name changes.
    fn renamed<E: Numeric, O: Numeric>(
        call: ErasedTensorExpand<E, Self>,
    ) -> ErasedTensorExpand<O, Self>;
}

impl RenamedIo for ReadOnly {
    fn renamed<E: Numeric, O: Numeric>(
        call: ErasedTensorExpand<E, Self>,
    ) -> ErasedTensorExpand<O, Self> {
        ErasedTensorExpand::new(Renamed { call })
    }
}

impl RenamedIo for WriteOnly {
    fn renamed<E: Numeric, O: Numeric>(
        call: ErasedTensorExpand<E, Self>,
    ) -> ErasedTensorExpand<O, Self> {
        ErasedTensorExpand::new(Renamed { call })
    }
}

/// A call's backing at another element than its own.
struct Renamed<E: Numeric, IO> {
    call: ErasedTensorExpand<E, IO>,
}

// The width a renamed line crosses at, bound to the call's own before each access.
define_size!(Width);

impl<E: Numeric, O: Numeric> ErasedTensorOperationsExpand<O> for Renamed<E, ReadOnly> {
    fn __expand_vector_size_method(&self, scope: &Scope) -> VectorSize {
        self.call.__expand_vector_size_method(scope)
    }

    fn __expand_lines_method(&self, scope: &Scope) -> NativeExpand<usize> {
        self.call.__expand_len_method(scope)
    }

    fn __expand_read_line_method(&self, scope: &Scope, index: NativeExpand<usize>) -> ExpandValue {
        scope.register_size::<Width>(self.call.__expand_vector_size_method(scope));
        self.call.__expand_read_method::<Width>(scope, index).expand
    }
}

impl<E: Numeric, O: Numeric> ReadsLines<O> for Renamed<E, ReadOnly> {}

impl<E: Numeric, O: Numeric> ErasedTensorOperationsExpand<O> for Renamed<E, WriteOnly> {
    fn __expand_vector_size_method(&self, scope: &Scope) -> VectorSize {
        self.call.__expand_vector_size_method(scope)
    }

    fn __expand_lines_method(&self, scope: &Scope) -> NativeExpand<usize> {
        self.call.__expand_len_method(scope)
    }

    fn __expand_write_line_method(
        &mut self,
        scope: &Scope,
        index: NativeExpand<usize>,
        value: ExpandValue,
    ) {
        scope.register_size::<Width>(self.call.__expand_vector_size_method(scope));
        self.call
            .__expand_write_method::<Width>(scope, index, value.into())
    }
}

impl<E: Numeric, O: Numeric> WritesLines<O> for Renamed<E, WriteOnly> {}

impl<K: RawKind> Clone for Raw<K> {
    fn clone(&self) -> Self {
        Raw { _kind: PhantomData }
    }
}

impl<K: RawKind> Clone for RawExpand<K> {
    fn clone(&self) -> Self {
        RawExpand {
            value: self.value,
            held: self.held,
            _kind: PhantomData,
        }
    }
}

impl<K: RawKind> CubeType for Raw<K> {
    type ExpandType = RawExpand<K>;
}

impl<IO: RenamedIo> CubeType for RawCall<IO> {
    type ExpandType = RawCallExpand<IO>;
}

macro_rules! expand_value {
    ($ty: ty $(, $param: ident: $bound: tt)?) => {
        impl$(<$param: $bound>)? IntoExpand for $ty {
            type Expand = Self;
            fn into_expand(self, _: &Scope) -> Self {
                self
            }
        }
        impl$(<$param: $bound>)? ExpandTypeClone for $ty {
            fn clone_unchecked(&self) -> Self {
                self.clone()
            }
        }
        impl$(<$param: $bound>)? PlaceExpand for $ty {
            fn create_mut_place(self, _: &Scope) -> Self {
                self
            }
            fn read_place(self, _: &Scope) -> Self {
                self
            }
        }
        impl$(<$param: $bound>)? CubeDebug for $ty {}
        impl$(<$param: $bound>)? AsRefExpand for $ty {
            fn __expand_ref_method(&self, _: &Scope) -> &Self {
                self
            }
        }
        impl$(<$param: $bound>)? AsMutExpand for $ty {
            fn __expand_ref_mut_method(&mut self, _: &Scope) -> &mut Self {
                self
            }
        }
    };
}

expand_value!(RawExpand<K>, K: RawKind);
expand_value!(RawCallExpand<IO>, IO: 'static);

/// The bytes of the list `slice` is a window of, read off its type: a slice of a pointer to an
/// array whose length its declaration fixes.
fn declared_bytes(scope: &Scope, slice: cubecl::ir::pliron::value::Value) -> usize {
    use cubecl::ir::interfaces::TypedExt;
    use cubecl::ir::pliron::r#type::Typed;
    use cubecl::ir::types::{PointerType, aggregate::SliceType};

    let ctx = scope.ctx();
    let ty = slice.get_type(ctx).deref(ctx);
    let SliceType { base_ty, .. } = *ty
        .downcast_ref()
        .expect("Raw::declared_bytes: a slice's value should be typed as a slice");
    let base = base_ty.deref(ctx);
    let PointerType { inner, .. } = base
        .downcast_ref()
        .expect("Raw::declared_bytes: a slice should be a window of a pointer to its list");
    inner
        .try_size(ctx)
        .expect("Raw::declared_bytes: a shared list's length is fixed where it is declared")
}

/// Static offset, length, backing array length, vector size, and shared-memory byte alignment of
/// `value`.
///
/// Inspects the slice's defining IR directly without emitting any new IR operations.
fn slice_geometry(scope: &Scope, value: ExpandValue) -> SliceGeometry {
    use cubecl::ir::{
        SliceMetadata,
        dialect::OperationPtrExt,
        interfaces::TypedExt,
        pliron::r#type::Typed,
        types::{ArrayType, PointerType},
    };

    let empty = SliceGeometry {
        offset_lines: None,
        length_lines: None,
        array_lines: None,
        vector_width_values: None,
        alignment_bytes: None,
    };
    let ExpandValue::Value(slice_val) = value else {
        return empty;
    };
    let ctx = scope.ctx();
    let Some(construct) = construct_of(ctx, slice_val) else {
        return empty;
    };

    let list = construct.operand(ctx, SliceMetadata::LIST);
    let offset_lines = eval_const_usize(ctx, construct.operand(ctx, SliceMetadata::OFFSET));
    let length_lines = eval_const_usize(ctx, construct.operand(ctx, SliceMetadata::LENGTH));
    let vector_width_values = list.try_get_vector_size(ctx);

    let array_lines = list
        .get_type(ctx)
        .deref(ctx)
        .downcast_ref::<PointerType>()
        .and_then(|ptr| {
            ptr.inner
                .deref(ctx)
                .downcast_ref::<ArrayType>()
                .map(|arr| arr.length)
        });

    let alignment_bytes = shared_base_alignment(ctx, list);

    SliceGeometry {
        offset_lines,
        length_lines,
        array_lines,
        vector_width_values,
        alignment_bytes,
    }
}

/// Declared byte alignment of a shared-memory allocation reachable from `ptr` through zero-offset
/// pointer-preserving operations only (`ReinterpretCastOp`, `CopyOp`, `CompositeExtractOp` from
/// `CompositeConstructOp`).
fn shared_base_alignment(
    ctx: &cubecl::ir::pliron::context::Context,
    mut ptr: cubecl::ir::pliron::value::Value,
) -> Option<usize> {
    use cubecl::ir::{
        AddressSpace, dialect::memory::DeclareVariableOp, pliron::operation::Operation,
    };

    loop {
        let op = ptr.defining_op()?;
        let op_dyn = Operation::get_op_dyn(op, ctx);
        if let Some(declare) = op_dyn.downcast_ref::<DeclareVariableOp>() {
            return (declare.addr_space(ctx).0 == AddressSpace::Shared)
                .then(|| declare.alignment(ctx).0);
        }
        ptr = zero_offset_source_ptr(ctx, &*op_dyn)?;
    }
}

/// Immediate zero-offset pointer source of `op_dyn`, or `None` for any offset-bearing or unknown
/// operation.
fn zero_offset_source_ptr(
    ctx: &cubecl::ir::pliron::context::Context,
    op_dyn: &dyn cubecl::ir::pliron::op::Op,
) -> Option<cubecl::ir::pliron::value::Value> {
    use cubecl::ir::dialect::general::{CopyOp, ReinterpretCastOp};

    op_dyn
        .downcast_ref::<ReinterpretCastOp>()
        .map(|cast| cast.input(ctx))
        .or_else(|| op_dyn.downcast_ref::<CopyOp>().map(|copy| copy.value(ctx)))
        .or_else(|| constructed_field(ctx, op_dyn))
}

/// The value `op_dyn` reads as a field of an aggregate; `None` unless `op_dyn` is a
/// `CompositeExtractOp` reading an existing field of an aggregate a `CompositeConstructOp` builds.
fn constructed_field(
    ctx: &cubecl::ir::pliron::context::Context,
    op_dyn: &dyn cubecl::ir::pliron::op::Op,
) -> Option<cubecl::ir::pliron::value::Value> {
    use cubecl::ir::dialect::{OperationPtrExt, vector::CompositeExtractOp};

    let extract = op_dyn.downcast_ref::<CompositeExtractOp>()?;
    let aggregate = construct_of(ctx, extract.composite(ctx))?;
    aggregate.operands(ctx).get(extract.index(ctx).0).copied()
}

/// The operation that builds `value`, where a `CompositeConstructOp` does; `None` where another
/// operation builds it, or none does.
fn construct_of(
    ctx: &cubecl::ir::pliron::context::Context,
    value: cubecl::ir::pliron::value::Value,
) -> Option<cubecl::ir::pliron::context::Ptr<cubecl::ir::pliron::operation::Operation>> {
    use cubecl::ir::dialect::{OperationPtrExt, vector::CompositeConstructOp};

    value
        .defining_op()
        .filter(|op| op.as_op::<CompositeConstructOp>(ctx).is_some())
}

/// Evaluates an IR index/integer value to a constant `usize` across slice extracts and arithmetic.
fn eval_const_usize(
    ctx: &cubecl::ir::pliron::context::Context,
    value: cubecl::ir::pliron::value::Value,
) -> Option<usize> {
    use cubecl::ir::pliron::{builtin::ops::ConstantOp, operation::Operation};

    let op = value.defining_op()?;
    let op_dyn = Operation::get_op_dyn(op, ctx);
    op_dyn
        .downcast_ref::<ConstantOp>()
        .and_then(|c| constant_op_usize(ctx, c))
        .or_else(|| {
            let field = constructed_field(ctx, &*op_dyn)?;
            eval_const_usize(ctx, field)
        })
        .or_else(|| eval_binary_usize(ctx, op, &*op_dyn))
}

/// Extracts a `usize` from a [`ConstantOp`] holding an `IndexAttr` or unsigned `IntegerAttr`.
fn constant_op_usize(
    ctx: &cubecl::ir::pliron::context::Context,
    constant: &cubecl::ir::pliron::builtin::ops::ConstantOp,
) -> Option<usize> {
    use cubecl::ir::{
        attributes::IndexAttr,
        pliron::{attribute::Attribute, builtin::attributes::IntegerAttr},
    };

    let attr = constant.get_value(ctx);
    let attr_ref: &dyn Attribute = &*attr;
    attr_ref
        .downcast_ref::<IndexAttr>()
        .map(|a| a.0)
        .or_else(|| {
            attr_ref.downcast_ref::<IntegerAttr>().and_then(|a| {
                (!a.get_type().deref(ctx).is_signed())
                    .then(|| usize::try_from(a.value().to_u64()).ok())
                    .flatten()
            })
        })
}

/// Bit width of an unsigned IR result type (`IndexType` or unsigned `IntegerType`), or `None` for
/// signed or non-integer types.
fn unsigned_result_bits(
    ctx: &cubecl::ir::pliron::context::Context,
    op: cubecl::ir::pliron::context::Ptr<cubecl::ir::pliron::operation::Operation>,
) -> Option<u32> {
    use cubecl::ir::{
        pliron::{builtin::types::IntegerType, r#type::Typed},
        types::scalar::IndexType,
    };

    let ty = op.deref(ctx).get_result(0).get_type(ctx);
    let ty_ref = ty.deref(ctx);
    ty_ref
        .downcast_ref::<IndexType>()
        .map(|_| usize::BITS)
        .or_else(|| {
            ty_ref
                .downcast_ref::<IntegerType>()
                .filter(|it| !it.is_signed())
                .map(|it| it.width())
        })
}

/// Evaluates an unsigned integer binary arithmetic op (`IAddOp`, `ISubOp`, `IMulOp`, `UDivOp`) to
/// a `usize`, declining any overflow past the IR result's bit width.
fn eval_binary_usize(
    ctx: &cubecl::ir::pliron::context::Context,
    op: cubecl::ir::pliron::context::Ptr<cubecl::ir::pliron::operation::Operation>,
    op_dyn: &dyn cubecl::ir::pliron::op::Op,
) -> Option<usize> {
    use cubecl::ir::dialect::{
        OperationPtrExt,
        math::{IAddOp, IMulOp, ISubOp, UDivOp},
    };

    let bits = unsigned_result_bits(ctx, op)?;
    let combine: fn(usize, usize) -> Option<usize> = op_dyn
        .is::<IAddOp>()
        .then_some(usize::checked_add as fn(usize, usize) -> Option<usize>)
        .or_else(|| op_dyn.is::<ISubOp>().then_some(usize::checked_sub))
        .or_else(|| op_dyn.is::<IMulOp>().then_some(usize::checked_mul))
        .or_else(|| op_dyn.is::<UDivOp>().then_some(usize::checked_div))?;
    let lhs = eval_const_usize(ctx, op.operand(ctx, 0))?;
    let rhs = eval_const_usize(ctx, op.operand(ctx, 1))?;
    let res = combine(lhs, rhs)?;
    let fits = bits >= usize::BITS || res < (1usize << bits);
    fits.then_some(res)
}

#[cfg(test)]
mod tests {
    use half::f16;

    use super::*;

    use crate::test_scope::test_scope;

    /// A slice of shared memory held at `H`, then named at `N`.
    #[cube]
    fn slice_named_at<H: Numeric, N: Numeric>() {
        let smem = Shared::<[H]>::new_slice(4usize);
        let raw = Raw::<Slice>::of::<H>(unsafe { smem.inner_ref().as_boxed_unchecked() });
        let _ = raw.at::<N>();
    }

    /// A slice is named at the element it holds.
    #[test]
    fn a_slice_is_named_at_its_element() {
        slice_named_at::expand::<f16, f16>(&test_scope());
    }

    /// A slice named at an element it does not hold is refused at expansion.
    ///
    /// Read at the wrong element, a slice addresses the wrong bytes: an `f16` slice read as `f32`
    /// takes two values for one, and nothing at runtime notices.
    #[test]
    #[should_panic(expected = "Raw: the value holds")]
    fn a_slice_refuses_another_element() {
        slice_named_at::expand::<f16, f32>(&test_scope());
    }

    /// A backing of four one-wide lines that the tests name but never read or write.
    struct Unread;

    impl<E: Numeric> ErasedTensorOperationsExpand<E> for Unread {
        fn __expand_vector_size_method(&self, _scope: &Scope) -> VectorSize {
            1
        }

        fn __expand_lines_method(&self, scope: &Scope) -> NativeExpand<usize> {
            4usize.into_expand(scope)
        }
    }

    impl<E: Numeric> ReadsLines<E> for Unread {}
    impl<E: Numeric> WritesLines<E> for Unread {}

    /// An erased call is named at the element it holds, read or written.
    #[test]
    fn an_erased_call_is_named_at_its_element() {
        let scope = test_scope();
        let read = RawCall::<ReadOnly>::__expand_of::<f16>(&scope, ErasedTensorExpand::new(Unread));
        let _ = read.__expand_call_method::<f16>(&scope);
        let mut write =
            RawCall::<WriteOnly>::__expand_of::<f16>(&scope, ErasedTensorExpand::new(Unread));
        let _ = write.__expand_call_mut_method::<f16>(&scope);
    }

    /// An erased call named at an element it does not hold is refused at expansion.
    ///
    /// The call's lines cross untyped, so a call named at the wrong element would hand its
    /// backing values of another width than it serves.
    #[test]
    #[should_panic(expected = "RawCall: the call holds")]
    fn an_erased_call_refuses_another_element() {
        let scope = test_scope();
        let read = RawCall::<ReadOnly>::__expand_of::<f16>(&scope, ErasedTensorExpand::new(Unread));
        let _ = read.__expand_call_method::<f32>(&scope);
    }

    #[cube]
    fn aligned_shared_raw(#[comptime] len: usize, #[comptime] align: usize) -> Raw<Slice> {
        let smem = Shared::<[f16]>::new_aligned_slice(len, align);
        Raw::<Slice>::of::<f16>(unsafe { smem.inner_ref().as_boxed_unchecked() })
    }

    #[cube]
    fn sub_sliced_shared_raw(#[comptime] len: usize, start: usize) -> Raw<Slice> {
        let smem = Shared::<[f16]>::new_aligned_slice(len, 128usize);
        let sub = smem.slice(start, len);
        Raw::<Slice>::of::<f16>(unsafe { sub.as_boxed_unchecked() })
    }

    #[cube]
    fn sub_sliced_dynamic_shared_raw(#[comptime] len: usize) -> Raw<Slice> {
        let smem = Shared::<[f16]>::new_aligned_slice(len, 128usize);
        let sub = smem.slice(UNIT_POS as usize, len);
        Raw::<Slice>::of::<f16>(unsafe { sub.as_boxed_unchecked() })
    }

    #[test]
    fn slice_geometry_reads_declared_shared_array_and_alignment() {
        let scope = test_scope();
        let raw = aligned_shared_raw::expand(&scope, 32, 128);
        assert_eq!(
            raw.slice_geometry(&scope),
            SliceGeometry {
                offset_lines: Some(0),
                length_lines: Some(32),
                array_lines: Some(32),
                vector_width_values: Some(1),
                alignment_bytes: Some(128),
            }
        );
    }

    #[test]
    fn slice_geometry_folds_constant_subslice_offset_and_length() {
        let scope = test_scope();
        let raw = sub_sliced_shared_raw::expand(&scope, 32, 8usize.into());
        assert_eq!(
            raw.slice_geometry(&scope),
            SliceGeometry {
                offset_lines: Some(8),
                length_lines: Some(24),
                array_lines: Some(32),
                vector_width_values: Some(1),
                alignment_bytes: Some(128),
            }
        );
    }

    #[test]
    fn slice_geometry_returns_none_for_runtime_subslice_offset() {
        let scope = test_scope();
        let raw = sub_sliced_dynamic_shared_raw::expand(&scope, 32);
        assert_eq!(
            raw.slice_geometry(&scope),
            SliceGeometry {
                offset_lines: None,
                length_lines: None,
                array_lines: Some(32),
                vector_width_values: Some(1),
                alignment_bytes: Some(128),
            }
        );
    }

    #[test]
    fn slice_geometry_returns_none_for_non_slice_constant_value() {
        let scope = test_scope();
        let empty = slice_geometry(&scope, 0usize.into_expand(&scope).expand);
        assert_eq!(
            empty,
            SliceGeometry {
                offset_lines: None,
                length_lines: None,
                array_lines: None,
                vector_width_values: None,
                alignment_bytes: None,
            }
        );
    }

    #[test]
    fn eval_const_usize_rejects_negative_signed_constant() {
        let scope = test_scope();
        let neg = (-4i32).into_expand(&scope).read_value(&scope);
        assert_eq!(eval_const_usize(scope.ctx(), neg), None);
    }
}
