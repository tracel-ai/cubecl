use alloc::vec;
use core::ops::{Deref, DerefMut};
use pliron::{builtin::ops::FuncOp, r#type::TypeHandle, value::DefiningEntity};

use alloc::boxed::Box;

use crate::{
    self as cubecl,
    frontend::container::iter::{SizedContainer, SizedContainerExpand},
    unexpanded,
};
use cubecl::prelude::*;
use cubecl_ir::{
    ExpandValue, OpInserter, SliceMetadata, VectorSize,
    attributes::{ATTR_BUFFER_BINDING, BufferBindingAttr, FuncInterface},
    dialect::{OperationPtrExt, general::ReinterpretCastOp, vector::CompositeConstructOp},
    interfaces::{TypedExt, aliasing::PointerExt},
    pliron::{context::Context, printable::Printable, r#type::Typed, value::Value},
    types::{
        ArrayType, AtomicType, PointerType, RuntimeArrayType, VectorType, aggregate::SliceType,
    },
};

pub type SliceExpand<T> = NativeExpand<[T]>;

#[derive(Clone, Copy)]
pub struct ReadOnly;
#[derive(Clone, Copy)]
pub struct ReadWrite;

pub trait SliceVisibility: Clone + Copy + Send + Sync + 'static {}

impl SliceVisibility for ReadOnly {}

impl SliceVisibility for ReadWrite {}

impl<E: SliceElement> SliceExpand<E> {
    pub fn __extract_list(&self, scope: &Scope) -> Value {
        scope.extract_field(self.value(scope), SliceMetadata::LIST)
    }

    pub fn __extract_offset(&self, scope: &Scope) -> NativeExpand<usize> {
        let field = scope.extract_field(self.value(scope), SliceMetadata::OFFSET);
        field.into()
    }

    pub fn __extract_length(&self, scope: &Scope) -> NativeExpand<usize> {
        let field = scope.extract_field(self.value(scope), SliceMetadata::LENGTH);
        field.into()
    }
}

pub(crate) fn buffer_idx(scope: &Scope, list: Value) -> usize {
    buffer_binding(scope, list).buffer_pos
}

pub(crate) fn ext_meta_idx(scope: &Scope, list: Value) -> usize {
    buffer_binding(scope, list)
        .ext_meta_pos
        .expect("Should have ext meta")
}

fn buffer_binding(scope: &Scope, list: Value) -> BufferBindingAttr {
    let ctx = scope.ctx();
    let (entry_block, idx) = match list.defining_entity() {
        // Op is only allowed as a source for pointers (i.e. slice), so chase the pointer to its root
        DefiningEntity::Op(_) => {
            let block = list
                .get_root_ptr_defining_block(ctx)
                .expect("Should be block arg");
            let idx = list.find_root_index(ctx);
            (block, idx)
        }
        DefiningEntity::Block(block) => (block, list.find_index(ctx)),
    };
    let func = entry_block.deref(ctx).get_parent_op(ctx).unwrap();
    let func = func.as_op::<FuncOp>(ctx).expect("Should be function");
    *func
        .get_arg_attr::<BufferBindingAttr>(scope.ctx(), idx, &ATTR_BUFFER_BINDING)
        .expect("Should be buffer binding")
}

pub trait SliceVectorExt<E: Scalar, N: Size> {
    fn with_vector_size<N2: Size>(&self) -> &[Vector<E, N2>] {
        unexpanded!()
    }
    fn with_vector_size_mut<N2: Size>(&mut self) -> &mut [Vector<E, N2>] {
        unexpanded!()
    }
    fn __expand_with_vector_size<'infer, N2: Size>(
        scope: &Scope,
        this: &'infer SliceExpand<Vector<E, N>>,
    ) -> &'infer SliceExpand<Vector<E, N2>> {
        this.__expand_with_vector_size_method(scope)
    }
    fn __expand_with_vector_size_mut<'infer, N2: Size>(
        scope: &Scope,
        this: &'infer mut SliceExpand<Vector<E, N>>,
    ) -> &'infer mut SliceExpand<Vector<E, N2>> {
        this.__expand_with_vector_size_mut_method(scope)
    }
}

impl<E: Scalar, N: Size> SliceVectorExt<E, N> for [Vector<E, N>] {}
impl<E: Scalar, N: Size> SliceExpand<Vector<E, N>> {
    pub fn __expand_with_vector_size_method<'infer, N2: Size>(
        &'infer self,
        scope: &Scope,
    ) -> &'infer SliceExpand<Vector<E, N2>> {
        let slice = self.with_vector_size_inner::<N2>(scope);
        scope.create_kernel_ref(slice)
    }

    pub fn __expand_with_vector_size_mut_method<'infer, N2: Size>(
        &'infer mut self,
        scope: &Scope,
    ) -> &'infer mut SliceExpand<Vector<E, N2>> {
        let slice = self.with_vector_size_inner::<N2>(scope);
        scope.create_kernel_ref(slice)
    }
}

impl<E: Scalar, N: Size> SliceExpand<Vector<E, N>> {
    fn with_vector_size_inner<N2: Size>(&self, scope: &Scope) -> SliceExpand<Vector<E, N2>> {
        let vector_size = N2::__expand_value(scope);
        let list = self.__extract_list(scope);

        let length = self.__extract_length(scope);
        let offset = self.__extract_offset(scope);

        let current = list.vector_size(scope.ctx());

        if vector_size == current {
            return self.expand.into();
        }

        let new_ptr_ty = change_list_vectorization(scope.ctx_mut(), list, vector_size);
        let reinterpret = ReinterpretCastOp::new(scope.ctx_mut(), new_ptr_ty, list);
        let new_ptr = scope.register_with_result(&reinterpret);

        if current < vector_size {
            let ratio = vector_size / current;
            let offset = offset.__expand_div_method(scope, ratio.into());
            let length = length.__expand_div_method(scope, ratio.into());
            from_raw_parts(scope, new_ptr, offset, length)
        } else {
            let ratio = current / vector_size;
            let offset = offset.__expand_mul_method(scope, ratio.into());
            let length = length.__expand_mul_method(scope, ratio.into());
            from_raw_parts(scope, new_ptr, offset, length)
        }
    }
}

/// A slice of atomic scalars viewed as atomic vectors: what a vector atomic operation, such as an
/// add of a whole vector at once, takes. The slice's offset and length must be multiples of the
/// vector size.
pub trait SliceAtomicVectorExt<E: Scalar> {
    fn with_vector_size<N: Size>(&self) -> &[Atomic<Vector<E, N>>] {
        unexpanded!()
    }
    fn __expand_with_vector_size<'infer, N: Size>(
        scope: &Scope,
        this: &'infer SliceExpand<Atomic<E>>,
    ) -> &'infer SliceExpand<Atomic<Vector<E, N>>> {
        this.__expand_with_vector_size_method(scope)
    }
}

impl<E: Scalar> SliceAtomicVectorExt<E> for [Atomic<E>] {}

impl<E: Scalar> SliceExpand<Atomic<E>> {
    pub fn __expand_with_vector_size_method<'infer, N: Size>(
        &'infer self,
        scope: &Scope,
    ) -> &'infer SliceExpand<Atomic<Vector<E, N>>> {
        let vector_size = N::__expand_value(scope);
        let list = self.__extract_list(scope);
        let length = self.__extract_length(scope);
        let offset = self.__extract_offset(scope);

        let new_ptr_ty = change_list_vectorization(scope.ctx_mut(), list, vector_size);
        let reinterpret = ReinterpretCastOp::new(scope.ctx_mut(), new_ptr_ty, list);
        let new_ptr = scope.register_with_result(&reinterpret);
        let offset = offset.__expand_div_method(scope, vector_size.into());
        let length = length.__expand_div_method(scope, vector_size.into());
        scope.create_kernel_ref(from_raw_parts(scope, new_ptr, offset, length))
    }
}

// This is really annoying but does have a lot more checks for invariants than before
fn change_list_vectorization(ctx: &Context, list: Value, new_vec: usize) -> TypeHandle {
    let current_vec = list.vector_size(ctx);
    let ty = list.get_type(ctx);
    let PointerType {
        inner,
        address_space,
    } = {
        let ty = ty.deref(ctx);
        *ty.downcast_ref().unwrap()
    };
    let (arr, runtime_arr) = {
        let list_ty = inner.deref(ctx);
        let arr = list_ty.downcast_ref::<ArrayType>().copied();
        let runtime_arr = list_ty.downcast_ref::<RuntimeArrayType>().copied();
        (arr, runtime_arr)
    };
    if let Some(ArrayType { inner, length }) = arr {
        let new_length = length * current_vec / new_vec;
        let new_vector_ty = revectorized(ctx, inner, new_vec);
        let new_arr_ty = ArrayType::get(ctx, new_vector_ty, new_length).into();
        let new_ptr_ty = PointerType::get(ctx, new_arr_ty, address_space);
        return new_ptr_ty.into();
    }
    if let Some(RuntimeArrayType { inner }) = runtime_arr {
        let new_vector_ty = revectorized(ctx, inner, new_vec);
        let new_arr_ty = RuntimeArrayType::get(ctx, new_vector_ty).into();
        let new_ptr_ty = PointerType::get(ctx, new_arr_ty, address_space);
        return new_ptr_ty.into();
    }
    unreachable!("Should be static or dynamic array")
}

/// A list's element type at `new_vec` of its scalar, an atomic element staying atomic.
fn revectorized(ctx: &Context, element: TypeHandle, new_vec: usize) -> TypeHandle {
    let atomic = element.deref(ctx).downcast_ref::<AtomicType>().is_some();
    let scalar_ty = element.scalar_ty(ctx);
    let vector_ty = if new_vec > 1 {
        VectorType::get(ctx, scalar_ty, new_vec).into()
    } else {
        scalar_ty
    };
    match atomic {
        true => AtomicType::get(ctx, vector_ty).into(),
        false => vector_ty,
    }
}

pub trait SliceExt<E: CubePrimitive> {
    /// Returns the same slice, but with the type reinterpreted as `Vector`.
    /// Preserves existing vector size of the primitive.
    fn as_vectorized(&self) -> &[Vector<E::Scalar, E::Size>] {
        unexpanded!()
    }

    /// Returns the same slice, but with the type reinterpreted as `Vector`.
    /// Preserves existing vector size of the primitive.
    fn as_vectorized_mut(&mut self) -> &mut [Vector<E::Scalar, E::Size>] {
        unexpanded!()
    }

    /// Downcast the slice to the given type and panic if the type isn't the same.
    ///
    /// This function should only be used to satisfy the Rust type system, when two generic
    /// types are supposed to be the same.
    fn downcast<T: CubePrimitive>(&self) -> &[T] {
        unexpanded!()
    }

    /// Downcast the slice to the given type and panic if the type isn't the same.
    ///
    /// This function should only be used to satisfy the Rust type system, when two generic
    /// types are supposed to be the same.
    fn downcast_mut<T: CubePrimitive>(&mut self) -> &mut [T] {
        unexpanded!()
    }

    /// Unsafely downcast the slice to the given type and panic if the type isn't the same.
    ///
    /// # Safety
    /// This function converts unsafely, and should only be used for temporary storage with a dummy
    /// type (i.e. `ReinterpretSlice`)
    unsafe fn downcast_unchecked<T: CubePrimitive>(&self) -> &[T] {
        unexpanded!()
    }

    /// Unsafely downcast the slice to the given type and panic if the type isn't the same.
    ///
    /// # Safety
    /// This function converts unsafely, and should only be used for temporary storage with a dummy
    /// type (i.e. `ReinterpretSlice`)
    unsafe fn downcast_mut_unchecked<T: CubePrimitive>(&mut self) -> &mut [T] {
        unexpanded!()
    }

    /// Unsafely cast an immutable slice to a mutable one.
    ///
    /// # Safety
    /// This is safe in practice, but breaks semantics. Should only be used if absolutely necessary.
    /// May cause problems if an immutable input is reinterpreted as mutable.
    #[allow(clippy::mut_from_ref)]
    unsafe fn as_mut_unchecked(&self) -> &mut [E] {
        unexpanded!()
    }

    /// Convert the slice to a start pointer, without any bounds checks.
    ///
    /// # Safety
    /// See [`get_unchecked`]([E]::get_unchecked)
    unsafe fn as_ptr_unchecked(&self) -> *const E {
        unexpanded!()
    }

    /// Convert the slice to a mutable start pointer, without any bounds checks.
    ///
    /// # Safety
    /// See [`get_unchecked_mut`]([E]::get_unchecked_mut)
    unsafe fn as_mut_ptr_unchecked(&mut self) -> *mut E {
        unexpanded!()
    }

    /// Convert to an owned boxed slice. This is very unsafe as it completely erases the lifetime.
    /// Only use it for global kernel inputs, which have a static lifetime.
    ///
    /// # Safety
    /// Erases the lifetime. Only use when an owned representation is absolutely needed.
    unsafe fn as_boxed_unchecked(&self) -> Box<[E]> {
        unexpanded!()
    }

    fn __expand_as_vectorized<'infer>(
        scope: &Scope,
        this: &'infer SliceExpand<E>,
    ) -> &'infer SliceExpand<Vector<E::Scalar, E::Size>>;

    fn __expand_as_vectorized_mut<'infer>(
        scope: &Scope,
        this: &'infer mut SliceExpand<E>,
    ) -> &'infer mut SliceExpand<Vector<E::Scalar, E::Size>>;

    fn __expand_downcast<'infer, T: CubePrimitive>(
        scope: &Scope,
        this: &'infer SliceExpand<E>,
    ) -> &'infer SliceExpand<T>;

    fn __expand_downcast_mut<'infer, T: CubePrimitive>(
        scope: &Scope,
        this: &'infer mut SliceExpand<E>,
    ) -> &'infer mut SliceExpand<T>;

    fn __expand_downcast_unchecked<'infer, T: CubePrimitive>(
        scope: &Scope,
        this: &'infer SliceExpand<E>,
    ) -> &'infer SliceExpand<T>;

    fn __expand_downcast_mut_unchecked<'infer, T: CubePrimitive>(
        scope: &Scope,
        this: &'infer mut SliceExpand<E>,
    ) -> &'infer mut SliceExpand<T>;

    fn __expand_as_ptr(scope: &Scope, this: &SliceExpand<E>) -> *const NativeExpand<E>;

    fn __expand_as_mut_ptr(scope: &Scope, this: &mut SliceExpand<E>) -> *mut NativeExpand<E>;

    #[doc(hidden)]
    unsafe fn __expand_as_ptr_unchecked(
        scope: &Scope,
        this: &SliceExpand<E>,
    ) -> *const NativeExpand<E>;

    #[doc(hidden)]
    unsafe fn __expand_as_mut_ptr_unchecked(
        scope: &Scope,
        this: &mut SliceExpand<E>,
    ) -> *mut NativeExpand<E>;

    #[allow(clippy::mut_from_ref)]
    #[doc(hidden)]
    unsafe fn __expand_as_mut_unchecked<'infer>(
        scope: &Scope,
        this: &'infer SliceExpand<E>,
    ) -> &'infer mut SliceExpand<E>;

    #[doc(hidden)]
    unsafe fn __expand_as_boxed_unchecked(
        scope: &Scope,
        this: &SliceExpand<E>,
    ) -> NativeExpand<Box<[E]>>;
}

impl<E: CubePrimitive> SliceExt<E> for [E] {
    fn __expand_as_vectorized<'infer>(
        scope: &Scope,
        this: &'infer SliceExpand<E>,
    ) -> &'infer SliceExpand<Vector<E::Scalar, E::Size>> {
        this.__expand_as_vectorized_method(scope)
    }

    fn __expand_as_vectorized_mut<'infer>(
        scope: &Scope,
        this: &'infer mut SliceExpand<E>,
    ) -> &'infer mut SliceExpand<Vector<E::Scalar, E::Size>> {
        this.__expand_as_vectorized_mut_method(scope)
    }

    fn __expand_downcast<'infer, T: CubePrimitive>(
        scope: &Scope,
        this: &'infer SliceExpand<E>,
    ) -> &'infer SliceExpand<T> {
        this.__expand_downcast_method::<T>(scope)
    }

    fn __expand_downcast_mut<'infer, T: CubePrimitive>(
        scope: &Scope,
        this: &'infer mut SliceExpand<E>,
    ) -> &'infer mut SliceExpand<T> {
        this.__expand_downcast_mut_method::<T>(scope)
    }

    fn __expand_downcast_unchecked<'infer, T: CubePrimitive>(
        scope: &Scope,
        this: &'infer SliceExpand<E>,
    ) -> &'infer SliceExpand<T> {
        this.__expand_downcast_unchecked_method::<T>(scope)
    }

    fn __expand_downcast_mut_unchecked<'infer, T: CubePrimitive>(
        scope: &Scope,
        this: &'infer mut SliceExpand<E>,
    ) -> &'infer mut SliceExpand<T> {
        this.__expand_downcast_mut_unchecked_method::<T>(scope)
    }

    fn __expand_as_ptr(scope: &Scope, this: &SliceExpand<E>) -> *const NativeExpand<E> {
        this.__expand_as_ptr_method(scope)
    }

    fn __expand_as_mut_ptr(scope: &Scope, this: &mut SliceExpand<E>) -> *mut NativeExpand<E> {
        this.__expand_as_mut_ptr_method(scope)
    }

    unsafe fn __expand_as_ptr_unchecked(
        scope: &Scope,
        this: &SliceExpand<E>,
    ) -> *const NativeExpand<E> {
        unsafe { this.__expand_as_ptr_unchecked_method(scope) }
    }

    unsafe fn __expand_as_mut_ptr_unchecked(
        scope: &Scope,
        this: &mut SliceExpand<E>,
    ) -> *mut NativeExpand<E> {
        unsafe { this.__expand_as_mut_ptr_unchecked_method(scope) }
    }

    unsafe fn __expand_as_mut_unchecked<'infer>(
        scope: &Scope,
        this: &'infer SliceExpand<E>,
    ) -> &'infer mut SliceExpand<E> {
        this.__expand_as_mut_unchecked_method(scope)
    }

    unsafe fn __expand_as_boxed_unchecked(
        scope: &Scope,
        this: &SliceExpand<E>,
    ) -> NativeExpand<Box<[E]>> {
        unsafe { this.__expand_as_boxed_unchecked_method(scope) }
    }
}

impl<E: CubePrimitive> SliceExpand<E> {
    pub fn __expand_as_vectorized_method(
        &self,
        _: &Scope,
    ) -> &SliceExpand<Vector<E::Scalar, E::Size>> {
        unsafe { self.as_type_ref_unchecked() }
    }

    pub fn __expand_as_vectorized_mut_method(
        &mut self,
        _: &Scope,
    ) -> &mut SliceExpand<Vector<E::Scalar, E::Size>> {
        unsafe { self.as_type_mut_unchecked() }
    }

    pub fn __expand_downcast_method<T: CubePrimitive>(&self, scope: &Scope) -> &SliceExpand<T> {
        let ty_t = T::__expand_as_type(scope);
        let ty_e = E::__expand_as_type(scope);
        if ty_t != ty_e && !is_tf32_cast::<E, T>(scope) && !is_flex32_cast::<E, T>(scope) {
            panic!(
                "Downcast should only be used to satisfy the Rust type system.
Expected types to be the same, got [{}, {}]",
                ty_t.disp(scope.ctx()),
                ty_e.disp(scope.ctx())
            )
        }

        self.__expand_downcast_unchecked_method(scope)
    }

    pub fn __expand_downcast_mut_method<T: CubePrimitive>(
        &mut self,
        scope: &Scope,
    ) -> &mut SliceExpand<T> {
        if T::__expand_as_type(scope) != E::__expand_as_type(scope) && !is_tf32_cast::<E, T>(scope)
        {
            let ty_t = T::__expand_as_type(scope);
            let ty_e = E::__expand_as_type(scope);
            if ty_t != ty_e && !is_tf32_cast::<E, T>(scope) && !is_flex32_cast::<E, T>(scope) {
                panic!(
                    "Downcast should only be used to satisfy the Rust type system.
Expected types to be the same, got [{}, {}]",
                    ty_t.disp(scope.ctx()),
                    ty_e.disp(scope.ctx())
                )
            }
        }

        self.__expand_downcast_mut_unchecked_method(scope)
    }

    #[doc(hidden)]
    pub fn __expand_downcast_unchecked_method<T: CubePrimitive>(
        &self,
        _: &Scope,
    ) -> &SliceExpand<T> {
        unsafe { self.as_type_ref_unchecked() }
    }

    #[doc(hidden)]
    pub fn __expand_downcast_mut_unchecked_method<T: CubePrimitive>(
        &mut self,
        _: &Scope,
    ) -> &mut SliceExpand<T> {
        unsafe { self.as_type_mut_unchecked() }
    }

    pub fn __expand_as_ptr_method(&self, scope: &Scope) -> *const NativeExpand<E> {
        self.__expand_index_method(scope, NativeExpand::<usize>::from_lit(scope, 0))
    }

    pub fn __expand_as_mut_ptr_method(&mut self, scope: &Scope) -> *mut NativeExpand<E> {
        self.__expand_index_mut_method(scope, NativeExpand::<usize>::from_lit(scope, 0))
    }

    #[doc(hidden)]
    pub unsafe fn __expand_as_ptr_unchecked_method(&self, scope: &Scope) -> *const NativeExpand<E> {
        unsafe {
            self.__expand_get_unchecked_method(scope, NativeExpand::<usize>::from_lit(scope, 0))
        }
    }

    #[doc(hidden)]
    pub unsafe fn __expand_as_mut_ptr_unchecked_method(
        &mut self,
        scope: &Scope,
    ) -> *mut NativeExpand<E> {
        unsafe {
            self.__expand_get_unchecked_mut_method(scope, NativeExpand::<usize>::from_lit(scope, 0))
        }
    }

    pub fn __expand_as_mut_unchecked_method(&self, scope: &Scope) -> &mut SliceExpand<E> {
        scope.create_kernel_ref(self.expand.into())
    }

    #[doc(hidden)]
    pub unsafe fn __expand_as_boxed_unchecked_method(&self, _: &Scope) -> NativeExpand<Box<[E]>> {
        self.expand.into()
    }
}

pub fn from_raw_parts<E: SliceElement>(
    scope: &Scope,
    list: Value,
    offset: NativeExpand<usize>,
    length: NativeExpand<usize>,
) -> SliceExpand<E> {
    let list_ty = list.get_type(scope.ctx());
    let offset = offset.read_value(scope);
    let length = length.read_value(scope);
    let ty = SliceType::get(scope.ctx(), list_ty).to_handle();
    let op = CompositeConstructOp::new(scope.ctx_mut(), ty, vec![list, offset, length]);
    scope.register_with_result(&op).into()
}

impl<E: SliceElement> SliceExpand<E> {
    /// Get the length of the slice.
    pub fn __expand_len_method(&self, scope: &Scope) -> NativeExpand<usize> {
        self.__extract_length(scope)
    }
    /// Returns true if the slice is empty.
    pub fn is_empty(&self, scope: &Scope) -> NativeExpand<bool> {
        self.__extract_length(scope)
            .__expand_eq_method(scope, &0usize.into_expand(scope))
    }
}

/// A type that can be the element of a buffer, the `T` of a kernel argument `&[T]`.
///
/// Implemented for every [`CubePrimitive`], constant sized arrays, and [`HostShareable`] structs.
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't be an element in a slice",
    note = "slice elements are floats, ints, arrays, vectors, #[repr(C)] structs deriving CubeType, or valueless #[repr(i32)] enums with #[cube(runtime_variants)]"
)]
pub trait SliceElement: CubeType + ConstantTyped + Sized + 'static {
    /// The place of the element `elem` points to.
    #[doc(hidden)]
    fn __expand_place(scope: &Scope, elem: ExpandValue) -> Self::ExpandType;
}

impl<P: NativeCubeType + ConstantTyped + 'static> SliceElement for P {
    fn __expand_place(_scope: &Scope, elem: ExpandValue) -> NativeExpand<P> {
        elem.into()
    }
}

impl<E: SliceElement> CubeType for [E] {
    type ExpandType = SliceExpand<E>;
}

impl<E: CubePrimitive> CubeType for Box<[E]> {
    type ExpandType = NativeExpand<Box<[E]>>;
}

impl<E> Deref for NativeExpand<Box<[E]>> {
    type Target = NativeExpand<[E]>;

    fn deref(&self) -> &Self::Target {
        unsafe { self.as_type_ref_unchecked() }
    }
}

impl<E> DerefMut for NativeExpand<Box<[E]>> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        unsafe { self.as_type_mut_unchecked() }
    }
}

macro_rules! impl_expand_traits {
    ($generic: ident: $bound: path, $ty: ty) => {
        impl<$generic: $bound> AsMutExpand for $ty {
            fn __expand_ref_mut_method(&mut self, _: &Scope) -> &mut Self {
                self
            }
        }

        impl<$generic: $bound> PlaceExpand for $ty {
            fn create_mut_place(self, _scope: &Scope) -> Self {
                self
            }
            fn read_place(self, _scope: &Scope) -> Self {
                self
            }
        }
    };
}

impl_expand_traits!(E: SliceElement, SliceExpand<E>);
impl_expand_traits!(E: CubePrimitive, NativeExpand<Box<[E]>>);

impl<'a, E: CubePrimitive> From<&'a NativeExpand<Box<[E]>>> for &'a NativeExpand<[E]> {
    fn from(value: &'a NativeExpand<Box<[E]>>) -> Self {
        unsafe { value.as_type_ref_unchecked() }
    }
}

impl<'a, E: CubePrimitive> From<&'a mut NativeExpand<Box<[E]>>> for &'a mut NativeExpand<[E]> {
    fn from(value: &'a mut NativeExpand<Box<[E]>>) -> Self {
        unsafe { value.as_type_mut_unchecked() }
    }
}

impl<E: CubePrimitive> SizedContainer<usize> for [E] {
    fn len(&self) -> usize {
        unexpanded!()
    }
}

impl<E: CubePrimitive> SizedContainerExpand<usize> for SliceExpand<E> {
    fn __expand_len_method(&self, scope: &Scope) -> NativeExpand<usize> {
        self.__expand_len_method(scope)
    }
}

impl<E: CubePrimitive> Iterable for SliceExpand<E> {
    type Item = E::ExpandType;

    fn expand(self, scope: &Scope, body: &mut dyn FnMut(&Scope, Self::Item)) {
        self.expand_with_likely_uniform(scope, false, body)
    }

    fn expand_with_likely_uniform(
        self,
        scope: &Scope,
        likely_uniform: bool,
        body: &mut dyn FnMut(&Scope, Self::Item),
    ) {
        let start = scope.const_usize(0);
        let end = self.__extract_length(scope).value(scope);
        let step = scope.const_usize(1);

        let range_loop = new_range_loop(scope, start, end, step, likely_uniform);
        let i = range_loop.iter_var(scope.ctx());
        let loop_body = range_loop.loop_body(scope.ctx());

        let child = scope.loop_child(OpInserter::new_at_block_end(loop_body));

        let index = NativeExpand::new(i.into());
        let item = self
            .__expand_index_method(&child, index)
            .__expand_deref_method(&child);
        body(&child, item);
        child.terminate_yield();

        register_range_loop::<usize>(scope, &range_loop, &child);
        scope.update_flags_after_loop(&[child]);
    }

    fn expand_unroll(self, _scope: &Scope, _body: &mut dyn FnMut(&Scope, Self::Item)) {
        unimplemented!("Can't unroll slice iterator")
    }
}

impl<'a, E: CubePrimitive> Iterable for &'a SliceExpand<E> {
    type Item = &'a E::ExpandType;

    fn expand(self, scope: &Scope, body: &mut dyn FnMut(&Scope, Self::Item)) {
        self.expand_with_likely_uniform(scope, false, body)
    }

    fn expand_with_likely_uniform(
        self,
        scope: &Scope,
        likely_uniform: bool,
        body: &mut dyn FnMut(&Scope, Self::Item),
    ) {
        let start = scope.const_usize(0);
        let end = self.__extract_length(scope).value(scope);
        let step = scope.const_usize(1);

        let range_loop = new_range_loop(scope, start, end, step, likely_uniform);
        let i = range_loop.iter_var(scope.ctx());
        let loop_body = range_loop.loop_body(scope.ctx());

        let child = scope.loop_child(OpInserter::new_at_block_end(loop_body));

        let index = NativeExpand::new(i.into());
        let item = self.__expand_index_method(&child, index);
        body(&child, item);
        child.terminate_yield();

        register_range_loop::<usize>(scope, &range_loop, &child);
        scope.update_flags_after_loop(&[child]);
    }

    fn expand_unroll(self, _scope: &Scope, _body: &mut dyn FnMut(&Scope, Self::Item)) {
        unimplemented!("Can't unroll slice iterator")
    }
}

impl<'a, E: CubePrimitive> Iterable for &'a mut SliceExpand<E> {
    type Item = &'a mut E::ExpandType;

    fn expand(self, scope: &Scope, body: &mut dyn FnMut(&Scope, Self::Item)) {
        self.expand_with_likely_uniform(scope, false, body)
    }

    fn expand_with_likely_uniform(
        self,
        scope: &Scope,
        likely_uniform: bool,
        body: &mut dyn FnMut(&Scope, Self::Item),
    ) {
        let start = scope.const_usize(0);
        let end = self.__extract_length(scope).value(scope);
        let step = scope.const_usize(1);

        let range_loop = new_range_loop(scope, start, end, step, likely_uniform);
        let i = range_loop.iter_var(scope.ctx());
        let loop_body = range_loop.loop_body(scope.ctx());

        let child = scope.loop_child(OpInserter::new_at_block_end(loop_body));

        let index = NativeExpand::new(i.into());
        let item = self.__expand_index_mut_method(&child, index);
        body(&child, item);
        child.terminate_yield();

        register_range_loop::<usize>(scope, &range_loop, &child);
        scope.update_flags_after_loop(&[child]);
    }

    fn expand_unroll(self, _scope: &Scope, _body: &mut dyn FnMut(&Scope, Self::Item)) {
        unimplemented!("Can't unroll slice iterator")
    }
}

impl<E: CubePrimitive> SliceExpand<E> {
    #[doc(hidden)]
    pub unsafe fn __expand_get_unchecked_method(
        &self,
        scope: &Scope,
        index: NativeExpand<usize>,
    ) -> &NativeExpand<E> {
        scope.create_kernel_ref(elem_ptr::expand::<E>(scope, self, index, false))
    }

    #[doc(hidden)]
    pub unsafe fn __expand_get_unchecked_mut_method(
        &mut self,
        scope: &Scope,
        index: NativeExpand<usize>,
    ) -> &mut NativeExpand<E> {
        scope.create_kernel_ref(elem_ptr::expand::<E>(scope, self, index, false))
    }
}

impl<E: SliceElement> IndexExpand<NativeExpand<usize>> for SliceExpand<E> {
    type Output = E::ExpandType;
    type PlaceOutput<'a>
        = E::ExpandType
    where
        E: 'a;

    fn __expand_index_method(&self, scope: &Scope, index: NativeExpand<usize>) -> &Self::Output {
        scope.create_kernel_ref(elem_ptr::expand::<E>(scope, self, index, true))
    }

    fn __expand_index_owned_method(
        &self,
        scope: &Scope,
        index: NativeExpand<usize>,
    ) -> Self::Output {
        elem_ptr::expand::<E>(scope, self, index, true)
    }
}

impl<E: SliceElement> IndexMutExpand<NativeExpand<usize>> for SliceExpand<E> {
    fn __expand_index_mut_method(
        &mut self,
        scope: &Scope,
        index: NativeExpand<usize>,
    ) -> &mut Self::Output {
        scope.create_kernel_ref(elem_ptr::expand::<E>(scope, self, index, true))
    }
}

impl_slice_ranges!([E: CubePrimitive] SliceExpand<E>);

impl<E: CubePrimitive> List<E> for [E] {
    fn len(&self) -> usize {
        unexpanded!()
    }
}
impl<E: CubePrimitive> ListExpand<E> for SliceExpand<E> {
    fn __expand_len_method(&self, scope: &Scope) -> NativeExpand<usize> {
        self.__expand_len_method(scope)
    }
}

impl<E: CubePrimitive> Vectorized for Box<[E]> {}
impl<E: CubePrimitive> Vectorized for [E] {}
impl<E: CubePrimitive> VectorizedExpand for SliceExpand<E> {
    fn __expand_vector_size_method(&self, scope: &Scope) -> VectorSize {
        self.__extract_list(scope).vector_size(scope.ctx())
    }
}
impl<E: CubePrimitive> VectorizedExpand for NativeExpand<Box<[E]>> {
    fn __expand_vector_size_method(&self, scope: &Scope) -> VectorSize {
        self.__extract_list(scope).vector_size(scope.ctx())
    }
}

/// The pointer to element `index` of `slice`.
fn elem_ptr<E: SliceElement>(
    scope: &Scope,
    slice: &SliceExpand<E>,
    index: NativeExpand<usize>,
    checked: bool,
) -> Value {
    let list = slice.__extract_list(scope);
    let offset = slice.__extract_offset(scope);
    let index = offset.__expand_add_method(scope, index).read_value(scope);
    index_expand(scope, list, index, checked)
}

mod elem_ptr {
    use super::*;

    pub(super) fn expand<E: SliceElement>(
        scope: &Scope,
        slice: &SliceExpand<E>,
        index: NativeExpand<usize>,
        checked: bool,
    ) -> <E as cubecl::prelude::CubeType>::ExpandType {
        let elem = elem_ptr(scope, slice, index, checked);
        E::__expand_place(scope, elem.into())
    }
}
