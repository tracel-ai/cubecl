//! This module exposes cooperative matrix-multiply and accumulate operations.
//!
//! Most of the functions are actually unsafe, since they mutate their input, even if they are
//! passed as reference.
//!
//! # Example
//!
//! This is a basic 16x16x16 matrix multiplication example.
//!
//! ```rust, ignore
//! #[cube(launch)]
//! pub fn example(lhs: &[f16], rhs: &[f16], out: &mut [f32]) {
//!     let a = cmma::Matrix::<f16>::new(
//!         cmma::MatrixIdent::A,
//!         16,
//!         16,
//!         16,
//!         cmma::MatrixLayout::RowMajor,
//!     );
//!     let b = cmma::Matrix::<f16>::new(
//!         cmma::MatrixIdent::B,
//!         16,
//!         16,
//!         16,
//!         cmma::MatrixLayout::ColMajor,
//!     );
//!     let c = cmma::Matrix::<f32>::new(
//!         cmma::MatrixIdent::Accumulator,
//!         16,
//!         16,
//!         16,
//!         cmma::MatrixLayout::Undefined,
//!     );
//!     cmma::fill(&c, 0.0);
//!     cmma::load(&a, lhs.as_slice(), 16);
//!     cmma::load(&b, rhs.as_slice(), 16);
//!
//!     cmma::execute(&a, &b, &c, &c);
//!
//!     cmma::store(
//!         out.as_mut_slice(),
//!         &c,
//!         16,
//!         cmma::MatrixLayout::RowMajor,
//!     );
//! }
//! ```

use super::element_positions::expand_position;
use super::{CubeDebug, CubePrimitive, CubeType, NativeExpand, PlaceExpand, SliceExpand};
use crate::unexpanded;
use crate::{self as cubecl, prelude::*};
use core::marker::PhantomData;
use cubecl_macros::{comptime_type, cube, intrinsic};

use alloc::format;
use cubecl_ir::{
    ElemType, ElementPositions, ExpandValue, FragmentPositions, Scope, VectorSize,
    attributes::ZeroAttr,
    dialect::matrix::{
        LdMatrixOp, LoadOp, MmaManualOp, MmaManualScaledOp, RegistersOp, StMatrixOp,
    },
    ident,
    interfaces::{ScalarType, TypedExt},
    pliron::value::Value,
    types,
};

pub use cubecl_ir::types::matrix::{
    LdMatrixForm, MatrixIdent, MatrixLayout, MatrixShape, MatrixType, StMatrixForm,
};
use pliron::r#type::{TypeHandle, type_cast};

#[derive(Clone, Copy)]
pub struct Plane;
#[derive(Clone, Copy)]
pub struct Cube;

pub trait MatrixScope: Copy {
    const SCOPE: types::MatrixScope;
}

impl MatrixScope for Plane {
    const SCOPE: types::MatrixScope = types::MatrixScope::Plane;
}

impl MatrixScope for Cube {
    const SCOPE: types::MatrixScope = types::MatrixScope::Cube;
}

/// A matrix represent a 2D grid of numbers.
///
/// They can either be in a [row major](MatrixLayout::RowMajor) or a
/// [column major](MatrixLayout::ColMajor) format.
#[derive(Copy, Clone)]
pub struct Matrix<C: CubeType, S: MatrixScope = Plane> {
    _c: PhantomData<C>,
    _s: PhantomData<S>,
}

/// A tile of `A` or `B` where it lies in memory, `stride` elements apart along its layout's
/// leading dimension, which [`execute()`] multiplies in place of a loaded [`Matrix`]. A device may
/// read it as the multiply runs rather than copy it ahead, so the tile must not change until the
/// multiply returns.
#[derive(Copy, Clone)]
pub struct MatrixView<C: CubeType> {
    _c: PhantomData<C>,
}

/// Defines a matrix multiplication operation, including the input and output type, and the shape.
#[derive(Copy, Clone)]
pub struct MmaDefinition<A: CubeType, B: CubeType, CD: CubeType> {
    _a: PhantomData<A>,
    _b: PhantomData<B>,
    _cd: PhantomData<CD>,
}

/// Expand type of [Matrix].
pub struct MatrixExpand<C: CubeType, S: MatrixScope> {
    elem: Value,
    ident: MatrixIdent,
    _c: PhantomData<C>,
    _s: PhantomData<S>,
}

/// Expand type of [`MatrixView`].
pub struct MatrixViewExpand<C: CubeType> {
    ptr: Value,
    stride: Value,
    layout: MatrixLayout,
    _c: PhantomData<C>,
}

impl<C: CubeType> Clone for MatrixViewExpand<C> {
    fn clone(&self) -> Self {
        Self {
            ptr: self.ptr,
            stride: self.stride,
            layout: self.layout,
            _c: PhantomData,
        }
    }
}

impl<C: CubeType> ExpandTypeClone for MatrixViewExpand<C> {
    fn clone_unchecked(&self) -> Self {
        self.clone()
    }
}

impl<C: CubeType> AsRefExpand for MatrixViewExpand<C> {
    fn __expand_ref_method(&self, _scope: &Scope) -> &Self {
        self
    }
}

impl<C: CubeType> AsMutExpand for MatrixViewExpand<C> {
    fn __expand_ref_mut_method(&mut self, _scope: &Scope) -> &mut Self {
        self
    }
}

impl<C: CubeType> CubeType for MatrixView<C> {
    type ExpandType = MatrixViewExpand<C>;
}

impl<C: CubeType> IntoExpand for MatrixViewExpand<C> {
    type Expand = Self;

    fn into_expand(self, _: &Scope) -> Self::Expand {
        self
    }
}

impl<C: CubeType> PlaceExpand for MatrixViewExpand<C> {
    fn create_mut_place(self, _scope: &Scope) -> Self {
        self
    }
    fn read_place(self, _scope: &Scope) -> Self {
        self
    }
}

impl<C: CubeType> CubeDebug for MatrixViewExpand<C> {}

#[cube]
impl<C: CubePrimitive> MatrixView<C> {
    /// The tile starting at `tile`'s first element.
    pub fn new(tile: &[C], stride: u32, #[comptime] layout: MatrixLayout) -> Self {
        intrinsic!(|scope| MatrixViewExpand {
            ptr: unsafe { *tile.__expand_as_ptr_method(scope) }.value(scope),
            stride: stride.read_value(scope),
            layout,
            _c: PhantomData,
        })
    }
}

/// An operand of [`execute()`]: a loaded [`Matrix`] or a [`MatrixView`].
pub trait MatrixOperandExpand<S: MatrixScope> {
    fn matrix(&self, scope: &Scope, ident: MatrixIdent, shape: MatrixShape) -> Value;
    fn view(&self) -> Option<(Value, Value, MatrixLayout)> {
        None
    }
}

impl<C: CubePrimitive, S: MatrixScope> MatrixOperandExpand<S> for MatrixExpand<C, S> {
    fn matrix(&self, _scope: &Scope, _ident: MatrixIdent, _shape: MatrixShape) -> Value {
        self.elem
    }
}

impl<C: CubePrimitive, S: MatrixScope> MatrixOperandExpand<S> for MatrixViewExpand<C> {
    fn matrix(&self, scope: &Scope, ident: MatrixIdent, shape: MatrixShape) -> Value {
        let mat = Matrix::<C, S>::__expand_uninitialized(
            scope,
            ident,
            shape.m,
            shape.n,
            shape.k,
            self.layout,
        );
        let load = LoadOp::new(
            scope.ctx_mut(),
            mat.elem,
            self.ptr,
            self.stride,
            self.layout,
        );
        scope.register(&load);
        mat.elem
    }
    fn view(&self) -> Option<(Value, Value, MatrixLayout)> {
        Some((self.ptr, self.stride, self.layout))
    }
}

/// Expand type of [`MmaDefinition`].
#[derive(Debug)]
pub struct MmaDefinitionExpand<A: CubeType, B: CubeType, CD: CubeType> {
    pub shape: MatrixShape,
    pub a_type: TypeHandle,
    pub b_type: TypeHandle,
    pub cd_type: TypeHandle,
    pub scales_factor: Option<usize>,
    pub scales_type: Option<TypeHandle>,
    _a: PhantomData<A>,
    _b: PhantomData<B>,
    _cd: PhantomData<CD>,
}

impl<C: CubeType, S: MatrixScope> Clone for MatrixExpand<C, S> {
    fn clone(&self) -> Self {
        Self {
            elem: self.elem,
            ident: self.ident,
            _c: self._c,
            _s: self._s,
        }
    }
}

impl<C: CubePrimitive, S: MatrixScope> Matrix<C, S> {
    /// This fragment named at `O`, panicking unless `O` is the element it holds.
    ///
    /// Like a slice's `downcast`, this only satisfies the Rust type system: the fragment is the
    /// same, so it costs nothing.
    pub fn downcast<O: CubePrimitive>(&self) -> Matrix<O, S> {
        unexpanded!()
    }

    /// This fragment named at `O`, whatever element it holds.
    ///
    /// # Safety
    ///
    /// Only for keeping the fragment at a dummy type, to be named again with
    /// [`downcast`](Self::downcast) where it is used, as a slice's `downcast_unchecked` is.
    pub unsafe fn downcast_unchecked<O: CubePrimitive>(&self) -> Matrix<O, S> {
        unexpanded!()
    }

    /// The cells this lane holds of the fragment, `N` to a register, in the order
    /// [`MmaDefinition::position_of_nth`] numbers a lane's elements of the manual MMA of the
    /// fragment's role, shape and element.
    ///
    /// # Assumptions
    ///
    /// - The target states which lane holds which cell of a fragment
    ///   ([`FragmentPositions::AsElementPositions`]).
    /// - The target has element positions for the fragment's role, shape and element
    ///   ([`MmaProperties::lanes`](cubecl_ir::MmaProperties::lanes)); on AMD, the fragment's
    ///   tile is `16 × 16`.
    /// - `N` divides the cells a lane holds.
    ///
    /// # Guarantees
    ///
    /// - Cell `i` of the registers, counted across them, is the fragment's cell at
    ///   `position_of_nth(lane, i)`.
    /// - The fragment is left as it is.
    ///
    /// # Panics
    ///
    /// - At expansion, where the target hides its fragments' positions or `N` does not divide the
    ///   cells a lane holds.
    pub fn to_registers<N: Size>(&self) -> Array<Vector<C::Scalar, N>> {
        unexpanded!()
    }
}

impl<C: CubeType, S: MatrixScope> MatrixExpand<C, S> {
    pub fn __expand_downcast_method<O: CubePrimitive>(&self, scope: &Scope) -> MatrixExpand<O, S> {
        let named = O::Scalar::__expand_as_type(scope);
        let ctx = scope.ctx();
        let held = self
            .elem
            .unwrap_ptr(ctx)
            .deref(ctx)
            .downcast_ref::<MatrixType>()
            .map(|matrix| matrix.elem_ty);
        assert_eq!(
            held,
            Some(named),
            "Matrix::downcast: the fragment holds {held:?}, not {named:?}"
        );
        self.__expand_downcast_unchecked_method(scope)
    }

    #[doc(hidden)]
    pub fn __expand_to_registers_method<N: Size>(
        &self,
        scope: &Scope,
    ) -> NativeExpand<Array<Vector<C::Scalar, N>>>
    where
        C: CubePrimitive,
    {
        let mma = &scope.state().target_properties.mma;
        assert_eq!(
            mma.fragment_positions,
            FragmentPositions::AsElementPositions,
            "Matrix::to_registers: the target should state which lane holds which cell of a \
             fragment"
        );
        let matrix = {
            let ctx = scope.ctx();
            *self
                .elem
                .unwrap_ptr(ctx)
                .deref(ctx)
                .downcast_ref::<MatrixType>()
                .expect("Matrix::to_registers: a fragment should point at a matrix")
        };
        let shape = matrix.shape;
        let cells = match matrix.ident {
            MatrixIdent::A => shape.m * shape.k,
            MatrixIdent::B => shape.k * shape.n,
            MatrixIdent::Accumulator => shape.m * shape.n,
        };
        let packing = matrix.elem_ty.packing_factor(scope.ctx());
        let held = mma.elems_per_lane(matrix.ident, cells / packing);
        let width = N::__expand_value(scope);
        assert!(
            held.is_multiple_of(width),
            "Matrix::to_registers: {width}-wide registers should divide the {held} cells a lane \
             holds"
        );
        let registers = Array::__expand_new(scope, held / width);
        let out = registers.__extract_list(scope);
        scope.register(&RegistersOp::new(scope.ctx_mut(), self.elem, out));
        registers
    }

    #[doc(hidden)]
    pub fn __expand_downcast_unchecked_method<O: CubePrimitive>(
        &self,
        _scope: &Scope,
    ) -> MatrixExpand<O, S> {
        MatrixExpand {
            elem: self.elem,
            ident: self.ident,
            _c: PhantomData,
            _s: PhantomData,
        }
    }
}

impl<C: CubeType, S: MatrixScope> ExpandTypeClone for MatrixExpand<C, S> {
    fn clone_unchecked(&self) -> Self {
        self.clone()
    }
}

impl<A: CubeType, B: CubeType, CD: CubeType> ExpandTypeClone for MmaDefinitionExpand<A, B, CD> {
    fn clone_unchecked(&self) -> Self {
        *self
    }
}

impl<C: CubeType, S: MatrixScope> AsRefExpand for MatrixExpand<C, S> {
    fn __expand_ref_method(&self, _scope: &Scope) -> &Self {
        self
    }
}
impl<C: CubeType, S: MatrixScope> AsMutExpand for MatrixExpand<C, S> {
    fn __expand_ref_mut_method(&mut self, _scope: &Scope) -> &mut Self {
        self
    }
}

impl<A: CubeType, B: CubeType, CD: CubeType> AsRefExpand for MmaDefinitionExpand<A, B, CD> {
    fn __expand_ref_method(&self, _scope: &Scope) -> &Self {
        self
    }
}
impl<A: CubeType, B: CubeType, CD: CubeType> AsMutExpand for MmaDefinitionExpand<A, B, CD> {
    fn __expand_ref_mut_method(&mut self, _scope: &Scope) -> &mut Self {
        self
    }
}

impl<A: CubeType, B: CubeType, CD: CubeType> Copy for MmaDefinitionExpand<A, B, CD> {}
impl<A: CubeType, B: CubeType, CD: CubeType> Clone for MmaDefinitionExpand<A, B, CD> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<C: CubeType, S: MatrixScope> CubeType for Matrix<C, S> {
    type ExpandType = MatrixExpand<C, S>;
}

impl<A: CubeType, B: CubeType, CD: CubeType> CubeType for MmaDefinition<A, B, CD> {
    type ExpandType = MmaDefinitionExpand<A, B, CD>;
}

impl<C: CubeType, S: MatrixScope> IntoExpand for MatrixExpand<C, S> {
    type Expand = Self;

    fn into_expand(self, _: &Scope) -> Self::Expand {
        self
    }
}

impl<C: CubeType, S: MatrixScope> PlaceExpand for MatrixExpand<C, S> {
    fn create_mut_place(self, _scope: &Scope) -> Self {
        self
    }
    fn read_place(self, _scope: &Scope) -> Self {
        self
    }
}

impl<C: CubeType, S: MatrixScope> CubeDebug for MatrixExpand<C, S> {
    fn set_debug_name(&self, scope: &Scope, name: &'static str) {
        self.elem.set_name(scope.ctx(), Some(ident(name)));
    }
}

impl<A: CubeType, B: CubeType, CD: CubeType> IntoExpand for MmaDefinitionExpand<A, B, CD> {
    type Expand = Self;

    fn into_expand(self, _: &Scope) -> Self::Expand {
        self
    }
}

impl<A: CubeType, B: CubeType, CD: CubeType> PlaceExpand for MmaDefinitionExpand<A, B, CD> {
    fn create_mut_place(self, _scope: &Scope) -> Self {
        self
    }
    fn read_place(self, _scope: &Scope) -> Self {
        self
    }
}

impl<A: CubeType, B: CubeType, CD: CubeType> CubeDebug for MmaDefinitionExpand<A, B, CD> {}

impl<A: CubeType, B: CubeType, CD: CubeType> MmaDefinitionExpand<A, B, CD> {
    /// The element the operand of role `ident` is stored in, which the target's facts of it are
    /// asked of.
    fn operand_elem(&self, scope: &Scope, ident: MatrixIdent) -> ElemType {
        let storage = match ident {
            MatrixIdent::A => self.a_type,
            MatrixIdent::B => self.b_type,
            MatrixIdent::Accumulator => self.cd_type,
        };
        let ctx = scope.ctx();
        let storage = storage.deref(ctx);
        type_cast::<dyn ScalarType>(&*storage)
            .expect("a matrix operand should be stored in a scalar type")
            .elem_type(ctx)
    }
}

#[cube]
impl<C: CubePrimitive, S: MatrixScope> Matrix<C, S> {
    /// Create a new uninitialized matrix that is going to be used in the
    /// [matrix-multiply and accumulate](execute()) function.
    ///
    /// # Safety
    /// Must be initialized with `load` or `fill` before use. Using it without initialization is
    /// undefined behaviour on CUDA, and completely invalid on Vulkan.
    ///
    /// You have to declare the shape used for the execution.
    /// The shape of the current matrix is determined using the [`MatrixIdent`].
    ///
    /// * [`MatrixIdent::A`] Shape => (M, K)
    /// * [`MatrixIdent::B`] Shape => (K, N)
    /// * [`MatrixIdent::Accumulator`] Shape => (M, N)
    ///
    /// Not all shapes are supported, and the permitted shapes depend on the element type.
    ///
    /// Refer to [nvidia documentation](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#element-types-and-matrix-sizes).
    pub unsafe fn uninitialized(
        #[comptime] ident: MatrixIdent,
        #[comptime] m: usize,
        #[comptime] n: usize,
        #[comptime] k: usize,
        layout: MatrixLayout,
    ) -> Self {
        intrinsic!(|scope| {
            // Devices only accept the exact (element type, rows, columns, use)
            // fragment combinations they advertise; anything else is undefined
            // behavior at runtime — on RADV for instance, loads and stores
            // silently produce garbage. Cube-scope matrices have flexible
            // dimensions and are validated by their own feature set.
            let props = scope.state().device_properties.clone();
            if let Some(props) = props.filter(|_| S::SCOPE == types::MatrixScope::Plane) {
                let elem_ty = C::Scalar::elem_type(scope);
                let cmma = &props.features.matmul.cmma;
                let supported = cmma.iter().any(|cfg| match ident {
                    MatrixIdent::A => {
                        cfg.a_type == elem_ty && cfg.m as usize == m && cfg.k as usize == k
                    }
                    MatrixIdent::B => {
                        cfg.b_type == elem_ty && cfg.k as usize == k && cfg.n as usize == n
                    }
                    MatrixIdent::Accumulator => {
                        cfg.cd_type == elem_ty && cfg.m as usize == m && cfg.n as usize == n
                    }
                });
                if !supported {
                    let (rows, cols) = match ident {
                        MatrixIdent::A => (m, k),
                        MatrixIdent::B => (k, n),
                        MatrixIdent::Accumulator => (m, n),
                    };
                    scope.push_error(format!(
                        "the device doesn't support a {rows}x{cols} {ident:?} cooperative \
                         matrix fragment of {elem_ty:?}; supported configurations: {cmma:?}"
                    ));
                }
            }

            let elem = C::Scalar::__expand_as_type(scope);
            let matrix_ty =
                MatrixType::get(scope.ctx(), ident, (m, n, k).into(), elem, layout, S::SCOPE);
            let null = ZeroAttr::new(matrix_ty);
            let elem = scope.create_local_mut(matrix_ty, Some(null.into()));
            MatrixExpand {
                elem,
                ident,
                _c: PhantomData,
                _s: PhantomData,
            }
        })
    }

    /// Create a new matrix that is going to be used in the
    /// [matrix-multiply and accumulate](execute()) function and is filled with `value`.
    ///
    /// You have to declare the shape used for the execution.
    /// The shape of the current matrix is determined using the [`MatrixIdent`].
    ///
    /// * [`MatrixIdent::A`] Shape => (M, K)
    /// * [`MatrixIdent::B`] Shape => (K, N)
    /// * [`MatrixIdent::Accumulator`] Shape => (M, N)
    ///
    /// Not all shapes are supported, and the permitted shapes depend on the element type.
    ///
    /// Refer to [nvidia documentation](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#element-types-and-matrix-sizes).
    pub fn from_value(
        #[comptime] ident: MatrixIdent,
        #[comptime] m: usize,
        #[comptime] n: usize,
        #[comptime] k: usize,
        layout: MatrixLayout,
        value: C,
    ) -> Self
    where
        C: Scalar,
    {
        let mut mat = unsafe { Self::uninitialized(ident, m, n, k, layout) };
        fill(&mut mat, value);
        mat
    }

    /// Create a new matrix that is going to be used in the
    /// [matrix-multiply and accumulate](execute()) function and is loaded from `value` with `stride`.
    ///
    /// You have to declare the shape used for the execution.
    /// The shape of the current matrix is determined using the [`MatrixIdent`].
    ///
    /// * [`MatrixIdent::A`] Shape => (M, K)
    /// * [`MatrixIdent::B`] Shape => (K, N)
    /// * [`MatrixIdent::Accumulator`] Shape => (M, N)
    ///
    /// Not all shapes are supported, and the permitted shapes depend on the element type.
    ///
    /// Refer to [nvidia documentation](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#element-types-and-matrix-sizes).
    pub fn from_slice(
        #[comptime] ident: MatrixIdent,
        #[comptime] m: usize,
        #[comptime] n: usize,
        #[comptime] k: usize,
        layout: MatrixLayout,
        value: &[C],
        stride: u32,
    ) -> Self {
        let mut mat = unsafe { Self::uninitialized(ident, m, n, k, layout) };

        if comptime![ident == MatrixIdent::Accumulator] {
            load_with_layout(&mut mat, value, stride, layout);
        } else {
            load(&mut mat, value, stride);
        }
        mat
    }

    /// Create a new matrix that is going to be used in the
    /// [matrix-multiply and accumulate](execute()) function and is loaded from `value` with `stride`.
    ///
    /// You have to declare the shape used for the execution.
    /// The shape of the current matrix is determined using the [`MatrixIdent`].
    ///
    /// * [`MatrixIdent::A`] Shape => (M, K)
    /// * [`MatrixIdent::B`] Shape => (K, N)
    /// * [`MatrixIdent::Accumulator`] Shape => (M, N)
    ///
    /// Not all shapes are supported, and the permitted shapes depend on the element type.
    ///
    /// Refer to [nvidia documentation](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#element-types-and-matrix-sizes).
    pub fn from_tensor(
        #[comptime] ident: MatrixIdent,
        #[comptime] m: usize,
        #[comptime] n: usize,
        #[comptime] k: usize,
        value: &TensorView<C>,
    ) -> Self {
        let mut mat = unsafe { Self::uninitialized(ident, m, n, k, MatrixLayout::Undefined) };
        load_tensor(&mut mat, value);
        mat
    }
}

#[cube]
impl<A: Scalar, B: Scalar, CD: Scalar> MmaDefinition<A, B, CD> {
    /// Create a new matrix definition that is going to be used in the manual
    /// matrix-multiply and accumulate ``execute_manual_mma()`` function.
    ///
    /// You have to declare the shape used for the execution.
    /// The shape of the current matrix is determined using the [`MatrixIdent`].
    ///
    /// * [`MatrixIdent::A`] Shape => (M, K)
    /// * [`MatrixIdent::B`] Shape => (K, N)
    /// * [`MatrixIdent::Accumulator`] Shape => (M, N)
    ///
    /// Not all shapes are supported, and the permitted shapes depend on the element type.
    /// Layout for manual MMA is determined by the runtime and must be handled manually.
    /// Use `vector_layout` to check the correct data layout for each element.
    ///
    /// Refer to [nvidia documentation](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#element-types-and-matrix-sizes).
    pub fn new(#[comptime] m: usize, #[comptime] n: usize, #[comptime] k: usize) -> Self {
        intrinsic!(|scope| {
            let a_type = A::Scalar::__expand_as_type(scope);
            let b_type = B::Scalar::__expand_as_type(scope);
            let cd_type = CD::Scalar::__expand_as_type(scope);

            MmaDefinitionExpand {
                shape: (m, n, k).into(),
                a_type,
                b_type,
                cd_type,
                scales_factor: None,
                scales_type: None,
                _a: PhantomData,
                _b: PhantomData,
                _cd: PhantomData,
            }
        })
    }

    /// Create a new matrix definition that is going to be used in the manual
    /// matrix-multiply and accumulate ``execute_manual_mma()`` function.
    ///
    /// You have to declare the shape used for the execution.
    /// The shape of the current matrix is determined using the [`MatrixIdent`].
    ///
    /// * [`MatrixIdent::A`] Shape => (M, K)
    /// * [`MatrixIdent::B`] Shape => (K, N)
    /// * [`MatrixIdent::Accumulator`] Shape => (M, N)
    ///
    /// Not all shapes are supported, and the permitted shapes depend on the element type.
    /// Layout for manual MMA is determined by the runtime and must be handled manually.
    /// Use `vector_layout` to check the correct data layout for each element.
    ///
    /// Refer to [nvidia documentation](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#element-types-and-matrix-sizes).
    pub fn new_scaled<S: CubePrimitive>(
        #[comptime] m: usize,
        #[comptime] n: usize,
        #[comptime] k: usize,
        #[comptime] scale_factor: usize,
    ) -> Self {
        intrinsic!(|scope| {
            let a_type = A::Scalar::__expand_as_type(scope);
            let b_type = B::Scalar::__expand_as_type(scope);
            let cd_type = CD::Scalar::__expand_as_type(scope);
            let s_type = S::Scalar::__expand_as_type(scope);

            MmaDefinitionExpand {
                shape: (m, n, k).into(),
                a_type,
                b_type,
                cd_type,
                scales_factor: Some(scale_factor),
                scales_type: Some(s_type),
                _a: PhantomData,
                _b: PhantomData,
                _cd: PhantomData,
            }
        })
    }

    /// Number of elements in the matrix
    #[allow(unused)]
    pub fn num_elems(&self, #[comptime] ident: MatrixIdent) -> comptime_type!(usize) {
        intrinsic!(|scope| {
            match ident {
                MatrixIdent::A => {
                    (self.shape.m * self.shape.k) / self.a_type.packing_factor(scope.ctx())
                }
                MatrixIdent::B => {
                    (self.shape.k * self.shape.n) / self.b_type.packing_factor(scope.ctx())
                }
                MatrixIdent::Accumulator => {
                    (self.shape.m * self.shape.n) / self.cd_type.packing_factor(scope.ctx())
                }
            }
        })
    }

    /// Returns the number of elements handled by each lane. Should be packed into `Vector`s of size
    /// `vector_size` with `vector_layout`.
    ///
    /// # Note
    /// "Lane" here refers to the unit relative to a plane, to distinguish it from a unit relative
    /// to a cube.
    #[allow(unused)]
    pub fn elems_per_lane(&self, #[comptime] ident: MatrixIdent) -> comptime_type!(usize) {
        intrinsic!(|scope| {
            let elems = self.__expand_num_elems_method(scope, ident);
            scope
                .state()
                .target_properties
                .mma
                .elems_per_lane(ident, elems)
        })
    }

    /// Returns the number of vectors of size `vector_size` with layout `vector_layout` per lane.
    ///
    /// # Note
    /// "Lane" here refers to the unit relative to a plane, to distinguish it from a unit relative
    /// to a cube.
    #[allow(unused)]
    pub fn vectors_per_lane(&self, #[comptime] ident: MatrixIdent) -> comptime_type!(usize) {
        intrinsic!(|scope| {
            let elems = self.clone().__expand_elems_per_lane_method(scope, ident);
            let vector_size = self.__expand_vector_size_method(scope, ident);
            elems / vector_size
        })
    }

    /// The layout of each vector in this matrix (row major or column major)
    #[allow(unused)]
    pub fn vector_layout(&self, #[comptime] ident: MatrixIdent) -> comptime_type!(MatrixLayout) {
        intrinsic!(|scope| {
            match ident {
                MatrixIdent::A => scope.state().target_properties.mma.register_layout_a,
                MatrixIdent::B => scope.state().target_properties.mma.register_layout_b,
                MatrixIdent::Accumulator => scope.state().target_properties.mma.register_layout_acc,
            }
        })
    }

    /// Number of elements in each vector passed to the execute function. Represents the maximum
    /// number of contiguous elements held by the thread.
    pub fn vector_size(&self, #[comptime] ident: MatrixIdent) -> comptime_type!(VectorSize) {
        intrinsic!(|scope| {
            let elem = self.operand_elem(scope, ident);
            let mma = &scope.state().target_properties.mma;
            mma.vector_size(ident, self.shape, elem)
        })
    }

    /// Returns the coordinates of the `nth` element handled by the `lane_id`, the unit's index in
    /// its plane rather than in its cube.
    /// Each lane contains `elems_per_lane` elements in `vector_size` chunks.
    /// Returns (`row_idx`, `col_idx`)
    ///
    /// # Panics
    ///
    /// Panics on a device that states no element positions, one with no manual matrix
    /// instruction.
    pub fn position_of_nth(
        &self,
        lane_id: u32,
        elem_idx: u32,
        #[comptime] ident: MatrixIdent,
    ) -> (u32, u32) {
        intrinsic!(|scope| {
            let positions = self
                .__expand_element_positions_method(scope, ident)
                .expect("a device with a manual mma should state where its lanes hold elements");
            expand_position(scope, &positions, lane_id, elem_idx)
        })
    }

    /// What [`position_of_nth`](Self::position_of_nth) answers, for any lane and element, while the
    /// kernel is built. `None` on a device with no manual matrix instruction.
    #[allow(unused_variables)]
    pub fn element_positions(
        &self,
        #[comptime] ident: MatrixIdent,
    ) -> comptime_type!(Option<ElementPositions>) {
        intrinsic!(|scope| {
            let elem = self.operand_elem(scope, ident);
            let mma = &scope.state().target_properties.mma;
            mma.element_positions_of(ident, self.shape, elem)
        })
    }

    /// Index of the scales for this thread, along the non-major dimension of the matrix.
    /// Each thread loads all scales in the major direction into a single `Vector`.
    pub fn scales_index(&self, lane_id: u32, #[comptime] ident: MatrixIdent) -> u32 {
        // Just do CUDA for now, call an actual intrinsic when HIP gets support
        let quad_id = lane_id / 4;
        let t_id = lane_id % 4;
        match ident {
            MatrixIdent::A => quad_id + (t_id % 2) * 8,
            MatrixIdent::B => quad_id,
            MatrixIdent::Accumulator => panic!("Accumulator doesn't have scales"),
        }
    }

    /// Number of scales in each vector (not the vector size!). Vector size may include padding bytes.
    pub fn scales_count(&self) -> comptime_type!(usize) {
        // We only have the CUDA version for now, so just use `scales_factor`. The function can
        // be modified for HIP in the future without having to redo all uses.
        intrinsic!(|_| {
            self.scales_factor
                .expect("Can't retrieve scales count for matrix with no scales")
        })
    }

    /// Vector size for the scale factors. May be larger than the total number of scales.
    pub fn scales_vector_size(&self) -> comptime_type!(VectorSize) {
        intrinsic!(|scope| {
            let elem = self
                .scales_type
                .expect("Can't retrieve scales vector size for matrix with no scales");
            scope.state().target_properties.mma.register_size_bits / (elem.size_bits(scope.ctx()))
        })
    }

    /// Load one or more matrix register using intrinsic instructions. CUDA only.
    /// The number of matrices must be 1, 2, or 4. The rows for the nth matrix are passed by the 8
    /// lanes starting at `n * 8`. All slice starts must be valid, even for non-participating lanes.
    /// The slice determines the starting address for a 16-byte row loaded by this unit, with
    /// the row index being `UNIT_POS_PLANE % 8`.
    /// The number of elements is determined by element size.
    ///
    /// # Constraints:
    /// Address must be aligned to 16 bytes
    /// Address must be in shared memory
    pub fn load_matrix<E: CubePrimitive, NO: Size>(
        &self,
        row: &[E],
        #[comptime] ident: MatrixIdent,
        #[comptime] num_matrices: usize,
        #[comptime] transpose: bool,
    ) -> Array<Vector<E::Scalar, NO>> {
        intrinsic!(|scope| {
            self.__expand_load_matrix_with_form_method(
                scope,
                row,
                LdMatrixForm::M8N8B16,
                num_matrices,
                transpose,
            )
        })
    }

    /// Load one or more matrices of the given [form](LdMatrixForm) using intrinsic instructions.
    /// CUDA only, and only with a form in the device's `ldmatrix_forms`.
    /// The rows of the nth group of 8 rows are passed by the 8 lanes starting at `n * 8`, so a
    /// 16x16 matrix takes its rows from 16 lanes. The slice determines the starting address of the
    /// 16-byte row passed by this unit. Each matrix fills
    /// [`registers_per_matrix`](LdMatrixForm::registers_per_matrix) 32-bit registers per unit, so
    /// `Vector<E::Scalar, NO>` must be 32 bits wide.
    ///
    /// # Constraints:
    /// Address must be aligned to 16 bytes
    /// Address must be in shared memory
    pub fn load_matrix_with_form<E: CubePrimitive, NO: Size>(
        &self,
        row: &[E],
        #[comptime] form: LdMatrixForm,
        #[comptime] num_matrices: usize,
        #[comptime] transpose: bool,
    ) -> Array<Vector<E::Scalar, NO>> {
        intrinsic!(|scope| {
            assert!(
                form.admits_matrix_count(num_matrices),
                "ldmatrix {form:?} cannot load {num_matrices} matrices at once"
            );
            assert!(
                form.transposition().admits(transpose),
                "ldmatrix {form:?} transposition is {:?}, but transpose is {transpose}",
                form.transposition()
            );
            let ptr = unsafe { *row.__expand_as_ptr_method(scope) }.value(scope);
            let out = Array::__expand_new(scope, num_matrices * form.registers_per_matrix());
            let out_ptr = out.__extract_list(scope);
            scope.register(&LdMatrixOp::new(
                scope.ctx_mut(),
                ptr,
                out_ptr,
                num_matrices,
                transpose,
                form,
            ));
            out
        })
    }

    pub fn load_matrix_inplace<E: Scalar, N: Size>(
        &self,
        row: &[E],
        fragment: &mut Array<Vector<E, N>>,
        #[comptime] ident: MatrixIdent,
        #[comptime] num_matrices: usize,
        #[comptime] transpose: bool,
    ) {
        intrinsic!(|scope| {
            let vector_size = self.__expand_vector_size_method(scope, ident);
            let ptr = unsafe { *row.__expand_as_ptr_method(scope) }.value(scope);
            let slice_vector_size = ptr.vector_size(scope.ctx());
            let fragment = fragment.__extract_list(scope);
            scope.register(&LdMatrixOp::new(
                scope.ctx_mut(),
                ptr,
                fragment,
                num_matrices,
                transpose,
                LdMatrixForm::M8N8B16,
            ));
        })
    }

    /// Store one or more matrix register using intrinsic instructions. CUDA only.
    /// The number of matrices must be 1, 2, or 4. The rows for the nth matrix are passed by the 8
    /// lanes starting at `n * 8`. All slice starts must be valid, even for non-participating lanes.
    /// The slice determines the starting address for a 16-byte row loaded by this unit, with
    /// the row index being `UNIT_POS_PLANE % 8`.
    /// The number of elements is determined by element size.
    ///
    /// # Constraints:
    /// Address must be aligned to 16 bytes
    /// Address must be in shared memory
    pub fn store_matrix<E: CubePrimitive, N: Size>(
        &self,
        row: &mut [E],
        registers: &Array<Vector<E::Scalar, N>>,
        #[comptime] ident: MatrixIdent,
        #[comptime] num_matrices: usize,
        #[comptime] transpose: bool,
    ) {
        intrinsic!(|scope| {
            let vector_size = self.__expand_vector_size_method(scope, ident);
            self.__expand_store_matrix_with_form_method(
                scope,
                row,
                registers,
                StMatrixForm::M8N8B16,
                num_matrices,
                transpose,
            )
        })
    }

    /// Store one or more matrices of the given [form](StMatrixForm) using intrinsic instructions.
    /// CUDA only, and only with a form in the device's `stmatrix_forms`.
    /// The rows of the nth group of 8 rows are passed by the 8 lanes starting at `n * 8`. The slice
    /// determines the starting address of the 16-byte row passed by this unit. Each matrix takes
    /// one 32-bit register per unit.
    ///
    /// # Constraints:
    /// Address must be aligned to 16 bytes
    /// Address must be in shared memory
    pub fn store_matrix_with_form<E: CubePrimitive, N: Size>(
        &self,
        row: &mut [E],
        registers: &Array<Vector<E::Scalar, N>>,
        #[comptime] form: StMatrixForm,
        #[comptime] num_matrices: usize,
        #[comptime] transpose: bool,
    ) {
        intrinsic!(|scope| {
            assert!(
                matches!(num_matrices, 1 | 2 | 4),
                "stmatrix {form:?} cannot store {num_matrices} matrices at once"
            );
            assert!(
                form.transposition().admits(transpose),
                "stmatrix {form:?} transposition is {:?}, but transpose is {transpose}",
                form.transposition()
            );
            let registers = registers.read_value(scope);
            let destination = unsafe { *row.__expand_as_ptr_method(scope) }.value(scope);

            scope.register(&StMatrixOp::new(
                scope.ctx_mut(),
                registers,
                destination,
                num_matrices,
                transpose,
                form,
            ));
        })
    }

    /// Execute a low level `mma` operation with manually managed registers. Register layout
    /// and index mapping can be retrieved from the [`MmaDefinition`]
    #[allow(unused)]
    pub fn execute<NA: Size, NB: Size, NC: Size>(
        &self,
        registers_a: &Array<Vector<A, NA>>,
        registers_b: &Array<Vector<B, NB>>,
        registers_c: &Array<Vector<CD, NC>>,
    ) -> Array<Vector<CD, NC>> {
        intrinsic!(|scope| {
            let acc_elems = self
                .clone()
                .__expand_elems_per_lane_method(scope, MatrixIdent::Accumulator);
            let acc_vector_size = self
                .clone()
                .__expand_vector_size_method(scope, MatrixIdent::Accumulator);
            let num_registers = acc_elems / acc_vector_size;

            let registers_d_arr = Array::__expand_new(scope, num_registers);

            let registers_a = registers_a.read_value(scope);
            let registers_b = registers_b.read_value(scope);
            let registers_c = registers_c.read_value(scope);
            let registers_d = registers_d_arr.__extract_list(scope);

            scope.register(&MmaManualOp::new(
                scope.ctx_mut(),
                registers_a,
                registers_b,
                registers_c,
                registers_d,
                self.shape,
            ));

            registers_d_arr
        })
    }

    #[allow(unused)]
    pub fn execute_inplace<NA: Size, NB: Size, NC: Size>(
        &self,
        registers_a: &Array<Vector<A, NA>>,
        registers_b: &Array<Vector<B, NB>>,
        registers_c: &mut Array<Vector<CD, NC>>,
    ) {
        intrinsic!(|scope| {
            let acc_elems = self
                .clone()
                .__expand_elems_per_lane_method(scope, MatrixIdent::Accumulator);
            let acc_vector_size = self
                .clone()
                .__expand_vector_size_method(scope, MatrixIdent::Accumulator);
            let num_registers = acc_elems / acc_vector_size;

            let registers_d = registers_c.__extract_list(scope);
            let registers_a = registers_a.read_value(scope);
            let registers_b = registers_b.read_value(scope);
            let registers_c = registers_c.read_value(scope);

            scope.register(&MmaManualOp::new(
                scope.ctx_mut(),
                registers_a,
                registers_b,
                registers_c,
                registers_d,
                self.shape,
            ));
        })
    }

    /// Execute a low level block scaled `mma` operation with manually managed registers. Register
    /// layout and index mapping can be retrieved from the [`MmaDefinition`]
    #[allow(unused)]
    pub fn execute_scaled<S: Scalar, NA: Size, NB: Size, NC: Size, NS: Size>(
        &self,
        registers_a: &Array<Vector<A, NA>>,
        registers_b: &Array<Vector<B, NB>>,
        registers_c: &Array<Vector<CD, NC>>,
        scales_a: Vector<S, NS>,
        scales_b: Vector<S, NS>,
    ) -> Array<Vector<CD, NC>> {
        intrinsic!(|scope| {
            let acc_elems = self
                .clone()
                .__expand_elems_per_lane_method(scope, MatrixIdent::Accumulator);
            let acc_vector_size = self
                .clone()
                .__expand_vector_size_method(scope, MatrixIdent::Accumulator);
            let num_registers = acc_elems / acc_vector_size;

            let registers_d_arr = Array::__expand_new(scope, num_registers);

            let registers_a = registers_a.read_value(scope);
            let registers_b = registers_b.read_value(scope);
            let registers_c = registers_c.read_value(scope);
            let registers_d = registers_d_arr.__extract_list(scope);
            let scales_a = scales_a.read_value(scope);
            let scales_b = scales_b.read_value(scope);

            scope.register(&MmaManualScaledOp::new(
                scope.ctx_mut(),
                registers_a,
                registers_b,
                registers_c,
                registers_d,
                scales_a,
                scales_b,
                self.scales_factor.expect("Should have scales"),
                self.shape,
            ));

            registers_d_arr
        })
    }
}

/// Fill the matrix with the provided value.
#[allow(unused_variables)]
pub fn fill<C: Scalar, S: MatrixScope>(mat: &mut Matrix<C, S>, value: C) {
    unexpanded!()
}

/// Module containing the expand function for [`fill()`].
pub mod fill {
    use cubecl_ir::dialect::matrix::FillOp;

    use super::*;

    /// Expand method of [`fill()`].
    pub fn expand<C: Scalar, S: MatrixScope>(
        scope: &Scope,
        mat: &mut MatrixExpand<C, S>,
        value: NativeExpand<C>,
    ) {
        let value = value.read_value(scope);
        scope.register(&FillOp::new(scope.ctx_mut(), mat.elem, value));
    }
}

/// Load the matrix with the provided array using the stride.
#[allow(unused_variables)]
pub fn load<C: CubePrimitive, V: CubePrimitive, S: MatrixScope>(
    mat: &mut Matrix<C, S>,
    value: &[V],
    stride: u32,
) {
    unexpanded!()
}

/// Module containing the expand function for [`load()`].
pub mod load {
    use cubecl_ir::dialect::matrix::LoadOp;

    use super::*;

    /// Expand method of [`load()`].
    pub fn expand<C: CubePrimitive, V: CubePrimitive, S: MatrixScope>(
        scope: &Scope,
        mat: &mut MatrixExpand<C, S>,
        value: &SliceExpand<V>,
        stride: NativeExpand<u32>,
    ) {
        let ctx = scope.ctx_mut();
        let stride = stride.read_value(scope);
        assert_ne!(
            mat.ident,
            MatrixIdent::Accumulator,
            "Loading accumulator requires explicit layout. Use `load_with_layout` instead."
        );

        let ptr = unsafe { *value.__expand_as_ptr_method(scope) }.value(scope);

        let layout = {
            let ty = mat.elem.unwrap_ptr(ctx).deref(ctx);
            ty.downcast_ref::<MatrixType>().unwrap().layout
        };

        scope.register(&LoadOp::new(ctx, mat.elem, ptr, stride, layout));
    }
}

/// Load the matrix with the provided array using the tensor layout.
#[allow(unused_variables)]
pub fn load_tensor<C: CubePrimitive, V: CubePrimitive, S: MatrixScope>(
    mat: &mut Matrix<C, S>,
    value: &TensorView<V>,
) {
    unexpanded!()
}

/// Module containing the expand function for [`load_tensor()`].
pub mod load_tensor {
    use cubecl_ir::dialect::spirv::LoadTensorOp;

    use super::*;

    /// Expand method of [`load()`].
    pub fn expand<C: CubePrimitive, V: CubePrimitive, S: MatrixScope>(
        scope: &Scope,
        mat: &mut MatrixExpand<C, S>,
        value: &TensorViewExpand<V>,
    ) {
        assert_ne!(
            mat.ident,
            MatrixIdent::Accumulator,
            "Loading accumulator requires explicit layout. Use `load_with_layout` instead."
        );
        let layout = value.layout.read_value(scope);
        let buffer = value.buffer.__extract_list(scope);
        let view = match &value.view {
            ComptimeOptionExpand::None => None,
            ComptimeOptionExpand::Some(view) => Some(view.read_value(scope)),
        };
        let out_ty = mat.elem.unwrap_ptr(scope.ctx());

        let mat_out = scope.register_with_result(&LoadTensorOp::new(
            scope.ctx_mut(),
            out_ty,
            buffer,
            layout,
            view,
        ));
        assign::expand_element(scope, mat_out.into(), mat.elem.into());
    }
}

/// Load the matrix with the provided array using the stride with an explicit layout.
/// Explicit layouts are required when loading accumulators.
#[allow(unused_variables)]
pub fn load_with_layout<C: CubePrimitive, V: CubePrimitive, S: MatrixScope>(
    mat: &mut Matrix<C, S>,
    value: &[V],
    stride: u32,
    layout: MatrixLayout,
) {
    unexpanded!()
}

/// Module containing the expand function for [`load_with_layout()`].
pub mod load_with_layout {
    use cubecl_ir::dialect::matrix::LoadOp;

    use super::*;

    /// Expand method of [`load_with_layout()`].
    pub fn expand<C: CubeType, V: CubePrimitive, S: MatrixScope>(
        scope: &Scope,
        mat: &mut MatrixExpand<C, S>,
        value: &SliceExpand<V>,
        stride: NativeExpand<u32>,
        layout: MatrixLayout,
    ) {
        let stride: ExpandValue = stride.into();
        let ptr = unsafe { *value.__expand_as_ptr_method(scope) }.value(scope);
        let stride = stride.read_value(scope);

        let load = LoadOp::new(scope.ctx_mut(), mat.elem, ptr, stride, layout);

        scope.register(&load);
    }
}

/// Store the matrix in the given array following the given stride and layout.
#[allow(unused_variables)]
pub fn store<C: CubePrimitive, O: CubePrimitive, S: MatrixScope>(
    output: &mut [O],
    mat: &Matrix<C, S>,
    stride: u32,
    layout: MatrixLayout,
) {
    unexpanded!()
}

/// Module containing the expand function for [`store()`].
pub mod store {
    use cubecl_ir::dialect::matrix::StoreOp;

    use super::*;

    /// Expand method of [`store()`].
    pub fn expand<C: CubePrimitive, O: CubePrimitive, S: MatrixScope>(
        scope: &Scope,
        output: &mut SliceExpand<O>,
        mat: &MatrixExpand<C, S>,
        stride: NativeExpand<u32>,
        layout: MatrixLayout,
    ) {
        let stride = stride.read_value(scope);

        let destination = unsafe { *output.__expand_as_ptr_method(scope) }.value(scope);

        scope.register(&StoreOp::new(
            scope.ctx_mut(),
            mat.elem,
            destination,
            stride,
            layout,
        ));
    }
}

/// Store the matrix in the given tensor view.
#[allow(unused_variables)]
pub fn store_tensor<C: CubePrimitive, O: CubePrimitive, S: MatrixScope>(
    output: &mut TensorView<O>,
    mat: &Matrix<C, S>,
) {
    unexpanded!()
}

/// Module containing the expand function for [`store_tensor()`].
pub mod store_tensor {
    use cubecl_ir::{dialect::spirv::StoreTensorOp, read_value};

    use super::*;

    /// Expand method of [`store()`].
    pub fn expand<C: CubePrimitive, O: CubePrimitive, S: MatrixScope>(
        scope: &Scope,
        output: &mut TensorViewExpand<O>,
        mat: &MatrixExpand<C, S>,
    ) {
        let buffer = output.buffer.__extract_list(scope);
        let layout = output.layout.read_value(scope);
        let view = match &output.view {
            ComptimeOptionExpand::None => None,
            ComptimeOptionExpand::Some(view) => Some(view.read_value(scope)),
        };

        scope.register(&StoreTensorOp::new(
            scope.ctx_mut(),
            buffer,
            read_value(scope, mat.elem),
            layout,
            view,
        ));
    }
}

/// Execute the matrix-multiply and accumulate operation `mat_d = mat_a · mat_b + mat_c`. `mat_a`
/// and `mat_b` are each a loaded [`Matrix`] or a [`MatrixView`].
#[allow(unused_variables)]
pub fn execute<OA: CubeType, OB: CubeType, C: CubePrimitive, D: CubePrimitive, S: MatrixScope>(
    mat_a: &OA,
    mat_b: &OB,
    mat_c: &Matrix<C, S>,
    mat_d: &Matrix<D, S>,
) {
    unexpanded!()
}

/// Module containing the expand function for [`execute()`].
pub mod execute {
    use cubecl_ir::dialect::matrix::{MultiplyAccumulateFromOp, MultiplyAccumulateOp};

    use super::*;

    /// Expand method of [`execute()`].
    pub fn expand<
        OA: MatrixOperandExpand<S>,
        OB: MatrixOperandExpand<S>,
        C: CubePrimitive,
        D: CubePrimitive,
        S: MatrixScope,
    >(
        scope: &Scope,
        mat_a: &OA,
        mat_b: &OB,
        mat_c: &MatrixExpand<C, S>,
        mat_d: &MatrixExpand<D, S>,
    ) {
        let in_place = S::SCOPE == types::MatrixScope::Cube
            && scope
                .state()
                .device_properties
                .as_ref()
                .is_some_and(|props| props.features.matmul.cube_mma_in_place);
        if in_place
            && let (Some((lhs, lhs_stride, lhs_layout)), Some((rhs, rhs_stride, rhs_layout))) =
                (mat_a.view(), mat_b.view())
        {
            assert_eq!(
                mat_c.elem, mat_d.elem,
                "A multiply that reads its operands in place accumulates: pass the same matrix as `mat_c` and `mat_d`"
            );
            scope.register(&MultiplyAccumulateFromOp::new(
                scope.ctx_mut(),
                lhs,
                lhs_stride,
                rhs,
                rhs_stride,
                mat_d.elem,
                lhs_layout,
                rhs_layout,
            ));
            return;
        }
        let shape = {
            let ctx = scope.ctx();
            let ty = mat_d.elem.unwrap_ptr(ctx).deref(ctx);
            ty.downcast_ref::<MatrixType>().unwrap().shape
        };
        let a = mat_a.matrix(scope, MatrixIdent::A, shape);
        let b = mat_b.matrix(scope, MatrixIdent::B, shape);
        scope.register(&MultiplyAccumulateOp::new(
            scope.ctx_mut(),
            a,
            b,
            mat_c.elem,
            mat_d.elem,
        ));
    }
}

/// Cast the matrix fragment to a different type
#[allow(unused_variables)]
pub fn cast<C: CubePrimitive, O: CubePrimitive, S: MatrixScope>(
    input: &Matrix<C, S>,
) -> Matrix<O, S> {
    unexpanded!()
}

/// Module containing the expand function for [`cast()`].
pub mod cast {
    use cubecl_ir::dialect::matrix::CastOp;

    use super::*;

    /// Expand method of [`cast()`].
    pub fn expand<C: CubePrimitive, O: CubePrimitive, S: MatrixScope>(
        scope: &Scope,
        input: &MatrixExpand<C, S>,
    ) -> MatrixExpand<O, S> {
        let ident = input.ident;

        // Compared as the scope resolves them: two `define!`d names for one element are one type.
        if C::Scalar::elem_type(scope) == O::Scalar::elem_type(scope) {
            return MatrixExpand {
                elem: input.elem,
                ident,
                _c: PhantomData,
                _s: PhantomData,
            };
        }
        let input = input.elem;
        let input_shape = {
            let ctx = scope.ctx();
            let input_mat = input.unwrap_ptr(ctx).deref(ctx);
            input_mat.downcast_ref::<MatrixType>().unwrap().shape
        };

        let output = Matrix::<O, S>::__expand_uninitialized(
            scope,
            ident,
            input_shape.m,
            input_shape.n,
            input_shape.k,
            MatrixLayout::Undefined,
        );

        scope.register(&CastOp::new(scope.ctx_mut(), input, output.elem));

        output
    }
}

/// Cast the matrix fragment to a different type and a different matrix ident.
/// This allows casting to otherwise unsupported types, i.e. casting an f32 accumulator to bf16
/// (which can't be used as the accumulator type).
#[allow(unused_variables)]
pub fn cast_with_ident<C: CubePrimitive, O: CubePrimitive, S: MatrixScope>(
    input: &Matrix<C, S>,
    ident: MatrixIdent,
) -> Matrix<O, S> {
    unexpanded!()
}

/// Module containing the expand function for [`cast()`].
pub mod cast_with_ident {
    use cubecl_ir::dialect::matrix::CastOp;

    use super::*;

    /// Expand method of [`cast()`].
    pub fn expand<C: CubePrimitive, O: CubePrimitive, S: MatrixScope>(
        scope: &Scope,
        input: MatrixExpand<C, S>,
        ident: MatrixIdent,
    ) -> MatrixExpand<O, S> {
        if C::Scalar::elem_type(scope) == O::Scalar::elem_type(scope) && ident == input.ident {
            return MatrixExpand {
                elem: input.elem,
                ident,
                _c: PhantomData,
                _s: PhantomData,
            };
        }
        let input = input.elem;
        let input_shape = {
            let ctx = scope.ctx();
            let input_mat = input.unwrap_ptr(ctx).deref(ctx);
            input_mat.downcast_ref::<MatrixType>().unwrap().shape
        };

        let output = Matrix::<O, S>::__expand_uninitialized(
            scope,
            ident,
            input_shape.m,
            input_shape.n,
            input_shape.k,
            MatrixLayout::Undefined,
        );

        scope.register(&CastOp::new(scope.ctx_mut(), input, output.elem));

        output
    }
}

impl CubeType for MatrixLayout {
    type ExpandType = Self;
}

impl IntoExpand for MatrixLayout {
    type Expand = Self;

    fn into_expand(self, _scope: &Scope) -> Self::Expand {
        self
    }
}

impl ExpandTypeClone for MatrixLayout {
    fn clone_unchecked(&self) -> Self {
        *self
    }
}

impl PlaceExpand for MatrixLayout {
    fn create_mut_place(self, _scope: &Scope) -> Self {
        self
    }
    fn read_place(self, _scope: &Scope) -> Self {
        self
    }
}

impl CubeDebug for MatrixLayout {}

impl AsRefExpand for MatrixLayout {
    fn __expand_ref_method(&self, _: &Scope) -> &Self {
        self
    }
}
impl AsMutExpand for MatrixLayout {
    fn __expand_ref_mut_method(&mut self, _: &Scope) -> &mut Self {
        self
    }
}

/// Execute an elementwise op on the matrix fragment.
///
/// Function parameters are (row, col, element) -> element
#[allow(unused_variables)]
pub fn execute_elementwise_op<A: CubePrimitive, S: MatrixScope>(
    matrix_in: &Matrix<A, S>,
    matrix_out: &Matrix<A, S>,
    op: impl Fn(u32, u32, A::Scalar) -> A::Scalar,
) {
    unexpanded!()
}

/// Module containing the expand function for [`execute()`].
pub mod execute_elementwise_op {
    use alloc::vec;
    use cubecl_ir::{
        OpInserter,
        convert::lift_closure,
        dialect::{branch::ReturnOp, matrix::ElementwiseOp},
        pliron::builtin::{ops::FuncOp, types::FunctionType},
    };

    use super::*;

    /// Expand method of [`execute()`].
    pub fn expand<A: CubePrimitive, S: MatrixScope>(
        scope: &Scope,
        matrix_in: &MatrixExpand<A, S>,
        matrix_out: &MatrixExpand<A, S>,
        mut op: impl FnMut(
            &Scope,
            NativeExpand<u32>,
            NativeExpand<u32>,
            NativeExpand<A::Scalar>,
        ) -> NativeExpand<A::Scalar>,
    ) {
        let u32 = u32::__expand_as_type(scope);
        let elem = A::Scalar::__expand_as_type(scope);

        let func_ty = FunctionType::get(scope.ctx(), vec![u32, u32, elem], vec![elem]);
        let func_name = scope.func_ident(Some("execute_elemwise"));
        let func = FuncOp::new(scope.ctx_mut(), func_name.clone(), func_ty);
        let func_body = func.get_entry_block(scope.ctx());

        let row = func_body.deref(scope.ctx()).get_argument(0);
        let col = func_body.deref(scope.ctx()).get_argument(1);
        let elem = func_body.deref(scope.ctx()).get_argument(2);

        let mut closure_scope = scope.func_child(OpInserter::new_at_block_end(func_body));
        let return_value = op(&mut closure_scope, row.into(), col.into(), elem.into()).value(scope);
        closure_scope.register(&ReturnOp::new_with_value(scope.ctx_mut(), return_value));

        let captures = lift_closure(scope.ctx(), &func);

        scope.register_func(func);
        scope.register(&ElementwiseOp::new(
            scope.ctx_mut(),
            matrix_in.elem,
            matrix_out.elem,
            func_name,
            captures,
        ));
    }
}

mod quantized;

pub use quantized::{QuantizedMma, QuantizedMmaExpand};
