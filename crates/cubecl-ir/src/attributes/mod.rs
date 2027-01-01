use core::{cell::Ref, fmt};

use alloc::{boxed::Box, vec::Vec};

use derive_more::{From, Into};
use derive_new::new;
use num_traits::{AsPrimitive, NumCast};
use pliron::{
    builtin::{
        attr_interfaces::{MaterializableAttr, TypedAttrInterface},
        attributes::IntegerAttr,
        ops::ConstantOp,
        types::IntegerType,
    },
    combine::{Parser, parser::char},
    context::{Context, Ptr},
    derive::{attr_interface_impl, pliron_attr},
    irfmt::parsers::{spaced, type_parse},
    op::Op,
    operation::Operation,
    parsable::{IntoParseResult, Parsable, ParseResult, StateStream},
    printable::{self, Printable},
    r#type::{TypeHandle, type_impls},
    utils::apint::{APInt, bw},
};

use crate::{
    ConstantValue,
    apfloat::{APFloat, APFloatType},
    interfaces::{ConstantAttr, TypedExt, control_flow::SymbolVisibility},
    settings::Dim3,
    try_cast_ty,
    types::scalar::*,
};

mod entrypoint;
mod fast_math;

pub use entrypoint::*;
pub use fast_math::*;

macro_rules! materialize_const {
    ($ty: ty) => {
        #[attr_interface_impl]
        impl MaterializableAttr for $ty {
            fn materialize(&self, ctx: &mut Context) -> Ptr<Operation> {
                let const_op = ConstantOp::new(ctx, Box::new(self.clone()));
                const_op.get_operation()
            }
        }
    };
}

#[macro_export]
macro_rules! ext_attribute {
    ($name: ident: $ty: ty, $($implementors: ty),*) => {
        paste::paste! {
            dict_key!([<ATTR_KEY_ $name:upper>], stringify!($name));

            #[op_interface]
            pub trait [<$name:upper:camel> Interface] {
                fn [<get_ $name>]<'a>(&self, ctx: &'a pliron::context::Context) -> Option<core::cell::Ref<'a, $ty>> {
                    let self_op = self.get_operation().deref(ctx);
                    Ref::filter_map(self_op, |self_op| {
                        self_op
                        .attributes
                        .get::<$ty>(&[<ATTR_KEY_ $name:upper>])
                    }).ok()
                }

                fn [<set_ $name>](&self, ctx: &mut Context, value: $ty) {
                    let mut self_op = self.get_operation().deref_mut(ctx);
                    self_op.attributes.set([<ATTR_KEY_ $name:upper>].clone(), value);
                }

                fn verify(_op: &dyn pliron::op::Op, _ctx: &pliron::context::Context) -> pliron::result::Result<()>
                where
                    Self: Sized,
                {
                    Ok(())
                }
            }
        }
    };
}

#[macro_export]
macro_rules! typed_vec_attr {
    ($ty: ty, $name: literal, $vec_ty: ident) => {
        /// A vector of other attributes.
        #[pliron::derive::def_attribute($name)]
        #[pliron::derive::format_attribute("`[` vec($0, CharSpace(`,`)) `]`")]
        #[pliron::derive::verify_succ]
        #[derive(PartialEq, Eq, Clone, Debug, Hash, Default, derive_more::From)]
        pub struct $vec_ty(pub Vec<$ty>);

        impl $vec_ty {
            pub fn new(value: alloc::vec::Vec<$ty>) -> Self {
                $vec_ty(value)
            }
        }
    };
}
/// A zero-value attribute, used for zero-initializing arbitrary types with whatever "zero" means
/// for it. Arrays get all fields zero-initialized, floats and ints initialize to zero, booleans
/// to false, etc.
#[pliron_attr(name = "cube.zero", format = "`<` $ty `>`", verifier = "succ")]
#[derive(PartialEq, Eq, Clone, Copy, Debug, Hash)]
pub struct ZeroAttr {
    pub ty: TypeHandle,
}
materialize_const!(ZeroAttr);

impl ZeroAttr {
    pub fn new(ty: impl Into<TypeHandle>) -> Self {
        Self { ty: ty.into() }
    }
}

#[attr_interface_impl]
impl TypedAttrInterface for ZeroAttr {
    fn get_type(&self, _ctx: &Context) -> TypeHandle {
        self.ty
    }
}

#[attr_interface_impl]
impl ConstantAttr for ZeroAttr {
    fn as_const_val(&self, ctx: &Context) -> Option<ConstantValue> {
        let ty = self.ty.deref(ctx);
        if type_impls::<dyn APFloatType>(&*ty) {
            Some(ConstantValue::Float(0.0))
        } else if self.ty.is_unsigned_int(ctx) || self.ty.is_index(ctx) {
            Some(ConstantValue::UInt(0))
        } else if self.ty.is_signed_int(ctx) {
            Some(ConstantValue::Int(0))
        } else if self.ty.is_bool(ctx) {
            Some(ConstantValue::Bool(false))
        } else {
            None
        }
    }
    fn as_int(&self, ctx: &Context) -> Option<APInt> {
        if self.ty.is_int(ctx) || self.ty.is_index(ctx) {
            Some(APInt::zero(bw(self.ty.size_bits(ctx))))
        } else {
            None
        }
    }
    fn float_as_f64(&self, ctx: &Context) -> Option<f64> {
        let ty = self.ty.deref(ctx);
        if type_impls::<dyn APFloatType>(&*ty) {
            Some(0.0)
        } else {
            None
        }
    }
    fn as_bool(&self, ctx: &Context) -> Option<bool> {
        self.ty.is_bool(ctx).then_some(false)
    }
}

#[pliron_attr(name = "cube.index", format = "$0", verifier = "succ")]
#[derive(new, From, PartialEq, Eq, Clone, Copy, Debug, Hash, PartialOrd, Ord)]
pub struct IndexAttr(pub usize);
materialize_const!(IndexAttr);

impl IndexAttr {
    pub fn as_value(&self, _ctx: &Context) -> Option<usize> {
        Some(self.0)
    }

    pub fn with_value(&self, _ctx: &Context, new_val: usize) -> Self {
        Self::new(new_val)
    }
}

#[attr_interface_impl]
impl ConstantAttr for IndexAttr {
    fn as_const_val(&self, _ctx: &Context) -> Option<ConstantValue> {
        Some(ConstantValue::UInt(self.0 as u64))
    }
    fn as_int(&self, ctx: &Context) -> Option<APInt> {
        let size = IndexType::get(ctx).to_handle().size_bits(ctx);
        Some(APInt::from_usize(self.0, bw(size)))
    }
}

impl From<IndexAttr> for usize {
    fn from(value: IndexAttr) -> Self {
        value.0
    }
}

#[attr_interface_impl]
impl TypedAttrInterface for IndexAttr {
    fn get_type(&self, ctx: &Context) -> TypeHandle {
        IndexType::get(ctx).into()
    }
}

/// A boolean attribute
#[pliron_attr(name = "cube.bool", format = "$0", verifier = "succ")]
#[derive(new, PartialEq, Eq, Clone, Copy, Debug, Hash)]
pub struct BoolAttr(pub bool);
materialize_const!(BoolAttr);

impl BoolAttr {
    pub fn as_value(&self, _ctx: &Context) -> Option<bool> {
        Some(self.0)
    }

    pub fn with_value(&self, _ctx: &Context, new_val: bool) -> Self {
        Self::new(new_val)
    }
}

impl From<BoolAttr> for bool {
    fn from(value: BoolAttr) -> Self {
        value.0
    }
}

impl From<bool> for BoolAttr {
    fn from(value: bool) -> Self {
        BoolAttr::new(value)
    }
}

impl BoolAttr {
    /// The answer for one lane of `result`, or [`None`] where `result` has more than one.
    ///
    /// A comparison answers once per lane, and [`BoolAttr`] carries no vectorization: it types
    /// itself as a bare [`BoolType`]. Folding a vector comparison to a single `true` would put
    /// one bool where a vector of them belongs, and the backends then emit a scalar into a slot
    /// typed for a vector. Folds that answer per lane build their attribute here rather than with
    /// [`BoolAttr::new`], and simply decline to fold a vector.
    pub fn per_lane(
        ctx: &Context,
        result: impl pliron::r#type::Typed,
        value: bool,
    ) -> Option<Self> {
        use crate::interfaces::TypedExt;
        (result.vector_size(ctx) == 1).then(|| Self::new(value))
    }
}

#[attr_interface_impl]
impl TypedAttrInterface for BoolAttr {
    fn get_type(&self, ctx: &Context) -> TypeHandle {
        BoolType::get(ctx).into()
    }
}

#[attr_interface_impl]
impl ConstantAttr for BoolAttr {
    fn as_const_val(&self, _ctx: &Context) -> Option<ConstantValue> {
        Some(ConstantValue::Bool(self.0))
    }
    fn as_bool(&self, _ctx: &Context) -> Option<bool> {
        Some(self.0)
    }
}

pub trait IntAttrExt {
    fn as_value<T>(&self, ctx: &Context) -> Option<T>
    where
        T: TypedLiteral + Copy + 'static,
        i128: AsPrimitive<T>;

    fn with_value<T: NumCast>(&self, ctx: &Context, new_val: T) -> Self;
}

impl IntAttrExt for IntegerAttr {
    fn as_value<T>(&self, ctx: &Context) -> Option<T>
    where
        T: TypedLiteral + Copy + 'static,
        i128: AsPrimitive<T>,
    {
        if T::is_same_type(ctx, self.get_type().into()) {
            Some(self.value().to_i128().as_())
        } else {
            None
        }
    }

    fn with_value<T: NumCast>(&self, ctx: &Context, new_val: T) -> Self {
        let width = bw(self.get_type().deref(ctx).width() as usize);
        let val = new_val.to_i128().expect("Should succeed");
        Self::new(self.get_type(), APInt::from_i128(val, width))
    }
}

#[attr_interface_impl]
impl ConstantAttr for IntegerAttr {
    fn as_const_val(&self, ctx: &Context) -> Option<ConstantValue> {
        if self.get_type().deref(ctx).is_signed() {
            Some(ConstantValue::Int(self.value().to_i64()))
        } else {
            Some(ConstantValue::UInt(self.value().to_u64()))
        }
    }
    fn as_int(&self, _ctx: &Context) -> Option<APInt> {
        Some(self.value())
    }
}

typed_vec_attr!(IntegerAttr, "cube.integer_vec", IntegerVecAttr);

#[pliron_attr(name = "cube.float", verifier = "succ")]
#[derive(new, PartialEq, Clone, Debug, Hash)]
pub struct FloatAttr {
    pub ty: TypeHandle,
    pub val: APFloat,
}
materialize_const!(FloatAttr);

impl Printable for FloatAttr {
    fn fmt(
        &self,
        ctx: &Context,
        state: &printable::State,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        write!(f, "{}: ", self.ty.disp(ctx))?;
        self.float_type(ctx).disp_value(self.val, ctx, state, f)
    }
}

impl Parsable for FloatAttr {
    type Arg = ();
    type Parsed = Self;

    fn parse<'a>(input: &mut StateStream<'a>, _: Self::Arg) -> ParseResult<'a, Self::Parsed> {
        let ty = type_parse(input)?.0;
        spaced(char::char(':')).parse_stream(input).into_result()?;
        // Safety: We know this context is not mutably borrowed for value parsing
        let ctx = dupe_ref(input.state.ctx);
        let val = try_cast_ty!(ty.deref(ctx), ctx, dyn APFloatType).parse_value(input)?;
        Ok(FloatAttr::new(ty, val.0)).into_parse_result()
    }
}

fn dupe_ref<'b>(ref_: &Context) -> &'b Context {
    let ctx: *const Context = ref_;
    unsafe { &*ctx }
}

impl FloatAttr {
    pub fn as_value<T: NumCast + TypedLiteral>(&self, ctx: &Context) -> Option<T> {
        if T::is_same_type(ctx, self.ty) {
            Some(T::from(self.float_type(ctx).value_to_f64(self.val)).expect("Should succeed"))
        } else {
            None
        }
    }

    pub fn with_value<T: NumCast>(&self, ctx: &Context, new_val: T) -> Self {
        Self::from_f64(ctx, self.ty, new_val.to_f64().expect("Should convert"))
    }

    pub fn from_f64(ctx: &Context, ty: TypeHandle, val: f64) -> Self {
        let val = try_cast_ty!(ty.deref(ctx), ctx, dyn APFloatType).value_from_f64(val);
        Self::new(ty, val)
    }

    pub fn float_type<'a>(&self, ctx: &'a Context) -> Ref<'a, dyn APFloatType> {
        Ref::map(self.ty.deref(ctx), |ty| {
            try_cast_ty!(ty, ctx, dyn APFloatType)
        })
    }
}

#[pliron_attr(name = "cube.complex", verifier = "succ")]
#[derive(new, PartialEq, Eq, Clone, Copy, Debug, Hash)]
pub struct ComplexAttr {
    pub ty: TypeHandle,
    pub re: APFloat,
    pub im: APFloat,
}
materialize_const!(ComplexAttr);

impl Printable for ComplexAttr {
    fn fmt(
        &self,
        ctx: &Context,
        state: &printable::State,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        write!(f, "{}, ", self.ty.disp(ctx))?;
        let float_ty = self.float_type(ctx);
        float_ty.disp_value(self.re, ctx, state, f)?;
        write!(f, ", ")?;
        float_ty.disp_value(self.im, ctx, state, f)
    }
}

impl Parsable for ComplexAttr {
    type Arg = ();
    type Parsed = Self;

    fn parse<'a>(input: &mut StateStream<'a>, _: Self::Arg) -> ParseResult<'a, Self::Parsed> {
        let ty = type_parse(input)?.0;
        spaced(char::char(',')).parse_stream(input).into_result()?;
        let ctx = dupe_ref(input.state.ctx);
        let float_ty = Self::float_type_for(ctx, ty);
        let re = float_ty.parse_value(input)?.0;
        spaced(char::char(',')).parse_stream(input).into_result()?;
        let im = float_ty.parse_value(input)?.0;
        Ok(Self::new(ty, re, im)).into_parse_result()
    }
}

impl ComplexAttr {
    pub fn from_f64(ctx: &Context, ty: TypeHandle, re: f64, im: f64) -> Self {
        let float_ty = Self::float_type_for(ctx, ty);
        Self::new(ty, float_ty.value_from_f64(re), float_ty.value_from_f64(im))
    }

    fn float_type_for(ctx: &Context, ty: TypeHandle) -> Ref<'_, dyn APFloatType> {
        let ty: TypeHandle = if ty.deref(ctx).is::<Complex32Type>() {
            Float32Type::get(ctx).into()
        } else if ty.deref(ctx).is::<Complex64Type>() {
            Float64Type::get(ctx).into()
        } else {
            panic!("expected complex type")
        };
        Ref::map(ty.deref(ctx), |ty| try_cast_ty!(ty, ctx, dyn APFloatType))
    }

    pub fn float_type<'a>(&self, ctx: &'a Context) -> Ref<'a, dyn APFloatType> {
        Self::float_type_for(ctx, self.ty)
    }
}

#[attr_interface_impl]
impl TypedAttrInterface for ComplexAttr {
    fn get_type(&self, _ctx: &Context) -> TypeHandle {
        self.ty
    }
}

#[attr_interface_impl]
impl ConstantAttr for ComplexAttr {
    fn as_const_val(&self, ctx: &Context) -> Option<ConstantValue> {
        let float_ty = self.float_type(ctx);
        Some(ConstantValue::Complex(
            float_ty.value_to_f64(self.re),
            float_ty.value_to_f64(self.im),
        ))
    }
}

#[pliron_attr(name = "cube.dim3", format, verifier = "succ")]
#[derive(new, From, PartialEq, Clone, Debug, Hash)]
pub struct Dim3Attr(pub Dim3);

#[attr_interface_impl]
impl TypedAttrInterface for FloatAttr {
    fn get_type(&self, _ctx: &Context) -> TypeHandle {
        self.ty
    }
}

#[attr_interface_impl]
impl ConstantAttr for FloatAttr {
    fn as_const_val(&self, ctx: &Context) -> Option<ConstantValue> {
        let value = self.float_type(ctx).value_to_f64(self.val);
        Some(ConstantValue::Float(value))
    }
    fn float_as_f64(&self, ctx: &Context) -> Option<f64> {
        let val = self.float_type(ctx).value_to_f64(self.val);
        Some(val)
    }
}

pub trait TypedLiteral {
    fn is_same_type(ctx: &Context, ty: TypeHandle) -> bool;
}

macro_rules! literal {
    ($ty: ty, $ir_ty: ty, $pred: expr) => {
        impl TypedLiteral for $ty {
            fn is_same_type(ctx: &Context, ty: TypeHandle) -> bool {
                ty.deref(ctx).downcast_ref::<$ir_ty>().is_some_and($pred)
            }
        }
    };
    ($ty: ty, $ir_ty: ty) => {
        literal!($ty, $ir_ty, |_| true);
    };
}

literal!(usize, IndexType);

literal!(i8, IntegerType, |it| it.width() == 8);
literal!(i16, IntegerType, |it| it.width() == 16);
literal!(i32, IntegerType, |it| it.width() == 32);
literal!(i64, IntegerType, |it| it.width() == 64);

literal!(u8, IntegerType, |it| it.width() == 8);
literal!(u16, IntegerType, |it| it.width() == 16);
literal!(u32, IntegerType, |it| it.width() == 32);
literal!(u64, IntegerType, |it| it.width() == 64);

literal!(half::f16, Float16Type);
literal!(half::bf16, BFloat16Type);
literal!(f32, Float32Type);
literal!(f64, Float64Type);

/// Symbol visibility
#[pliron_attr(name = "cube.sym_visibility", format = "$0", verifier = "succ")]
#[derive(new, PartialEq, Eq, Clone, Copy, Debug, Hash, From, Into)]
pub struct SymbolVisibilityAttr(pub SymbolVisibility);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{
        VectorType,
        scalar::{Float16Type, Float32Type},
    };

    #[test]
    fn zero_attr_as_const_val_returns_none_for_vector() {
        let ctx = Context::default();
        let f16 = Float16Type::get(&ctx);
        let vec_f16 = VectorType::get(&ctx, f16.to_handle(), 4);
        let f32 = Float32Type::get(&ctx);

        assert_eq!(ZeroAttr::new(vec_f16).as_const_val(&ctx), None);
        assert_eq!(
            ZeroAttr::new(f32).as_const_val(&ctx),
            Some(ConstantValue::Float(0.0))
        );
    }
}
