use core::cell::Ref;

use cubecl_core::ir::{
    AddressSpace, ContextExt, GlobalState, aligned,
    attributes::{
        ATTR_BUFFER_BINDING, ATTR_BUFFER_IO, BufferBindingAttr, BufferIOAttr, FuncInterface,
    },
    interfaces::TypedExt,
    match_ty,
    prelude::*,
    scalar, sized,
    types::{
        ArrayType, AtomicType, PointerType, RuntimeArrayType, StructType, VectorType, scalar::*,
    },
};
use pliron::{
    builtin::{
        attributes::TypeAttr,
        types::{IntegerType, Signedness, UnitType},
    },
    derive::format,
    r#type::TypedHandle,
};

use crate::{
    error::CompileError,
    target::{Shared, dispatch_target},
};

#[pliron_type(
    name = "cpp.f16x2",
    format = "",
    generate_get = true,
    verifier = "succ"
)]
#[derive(new, Hash, PartialEq, Eq, Debug, Clone, Copy)]
pub struct Float16x2Type;
sized!(Float16x2Type, size_of::<u32>());
aligned!(Float16x2Type, align_of::<u32>());
scalar!(Float16x2Type);

#[pliron_type(
    name = "cpp.bf16x2",
    format = "",
    generate_get = true,
    verifier = "succ"
)]
#[derive(new, Hash, PartialEq, Eq, Debug, Clone, Copy)]
pub struct BFloat16x2Type;
sized!(BFloat16x2Type, size_of::<u32>());
aligned!(BFloat16x2Type, align_of::<u32>());
scalar!(BFloat16x2Type);

#[pliron_type(
    name = "cuda.ue8m0x2",
    format = "",
    generate_get = true,
    verifier = "succ"
)]
#[derive(Debug, Hash, PartialEq, Eq)]
pub struct Float8E8M0x2Type;
sized!(Float8E8M0x2Type, size_of::<u16>());
aligned!(Float8E8M0x2Type, align_of::<u16>());
scalar!(Float8E8M0x2Type);

#[pliron_type(
    name = "cuda.e4m3x2",
    format = "",
    generate_get = true,
    verifier = "succ"
)]
#[derive(Debug, Hash, PartialEq, Eq)]
pub struct Float8E4M3x2Type;
sized!(Float8E4M3x2Type, size_of::<u16>());
aligned!(Float8E4M3x2Type, align_of::<u16>());
scalar!(Float8E4M3x2Type);

#[pliron_type(
    name = "cuda.e5m2x2",
    format = "",
    generate_get = true,
    verifier = "succ"
)]
#[derive(Debug, Hash, PartialEq, Eq)]
pub struct Float8E5M2x2Type;
sized!(Float8E5M2x2Type, size_of::<u16>());
aligned!(Float8E5M2x2Type, align_of::<u16>());
scalar!(Float8E5M2x2Type);

#[pliron_type(
    name = "cuda.e3m2x2",
    format = "",
    generate_get = true,
    verifier = "succ"
)]
#[derive(Debug, Hash, PartialEq, Eq)]
pub struct Float6E3M2x2Type;
sized!(Float6E3M2x2Type, size_of::<u16>());
aligned!(Float6E3M2x2Type, align_of::<u16>());
scalar!(Float6E3M2x2Type);

#[pliron_type(
    name = "cuda.e2m3x2",
    format = "",
    generate_get = true,
    verifier = "succ"
)]
#[derive(Debug, Hash, PartialEq, Eq)]
pub struct Float6E2M3x2Type;
sized!(Float6E2M3x2Type, size_of::<u16>());
aligned!(Float6E2M3x2Type, align_of::<u16>());
scalar!(Float6E2M3x2Type);

macro_rules! shared_ty {
    ($ty: ty, $impl: expr) => {
        #[type_interface_impl]
        impl TypeToCPP<Shared> for $ty {
            fn to_cpp(&self, ctx: &Context) -> String {
                $crate::shared::closure_inference_hack::<$ty, String>(self, ctx, $impl)
            }
        }
    };
}

pub trait TypeExtCPP {
    fn to_cpp(&self, ctx: &Context) -> String;
}
impl TypeExtCPP for Ref<'_, dyn Type> {
    fn to_cpp(&self, ctx: &Context) -> String {
        let target_cpp = dispatch_target!(ctx, {
            let inner_cpp = type_cast::<dyn TypeToCPP<Target>>(&**self);
            inner_cpp.map(|it| it.to_cpp(ctx))
        });
        if let Some(cpp) = target_cpp {
            return cpp;
        }
        let shared = type_cast::<dyn TypeToCPP<Shared>>(&**self)
            .ok_or_else(|| {
                CompileError::UnsupportedType(format!("{}{}", self.get_type_id(), self.disp(ctx)))
            })
            .unwrap(); // Unwrap for now because handling errors everywhere is annoying
        shared.to_cpp(ctx)
    }
}
impl TypeExtCPP for TypeHandle {
    fn to_cpp(&self, ctx: &Context) -> String {
        self.deref(ctx).to_cpp(ctx)
    }
}
impl<T: Type> TypeExtCPP for TypedHandle<T> {
    fn to_cpp(&self, ctx: &Context) -> String {
        self.to_handle().to_cpp(ctx)
    }
}
impl TypeExtCPP for TypeAttr {
    fn to_cpp(&self, ctx: &Context) -> String {
        self.get_type(ctx).to_cpp(ctx)
    }
}

impl<T: Type + ?Sized> TypeExt for T {}
pub trait TypeExt: Type {
    fn display(&self, ctx: &Context) -> String {
        format!("{}{}", self.get_type_id(), self.disp(ctx))
    }
}

macro_rules! is_one_of {
    ($ty: expr; $($types: ty),*) => {
        false $(|| $ty.is::<$types>())*
    };
}

pub trait TypedExtCPP: Typed {
    fn is_uniform_ptr(&self, ctx: &Context) -> bool {
        let ty = self.get_type(ctx).deref(ctx);
        ty.is::<UniformPointerType>()
    }

    fn is_complex(&self, ctx: &Context) -> bool {
        let ty = self.scalar_ty(ctx).deref(ctx);
        is_one_of!(ty; Complex32Type, Complex64Type)
    }

    fn is_half(&self, ctx: &Context) -> bool {
        let ty = self.scalar_ty(ctx).deref(ctx);
        is_one_of!(ty; Float16Type, BFloat16Type)
    }

    fn is_bf16(&self, ctx: &Context) -> bool {
        self.scalar_ty(ctx).deref(ctx).is::<BFloat16Type>()
    }

    fn is_half2(&self, ctx: &Context) -> bool {
        let ty = self.scalar_ty(ctx).deref(ctx);
        is_one_of!(ty; Float16x2Type, BFloat16x2Type)
    }

    fn is_float8(&self, ctx: &Context) -> bool {
        let ty = self.scalar_ty(ctx).deref(ctx);
        is_one_of!(ty; Float8E8M0Type, Float8E5M2Type, Float8E4M3Type)
    }

    fn is_float8x2(&self, ctx: &Context) -> bool {
        let ty = self.scalar_ty(ctx).deref(ctx);
        is_one_of!(ty; Float8E8M0x2Type, Float8E5M2x2Type, Float8E4M3x2Type)
    }

    fn is_float6(&self, ctx: &Context) -> bool {
        let ty = self.scalar_ty(ctx).deref(ctx);
        is_one_of!(ty; Float6E3M2Type, Float6E2M3Type)
    }

    fn is_float6x2(&self, ctx: &Context) -> bool {
        let ty = self.scalar_ty(ctx).deref(ctx);
        is_one_of!(ty; Float6E3M2x2Type, Float6E2M3x2Type)
    }

    fn is_float4(&self, ctx: &Context) -> bool {
        let ty = self.scalar_ty(ctx).deref(ctx);
        ty.is::<Float4E2M1Type>()
    }

    fn is_float4x2(&self, ctx: &Context) -> bool {
        let ty = self.scalar_ty(ctx).deref(ctx);
        ty.is::<Float4E2M1x2Type>()
    }

    fn is_fp8_fp6_fp4(&self, ctx: &Context) -> bool {
        self.is_float8(ctx) || self.is_float6(ctx) || self.is_float4(ctx)
    }

    fn is_packed_fp6_fp8_fp4(&self, ctx: &Context) -> bool {
        self.is_float8x2(ctx) || self.is_float6x2(ctx) || self.is_float4x2(ctx)
    }

    fn can_pack(&self, ctx: &Context) -> bool {
        let even_vector = self.is_vector(ctx)
            && self.vector_size(ctx) >= 2
            && self.vector_size(ctx).is_multiple_of(2);
        if !even_vector && !self.is_float4x2(ctx) {
            return false;
        }
        let scalar = self.scalar_ty(ctx);
        scalar.is_float16(ctx)
            || scalar.is_bfloat16(ctx)
            || scalar.is_fp8_fp6_fp4(ctx)
            || scalar.is_float4x2(ctx)
    }

    fn packed_type(&self, ctx: &Context) -> TypeHandle {
        let ty = self.get_type(ctx).deref(ctx);
        if let Some(ptr) = ty.downcast_ref::<PointerType>() {
            return PointerType::get(ctx, ptr.inner.packed_type(ctx), ptr.address_space)
                .to_handle();
        } else if let Some(atomic) = ty.downcast_ref::<AtomicType>() {
            return AtomicType::get(ctx, atomic.inner.packed_type(ctx)).to_handle();
        }

        assert!(self.can_pack(ctx), "Should be packable");
        // Already natively packed
        if self.is_float4x2(ctx) {
            return self.get_type(ctx);
        }
        let vec = ty.downcast_ref::<VectorType>().unwrap();
        let scalar = vec.inner.deref(ctx);
        let scalar = match_ty!((scalar) {
            Float16Type => Float16x2Type::get(ctx).into(),
            BFloat16Type => BFloat16x2Type::get(ctx).into(),
            Float8E8M0Type => Float8E8M0x2Type::get(ctx).into(),
            Float8E5M2Type => Float8E5M2x2Type::get(ctx).into(),
            Float8E4M3Type => Float8E4M3x2Type::get(ctx).into(),
            Float6E2M3Type => Float6E2M3x2Type::get(ctx).into(),
            Float6E3M2Type => Float6E3M2x2Type::get(ctx).into(),
            Float4E2M1Type => Float4E2M1x2Type::get(ctx).into(),;
            _ => panic!("Unexpected type {}", scalar.display(ctx))
        });
        if vec.vectorization > 2 {
            VectorType::get(ctx, scalar, vec.vectorization / 2).to_handle()
        } else {
            scalar
        }
    }

    /// Whether the type is an integer that may be auto-promoted by C++
    /// They need special handling
    fn is_small_int(&self, ctx: &Context) -> bool {
        self.is_int(ctx) && self.scalar_ty(ctx).size(ctx) < 4
    }

    fn is_small_signed_int(&self, ctx: &Context) -> bool {
        self.is_signed_int(ctx) && self.scalar_ty(ctx).size(ctx) < 4
    }

    fn is_small_unsigned_int(&self, ctx: &Context) -> bool {
        self.is_unsigned_int(ctx) && self.scalar_ty(ctx).size(ctx) < 4
    }
}
impl<T: Typed> TypedExtCPP for T {}

#[type_interface]
pub trait TypeToCPP<T> {
    verify_ty_succ!();
    fn to_cpp(&self, ctx: &Context) -> String;
}

shared_ty!(VectorType, |ty, ctx| {
    format!("{}_{}", ty.inner.to_cpp(ctx), ty.vectorization)
});

shared_ty!(AtomicType, |ty, ctx| ty.inner.to_cpp(ctx));
shared_ty!(RuntimeArrayType, |ty, ctx| ty.inner.to_cpp(ctx));

shared_ty!(ArrayType, |ty, ctx| {
    format!("array<{}, {}>", ty.inner.to_cpp(ctx), ty.length)
});

shared_ty!(StructType, |ty, _| {
    format!("struct_{:x}", ty.stable_hash())
});

pub fn ptr_constness(ctx: &Context, addr_space: AddressSpace) -> &'static str {
    match addr_space {
        AddressSpace::Global(idx) => match find_global_constness(ctx, idx) {
            true => "const",
            false => "",
        },
        AddressSpace::Shared | AddressSpace::Local => "",
    }
}

fn find_global_arg(ctx: &Context, idx: usize) -> (pliron::builtin::ops::FuncOp, usize) {
    let func = ctx.aux_ty::<GlobalState>().entry_func;
    let num_args = func.get_entry_block(ctx).deref(ctx).get_num_arguments();
    let arg_pos = (0..num_args)
        .filter_map(|i| Some((i, func.get_arg_attr(ctx, i, &ATTR_BUFFER_BINDING)?)))
        .find(|(_, binding): &(_, Ref<'_, BufferBindingAttr>)| binding.buffer_pos == idx)
        .expect("Global buffer binding should exist");
    (func, arg_pos.0)
}

pub fn find_global_io(ctx: &Context, idx: usize) -> BufferIOAttr {
    let (func, arg_pos) = find_global_arg(ctx, idx);
    let io = func.get_arg_attr::<BufferIOAttr>(ctx, arg_pos, &ATTR_BUFFER_IO);
    *io.expect("Global buffer binding should have IO attribute")
}

fn find_global_constness(ctx: &Context, idx: usize) -> bool {
    !find_global_io(ctx, idx).is_writable()
}

/// Whether global binding `idx` is read-only, non-peer, and marked for streaming loads.
#[cfg(feature = "cuda")]
pub(crate) fn is_global_streaming_readonly(ctx: &Context, idx: usize) -> bool {
    use cubecl_core::ir::attributes::{ATTR_PEER_BINDING, ATTR_STREAMING_BINDING};

    let (func, arg_pos) = find_global_arg(ctx, idx);
    let streaming = func.has_arg_attr(ctx, arg_pos, &ATTR_STREAMING_BINDING);
    let peer = func.has_arg_attr(ctx, arg_pos, &ATTR_PEER_BINDING);
    let readonly = func
        .get_arg_attr::<BufferIOAttr>(ctx, arg_pos, &ATTR_BUFFER_IO)
        .is_some_and(|io| !io.is_writable());
    streaming && !peer && readonly
}

#[pliron_type(
    name = "cpp.info_ptr",
    format = "`<` $inner `>`",
    generate_get = true,
    verifier = "succ"
)]
#[derive(Hash, PartialEq, Eq, Debug, Clone, Copy)]
pub struct UniformPointerType {
    pub inner: TypeHandle,
}

shared_ty!(UnitType, |_, _| "void".into());
shared_ty!(IntegerType, |ty, _| match ty.signedness() {
    Signedness::Signed => format!("int{}_t", ty.width()),
    Signedness::Unsigned | Signedness::Signless => format!("uint{}_t", ty.width()),
});
shared_ty!(BoolType, |_, _| "bool".into());

shared_ty!(FloatFlex32Type, |_, _| "float".into());
shared_ty!(Float32Type, |_, _| "float".into());
shared_ty!(Float64Type, |_, _| "double".into());

shared_ty!(IndexType, |_, ctx| {
    ctx.address_type().unsigned_type().to_type(ctx).to_cpp(ctx)
});

/// Vector of three unsigned integers. This is the only native vector type that's actually relevant
/// for codegen, so we can just special case it and only use it where necessary (builtin types).
#[pliron_type(
    name = "cpp.uvec3",
    format = "",
    generate_get = true,
    verifier = "succ"
)]
#[derive(Hash, PartialEq, Eq, Debug, Clone, Copy)]
pub struct Uvec3Type;

shared_ty!(Uvec3Type, |_, _| "uint3".into());

#[pliron_type(
    name = "cpp.info_st",
    format = "",
    generate_get = true,
    verifier = "succ"
)]
#[derive(Hash, PartialEq, Eq, Debug, Clone, Copy)]
pub struct InfoStructType;

shared_ty!(InfoStructType, |_, _| "info_st".into());
