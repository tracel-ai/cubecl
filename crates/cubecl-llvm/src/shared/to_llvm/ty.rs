use crate::prelude::*;
#[cfg(any(feature = "amdgpu", feature = "nvptx"))]
use cubecl_core::ir::AddressType;
use cubecl_core::ir::types::{
    ArrayType, AtomicType,
    scalar::{
        BFloat16Type, Float4E2M1Type, Float4E2M1x2Type, Float8E4M3Type, Float8E5M2Type,
        Float8E8M0Type, Float16Type, Float32Type, Float64Type, FloatFlex32Type, TFloat32Type,
    },
};
use pliron_llvm::types::StructLayout;

/// Index width in bits. The GPU targets follow the address type: a kernel whose buffers fit in
/// 32-bit addressing does its index arithmetic in 32 bits, which on AMDGPU is one vector or
/// scalar ALU instruction where 64 bits takes two or more, and on NVPTX half the registers. The
/// CPU uses 64 bits.
pub fn index_width(ctx: &Context) -> u32 {
    match ctx.target() {
        #[cfg(feature = "cpu")]
        LlvmTarget::Cpu => 64,
        #[cfg(feature = "nvptx")]
        LlvmTarget::Nvptx => address_width(ctx),
        #[cfg(feature = "amdgpu")]
        LlvmTarget::AmdGpu => address_width(ctx),
    }
}

/// The width a kernel's addresses are computed in.
#[cfg(any(feature = "amdgpu", feature = "nvptx"))]
fn address_width(ctx: &Context) -> u32 {
    match ctx.address_type() {
        AddressType::U32 => 32,
        AddressType::U64 => 64,
    }
}

/// Pointer index width in bits.
pub const GEP_INDEX_WIDTH: u32 = 64;

macro_rules! impl_cube_to_llvm_type {
    ($src:ty, $self:ident, $ctx:ident => $body:expr) => {
        #[type_interface_impl]
        impl CubeToLLVMType for $src {
            fn convert(&$self, $ctx: &Context) -> TypeHandle {
                ($body).into()
            }
        }
    };
}

impl_cube_to_llvm_type!(IntegerType, self, ctx => IntegerType::get(ctx, self.width(), Signedness::Signless));
impl_cube_to_llvm_type!(BoolType, self, ctx => IntegerType::get(ctx, 1, Signedness::Signless));
impl_cube_to_llvm_type!(IndexType, self, ctx => IntegerType::get(ctx, index_width(ctx), Signedness::Signless));
impl_cube_to_llvm_type!(Float64Type, self, ctx => FP64Type::get(ctx));
impl_cube_to_llvm_type!(Float32Type, self, ctx => FP32Type::get(ctx));
impl_cube_to_llvm_type!(FloatFlex32Type, self, ctx => FP32Type::get(ctx));
// TF32 keeps its FP32 storage. Casts round the mantissa; matrix instructions take its bits.
impl_cube_to_llvm_type!(TFloat32Type, self, ctx => FP32Type::get(ctx));
impl_cube_to_llvm_type!(Float16Type, self, ctx => FP16Type::get(ctx));
// LLVM legalizes `bfloat` per target: native where the hardware has it, through `f32` elsewhere.
impl_cube_to_llvm_type!(BFloat16Type, self, ctx => BF16Type::get(ctx));
impl_cube_to_llvm_type!(Float8E4M3Type, self, ctx => IntegerType::get(ctx, 8, Signedness::Signless));
impl_cube_to_llvm_type!(Float8E5M2Type, self, ctx => IntegerType::get(ctx, 8, Signedness::Signless));
impl_cube_to_llvm_type!(Float8E8M0Type, self, ctx => IntegerType::get(ctx, 8, Signedness::Signless));
// A code, or a pair of them, in the byte that holds it: what a buffer stores and a reinterpret
// reads, while every conversion is the software codec (`LowerFp4CastPass`).
impl_cube_to_llvm_type!(Float4E2M1Type, self, ctx => IntegerType::get(ctx, 8, Signedness::Signless));
impl_cube_to_llvm_type!(Float4E2M1x2Type, self, ctx => IntegerType::get(ctx, 8, Signedness::Signless));
impl_cube_to_llvm_type!(CubePointerType, self, ctx => LlvmPointerType::get(ctx, 0));
impl_cube_to_llvm_type!(CubeVectorType, self, ctx => LlvmVectorType::get(ctx, cube_type_to_llvm(ctx, self.inner), self.vectorization as u32, VectorTypeKind::Fixed));
impl_cube_to_llvm_type!(AtomicType, self, ctx => cube_type_to_llvm(ctx, self.inner));
impl_cube_to_llvm_type!(ArrayType, self, ctx => {
    let inner = cube_type_to_llvm(ctx, self.inner);
    LlvmArrayType::get(ctx, inner, self.length as u64)
});
impl_cube_to_llvm_type!(CubeStructType, self, ctx => {
    let i8 = IntegerType::get(ctx, 8, Signedness::Signless).to_handle();
    let fields = struct_fields_explicit(ctx, self).into_iter().map(|field| match field {
        LlvmStructField::Field(ty) => cube_type_to_llvm(ctx, ty),
        LlvmStructField::Padding(size) => LlvmArrayType::get(ctx, i8, size).to_handle(),
    });
    LlvmStructType::get_unnamed(ctx, (fields.collect(), StructLayout::Packed))
});

/// Explicit padding needs to be skipped when offsetting into a struct field
pub(crate) enum LlvmStructField {
    Field(TypeHandle),
    Padding(u64),
}

// LLVM struct layout is target specific, so we need to use packed and manual padding
pub(crate) fn struct_fields_explicit(
    ctx: &Context,
    r#struct: &CubeStructType,
) -> Vec<LlvmStructField> {
    let mut fields = vec![];
    for (i, field) in r#struct.fields.iter().enumerate() {
        let next_offs = r#struct.fields.get(i + 1).map(|it| it.offset);
        let next_offs = next_offs.unwrap_or(r#struct.size);
        let field_end = field.offset + field.ty.size(ctx) as u64;
        let padding = next_offs - field_end;
        fields.push(LlvmStructField::Field(field.ty));
        if padding > 0 {
            fields.push(LlvmStructField::Padding(padding));
        }
    }
    fields
}

pub(crate) fn padded_field_index(ctx: &Context, struct_ty: impl Typed, field: usize) -> usize {
    let struct_ty = struct_ty.get_type(ctx).deref(ctx);
    let struct_ty = struct_ty.downcast_ref::<CubeStructType>().unwrap();
    let (padded_idx, _) = struct_fields_explicit(ctx, struct_ty)
        .iter()
        .enumerate()
        .filter(|(_, field)| matches!(field, LlvmStructField::Field(_)))
        .nth(field)
        .expect("Field idx is out of bounds");
    padded_idx
}

pub fn cube_type_to_llvm(ctx: &Context, ty: TypeHandle) -> TypeHandle {
    type_cast::<dyn CubeToLLVMType>(&*ty.deref(ctx))
        .map(|convertible| convertible.convert(ctx))
        .unwrap_or(ty)
}

/// Access alignment is limited by CPU buffer guarantees. GPU accesses use type
/// alignment. Matrix tiles use [`scalar_alignment`] to allow padded strides.
pub fn type_alignment(ctx: &Context, ty: TypeHandle) -> u32 {
    let ty = ty.deref(ctx);
    let alignment = type_cast::<dyn AlignedType>(&*ty)
        .expect("load/store value type should implement AlignedType")
        .align(ctx) as u32;
    #[cfg(feature = "cpu")]
    if ctx.target() == LlvmTarget::Cpu {
        return alignment.min(ctx.aux_ty::<crate::target::CpuBufferAlignment>().0);
    }
    alignment
}

pub fn scalar_alignment(ctx: &Context, ty: TypeHandle) -> u32 {
    let scalar = {
        let ty = ty.deref(ctx);
        type_cast::<dyn ScalarizableType>(&*ty).map(|s| s.scalar_type(ctx))
    }
    .unwrap_or(ty);

    let scalar = scalar.deref(ctx);
    type_cast::<dyn AlignedType>(&*scalar)
        .unwrap_or_else(|| {
            panic!(
                "load/store value type must implement AlignedType, `{}` does not",
                ty.disp(ctx)
            )
        })
        .align(ctx) as u32
}

#[type_interface]
pub trait LlvmTypeToMangledOverload {
    verify_ty_succ!();
    fn to_string(&self, ctx: &Context) -> String;
}

macro_rules! impl_llvm_type_to_mangled_overload {
    ($src:ty, $self:ident, $ctx:ident => $body:expr) => {
        #[type_interface_impl]
        impl LlvmTypeToMangledOverload for $src {
            fn to_string(&$self, $ctx: &Context) -> String {
                $body
            }
        }
    };
}

impl_llvm_type_to_mangled_overload!(IntegerType, self, _ctx => format!("i{}", self.width()));
impl_llvm_type_to_mangled_overload!(FP16Type, self, _ctx => "f16".to_string());
impl_llvm_type_to_mangled_overload!(BF16Type, self, _ctx => "bf16".to_string());
impl_llvm_type_to_mangled_overload!(FP32Type, self, _ctx => "f32".to_string());
impl_llvm_type_to_mangled_overload!(FP64Type, self, _ctx => "f64".to_string());
impl_llvm_type_to_mangled_overload!(LlvmPointerType, self, _ctx => format!("p{}", self.address_space()));
impl_llvm_type_to_mangled_overload!(LlvmVectorType, self, ctx => {
    let prefix = if self.is_scalable() {
        "nx"
    } else {
        ""
    };
    let (n, elem) = (self.num_elements(), self.elem_type());
    format!("{prefix}v{n}{}", llvm_mangled_ty(ctx, elem))
});

pub fn llvm_mangled_ty(ctx: &Context, ty: TypeHandle) -> String {
    type_cast::<dyn LlvmTypeToMangledOverload>(&*ty.deref(ctx))
        .map(|ty| ty.to_string(ctx))
        .expect("Type not supported for overloading of intrinsic")
}

/// `find` of the first cube type `value` had, newest first, that it accepts: the operand history
/// of a converted value, then its current type.
pub fn cube_origin<T>(
    ctx: &Context,
    info: &OperandsInfo,
    value: Value,
    find: impl Fn(&dyn Type) -> Option<T>,
) -> Option<T> {
    info.lookup_operand_history(value)
        .into_iter()
        .rev()
        .chain(core::iter::once(value.get_type(ctx)))
        .find_map(|ty| find(&*ty.deref(ctx)))
}

/// The cube type the pointer `value` was converted from points at, passed to `find`.
pub fn cube_pointee<T>(
    ctx: &Context,
    info: &OperandsInfo,
    value: Value,
    find: impl Fn(&dyn Type) -> Option<T>,
) -> Option<T> {
    cube_origin(ctx, info, value, |ty| {
        let ptr = ty.downcast_ref::<CubePointerType>()?;
        find(&*ptr.inner.deref(ctx))
    })
}

/// The size of what `ptr` points at, read off the cube pointer type it was converted from.
pub fn pointee_size(ctx: &Context, info: &OperandsInfo, ptr: Value) -> Option<usize> {
    cube_pointee(ctx, info, ptr, |inner| inner.try_size(ctx))
}
