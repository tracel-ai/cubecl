//! Cuda conversion functions
#![allow(unused)]

use core::{fmt, ops::Deref};

use cubecl_core::{
    self as cubecl,
    frontend::reinterpret_value,
    ir::types::Fp8Format,
    ir::{
        dialect::general::CastOp,
        interfaces::{ScalarType, TypedExt},
        match_ty,
        prelude::*,
        types::{VectorType, scalar::*},
    },
    prelude::*,
};
use pliron::{
    builtin::types::{IntegerType, Signedness},
    printable::Printable,
    utils::apfloat::Float8E5M2,
};

use crate::{
    cuda::{cuda_op_with_out, ptx::InlinePtxOp},
    ptx_block,
    shared::{
        CompilationOptions, CppValue,
        lowering::LowerOp,
        ty::{
            BFloat16x2Type, Float6E2M3x2Type, Float6E3M2x2Type, Float8E4M3x2Type, Float8E5M2x2Type,
            Float8E8M0x2Type, Float16x2Type, TypeExt, TypeExtCPP, TypedExtCPP,
        },
    },
    target::Cuda,
};

/// special cast function for recursive conversion in the case of minifloat to minifloat conversion
///
/// Needs to jump through a lot of hoops to deal with CUDA nonsense.
/// The overview of available conversions is as follows:
///
/// | From                     | To             | Extra args                 |
/// | ------------------------ | -------------- | -------------------------- |
/// | f16/bf16/f32/f64         | e4m3/e5m2      | Interpretation, saturation |
/// | f16/bf16/f32/f64         | e3m2/e2m3/e2m1 | Interpretation, rounding   |
/// | bf16/f32/f64             | e8m0           | saturation, rounding       |
/// | e4m3/e5m2/e3m2/e2m3/e2m1 | f16            | Interpretation,            |
/// | e8m0                     | bf16           |                            |
///
/// When the input and output don't match these options, we need to do a two-step conversion.
/// When the input is a minifloat we always need to cast out to `f16`/`bf16`, and then convert to
/// the actual out type if it differs. Trying to cast ints also requires an extra conversion, and
/// so does `f16` to `e8m0` (though it's not recommended to do that anyways, you should be using
/// `e5m2` for that since you don't have 8 bits of exponent in f16).
///
/// See also:
/// <https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__FP8__MISC.html>
/// <https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__FP6__MISC.html>
/// <https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__FP4__MISC.html>
#[op_interface_impl]
impl LowerOp<Cuda> for CastOp {
    fn should_lower(&self, ctx: &Context) -> bool {
        let input = self.input(ctx);
        let out = self.get_result(ctx);
        let should_lower_to = (out.is_fp8_fp6_fp4(ctx) || out.is_float4x2(ctx))
            && !encodes_directly(ctx, input, out.get_type(ctx));
        MinifloatSource::of(ctx, input, out.get_type(ctx)) != MinifloatSource::NotConverted
            || should_lower_to
    }

    fn lower(&self, scope: &Scope) -> Vec<Value> {
        let ctx = scope.ctx();
        let mut current = self.input(ctx);
        let out_ty = self.get_result(ctx).get_type(ctx);
        let intermediate = intermediate_for_ty(ctx, current.get_type(ctx));
        current = match MinifloatSource::of(ctx, current, out_ty) {
            MinifloatSource::NotConverted => current,
            MinifloatSource::Converted => cast_value(scope, current, intermediate),
            MinifloatSource::ByteSelected => byte_selected(scope, current, intermediate),
        };
        if (out_ty.is_fp8_fp6_fp4(ctx) || out_ty.is_float4x2(ctx))
            && !encodes_directly(ctx, current, out_ty)
        {
            let intermediate = match is_fp8(ctx, out_ty) {
                true => f32_like(ctx, out_ty),
                false => intermediate_for_ty(ctx, out_ty),
            };
            current = cast_value(scope, current, intermediate);
        }
        vec![cast_value(scope, current, out_ty)]
    }
}

/// How a cast's minifloat input reaches the `f16`/`bf16` its type converts to
/// ([`intermediate_for_ty`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum MinifloatSource {
    /// The input is no minifloat, or its conversion is the cast itself.
    NotConverted,
    /// Through the conversion its type has, one value or pair at a time.
    Converted,
    /// A word of byte-wide pairs on a device that converts them itself: each pair read out of the
    /// word's one register by the conversion's own byte select ([`byte_selected`]). Converted a
    /// pair at a time, the compiler first isolates each byte into a register of its own, five or
    /// six instructions a word. A wider pair is read as half a register, which costs nothing.
    ByteSelected,
}

impl MinifloatSource {
    fn of(ctx: &Context, input: Value, out_ty: TypeHandle) -> Self {
        if !(input.is_fp8_fp6_fp4(ctx) || input.is_float4x2(ctx)) {
            Self::NotConverted
        } else if byte_pairs_in_a_word(ctx, input) {
            Self::ByteSelected
        } else if intermediate_for_ty(ctx, input.get_type(ctx)) != out_ty {
            Self::Converted
        } else {
            Self::NotConverted
        }
    }
}

/// Bytes in the word a [`ByteSelected`](MinifloatSource::ByteSelected) conversion reads.
const WORD_BYTES: usize = 4;

/// Whether `value` is one word of byte-wide pairs on a device that converts them itself.
fn byte_pairs_in_a_word(ctx: &Context, value: Value) -> bool {
    value.is_packed_fp6_fp8_fp4(ctx)
        && value.scalar_ty(ctx).size(ctx) == 1
        && value.vector_size(ctx) == WORD_BYTES
        && ctx
            .try_aux_ty::<CompilationOptions>()
            .is_some_and(|options| options.supports_features.byte_pair_conversion)
}

/// A word of byte-wide pairs as `out_ty`, their values: the word split into its bytes in PTX and
/// each pair converted from its byte of the one register, which the assembler folds into the
/// conversion's byte select ([`MinifloatSource::ByteSelected`]).
fn byte_selected(scope: &Scope, word: Value, out_ty: TypeHandle) -> Value {
    let pair = pair_name(scope.ctx(), word.scalar_ty(scope.ctx()));
    let u32 = IntegerType::get(scope.ctx_mut(), 32, Signedness::Unsigned).to_handle();
    let converted = VectorType::get(scope.ctx_mut(), u32, WORD_BYTES).to_handle();
    let bits = reinterpret_value(scope, word, u32);
    // `$0` reads as the four result registers together, so the pairs reach it through one 128-bit
    // move, which the assembler folds away.
    let ptx = ptx_block! {
        ".reg .b8 b0, b1, b2, b3;"
        ".reg .b32 h0, h1, h2, h3;"
        ".reg .b128 pairs;"
        "mov.b32 {b0, b1, b2, b3}, $1;"
        format!("cvt.rn.f16x2.{pair} h0, b0;")
        format!("cvt.rn.f16x2.{pair} h1, b1;")
        format!("cvt.rn.f16x2.{pair} h2, b2;")
        format!("cvt.rn.f16x2.{pair} h3, b3;")
        "mov.b128 pairs, {h0, h1, h2, h3};"
        "mov.b128 $0, pairs;"
    };
    let op = InlinePtxOp::new(scope.ctx_mut(), Some(converted), ptx, vec![bits]);
    scope.register(&op);
    let result = op.result(scope.ctx()).expect("the conversion has a result");
    reinterpret_value(scope, result, out_ty)
}

/// PTX's name for a byte-wide pair, as `cvt` spells it.
fn pair_name(ctx: &Context, ty: TypeHandle) -> &'static str {
    match_ty!((ty.deref(ctx)) {
        Float4E2M1x2Type => "e2m1x2",;
        _ => panic!("{} is no byte-wide pair PTX converts", ty.deref(ctx).display(ctx))
    })
}

/// fp8 must convert straight from its source: an f16 detour rounds twice. e8m0 converts from
/// bf16, f32 and f64 alone ([`e8m0_source_prefix`]), so an f16 one goes through f32 first.
fn encodes_directly(ctx: &Context, input: Value, out_ty: TypeHandle) -> bool {
    if !is_fp8(ctx, out_ty) {
        return intermediate_for_ty(ctx, out_ty) == input.get_type(ctx);
    }
    let scalar = input.get_type(ctx).scalar_ty(ctx);
    let e8m0 = out_ty.scalar_ty(ctx).deref(ctx).is::<Float8E8M0Type>();
    (scalar.is_float16(ctx) && !e8m0)
        || scalar.is_bfloat16(ctx)
        || scalar.is_float32(ctx)
        || scalar.is_float64(ctx)
}

/// `is_float8` also covers e8m0.
fn is_fp8(ctx: &Context, ty: TypeHandle) -> bool {
    Fp8Format::of_type(ctx, ty.scalar_ty(ctx)).is_some()
}

fn f32_like(ctx: &Context, ty: TypeHandle) -> TypeHandle {
    vectorized(ctx, Float32Type::get(ctx).to_handle(), ty.vector_size(ctx))
}

fn intermediate_for_ty(ctx: &Context, ty: TypeHandle) -> TypeHandle {
    let vector_size = ty.vector_size(ctx);
    let intermediate = if ty.scalar_ty(ctx).deref(ctx).is::<Float8E8M0Type>() {
        BFloat16Type::get(ctx).to_handle()
    } else if ty.is_float4x2(ctx) {
        return VectorType::get(ctx, Float16Type::get(ctx).to_handle(), vector_size * 2)
            .to_handle();
    } else {
        Float16Type::get(ctx).to_handle()
    };
    vectorized(ctx, intermediate, vector_size)
}

/// A width-1 `VectorType` is a distinct handle from the bare scalar, which callers compare against.
fn vectorized(ctx: &Context, scalar: TypeHandle, vector_size: usize) -> TypeHandle {
    if vector_size > 1 {
        VectorType::get(ctx, scalar, vector_size).to_handle()
    } else {
        scalar
    }
}

cuda_op_with_out!(CastOp, |op, ctx| {
    let input = op.input(ctx);
    let input_name = input.name(ctx);
    let out_ty = op.get_result(ctx).get_type(ctx);
    let out_scalar = out_ty.scalar_ty(ctx).deref(ctx);

    if out_scalar.is::<Complex32Type>() {
        if input.is_complex(ctx) {
            format!("make_cuFloatComplex({input_name}.x, {input_name}.y)")
        } else {
            format!("make_cuFloatComplex({input_name}, 0.0f)")
        }
    } else if out_scalar.is::<Complex64Type>() {
        if input.is_complex(ctx) {
            format!("make_cuDoubleComplex({input_name}.x, {input_name}.y)")
        } else {
            format!("make_cuDoubleComplex({input_name}, 0.0)")
        }
    } else if input.is_complex(ctx) {
        if out_ty.is_tfloat32(ctx) {
            format!("nvcuda::wmma::__float_to_tf32({input_name}.x)")
        } else if out_ty.is_bool(ctx) {
            format!("({input_name}.x != 0 || {input_name}.y != 0)")
        } else {
            format!("{}({input_name}.x)", out_ty.to_cpp(ctx))
        }
    } else if input.get_type(ctx).deref(ctx).is::<Float16x2Type>()
        && out_ty.deref(ctx).is::<BFloat16x2Type>()
    {
        format!("__float22bfloat162_rn(__half22float2({input_name}))")
    } else if input.get_type(ctx).deref(ctx).is::<BFloat16x2Type>()
        && out_ty.deref(ctx).is::<Float16x2Type>()
    {
        format!("__float22half2_rn(__bfloat1622float2({input_name}))")
    } else if input.is_fp8_fp6_fp4(ctx) || input.is_packed_fp6_fp8_fp4(ctx) {
        cast_minifloat_to_half(ctx, input)
    } else if out_ty.is_fp8_fp6_fp4(ctx) || out_ty.is_packed_fp6_fp8_fp4(ctx) {
        cast_half_to_minifloat(ctx, input, out_ty)
    } else if out_ty.is_tfloat32(ctx) {
        format!("nvcuda::wmma::__float_to_tf32({input_name})")
    } else {
        format!("{}({input_name})", out_ty.to_cpp(ctx))
    }
});

// Cast from minifloat to half/bf16. Could be made more generic, but a simple mapping is easier
// to understand. The naming is very inconsistent (i.e. halfraw2 vs bf162raw)
fn cast_minifloat_to_half(ctx: &Context, input: Value) -> String {
    let in_ty = input.get_type(ctx).deref(ctx);
    let in_val = input.name(ctx);
    match_ty!((in_ty) {
        Float8E8M0Type => format!("__nv_bfloat16(__nv_cvt_e8m0_to_bf16raw({in_val}))"),
        Float8E8M0x2Type => format!("__nv_bfloat162(__nv_cvt_e8m0x2_to_bf162raw({in_val}))"),
        Float8E4M3Type => format!("__half(__nv_cvt_fp8_to_halfraw({in_val}, __NV_E4M3))"),
        Float8E4M3x2Type => format!("__half2(__nv_cvt_fp8x2_to_halfraw2({in_val}, __NV_E4M3))"),
        Float8E5M2Type => format!("__half(__nv_cvt_fp8_to_halfraw({in_val}, __NV_E5M2))"),
        Float8E5M2x2Type => format!("__half2(__nv_cvt_fp8x2_to_halfraw2({in_val}, __NV_E5M2))"),
        Float6E2M3Type => format!("__half(__nv_cvt_fp6_to_halfraw({in_val}, __NV_E2M3))"),
        Float6E2M3x2Type => format!("__half2(__nv_cvt_fp6x2_to_halfraw2({in_val}, __NV_E2M3))"),
        Float6E3M2Type => format!("__half(__nv_cvt_fp6_to_halfraw({in_val}, __NV_E3M2))"),
        Float6E3M2x2Type => format!("__half(__nv_cvt_fp6x2_to_halfraw2({in_val}, __NV_E3M2))"),
        Float4E2M1Type => format!("__half(__nv_cvt_fp4_to_halfraw({in_val}, __NV_E2M1))"),
        Float4E2M1x2Type => format!("__half2(__nv_cvt_fp4x2_to_halfraw2({in_val}, __NV_E2M1))"),;
        _ => panic!("Unsupported type {}", in_ty.display(ctx))
    })
}

// The naming is very inconsistent (i.e. halfraw2 vs bf162raw). fp8 saturates like the codecs;
// `__NV_NOSAT` is the header's software path even on sm_89.
fn cast_half_to_minifloat(ctx: &Context, input: Value, out_ty: TypeHandle) -> String {
    let in_val = input.name(ctx);
    let fp8_source = || fp8_source_prefix(ctx, input);
    match_ty!((out_ty.deref(ctx)) {
        Float8E8M0Type => format!("__nv_cvt_{}_to_e8m0({in_val}, __NV_NOSAT, cudaRoundPosInf)", e8m0_source_prefix(ctx, input)),
        Float8E8M0x2Type => format!("__nv_cvt_bfloat162raw_to_e8m0x2({in_val}, __NV_NOSAT, cudaRoundPosInf)"),
        Float8E4M3Type => format!("__nv_cvt_{}_to_fp8({in_val}, __NV_SATFINITE, __NV_E4M3)", fp8_source()),
        Float8E4M3x2Type => format!("__nv_cvt_{}_to_fp8x2({in_val}, __NV_SATFINITE, __NV_E4M3)", fp8_source()),
        Float8E5M2Type => format!("__nv_cvt_{}_to_fp8({in_val}, __NV_SATFINITE, __NV_E5M2)", fp8_source()),
        Float8E5M2x2Type => format!("__nv_cvt_{}_to_fp8x2({in_val}, __NV_SATFINITE, __NV_E5M2)", fp8_source()),
        Float6E2M3Type => format!("__nv_cvt_halfraw_to_fp6({in_val}, __NV_E2M3, cudaRoundNearest)"),
        Float6E2M3x2Type => format!("__nv_cvt_halfraw2_to_fp6x2({in_val}, __NV_E2M3, cudaRoundNearest)"),
        Float6E3M2Type => format!("__nv_cvt_halfraw_to_fp6({in_val}, __NV_E3M2, cudaRoundNearest)"),
        Float6E3M2x2Type => format!("__nv_cvt_halfraw2_to_fp6x2({in_val}, __NV_E3M2, cudaRoundNearest)"),
        Float4E2M1Type => format!("__nv_cvt_halfraw_to_fp4({in_val}, __NV_E2M1, cudaRoundNearest)"),
        Float4E2M1x2Type => format!("__nv_cvt_halfraw2_to_fp4x2({in_val}, __NV_E2M1, cudaRoundNearest)"),;
        _ => panic!("Unsupported type {}", out_ty.deref(ctx).display(ctx))
    })
}

/// e8m0 converts from a bf16, an f32 or an f64 scalar, each through a converter of its own.
fn e8m0_source_prefix(ctx: &Context, input: Value) -> &'static str {
    let ty = input.get_type(ctx);
    match_ty!((ty.deref(ctx)) {
        BFloat16Type => "bfloat16raw",
        Float32Type => "float",
        FloatFlex32Type => "float",
        Float64Type => "double",;
        _ => panic!(
            "e8m0 converts from a bf16, f32 or f64 scalar, got {}",
            ty.deref(ctx).display(ctx)
        )
    })
}

/// The packed `x2` converters only exist for the 16-bit pairs.
fn fp8_source_prefix(ctx: &Context, input: Value) -> &'static str {
    let ty = input.get_type(ctx);
    let unsupported = || {
        panic!(
            "fp8 converts from a float scalar or a packed 16-bit pair, got {}",
            ty.deref(ctx).display(ctx)
        )
    };
    match_ty!((ty.deref(ctx)) {
        Float16Type => "halfraw",
        Float16x2Type => "halfraw2",
        BFloat16Type => "bfloat16raw",
        BFloat16x2Type => "bfloat16raw2",
        Float32Type => "float",
        FloatFlex32Type => "float",
        Float64Type => "double",;
        _ => unsupported()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        shared::operation::OpToCPP,
        target::{CtxTarget, Target},
    };
    use cubecl_core::ir::{ComplexKind, ConstantValue, ElemType, FloatKind, UIntKind};
    use pliron::{attribute::boxed_attr_cast, builtin::ops::ConstantOp};

    fn cast(input: ConstantValue, input_ty: ElemType, output_ty: ElemType) -> String {
        let mut ctx = Context::new();
        ctx.set_target(Target::Cuda);
        let input_attr = input.as_attribute(&ctx, input_ty);
        let input_attr = boxed_attr_cast(input_attr).unwrap();
        let input = ConstantOp::new(&mut ctx, input_attr).get_result(&ctx);
        let input_name = input.name(&ctx).to_string();
        let output_ty = output_ty.to_type(&ctx);
        let op = CastOp::new(&mut ctx, output_ty, input);
        let cpp = OpToCPP::<Cuda>::to_cpp(&op, &ctx);
        cpp.split_once(" = ")
            .unwrap()
            .1
            .replace(&input_name, "input")
    }

    /// e8m0 converts through the converter its source has: an f32 scale is no bf16, which nvrtc
    /// refuses to read one as.
    #[test]
    fn e8m0_converts_through_its_sources_converter() {
        let e8m0 = || ElemType::Float(FloatKind::UE8M0);
        assert_eq!(
            cast(ConstantValue::Float(2.0), FloatKind::F32.into(), e8m0()),
            "__nv_cvt_float_to_e8m0(input, __NV_NOSAT, cudaRoundPosInf);\n"
        );
        assert_eq!(
            cast(ConstantValue::Float(2.0), FloatKind::F64.into(), e8m0()),
            "__nv_cvt_double_to_e8m0(input, __NV_NOSAT, cudaRoundPosInf);\n"
        );
        assert_eq!(
            cast(ConstantValue::Float(2.0), FloatKind::BF16.into(), e8m0()),
            "__nv_cvt_bfloat16raw_to_e8m0(input, __NV_NOSAT, cudaRoundPosInf);\n"
        );
        assert_eq!(
            cast(ConstantValue::Float(2.0), FloatKind::Flex32.into(), e8m0()),
            "__nv_cvt_float_to_e8m0(input, __NV_NOSAT, cudaRoundPosInf);\n"
        );
    }

    #[test]
    fn flex32_encodes_directly_to_fp8_and_e8m0() {
        let mut ctx = Context::new();
        ctx.set_target(Target::Cuda);
        let flex32_attr = boxed_attr_cast(
            ConstantValue::Float(1.5).as_attribute(&ctx, ElemType::Float(FloatKind::Flex32)),
        )
        .unwrap();
        let input = ConstantOp::new(&mut ctx, flex32_attr).get_result(&ctx);
        let e4m3 = Float8E4M3Type::get(&ctx).to_handle();
        let e8m0 = Float8E8M0Type::get(&ctx).to_handle();
        assert!(encodes_directly(&ctx, input, e4m3));
        assert!(encodes_directly(&ctx, input, e8m0));
        assert_eq!(
            cast(
                ConstantValue::Float(1.5),
                FloatKind::Flex32.into(),
                FloatKind::E4M3.into()
            ),
            "__nv_cvt_float_to_fp8(input, __NV_SATFINITE, __NV_E4M3);\n"
        );
    }

    #[test]
    fn complex_casts_use_cucomplex_components_and_constructors() {
        assert_eq!(
            cast(
                ConstantValue::UInt(0),
                UIntKind::U32.into(),
                ComplexKind::C64.into()
            ),
            "make_cuDoubleComplex(input, 0.0);\n"
        );
        assert_eq!(
            cast(
                ConstantValue::Float(1.0),
                FloatKind::F64.into(),
                ComplexKind::C32.into()
            ),
            "make_cuFloatComplex(input, 0.0f);\n"
        );
        assert_eq!(
            cast(
                ConstantValue::Complex(1.0, 2.0),
                ComplexKind::C64.into(),
                ComplexKind::C32.into()
            ),
            "make_cuFloatComplex(input.x, input.y);\n"
        );
        assert_eq!(
            cast(
                ConstantValue::Complex(1.0, 2.0),
                ComplexKind::C32.into(),
                ComplexKind::C64.into()
            ),
            "make_cuDoubleComplex(input.x, input.y);\n"
        );
        assert_eq!(
            cast(
                ConstantValue::Complex(1.0, 2.0),
                ComplexKind::C32.into(),
                FloatKind::F64.into()
            ),
            "double(input.x);\n"
        );
        assert_eq!(
            cast(
                ConstantValue::Complex(0.0, 1.0),
                ComplexKind::C32.into(),
                ElemType::Bool
            ),
            "(input.x != 0 || input.y != 0);\n"
        );
    }
}
