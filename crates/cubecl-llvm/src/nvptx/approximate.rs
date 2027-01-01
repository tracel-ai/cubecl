//! The approximations PTX has an instruction for. They take one `f32` at a time and flush
//! subnormal numbers to zero, without which the driver adds instructions to rescale them.

use crate::{prelude::*, shared::to_llvm::vector::per_lane};
use std::f64::consts::{LN_2, LOG2_E};

const DIV: &str = "llvm.nvvm.div.approx.ftz.f";
const SQRT: &str = "llvm.nvvm.sqrt.approx.ftz.f";
const RSQRT: &str = "llvm.nvvm.rsqrt.approx.ftz.f";
const EXP2: &str = "llvm.nvvm.ex2.approx.ftz.f32";
const LOG2: &str = "llvm.nvvm.lg2.approx.ftz.f";
const SIN: &str = "llvm.nvvm.sin.approx.ftz.f";
const COS: &str = "llvm.nvvm.cos.approx.ftz.f";

pub(crate) fn div(
    ctx: &mut Context,
    rw: &mut DialectConversionRewriter,
    lhs: Value,
    rhs: Value,
) -> Value {
    call(ctx, rw, DIV, [lhs, rhs])
}

pub(crate) fn sqrt(ctx: &mut Context, rw: &mut DialectConversionRewriter, x: Value) -> Value {
    call(ctx, rw, SQRT, [x])
}

pub(crate) fn inverse_sqrt(
    ctx: &mut Context,
    rw: &mut DialectConversionRewriter,
    x: Value,
) -> Value {
    call(ctx, rw, RSQRT, [x])
}

pub(crate) fn exp(ctx: &mut Context, rw: &mut DialectConversionRewriter, x: Value) -> Value {
    let power = scale(ctx, rw, x, LOG2_E);
    exp2(ctx, rw, power)
}

pub(crate) fn exp2(ctx: &mut Context, rw: &mut DialectConversionRewriter, x: Value) -> Value {
    call(ctx, rw, EXP2, [x])
}

pub(crate) fn log(ctx: &mut Context, rw: &mut DialectConversionRewriter, x: Value) -> Value {
    let log2 = call(ctx, rw, LOG2, [x]);
    scale(ctx, rw, log2, LN_2)
}

pub(crate) fn sin(ctx: &mut Context, rw: &mut DialectConversionRewriter, x: Value) -> Value {
    call(ctx, rw, SIN, [x])
}

pub(crate) fn cos(ctx: &mut Context, rw: &mut DialectConversionRewriter, x: Value) -> Value {
    call(ctx, rw, COS, [x])
}

/// The result of `intrinsic`, which takes scalars, for each lane of `operands`.
fn call<const N: usize>(
    ctx: &mut Context,
    rw: &mut DialectConversionRewriter,
    intrinsic: &str,
    operands: [Value; N],
) -> Value {
    let ty = operands[0].get_type(ctx);
    per_lane(ctx, rw, ty, operands, |ctx, rw, operands| {
        let float = operands[0].get_type(ctx);
        call_intrinsic(ctx, rw, intrinsic, float, operands.to_vec())
    })
}

fn scale(ctx: &mut Context, rw: &mut DialectConversionRewriter, x: Value, factor: f64) -> Value {
    let ty = x.get_type(ctx);
    per_lane(ctx, rw, ty, [x], |ctx, rw, [x]| {
        let factor = llvm::ConstantOp::new(ctx, Box::new(FPSingleAttr::from(factor as f32)));
        let factor = insert(ctx, rw, &factor);
        let flags = FastmathFlagsAttr::default();
        let product = llvm::FMulOp::new_with_fast_math_flags(ctx, x, factor, flags);
        insert(ctx, rw, &product)
    })
}
