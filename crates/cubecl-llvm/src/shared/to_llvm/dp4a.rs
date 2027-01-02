//! The dot product of four packed bytes, one instruction on the NVIDIA and AMD parts that have
//! it.

use crate::{prelude::*, shared::to_llvm::lower_by_target};
use cubecl_core::ir::dialect::math::Dp4aOp;

lower_by_target!(
    Dp4aOp,
    ["nvptx" Nvptx => nvptx, "amdgpu" AmdGpu => amdgpu],
    |_: &Dp4aOp, _: &mut Context, _: &mut DialectConversionRewriter, _| -> Result<()> {
        unreachable!("the polyfill should lower a packed dot product on every other target")
    }
);

#[cfg(feature = "nvptx")]
fn nvptx(
    op: &Dp4aOp,
    ctx: &mut Context,
    rw: &mut DialectConversionRewriter,
    _info: &OperandsInfo,
) -> Result<()> {
    let word = i32_ty(ctx);
    let operands = vec![op.a(ctx), op.b(ctx), op.c(ctx)];
    let sum = call_intrinsic(ctx, rw, "llvm.nvvm.idp4a.s.s", word, operands);
    rw.replace_operation_with_values(ctx, op.get_operation(), vec![sum]);
    Ok(())
}

#[cfg(feature = "amdgpu")]
fn amdgpu(
    op: &Dp4aOp,
    ctx: &mut Context,
    rw: &mut DialectConversionRewriter,
    _info: &OperandsInfo,
) -> Result<()> {
    let word = i32_ty(ctx);
    let clamp = insert_bool_const(ctx, rw, false);
    let operands = vec![op.a(ctx), op.b(ctx), op.c(ctx), clamp];
    let sum = call_intrinsic(ctx, rw, "llvm.amdgcn.sdot4", word, operands);
    rw.replace_operation_with_values(ctx, op.get_operation(), vec![sum]);
    Ok(())
}
