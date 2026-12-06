//! Exact CUDA f32 remainder through libdevice.

use crate::{
    prelude::*,
    shared::to_llvm::vector::{extract_lane, insert_vector_construct},
};
use cubecl_core::ir::dialect::math::FRemOp;
use pliron_llvm::function_call_utils::lookup_or_insert_function;

pub(crate) fn remainder(
    rem: &FRemOp,
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    _operands_info: &OperandsInfo,
) -> Result<()> {
    if !rem.result_type(ctx).scalar_ty(ctx).is_float32(ctx) {
        return crate::shared::to_llvm::math::lower_remainder(rem, ctx, rewriter);
    }
    let op = rem.get_operation();
    let module = op.parent_module(ctx);
    let ty = FP32Type::get(ctx).to_handle();
    let fmod = lookup_or_insert_function(
        ctx,
        &mut SymbolTableCollection::new(),
        Box::new(module),
        "__nv_fmodf".try_into().unwrap(),
        ty,
        vec![ty, ty],
        false,
    )?;
    let lanes = rem.result_type(ctx).vector_size(ctx);
    let result_ty = cube_type_to_llvm(ctx, rem.result_type(ctx));
    let operands = [rem.lhs(ctx), rem.rhs(ctx)];
    let mut results = Vec::with_capacity(lanes);
    for lane in 0..lanes {
        let args = operands.map(|value| {
            if lanes == 1 {
                value
            } else {
                extract_lane(ctx, rewriter, value, lane)
            }
        });
        let call = llvm::CallOp::new(
            ctx,
            CallOpCallable::Direct(fmod.get_symbol_name(ctx)),
            fmod.get_type(ctx),
            args.into(),
        );
        results.push(insert(ctx, rewriter, &call));
    }
    let result = if lanes == 1 {
        results[0]
    } else {
        insert_vector_construct(ctx, rewriter, result_ty, results)
    };
    rewriter.replace_operation_with_values(ctx, op, vec![result]);
    Ok(())
}
