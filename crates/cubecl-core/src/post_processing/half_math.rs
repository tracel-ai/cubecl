//! Half-precision transcendentals evaluated in `f32`.
//!
//! Half-precision builtins and polyfills can lose most of the precision: SPIR-V and WGSL leave it
//! to the driver, and Intel's `f16` `tanh` returns `0` for `1e-4`; the LLVM backend's `acosh`
//! polyfill squares its input, which overflows `f16` from `256`. [`PromoteHalfMath`] evaluates
//! these functions in `f32` and rounds the result once, as the C++ targets already do for most
//! of them.

use alloc::{vec, vec::Vec};
use cubecl_ir::{NamedRewrite, Scope, dialect::math::*, interfaces::TypedExt, prelude::*};

use crate::prelude::*;

define_size!(N);

pub type PromoteHalfMathPass = MatchRewritePass<PromoteHalfMath>;

/// Rewrites a transcendental function of `f16` or `bf16` operands as the same function of their
/// `f32` conversions, converted back to the half type.
#[derive(new, Clone, Copy, Debug, Default, NamedRewrite)]
pub struct PromoteHalfMath;

impl MatchRewrite for PromoteHalfMath {
    fn r#match(&mut self, ctx: &Context, op: Ptr<Operation>) -> bool {
        arity(ctx, op).is_some() && is_half(ctx, op.result(ctx))
    }

    fn rewrite(
        &mut self,
        ctx: &mut Context,
        rewriter: &mut MatchRewriter,
        op: Ptr<Operation>,
    ) -> Result<()> {
        let arity = arity(ctx, op).expect("Matched ops have a known arity");
        let result_ty = op.result(ctx).get_type(ctx);
        let scope = Scope::from_context_and_inserter(ctx, rewriter);
        scope.register_size::<N>(result_ty.vector_size(scope.ctx()));
        let f32_ty = Vector::<f32, N>::__expand_as_type(&scope);

        let operands: Vec<Value> = (0..arity)
            .map(|i| cast_value(&scope, op.operand(scope.ctx(), i), f32_ty))
            .collect();
        let value = rebuild(&scope, op, &operands);
        let value = cast_value(&scope, value, result_ty);
        rewriter.replace_operation_with_values(ctx, op, vec![value]);
        Ok(())
    }
}

fn is_half(ctx: &Context, value: impl Typed) -> bool {
    value
        .try_get_scalar_ty(ctx)
        .is_some_and(|scalar| scalar.is_float16(ctx) || scalar.is_bfloat16(ctx))
}

macro_rules! promoted_ops {
    (unary: [$($unary:ident),* $(,)?], binary: [$($binary:ident),* $(,)?] $(,)?) => {
        /// The number of operands of a promoted op, or `None` if `op` isn't promoted.
        fn arity(ctx: &Context, op: Ptr<Operation>) -> Option<usize> {
            $(if op.is_op::<$unary>(ctx) {
                return Some(1);
            })*
            $(if op.is_op::<$binary>(ctx) {
                return Some(2);
            })*
            None
        }

        /// `op` again, on `operands`.
        fn rebuild(scope: &Scope, op: Ptr<Operation>, operands: &[Value]) -> Value {
            $(if op.is_op::<$unary>(scope.ctx()) {
                let new = $unary::new(scope.ctx_mut(), operands[0]);
                return scope.register_with_result(&new);
            })*
            $(if op.is_op::<$binary>(scope.ctx()) {
                let new = $binary::new(scope.ctx_mut(), operands[0], operands[1]);
                return scope.register_with_result(&new);
            })*
            unreachable!("Only matched ops are rebuilt")
        }
    };
}

promoted_ops!(
    unary: [
        ExpOp, Exp2Op, LogOp, SinOp, CosOp, TanOp, SinhOp, CoshOp, TanhOp, ArcSinOp, ArcCosOp,
        ArcTanOp, ArcSinhOp, ArcCoshOp, ArcTanhOp,
    ],
    binary: [ArcTan2Op, PowfOp],
);
