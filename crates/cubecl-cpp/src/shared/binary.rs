use cubecl_core::{
    self as cubecl, define_scalar, define_size,
    frontend::polyfills::{
        expand_byte_permute_polyfill, expand_dp4a_polyfill, float_mod_floor, powi_int,
    },
    ir::{
        dialect::{
            bitwise::*,
            cmp::*,
            general::{BoolAndOp, BoolOrOp},
            math::*,
            memory::{self, IndexOp, StructFieldOp},
        },
        interfaces::TypedExt,
        prelude::*,
        types::{ArrayType, PointerType},
    },
    prelude::*,
};
use itertools::Itertools;

use crate::{
    shared::{
        CppValue,
        convert::{no_half, no_msl_bfloat, promotes_int},
        lowering::LowerOp,
        packable, packable_half, shared_op, shared_op_with_out,
        ty::TypedExtCPP,
        unroll::unrolling,
    },
    target::{CtxTarget, Hip, Target},
};

#[op_interface_impl]
impl LowerOp for Dp4aOp {
    fn should_lower(&self, ctx: &Context) -> bool {
        ctx.target() != Target::Cuda
    }

    fn lower(&self, scope: &Scope) -> Vec<Value> {
        let ctx = scope.ctx();
        vec![expand_dp4a_polyfill(
            scope,
            self.a(ctx),
            self.b(ctx),
            self.c(ctx),
        )]
    }
}

#[op_interface_impl]
impl LowerOp for BytePermuteOp {
    fn should_lower(&self, ctx: &Context) -> bool {
        ctx.target() == Target::Metal
    }

    fn lower(&self, scope: &Scope) -> Vec<Value> {
        vec![expand_byte_permute_polyfill(scope, self)]
    }
}
unrolling!(BytePermuteOp);

macro_rules! operator {
    ($name:ident, $op:expr) => {
        shared_op_with_out!($name, |op, ctx| {
            let lhs = op.lhs(ctx).name(ctx);
            let rhs = op.rhs(ctx).name(ctx);
            format!("{lhs} {} {rhs}", $op)
        });
        unrolling!($name);
        promotes_int!($name);
    };
}

operator!(IAddOp, "+");
operator!(FAddOp, "+");
packable_half!(FAddOp);
operator!(ISubOp, "-");
operator!(FSubOp, "-");
packable_half!(FSubOp);
operator!(SDivOp, "/");
operator!(UDivOp, "/");
operator!(FDivOp, "/");
operator!(IMulOp, "*");
operator!(FMulOp, "*");
packable_half!(FMulOp);
operator!(IEqualOp, "==");
operator!(FEqualOp, "==");
operator!(BoolEqualOp, "==");
operator!(INotEqualOp, "!=");
operator!(FNotEqualOp, "!=");
operator!(BoolNotEqualOp, "!=");
operator!(SLessThanOp, "<");
operator!(ULessThanOp, "<");
operator!(FLessThanOp, "<");
operator!(SLessThanOrEqualOp, "<=");
operator!(ULessThanOrEqualOp, "<=");
operator!(FLessThanOrEqualOp, "<=");
operator!(SGreaterThanOp, ">");
operator!(UGreaterThanOp, ">");
operator!(FGreaterThanOp, ">");
operator!(SGreaterThanOrEqualOp, ">=");
operator!(UGreaterThanOrEqualOp, ">=");
operator!(FGreaterThanOrEqualOp, ">=");
operator!(ShiftLeftOp, "<<");
operator!(ShiftRightOp, ">>");
operator!(BitwiseOrOp, "|");
operator!(BitwiseAndOp, "&");
operator!(BitwiseXorOp, "^");
operator!(BoolOrOp, "||");
operator!(BoolAndOp, "&&");

shared_op_with_out!(SRemOp, |op, ctx| {
    let lhs = op.lhs(ctx).name(ctx);
    let rhs = op.rhs(ctx).name(ctx);
    format!("{lhs} % {rhs}")
});
unrolling!(SRemOp);
promotes_int!(SRemOp);

shared_op_with_out!(URemOp, |op, ctx| {
    let lhs = op.lhs(ctx).name(ctx);
    let rhs = op.rhs(ctx).name(ctx);
    format!("{lhs} % {rhs}")
});
unrolling!(URemOp);
promotes_int!(URemOp);

shared_op_with_out!(FRemOp, |op, ctx| {
    let lhs = op.lhs(ctx).name(ctx);
    let rhs = op.rhs(ctx).name(ctx);
    format!("fmod({lhs}, {rhs})")
});
unrolling!(FRemOp);
no_half!(FRemOp);

#[op_interface_impl]
impl LowerOp for SModFloorOp {
    fn lower(&self, scope: &Scope) -> Vec<Value> {
        let ctx = scope.ctx();
        vec![cubecl_core::frontend::polyfills::expand_signed_mod_floor(
            scope,
            self.lhs(ctx),
            self.rhs(ctx),
        )]
    }
}

self::lower_binop!(FModFloorOp, float_mod_floor, |op, ctx| op
    .lhs(ctx)
    .scalar_ty(ctx)
    .is_float32(ctx));

shared_op_with_out!(FModFloorOp, |op, ctx| {
    let lhs = op.lhs(ctx).name(ctx);
    let rhs = op.rhs(ctx).name(ctx);
    let prefix = ctx.target().ty_prefix(ctx, op.get_result(ctx));
    let floor = format!("{prefix}floor");
    format!("{lhs} - {rhs} * {floor}({lhs} / {rhs})")
});
unrolling!(FModFloorOp);
no_msl_bfloat!(FModFloorOp);
packable!(FModFloorOp);

// pub struct FastDiv;

// impl<D: Dialect> Binary<D> for FastDiv {
//     fn format_scalar<Lhs: Display, Rhs: Display>(
//         f: &mut std::fmt::Formatter<'_>,
//         lhs: Lhs,
//         rhs: Rhs,
//         _out_item: Item<D>,
//     ) -> std::fmt::Result {
//         // f32 only
//         write!(f, "__fdividef({lhs}, {rhs})")
//     }
// }

shared_op_with_out!(SMulHiOp, |op, ctx| {
    let lhs = op.lhs(ctx);
    let rhs = op.rhs(ctx).name(ctx);
    match lhs.size(ctx) {
        4 => format!("__mulhi({}, {rhs})", lhs.name(ctx)),
        8 => format!("__mul64hi({}, {rhs})", lhs.name(ctx)),
        _ => unreachable!("HiMul only supports 32 and 64 bit ints"),
    }
});
unrolling!(SMulHiOp);

shared_op_with_out!(UMulHiOp, |op, ctx| {
    let lhs = op.lhs(ctx);
    let rhs = op.rhs(ctx).name(ctx);
    match lhs.size(ctx) {
        4 => format!("__umulhi({}, {rhs})", lhs.name(ctx)),
        8 => format!("__umul64hi({}, {rhs})", lhs.name(ctx)),
        _ => unreachable!("HiMul only supports 32 and 64 bit ints"),
    }
});
unrolling!(UMulHiOp);

macro_rules! lower_binop {
    ($ty: ty, $name: ident, $pred: expr) => {
        $crate::shared::binary::lower_target_binop!($ty, $name, $crate::target::Shared, $pred);
    };
    ($ty: ty, $name: ident) => {
        $crate::shared::binary::lower_binop!($ty, $name, |_, _| true);
    };
}
pub(crate) use lower_binop;

macro_rules! lower_target_binop {
    ($ty: ty, $name: ident, $target: ty, $pred: expr) => {
        #[op_interface_impl]
        impl $crate::shared::lowering::LowerOp<$target> for $ty {
            fn should_lower(&self, ctx: &Context) -> bool {
                $crate::shared::closure_inference_hack::<$ty, bool>(self, ctx, $pred)
            }

            fn lower(&self, scope: &Scope) -> Vec<Value> {
                use cubecl_core::ir::dialect::OperationPtrExt;
                define_scalar!(T);
                define_size!(S);
                let lhs = self.get_operation().operand(scope.ctx(), 0);
                let rhs = self.get_operation().operand(scope.ctx(), 1);
                scope.register_value_type::<T, S>(rhs);
                vec![$name::expand::<T, S>(scope, lhs.into(), rhs.into()).read_value(scope)]
            }
        }
    };
    ($ty: ty, $name: ident, $target: ty) => {
        lower_target_binop!($ty, $name, $target, |_, _| true);
    };
}
pub(crate) use lower_target_binop;

#[cube]
fn min_bf16<T: Numeric, N: Size>(lhs: Vector<T, N>, rhs: Vector<T, N>) -> Vector<T, N> {
    let lhs = Vector::<f32, N>::cast_from(lhs);
    let rhs = Vector::<f32, N>::cast_from(rhs);
    Vector::cast_from(lhs.min(rhs))
}

#[cube]
fn max_bf16<T: Numeric, N: Size>(lhs: Vector<T, N>, rhs: Vector<T, N>) -> Vector<T, N> {
    let lhs = Vector::<f32, N>::cast_from(lhs);
    let rhs = Vector::<f32, N>::cast_from(rhs);
    Vector::cast_from(lhs.max(rhs))
}

lower_target_binop!(FMinOp, min_bf16, Hip, |op, ctx| {
    op.lhs(ctx).is_bfloat16(ctx)
});
lower_target_binop!(FMaxOp, max_bf16, Hip, |op, ctx| {
    op.lhs(ctx).is_bfloat16(ctx)
});

shared_op_with_out!(SMinOp, |op, ctx| {
    let lhs = op.lhs(ctx).name(ctx);
    let rhs = op.rhs(ctx).name(ctx);
    format!("min({lhs}, {rhs})")
});
unrolling!(SMinOp);
promotes_int!(SMinOp);

shared_op_with_out!(UMinOp, |op, ctx| {
    let lhs = op.lhs(ctx).name(ctx);
    let rhs = op.rhs(ctx).name(ctx);
    format!("min({lhs}, {rhs})")
});
unrolling!(UMinOp);
promotes_int!(UMinOp);

shared_op_with_out!(FMinOp, |op, ctx| {
    let lhs = op.lhs(ctx);
    let rhs = op.rhs(ctx).name(ctx);
    if lhs.is_half(ctx) {
        format!("__hmin({}, {rhs})", lhs.name(ctx))
    } else if lhs.is_half2(ctx) {
        format!("__hmin2({}, {rhs})", lhs.name(ctx))
    } else {
        format!("min({}, {rhs})", lhs.name(ctx))
    }
});
unrolling!(FMinOp);
packable!(FMinOp);

shared_op_with_out!(SMaxOp, |op, ctx| {
    let lhs = op.lhs(ctx).name(ctx);
    let rhs = op.rhs(ctx).name(ctx);
    format!("max({lhs}, {rhs})")
});
unrolling!(SMaxOp);
promotes_int!(SMaxOp);

shared_op_with_out!(UMaxOp, |op, ctx| {
    let lhs = op.lhs(ctx).name(ctx);
    let rhs = op.rhs(ctx).name(ctx);
    format!("max({lhs}, {rhs})")
});
unrolling!(UMaxOp);
promotes_int!(UMaxOp);

shared_op_with_out!(FMaxOp, |op, ctx| {
    let lhs = op.lhs(ctx);
    let rhs = op.rhs(ctx).name(ctx);
    if lhs.is_half(ctx) {
        format!("__hmax({}, {rhs})", lhs.name(ctx))
    } else if lhs.is_half2(ctx) {
        format!("__hmax2({}, {rhs})", lhs.name(ctx))
    } else {
        format!("max({}, {rhs})", lhs.name(ctx))
    }
});
unrolling!(FMaxOp);
packable!(FMaxOp);

shared_op_with_out!(SClampOp, |op, ctx| {
    let input = op.input(ctx).name(ctx);
    let min = op.min(ctx).name(ctx);
    let max = op.max(ctx).name(ctx);
    format!("max(min({input}, {max}), {min})")
});
unrolling!(SClampOp);
promotes_int!(SClampOp);

shared_op_with_out!(UClampOp, |op, ctx| {
    let input = op.input(ctx).name(ctx);
    let min = op.min(ctx).name(ctx);
    let max = op.max(ctx).name(ctx);
    format!("max(min({input}, {max}), {min})")
});
unrolling!(UClampOp);
promotes_int!(UClampOp);

shared_op_with_out!(FClampOp, |op, ctx| {
    let input = op.input(ctx);
    let min = op.min(ctx).name(ctx);
    let max = op.max(ctx).name(ctx);
    if input.is_half(ctx) {
        format!("__hmax(__hmin({}, {max}), {min})", input.name(ctx))
    } else if input.is_half2(ctx) {
        format!("__hmax2(__hmin2({}, {max}), {min})", input.name(ctx))
    } else {
        format!("max(min({}, {max}), {min})", input.name(ctx))
    }
});
unrolling!(FClampOp);
packable!(FClampOp);

// CUDA/HIP half intrinsics propagate NaNs and permit native packed lowering.
macro_rules! nan_extreme {
    ($op:ident, $name:literal, $fallback:ident) => {
        shared_op_with_out!($op, |op, ctx| {
            let lhs = op.lhs(ctx);
            let rhs = op.rhs(ctx).name(ctx);
            let name = $name;
            if lhs.is_half(ctx) {
                format!("__h{name}_nan({}, {rhs})", lhs.name(ctx))
            } else if lhs.is_half2(ctx) {
                format!("__h{name}2_nan({}, {rhs})", lhs.name(ctx))
            } else {
                let lhs = lhs.name(ctx);
                // PTX NaN-propagating f32 min/max require SM 80.
                format!(
                    r#"[&] {{
#if __CUDA_ARCH__ >= 800
    float result;
    asm("{name}.NaN.f32 %0, %1, %2;" : "=f"(result) : "f"({lhs}), "f"({rhs}));
    return result;
#else
    return isnan({lhs}) ? {lhs} : (isnan({rhs}) ? {rhs} : f{name}f({lhs}, {rhs}));
#endif
}}()"#
                )
            }
        });
        unrolling!($op);
        packable!($op);

        #[op_interface_impl]
        impl LowerOp for $op {
            fn should_lower(&self, ctx: &Context) -> bool {
                let ty = self.lhs(ctx).scalar_ty(ctx);
                match ctx.target() {
                    Target::Cuda => !(ty.is_half(ctx) || ty.is_float32(ctx)),
                    Target::Hip => !ty.is_float16(ctx),
                    Target::Metal => true,
                }
            }

            fn lower(&self, scope: &Scope) -> Vec<Value> {
                let ctx = scope.ctx();
                vec![cubecl_core::frontend::polyfills::$fallback(
                    scope,
                    self.lhs(ctx),
                    self.rhs(ctx),
                )]
            }
        }
    };
}
nan_extreme!(FMinNanOp, "min", expand_min_nan);
nan_extreme!(FMaxNanOp, "max", expand_max_nan);

#[op_interface_impl]
impl LowerOp for FClampNanOp {
    fn should_lower(&self, _ctx: &Context) -> bool {
        true
    }

    fn lower(&self, scope: &Scope) -> Vec<Value> {
        let ctx = scope.ctx();
        vec![cubecl_core::frontend::polyfills::expand_clamp_nan(
            scope,
            self.input(ctx),
            self.min(ctx),
            self.max(ctx),
        )]
    }
}

shared_op_with_out!(PowfOp, |op, ctx| {
    format!("pow({}, {})", op.lhs(ctx).name(ctx), op.rhs(ctx).name(ctx))
});
unrolling!(PowfOp);
no_half!(PowfOp);

#[op_interface_impl]
impl LowerOp for PowiOp {
    fn should_lower(&self, ctx: &Context) -> bool {
        let ty = self.get_result(ctx).scalar_ty(ctx);
        ty.is_int(ctx) || ty.is_index(ctx)
    }

    fn lower(&self, scope: &Scope) -> Vec<Value> {
        use cubecl_core::ir::dialect::OperationPtrExt;

        define_scalar!(T);
        define_size!(S);
        let lhs = self.get_operation().operand(scope.ctx(), 0);
        let rhs = self.get_operation().operand(scope.ctx(), 1);
        scope.register_value_type::<T, S>(lhs);
        vec![powi_int::expand::<T, S>(scope, lhs.into(), rhs.into()).read_value(scope)]
    }
}

shared_op_with_out!(PowiOp, |op, ctx| {
    let lhs = op.lhs(ctx);
    let rhs = op.rhs(ctx).name(ctx);
    format!("pow({}, {rhs})", lhs.name(ctx))
});
unrolling!(PowiOp);
no_half!(PowiOp);

// pub struct FastPowf;

// impl<D: Dialect> Binary<D> for FastPowf {
//     // Only executed for f32
//     fn format_scalar<Lhs: Display, Rhs: Display>(
//         f: &mut std::fmt::Formatter<'_>,
//         lhs: Lhs,
//         rhs: Rhs,
//         _item: Item<D>,
//     ) -> std::fmt::Result {
//         write!(f, "__powf({lhs}, {rhs})")
//     }
// }

shared_op_with_out!(LdexpOp, |op, ctx| {
    let lhs = op.lhs(ctx).name(ctx);
    let rhs = op.rhs(ctx).name(ctx);
    format!("ldexp({lhs}, {rhs})")
});
unrolling!(LdexpOp);
no_half!(LdexpOp);

shared_op_with_out!(ArcTan2Op, |op, ctx| {
    let lhs = op.lhs(ctx).name(ctx);
    let rhs = op.rhs(ctx).name(ctx);
    format!("atan2({lhs}, {rhs})")
});
unrolling!(ArcTan2Op);
no_half!(ArcTan2Op);

shared_op_with_out!(HypotOp, |op, ctx| {
    let lhs = op.lhs(ctx);
    let rhs = op.rhs(ctx).name(ctx);
    format!("hypot({}, {rhs})", lhs.name(ctx))
});
unrolling!(HypotOp);
no_half!(HypotOp);

shared_op_with_out!(RhypotOp, |op, ctx| {
    let lhs = op.lhs(ctx);
    let rhs = op.rhs(ctx).name(ctx);
    if lhs.is_float32(ctx) {
        format!("rhypotf({}, {rhs})", lhs.name(ctx))
    } else {
        format!("rhypot({}, {rhs})", lhs.name(ctx))
    }
});
unrolling!(RhypotOp);
no_half!(RhypotOp);

shared_op_with_out!(IndexOp, |op, ctx| {
    format!("&{}", fmt_index(ctx, op.base(ctx), op.index(ctx)))
});
shared_op_with_out!(StructFieldOp, |op, ctx| {
    format!("&{}->_{}", op.base(ctx).name(ctx), op.field(ctx).0)
});

pub fn fmt_index(ctx: &Context, list: Value, index: Value) -> String {
    let list_ty = list.get_type(ctx).deref(ctx);
    let list = list.name(ctx);
    let index = index.name(ctx);
    // Array nested in pointer, deref first
    if let Some(PointerType { inner, .. }) = list_ty.downcast_ref()
        && inner.deref(ctx).is::<ArrayType>()
    {
        format!("(*{list})[{index}]")
    } else {
        format!("{list}[{index}]")
    }
}

shared_op!(memory::CopyOp, |op, ctx| {
    let source = op.source(ctx).name(ctx);
    let dest = op.destination(ctx).name(ctx);
    (0..op.len(ctx).0)
        .map(|i| format!("*({dest} + {i}) = *({source} + {i});\n"))
        .join("")
});

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{shared::operation::OpToCPP, target::CtxTarget};
    use cubecl_core::ir::{ConstantValue, ElemType, FloatKind};
    use pliron::{attribute::boxed_attr_cast, builtin::ops::ConstantOp};

    fn scalar_const(ctx: &mut Context, kind: FloatKind) -> Value {
        let attr = ConstantValue::Float(1.5).as_attribute(ctx, ElemType::Float(kind));
        let attr = boxed_attr_cast(attr).unwrap();
        ConstantOp::new(ctx, attr).get_result(ctx)
    }

    #[test]
    fn flex32_uses_f32_paths_for_nan_extremes_rhypot_and_mod_floor() {
        use crate::target::Shared as SharedTarget;

        let mut ctx = Context::new();
        ctx.set_target(Target::Cuda);
        let flex = scalar_const(&mut ctx, FloatKind::Flex32);
        let f32_v = scalar_const(&mut ctx, FloatKind::F32);
        let f64_v = scalar_const(&mut ctx, FloatKind::F64);

        let fmin_flex = FMinNanOp::new(&mut ctx, flex, flex);
        let fmin_f32 = FMinNanOp::new(&mut ctx, f32_v, f32_v);
        let fmin_f64 = FMinNanOp::new(&mut ctx, f64_v, f64_v);
        assert!(!<FMinNanOp as LowerOp<SharedTarget>>::should_lower(
            &fmin_flex, &ctx
        ));
        assert!(!<FMinNanOp as LowerOp<SharedTarget>>::should_lower(
            &fmin_f32, &ctx
        ));
        assert!(<FMinNanOp as LowerOp<SharedTarget>>::should_lower(
            &fmin_f64, &ctx
        ));

        let fmax_flex = FMaxNanOp::new(&mut ctx, flex, flex);
        let fmax_f32 = FMaxNanOp::new(&mut ctx, f32_v, f32_v);
        assert!(!<FMaxNanOp as LowerOp<SharedTarget>>::should_lower(
            &fmax_flex, &ctx
        ));
        assert!(!<FMaxNanOp as LowerOp<SharedTarget>>::should_lower(
            &fmax_f32, &ctx
        ));

        let rhypot_flex = RhypotOp::new(&mut ctx, flex, flex);
        let rhypot_f64 = RhypotOp::new(&mut ctx, f64_v, f64_v);
        assert!(OpToCPP::<SharedTarget>::to_cpp(&rhypot_flex, &ctx).contains("rhypotf("));
        assert!(!OpToCPP::<SharedTarget>::to_cpp(&rhypot_f64, &ctx).contains("rhypotf("));

        let fmod_flex = FModFloorOp::new(&mut ctx, flex, flex);
        let fmod_f32 = FModFloorOp::new(&mut ctx, f32_v, f32_v);
        assert!(<FModFloorOp as LowerOp<SharedTarget>>::should_lower(
            &fmod_flex, &ctx
        ));
        assert!(<FModFloorOp as LowerOp<SharedTarget>>::should_lower(
            &fmod_f32, &ctx
        ));
    }
}
