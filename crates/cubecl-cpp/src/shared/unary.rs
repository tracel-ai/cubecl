use cubecl_core::{
    self as cubecl,
    frontend::polyfills::{cbrt, erf, inverse_cbrt, log1p, recip, to_degrees, to_radians},
    ir::{
        dialect::{
            atomic::AtomicLoadOp,
            bitwise::{
                BitwiseNotOp, CountOnesOp, FindFirstSetOp, LeadingZerosBitsOp, ReverseBitsOp,
                TrailingZerosBitsOp,
            },
            general::{BoolNotOp, CastOp, FreeOp, ReinterpretCastOp},
            math::*,
            memory::{LoadOp, StoreOp},
            plane::{AtomicUniformLoadOp, UniformLoadOp},
            synchronization::{SyncOp, SyncScope, SyncScopeAttr},
        },
        interfaces::TypedExt,
        prelude::*,
    },
    prelude::*,
};
use num_traits::{One, Zero};

#[cfg(feature = "cuda")]
use crate::cuda::packed_ops::PackableOp;
use crate::{
    shared::{
        CppValue, OpToCPP,
        convert::{no_half, no_msl_bfloat, promotes_int},
        lowering::LowerOp,
        packable, shared_op, shared_op_with_out,
        ty::{TypeExtCPP, TypedExtCPP},
        unroll::unrolling,
    },
    target::{CtxTarget, Shared, Target},
};

pub trait FunctionFmt {
    fn base_function_name() -> &'static str;
    fn function_name(ctx: &Context, ty: impl Typed) -> String {
        let prefix = ctx.target().ty_prefix(ctx, ty);
        format!("{prefix}{}", Self::base_function_name())
    }
    fn format_unary(ctx: &Context, input: Value) -> String {
        format!("{}({})", Self::function_name(ctx, input), input.name(ctx))
    }
}

macro_rules! function {
    ($name:ident, $func:expr, $($flags: ident),*) => {
        impl FunctionFmt for $name {
            fn base_function_name() -> &'static str {
                $func
            }
        }

        #[op_interface_impl]
        impl OpToCPP<Shared> for $name {
            fn to_cpp(&self, ctx: &Context) -> String {
                format!(
                    "{} = {};",
                    self.get_result(ctx).fmt_left(ctx),
                    Self::format_unary(ctx, self.input(ctx))
                )
            }
        }
        unrolling!($name);
        $($flags!($name);)*
    };
}

function!(LogOp, "log", packable, no_msl_bfloat);
// function!(FastLog, "__logf", no_half);
function!(SinOp, "sin", packable, no_msl_bfloat);
function!(CosOp, "cos", packable, no_msl_bfloat);
function!(TanOp, "tan", no_half);
function!(TanhOp, "tanh", packable, no_msl_bfloat);
function!(SinhOp, "sinh", no_half);
function!(CoshOp, "cosh", no_half);
function!(ArcCosOp, "acos", no_half);
function!(ArcSinOp, "asin", no_half);
function!(ArcTanOp, "atan", no_half);
function!(ArcSinhOp, "asinh", no_half);
function!(ArcCoshOp, "acosh", no_half);
function!(ArcTanhOp, "atanh", no_half);
// function!(FastSinOp, "__sinf", false);
// function!(FastCosOp, "__cosf", false);
function!(SqrtOp, "sqrt", packable, no_msl_bfloat);
function!(RsqrtOp, "rsqrt", packable, no_msl_bfloat);
function!(CbrtOp, "cbrt", no_half);
function!(RcbrtOp, "rcbrt", no_half);
// function!(FastSqrt, "__fsqrt_rn", false);
// function!(FastInverseSqrt, "__frsqrt_rn", false);
function!(ExpOp, "exp", packable, no_msl_bfloat);
// function!(FastExp, "__expf", false);

// On CUDA a float lowers to the hardware base-2 exponential (one `MUFU.EX2`). The libm `exp2f`
// adds a denormal-range fixup around it; `exp2` promises no more than the hardware gives.
shared_op_with_out!(Exp2Op, |op, ctx| {
    let input = op.input(ctx);
    if ctx.target() == Target::Cuda && input.is_float32(ctx) {
        let input = input.name(ctx);
        format!(
            r#"[&] {{
    float result;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"({input}));
    return result;
}}()"#
        )
    } else {
        let prefix = ctx.target().ty_prefix(ctx, input);
        format!("{prefix}exp2({})", input.name(ctx))
    }
});
unrolling!(Exp2Op);
packable!(Exp2Op);
no_msl_bfloat!(Exp2Op);
function!(Expm1Op, "expm1", no_half);
function!(CeilOp, "ceil", packable, no_msl_bfloat);
function!(TruncOp, "trunc", packable, no_msl_bfloat);
function!(FloorOp, "floor", packable, no_msl_bfloat);
function!(RoundOp, "rint", packable, no_msl_bfloat);
// function!(FastRecip, "__frcp_rn", false);
// function!(FastTanhOp, "__tanhf", false);

function!(ErfOp, "erf", no_half);
function!(Log1pOp, "log1p", no_half);

shared_op_with_out!(SAbsOp, |op, ctx| {
    format!("abs({})", op.input(ctx).name(ctx))
});
unrolling!(SAbsOp);
promotes_int!(SAbsOp);

shared_op!(FreeOp, |_, _| String::new());

shared_op_with_out!(CAbsOp, |op, ctx| {
    format!("abs({})", op.input(ctx).name(ctx))
});
shared_op_with_out!(CConjOp, |op, ctx| {
    let input = op.input(ctx);
    let function = if input.size(ctx) == 8 {
        "cuConjf"
    } else {
        "cuConj"
    };
    format!("{function}({})", input.name(ctx))
});
shared_op_with_out!(CRealOp, |op, ctx| {
    let input = op.input(ctx);
    let function = if input.size(ctx) == 8 {
        "cuCrealf"
    } else {
        "cuCreal"
    };
    format!("{function}({})", input.name(ctx))
});
shared_op_with_out!(CImagOp, |op, ctx| {
    let input = op.input(ctx);
    let function = if input.size(ctx) == 8 {
        "cuCimagf"
    } else {
        "cuCimag"
    };
    format!("{function}({})", input.name(ctx))
});

shared_op_with_out!(FAbsOp, |op, ctx| {
    let input = op.input(ctx);
    if input.is_half(ctx) {
        format!("__habs({})", input.name(ctx))
    } else if input.is_half2(ctx) {
        format!("__habs2({})", input.name(ctx))
    } else {
        format!("fabs({})", input.name(ctx))
    }
});
unrolling!(FAbsOp);
packable!(FAbsOp);

shared_op_with_out!(SNegOp, |op, ctx| format!("-{}", op.input(ctx).name(ctx)));
unrolling!(SNegOp);
promotes_int!(SNegOp);

shared_op_with_out!(FNegOp, |op, ctx| format!("-{}", op.input(ctx).name(ctx)));
unrolling!(FNegOp);
packable!(FNegOp);

shared_op_with_out!(BoolNotOp, |op, ctx| format!("!{}", op.input(ctx).name(ctx)));
unrolling!(BoolNotOp);

shared_op_with_out!(BitwiseNotOp, |op, ctx| format!(
    "~{}",
    op.input(ctx).name(ctx)
));
unrolling!(BitwiseNotOp);
promotes_int!(BitwiseNotOp);

// Handle bitcount stuff

shared_op_with_out!(CountOnesOp, |op, ctx| {
    let input = op.input(ctx);
    match input.size(ctx) {
        4 => format!("__popc({})", input.name(ctx)),
        8 => format!("__popcll({})", input.name(ctx)),
        _ => unreachable!("Unsupported size"),
    }
});
unrolling!(CountOnesOp);

shared_op_with_out!(ReverseBitsOp, |op, ctx| {
    let input = op.input(ctx);
    match input.size(ctx) {
        4 => format!("__brev({})", input.name(ctx)),
        8 => format!("__brevll({})", input.name(ctx)),
        _ => unreachable!("Unsupported size"),
    }
});
unrolling!(ReverseBitsOp);

shared_op_with_out!(LeadingZerosBitsOp, |op, ctx| {
    let input = op.input(ctx);
    match input.size(ctx) {
        4 => format!("__clz({})", input.name(ctx)),
        8 => format!("__clzll({})", input.name(ctx)),
        _ => unreachable!("Unsupported size"),
    }
});
unrolling!(LeadingZerosBitsOp);

shared_op_with_out!(FindFirstSetOp, |op, ctx| {
    let input = op.input(ctx);
    match input.size(ctx) {
        4 => format!("__ffs({})", input.name(ctx)),
        8 => format!("__ffsll({})", input.name(ctx)),
        _ => unreachable!("Unsupported size"),
    }
});
unrolling!(FindFirstSetOp);

shared_op_with_out!(CastOp, |op, ctx| {
    let input = op.input(ctx);
    let ty = op.get_result(ctx).get_type(ctx);
    format!("{}({})", ty.to_cpp(ctx), input.name(ctx))
});
unrolling!(CastOp);

// In and out packability might differ for cast. On CUDA, even-width `f16 <-> bf16` casts pack to
// `__half2 <-> __nv_bfloat162` and lower through `float2` pair conversions.
#[cfg(feature = "cuda")]
#[op_interface_impl]
impl PackableOp for CastOp {
    fn should_pack(&self, ctx: &Context) -> bool {
        self.input(ctx).can_pack(ctx) && self.get_result(ctx).can_pack(ctx)
    }
}

fn is_f16(ctx: &Context, val: Value) -> bool {
    val.try_get_scalar_ty(ctx)
        .is_some_and(|scalar| scalar.is_float16(ctx))
}

fn is_bf16(ctx: &Context, val: Value) -> bool {
    val.try_get_scalar_ty(ctx)
        .is_some_and(|scalar| scalar.is_bfloat16(ctx))
}

shared_op_with_out!(ReinterpretCastOp, |op, ctx| {
    let input = op.input(ctx);
    let ty = op.get_result(ctx).get_type(ctx).to_cpp(ctx);
    if input.is_ptr(ctx) {
        format!("reinterpret_cast<{ty}>({})", input.name(ctx))
    } else {
        format!("reinterpret_cast<const {ty}&>({})", input.name(ctx))
    }
});

shared_op_with_out!(LoadOp, |op, ctx| format!("*{}", op.ptr(ctx).name(ctx)));
shared_op!(StoreOp, |op, ctx| {
    let value = op.value(ctx).name(ctx);
    format!("*{} = {value};\n", op.ptr(ctx).name(ctx))
});

macro_rules! lower_unop {
    ($ty: ty, $name: ident, $pred: expr) => {
        $crate::shared::unary::lower_target_unop!($ty, $name, $crate::target::Shared, $pred);
    };
    ($ty: ty, $name: ident) => {
        $crate::shared::unary::lower_unop!($ty, $name, |_, _| true);
    };
}
pub(crate) use lower_unop;

macro_rules! lower_target_unop {
    ($ty: ty, $name: ident, $target: ty, $pred: expr) => {
        #[::pliron::derive::op_interface_impl]
        impl $crate::shared::lowering::LowerOp<$target> for $ty {
            fn should_lower(&self, ctx: &pliron::context::Context) -> bool {
                $crate::shared::closure_inference_hack::<$ty, bool>(self, ctx, $pred)
            }

            fn lower(&self, scope: &cubecl_core::ir::Scope) -> Vec<pliron::value::Value> {
                use cubecl_core::ir::prelude::*;
                use cubecl_core::prelude::*;
                define_scalar!(T);
                define_size!(S);
                let input = self.get_operand(scope.ctx());
                scope.register_value_type::<T, S>(input);
                vec![$name::expand::<T, S>(scope, input.into()).read_value(scope)]
            }
        }
    };
    ($ty: ty, $name: ident, $target: ty) => {
        lower_target_unop!($ty, $name, $target, |_, _| true);
    };
}
pub(crate) use lower_target_unop;

#[cube]
fn find_first_set<T: Int, N: Size>(input: Vector<T, N>) -> Vector<u32, N> {
    let bits = Vector::new(T::size_bits().comptime() as u32);
    let out = bits - (input & (!input + Vector::one())).leading_zeros();
    select_many(input.equal(&Vector::zero()), Vector::zero(), out)
}

#[cube]
fn trailing_zeros<T: Int, N: Size>(input: Vector<T, N>) -> Vector<u32, N> {
    let bits = Vector::new(T::size_bits().comptime() as u32);
    let out = input.find_first_set() - Vector::one();
    select_many(input.equal(&Vector::zero()), bits, out)
}

#[cube]
pub(crate) fn tanh_via_f32<T: Float, N: Size>(input: Vector<T, N>) -> Vector<T, N> {
    Vector::cast_from(Vector::<f32, N>::cast_from(input).tanh())
}

#[cube]
fn count_ones<T: Scalar, N: Size>(input: Vector<T, N>) -> Vector<u32, N> {
    Vector::<u32, N>::cast_from(Vector::<u32, N>::cast_from(input).count_ones())
}

lower_unop!(RecipOp, recip);
lower_unop!(Log1pOp, log1p, |_, ctx| ctx.target() == Target::Metal);
lower_unop!(DegreesOp, to_degrees);
lower_unop!(RadiansOp, to_radians);
lower_unop!(FindFirstSetOp, find_first_set, |_, ctx| {
    ctx.target() == Target::Metal
});
lower_unop!(TrailingZerosBitsOp, trailing_zeros, |_, ctx| {
    matches!(ctx.target(), Target::Cuda | Target::Hip)
});
lower_unop!(ErfOp, erf, |_, ctx| ctx.target() == Target::Metal);
// MSL has no cube root. `rcbrt` is a CUDA extension HIP only declares for `double`, so a float
// call there would go through `double`.
lower_unop!(CbrtOp, cbrt, |_, ctx| ctx.target() == Target::Metal);
lower_unop!(RcbrtOp, inverse_cbrt, |_, ctx| ctx.target() != Target::Cuda);
/// CUDA has no scalar conversion between `f16` and `bf16` and HIP's is ambiguous: scalar or odd
/// widths go through the `f32` that holds either exactly, while even-width vectors on CUDA pack to
/// `__half2 <-> __nv_bfloat162` through `float2` pair conversions.
#[op_interface_impl]
impl LowerOp<Shared> for CastOp {
    fn should_lower(&self, ctx: &Context) -> bool {
        let (input, output) = (self.input(ctx), self.get_result(ctx));
        let halves = (is_f16(ctx, input) && is_bf16(ctx, output))
            || (is_bf16(ctx, input) && is_f16(ctx, output));
        let packed_cuda = cfg!(feature = "cuda")
            && ctx.target() == Target::Cuda
            && input.can_pack(ctx)
            && output.can_pack(ctx);
        halves && matches!(ctx.target(), Target::Cuda | Target::Hip) && !packed_cuda
    }

    fn lower(&self, scope: &Scope) -> Vec<Value> {
        define_size!(N);
        let input = self.input(scope.ctx());
        let output_ty = self.get_result(scope.ctx()).get_type(scope.ctx());
        scope.register_size::<N>(input.vector_size(scope.ctx()));
        let wide = cast_value(scope, input, Vector::<f32, N>::__expand_as_type(scope));
        vec![cast_value(scope, wide, output_ty)]
    }
}

// `isnan` / `isinf` are defined for cuda/hip/metal with same prefixes for half/bf16 on cuda/hip

fn elem_function_name(ctx: &Context, base_name: &'static str, ty: impl Typed) -> String {
    // Math functions prefix (no leading underscores)
    let prefix = ctx.target().ty_prefix(ctx, ty);
    if prefix.is_empty() {
        base_name.to_string()
    } else if prefix == "h" || prefix == "h2" {
        format!("__{prefix}{base_name}")
    } else {
        panic!("Unknown prefix '{prefix}'");
    }
}

shared_op_with_out!(IsNanOp, |op, ctx| {
    let input = op.input(ctx);
    let func = elem_function_name(ctx, "isnan", input);
    format!("{func}({})", input.name(ctx))
});
unrolling!(IsNanOp);

shared_op_with_out!(IsInfOp, |op, ctx| {
    let input = op.input(ctx);
    let func = elem_function_name(ctx, "isinf", input);
    format!("{func}({})", input.name(ctx))
});
unrolling!(IsInfOp);

#[op_interface_impl]
impl LowerOp for UniformLoadOp {
    fn lower(&self, scope: &Scope) -> Vec<Value> {
        load_between_barriers(scope, |scope| {
            let ptr = self.ptr(scope.ctx());
            scope.register_with_result(&LoadOp::new(scope.ctx_mut(), ptr))
        })
    }
}

#[op_interface_impl]
impl LowerOp for AtomicUniformLoadOp {
    fn lower(&self, scope: &Scope) -> Vec<Value> {
        load_between_barriers(scope, |scope| {
            let ptr = self.ptr(scope.ctx());
            scope.register_with_result(&AtomicLoadOp::new(scope.ctx_mut(), ptr))
        })
    }
}

/// The second barrier keeps a unit from writing the location before every unit has read it.
fn load_between_barriers(scope: &Scope, load: impl FnOnce(&Scope) -> Value) -> Vec<Value> {
    let barrier = || {
        let scope_attr = SyncScopeAttr::new(SyncScope::Cube);
        scope.register(&SyncOp::new(scope.ctx_mut(), scope_attr));
    };
    barrier();
    let value = load(scope);
    barrier();
    vec![value]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        shared::lowering::LowerOp,
        shared::operation::OpToCPP,
        target::{CtxTarget, Target},
    };
    use cubecl_core::ir::{ConstantValue, ElemType, FloatKind};
    use pliron::{attribute::boxed_attr_cast, builtin::ops::ConstantOp};

    /// `log1p`'s native emission and whether this target needs the polyfill.
    fn log1p(target: Target) -> (String, bool) {
        let mut ctx = Context::new();
        ctx.set_target(target);
        let attr = ConstantValue::Float(1.0e-7).as_attribute(&ctx, ElemType::Float(FloatKind::F32));
        let attr = boxed_attr_cast(attr).unwrap();
        let input = ConstantOp::new(&mut ctx, attr).get_result(&ctx);
        let op = Log1pOp::new(&mut ctx, input);
        let should_lower = <Log1pOp as LowerOp<Shared>>::should_lower(&op, &ctx);
        (OpToCPP::<Shared>::to_cpp(&op, &ctx), should_lower)
    }

    #[test]
    fn log1p_is_emitted_natively_where_the_target_has_it() {
        let (cpp, should_lower) = log1p(Target::Cuda);
        assert!(cpp.contains("log1p("), "expected a native call, got {cpp}");
        assert!(!cpp.contains(".ln()"), "expected no polyfill, got {cpp}");
        assert!(!should_lower, "CUDA must not take the polyfill: {cpp}");
    }

    /// `exp2`'s emission for an `f32` input.
    fn exp2(target: Target) -> String {
        let mut ctx = Context::new();
        ctx.set_target(target);
        let attr = ConstantValue::Float(0.5).as_attribute(&ctx, ElemType::Float(FloatKind::F32));
        let attr = boxed_attr_cast(attr).unwrap();
        let input = ConstantOp::new(&mut ctx, attr).get_result(&ctx);
        let op = Exp2Op::new(&mut ctx, input);
        OpToCPP::<Shared>::to_cpp(&op, &ctx)
    }

    #[test]
    fn exp2_is_the_raw_hardware_instruction_on_cuda() {
        let cpp = exp2(Target::Cuda);
        assert!(
            cpp.contains("ex2.approx.ftz.f32"),
            "expected the raw instruction, got {cpp}"
        );
    }

    #[test]
    fn exp2_flex32_uses_raw_hardware_instruction_on_cuda() {
        let mut ctx = Context::new();
        ctx.set_target(Target::Cuda);
        let flex_attr =
            ConstantValue::Float(0.5).as_attribute(&ctx, ElemType::Float(FloatKind::Flex32));
        let flex_input =
            ConstantOp::new(&mut ctx, boxed_attr_cast(flex_attr).unwrap()).get_result(&ctx);
        let flex_cpp = OpToCPP::<Shared>::to_cpp(&Exp2Op::new(&mut ctx, flex_input), &ctx);
        assert!(
            flex_cpp.contains("ex2.approx.ftz.f32"),
            "expected the raw instruction for flex32, got {flex_cpp}"
        );

        #[cfg(feature = "cuda")]
        {
            let f16_attr =
                ConstantValue::Float(0.5).as_attribute(&ctx, ElemType::Float(FloatKind::F16));
            let f16_input =
                ConstantOp::new(&mut ctx, boxed_attr_cast(f16_attr).unwrap()).get_result(&ctx);
            let f16_cpp = OpToCPP::<Shared>::to_cpp(&Exp2Op::new(&mut ctx, f16_input), &ctx);
            assert!(
                f16_cpp.contains("hexp2("),
                "expected hexp2 negative control for f16, got {f16_cpp}"
            );
        }
    }

    #[test]
    fn exp2_is_the_native_function_elsewhere() {
        for target in [Target::Hip, Target::Metal] {
            let cpp = exp2(target);
            assert!(cpp.contains("exp2("), "expected a native call, got {cpp}");
        }
    }

    #[test]
    fn log1p_keeps_the_polyfill_where_the_target_lacks_it() {
        let (_, should_lower) = log1p(Target::Metal);
        assert!(
            should_lower,
            "MSL has no log1p, so Metal needs the polyfill"
        );
    }

    #[test]
    fn hip_still_lowers_even_f16_to_bf16_cast_through_f32() {
        use cubecl_core::ir::{
            dialect::general::PoisonOp,
            types::{
                VectorType,
                scalar::{BFloat16Type, Float16Type},
            },
        };

        let mut ctx = Context::new();
        ctx.set_target(Target::Hip);
        let f16_vec = VectorType::get(&ctx, Float16Type::get(&ctx).to_handle(), 8).to_handle();
        let bf16_vec = VectorType::get(&ctx, BFloat16Type::get(&ctx).to_handle(), 8).to_handle();
        let input = PoisonOp::new(&mut ctx, f16_vec).get_result(&ctx);
        let op = CastOp::new(&mut ctx, bf16_vec, input);
        assert!(
            <CastOp as LowerOp<Shared>>::should_lower(&op, &ctx),
            "HIP must keep lowering even-width f16 -> bf16 through f32"
        );
    }
}
