use crate::{prelude::*, shared::to_llvm::lower_by_target};
use cubecl_core::ir::dialect::{
    bitwise::*,
    cmp::{FMaxNanOp, FMaxOp, FMinNanOp, FMinOp, SMaxOp, SMinOp, UMaxOp, UMinOp},
    general::{BoolAndOp, BoolNotOp, BoolOrOp},
    math::*,
};
use cubecl_core::ir::{FastMath, attributes::fast_math, settings::FloatContraction};

/// Whether the [`FastMath`] flags of `op` allow for an approximation. Only for f32: an f64 estimate
/// falls too far short of its type.
pub(crate) fn allows_approximation(ctx: &Context, op: &dyn OneResultInterface) -> bool {
    use FastMath::*;
    let required = match op.get_operation().is_op::<FDivOp>(ctx) {
        true => AllowReciprocal | ReducedPrecision | UnsignedZero | NotInf,
        false => ReducedPrecision | NotNaN | NotInf,
    };
    op.get_result(ctx).scalar_ty(ctx).is_float32(ctx)
        && required.is_subset(fast_math(ctx, op.get_operation()))
}

/// Replaces `$op` by its approximation in [`crate::nvptx::approximate`] if its flags allow for one,
/// and returns from the rewrite.
macro_rules! approximate_on_nvptx {
    ($op:expr, $approximation:ident($($operand:expr),+), $ctx:expr, $rewriter:expr) => {
        #[cfg(feature = "nvptx")]
        if $ctx.target() == LlvmTarget::Nvptx && allows_approximation($ctx, $op) {
            let value =
                crate::nvptx::approximate::$approximation($ctx, $rewriter, $($operand),+);
            $rewriter.replace_operation_with_values($ctx, $op.get_operation(), vec![value]);
            return Ok(());
        }
    };
}

/// Lets LLVM approximate `op`, for the targets where that is all it takes.
fn approximate(ctx: &Context, op: &dyn OneResultInterface) -> FastmathFlagsAttr {
    match allows_approximation(ctx, op) {
        true => FastmathFlagsAttr(FastmathFlags::AFN),
        false => FastmathFlagsAttr::default(),
    }
}

macro_rules! lower_unary_intrinsic_arith {
    ($cube_op:ty => $llvm_op:expr) => {
        lower_unary_intrinsic_arith!($cube_op => $llvm_op, no_fast_math,);
    };
    ($cube_op:ty => $llvm_op:expr, approximate::$approximation:ident) => {
        lower_unary_intrinsic_arith!($cube_op => $llvm_op, approximate, $approximation);
    };
    ($cube_op:ty => $llvm_op:expr, $flags:ident, $($approximation:ident)?) => {
        #[op_interface_impl]
        impl ToLLVMDialect for $cube_op {
            fn rewrite(
                &self,
                ctx: &mut Context,
                rewriter: &mut DialectConversionRewriter,
                _operands_info: &OperandsInfo,
            ) -> Result<()> {
                let input = self.input(ctx);
                $(approximate_on_nvptx!(self, $approximation(input), ctx, rewriter);)?
                let elem_ty = input.get_type(ctx);
                let res_ty = cube_type_to_llvm(ctx, self.get_result(ctx).get_type(ctx));
                let intrinsic_type = FuncType::get(ctx, res_ty, vec![elem_ty], false);

                let mut llvm_op = $llvm_op.to_string();
                llvm_op.push('.');
                llvm_op.push_str(llvm_mangled_ty(ctx, elem_ty).as_str());

                let op =
                    llvm::CallIntrinsicOp::new(ctx, llvm_op.into(), intrinsic_type, vec![input]);
                let flags = $flags(ctx, self);
                if flags != FastmathFlagsAttr::default() {
                    op.set_attr_llvm_intrinsic_fastmath_flags(ctx, flags);
                }

                rewriter.insert_op(ctx, &op);
                rewriter.replace_operation_with_values(
                    ctx,
                    self.get_operation(),
                    vec![op.get_result(ctx)],
                );
                Ok(())
            }
        }
    };
}

lower_unary_intrinsic_arith!(FAbsOp => "llvm.fabs");
lower_unary_intrinsic_arith!(ExpOp => "llvm.exp", approximate::exp);
lower_unary_intrinsic_arith!(Exp2Op => "llvm.exp2", approximate::exp2);
lower_unary_intrinsic_arith!(LogOp => "llvm.log", approximate::log);
lower_unary_intrinsic_arith!(SinOp => "llvm.sin", approximate::sin);
lower_unary_intrinsic_arith!(CosOp => "llvm.cos", approximate::cos);
lower_unary_intrinsic_arith!(TanOp => "llvm.tan");
lower_unary_intrinsic_arith!(SinhOp => "llvm.sinh");
lower_unary_intrinsic_arith!(CoshOp => "llvm.cosh");
lower_unary_intrinsic_arith!(TanhOp => "llvm.tanh");
lower_unary_intrinsic_arith!(ArcSinOp => "llvm.asin");
lower_unary_intrinsic_arith!(ArcCosOp => "llvm.acos");
lower_unary_intrinsic_arith!(ArcTanOp => "llvm.atan");
lower_unary_intrinsic_arith!(SqrtOp => "llvm.sqrt", approximate::sqrt);
lower_unary_intrinsic_arith!(RoundOp => "llvm.roundeven");
lower_unary_intrinsic_arith!(FloorOp => "llvm.floor");
lower_unary_intrinsic_arith!(CeilOp => "llvm.ceil");
lower_unary_intrinsic_arith!(TruncOp => "llvm.trunc");
lower_unary_intrinsic_arith!(ReverseBitsOp => "llvm.bitreverse");

lower_by_target!(
    RsqrtOp,
    ["nvptx" Nvptx => approximate_rsqrt],
    |_: &RsqrtOp, _: &mut Context, _: &mut DialectConversionRewriter, _| -> Result<()> {
        unreachable!("the polyfill lowers an inverse square root on every other target")
    }
);

/// The polyfill leaves only the ones that allow for an approximation.
#[cfg(feature = "nvptx")]
fn approximate_rsqrt(
    op: &RsqrtOp,
    ctx: &mut Context,
    rw: &mut DialectConversionRewriter,
    _info: &OperandsInfo,
) -> Result<()> {
    let value = crate::nvptx::approximate::inverse_sqrt(ctx, rw, op.input(ctx));
    rw.replace_operation_with_values(ctx, op.get_operation(), vec![value]);
    Ok(())
}

/// Integer absolute value wraps at `INT_MIN`.
#[op_interface_impl]
impl ToLLVMDialect for SAbsOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let input = self.input(ctx);
        let elem_ty = input.get_type(ctx);
        let res_ty = cube_type_to_llvm(ctx, self.get_result(ctx).get_type(ctx));
        let bool_ty = IntegerType::get(ctx, 1, Signedness::Signless);
        let is_int_min_poison = insert_bool_const(ctx, rewriter, false);

        let intrinsic_type = FuncType::get(ctx, res_ty, vec![elem_ty, bool_ty.into()], false);
        let name = format!("llvm.abs.{}", llvm_mangled_ty(ctx, elem_ty));
        let op = llvm::CallIntrinsicOp::new(
            ctx,
            name.into(),
            intrinsic_type,
            vec![input, is_int_min_poison],
        );

        rewriter.insert_op(ctx, &op);
        rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![op.get_result(ctx)]);
        Ok(())
    }
}

fn int_elem_width(ctx: &Context, ty: TypeHandle) -> u32 {
    let elem_ty = ty
        .deref(ctx)
        .downcast_ref::<LlvmVectorType>()
        .map(|vector| vector.elem_type())
        .unwrap_or(ty);
    elem_ty
        .deref(ctx)
        .downcast_ref::<IntegerType>()
        .expect("bit counting intrinsics only apply to integers")
        .width()
}

macro_rules! lower_count_bits_intrinsic {
    ($cube_op:ty => $llvm_op:expr) => {
        lower_count_bits_intrinsic!($cube_op => $llvm_op, false);
    };
    ($cube_op:ty => $llvm_op:expr, $has_zero_poison_arg:literal) => {
        #[op_interface_impl]
        impl ToLLVMDialect for $cube_op {
            fn rewrite(
                &self,
                ctx: &mut Context,
                rewriter: &mut DialectConversionRewriter,
                _operands_info: &OperandsInfo,
            ) -> Result<()> {
                let input = self.input(ctx);
                let elem_ty = input.get_type(ctx);
                let res_ty = cube_type_to_llvm(ctx, self.get_result(ctx).get_type(ctx));

                let mut params = vec![elem_ty];
                let mut args = vec![input];
                if $has_zero_poison_arg {
                    let bool_ty = IntegerType::get(ctx, 1, Signedness::Signless);
                    params.push(bool_ty.into());
                    args.push(insert_bool_const(ctx, rewriter, false));
                }
                let intrinsic_type = FuncType::get(ctx, elem_ty, params, false);

                let name = format!("{}.{}", $llvm_op, llvm_mangled_ty(ctx, elem_ty));
                let op = llvm::CallIntrinsicOp::new(ctx, name.into(), intrinsic_type, args);
                rewriter.insert_op(ctx, &op);

                let count = op.get_result(ctx);
                let in_width = int_elem_width(ctx, elem_ty);
                let out_width = int_elem_width(ctx, res_ty);
                let count = if in_width == out_width {
                    count
                } else if in_width > out_width {
                    let trunc = llvm::TruncOp::new(ctx, count, res_ty);
                    rewriter.insert_op(ctx, &trunc);
                    trunc.get_result(ctx)
                } else {
                    let zext = llvm::ZExtOp::new_with_nneg(ctx, count, res_ty, false);
                    rewriter.insert_op(ctx, &zext);
                    zext.get_result(ctx)
                };

                rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![count]);
                Ok(())
            }
        }
    };
}

lower_count_bits_intrinsic!(CountOnesOp => "llvm.ctpop");
lower_count_bits_intrinsic!(LeadingZerosBitsOp => "llvm.ctlz", true);
lower_count_bits_intrinsic!(TrailingZerosBitsOp => "llvm.cttz", true);

const IS_NAN: i32 = 0x0003;
const IS_INF: i32 = 0x0204;

macro_rules! lower_float_fpclass {
    ($cube_op:ty => $bitmask:expr) => {
        #[op_interface_impl]
        impl ToLLVMDialect for $cube_op {
            fn rewrite(
                &self,
                ctx: &mut Context,
                rewriter: &mut DialectConversionRewriter,
                _operands_info: &OperandsInfo,
            ) -> Result<()> {
                let input = self.input(ctx);
                let elem_ty = input.get_type(ctx);
                let int_ty = IntegerType::get(ctx, I32_WIDTH, Signedness::Signless);
                let val = insert_i32_const(ctx, rewriter, $bitmask);

                let mut bool_ty = IntegerType::get(ctx, 1, Signedness::Signless).into();
                if let Some(vector) = elem_ty.deref(ctx).downcast_ref::<LlvmVectorType>() {
                    let num_elems = vector.num_elements();
                    bool_ty =
                        LlvmVectorType::get(ctx, bool_ty, num_elems, VectorTypeKind::Fixed).into();
                }
                let intrinsic_type =
                    FuncType::get(ctx, bool_ty, vec![elem_ty, int_ty.into()], false);

                let mut llvm_op = "llvm.is.fpclass".to_string();
                llvm_op.push('.');
                llvm_op.push_str(llvm_mangled_ty(ctx, elem_ty).as_str());

                let op = llvm::CallIntrinsicOp::new(
                    ctx,
                    llvm_op.into(),
                    intrinsic_type,
                    vec![input, val],
                );

                rewriter.insert_op(ctx, &op);
                rewriter.replace_operation_with_values(
                    ctx,
                    self.get_operation(),
                    vec![op.get_result(ctx)],
                );
                Ok(())
            }
        }
    };
}

lower_float_fpclass!(IsNanOp => IS_NAN);
lower_float_fpclass!(IsInfOp => IS_INF);

macro_rules! lower_int_bin_with_overflow_arith {
    ($cube_op:ty => $llvm_op:ty) => {
        #[op_interface_impl]
        impl ToLLVMDialect for $cube_op {
            fn rewrite(
                &self,
                ctx: &mut Context,
                rewriter: &mut DialectConversionRewriter,
                _operands_info: &OperandsInfo,
            ) -> Result<()> {
                let lhs = self.lhs(ctx);
                let rhs = self.rhs(ctx);
                let op = <$llvm_op>::new_with_overflow_flag(
                    ctx,
                    lhs,
                    rhs,
                    IntegerOverflowFlagsAttr::default(),
                );
                rewriter.insert_op(ctx, &op);
                rewriter.replace_operation_with_values(
                    ctx,
                    self.get_operation(),
                    vec![op.get_result(ctx)],
                );
                Ok(())
            }
        }
    };
}

lower_int_bin_with_overflow_arith!(IAddOp => llvm::AddOp);
lower_int_bin_with_overflow_arith!(IMulOp => llvm::MulOp);
lower_int_bin_with_overflow_arith!(ISubOp => llvm::SubOp);

macro_rules! lower_int_bin_arith {
    ($cube_op:ty => $llvm_op:ty $(, $rhs:expr)?) => {
        #[op_interface_impl]
        impl ToLLVMDialect for $cube_op {
            fn rewrite(
                &self,
                ctx: &mut Context,
                rewriter: &mut DialectConversionRewriter,
                _operands_info: &OperandsInfo,
            ) -> Result<()> {
                let lhs = self.lhs(ctx);
                let rhs = self.rhs(ctx);
                $(let rhs = $rhs(ctx, rewriter, rhs);)?
                let op = <$llvm_op>::new(ctx, lhs, rhs);
                rewriter.insert_op(ctx, &op);
                rewriter.replace_operation_with_values(
                    ctx,
                    self.get_operation(),
                    vec![op.get_result(ctx)],
                );
                Ok(())
            }
        }
    };
}

/// A divisor SCEV cannot prove non-zero keeps LSR from reducing any address derived from it.
fn insert_umax_one(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    value: Value,
) -> Value {
    let value_ty = value.get_type(ctx);
    let width = int_elem_width(ctx, value_ty);
    let lanes = value_ty
        .deref(ctx)
        .downcast_ref::<LlvmVectorType>()
        .map(|vector| vector.num_elements() as usize);
    let mut one = insert_int_const(ctx, rewriter, width, 1);
    if let Some(lanes) = lanes {
        one = insert_splat(ctx, rewriter, value_ty, one, lanes);
    }

    let name = format!("llvm.umax.{}", llvm_mangled_ty(ctx, value_ty));
    let op = call_op(ctx, &name, value_ty, vec![value, one]);
    insert(ctx, rewriter, &op)
}

lower_int_bin_arith!(BoolAndOp => llvm::AndOp);
lower_int_bin_arith!(BoolOrOp => llvm::OrOp);

lower_int_bin_arith!(BitwiseAndOp => llvm::AndOp);
lower_int_bin_arith!(BitwiseOrOp => llvm::OrOp);
lower_int_bin_arith!(BitwiseXorOp => llvm::XorOp);
lower_int_bin_arith!(UDivOp => llvm::UDivOp, insert_umax_one);
lower_int_bin_arith!(URemOp => llvm::URemOp, insert_umax_one);
lower_int_bin_arith!(SDivOp => llvm::SDivOp);
lower_int_bin_arith!(SRemOp => llvm::SRemOp);

#[op_interface_impl]
impl ToLLVMDialect for ShiftRightOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let lhs = self.lhs(ctx);
        let rhs = self.rhs(ctx);
        // Signedness comes from the shift's own (still unconverted) cube result type. The
        // operand's history is wrong here: same-width int casts lower to their input, so
        // `i32::cast_from(u) >> n` would see `u`'s unsigned origin.
        let res_ty = self.get_result(ctx).get_type(ctx);
        let elem_ty = res_ty.try_get_scalar_ty(ctx).unwrap_or(res_ty);
        let signed = {
            let elem = elem_ty.deref(ctx);
            match elem.downcast_ref::<IntegerType>() {
                Some(int) => int.is_signed(),
                // `usize` is unsigned.
                None if elem.is::<IndexType>() => false,
                None => panic!("ShiftRightOp result is an integer or index"),
            }
        };
        let op: &dyn OneResultInterface = if signed {
            &llvm::AShrOp::new(ctx, lhs, rhs)
        } else {
            &llvm::LShrOp::new(ctx, lhs, rhs)
        };
        rewriter.insert_op(ctx, op);
        rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![op.get_result(ctx)]);
        Ok(())
    }
}

lower_int_bin_with_overflow_arith!(ShiftLeftOp => llvm::ShlOp);

#[op_interface_impl]
impl ToLLVMDialect for BoolNotOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let input = self.input(ctx);
        let res_ty = self.get_result(ctx).get_type(ctx);
        let num_lanes = res_ty.vector_size(ctx);

        let mut ones = insert_bool_const(ctx, rewriter, true);
        if num_lanes > 1 {
            let vec_ty = cube_type_to_llvm(ctx, res_ty);
            ones = insert_splat(ctx, rewriter, vec_ty, ones, num_lanes);
        }

        let op = llvm::XorOp::new(ctx, input, ones);
        rewriter.insert_op(ctx, &op);
        rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![op.get_result(ctx)]);
        Ok(())
    }
}

/// Lets LLVM fuse a product with the add or subtract that consumes it, on every target, unless
/// the kernel turned [float contraction](FloatContraction) off.
fn fma_contraction(ctx: &Context, _op: &dyn OneResultInterface) -> FastmathFlagsAttr {
    match ctx.float_contraction() {
        FloatContraction::Allowed => FastmathFlagsAttr(FastmathFlags::CONTRACT),
        FloatContraction::Off => FastmathFlagsAttr::default(),
    }
}

macro_rules! lower_float_bin_arith {
    ($cube_op:ty => $llvm_op:ty, $flags:ident) => {
        lower_float_bin_arith!($cube_op => $llvm_op, $flags,);
    };
    ($cube_op:ty => $llvm_op:ty, approximate::$approximation:ident) => {
        lower_float_bin_arith!($cube_op => $llvm_op, approximate, $approximation);
    };
    ($cube_op:ty => $llvm_op:ty, $flags:ident, $($approximation:ident)?) => {
        #[op_interface_impl]
        impl ToLLVMDialect for $cube_op {
            fn rewrite(
                &self,
                ctx: &mut Context,
                rewriter: &mut DialectConversionRewriter,
                _operands_info: &OperandsInfo,
            ) -> Result<()> {
                let lhs = self.lhs(ctx);
                let rhs = self.rhs(ctx);
                $(approximate_on_nvptx!(self, $approximation(lhs, rhs), ctx, rewriter);)?
                let flags = $flags(ctx, self);
                let op = <$llvm_op>::new_with_fast_math_flags(ctx, lhs, rhs, flags);
                rewriter.insert_op(ctx, &op);
                rewriter.replace_operation_with_values(
                    ctx,
                    self.get_operation(),
                    vec![op.get_result(ctx)],
                );
                Ok(())
            }
        }
    };
}

fn no_fast_math(_ctx: &Context, _op: &dyn OneResultInterface) -> FastmathFlagsAttr {
    FastmathFlagsAttr::default()
}

lower_float_bin_arith!(FAddOp => llvm::FAddOp, fma_contraction);
lower_float_bin_arith!(FSubOp => llvm::FSubOp, fma_contraction);
lower_float_bin_arith!(FMulOp => llvm::FMulOp, fma_contraction);
lower_float_bin_arith!(FDivOp => llvm::FDivOp, approximate::div);
lower_float_bin_arith!(FRemOp => llvm::FRemOp, no_fast_math);

macro_rules! lower_binary_intrinsic_arith {
    ($cube_op:ty => $llvm_op:expr) => {
        #[op_interface_impl]
        impl ToLLVMDialect for $cube_op {
            fn rewrite(
                &self,
                ctx: &mut Context,
                rewriter: &mut DialectConversionRewriter,
                _operands_info: &OperandsInfo,
            ) -> Result<()> {
                let lhs = self.lhs(ctx);
                let rhs = self.rhs(ctx);
                let lhs_ty = lhs.get_type(ctx);
                let rhs_ty = rhs.get_type(ctx);
                let res_ty = cube_type_to_llvm(ctx, self.get_result(ctx).get_type(ctx));
                let intrinsic_type = FuncType::get(ctx, res_ty, vec![lhs_ty, rhs_ty], false);

                let mut llvm_op = $llvm_op.to_string();
                llvm_op.push('.');
                llvm_op.push_str(llvm_mangled_ty(ctx, lhs_ty).as_str());

                let op =
                    llvm::CallIntrinsicOp::new(ctx, llvm_op.into(), intrinsic_type, vec![lhs, rhs]);

                rewriter.insert_op(ctx, &op);
                rewriter.replace_operation_with_values(
                    ctx,
                    self.get_operation(),
                    vec![op.get_result(ctx)],
                );
                Ok(())
            }
        }
    };
}

lower_binary_intrinsic_arith!(ArcTan2Op => "llvm.atan2");
lower_binary_intrinsic_arith!(PowfOp => "llvm.pow");
// `minnum`/`maxnum` ignore a NaN operand, as `fminf`/`fmaxf` in the C++ backends and Rust's
// `f32::min` do. `minimum`/`maximum` propagate it instead, and have no single instruction
// before sm_80 or gfx12, so every max-reduce and ReLU would pay for a NaN test and a select.
lower_binary_intrinsic_arith!(FMinOp => "llvm.minnum");
lower_binary_intrinsic_arith!(UMinOp => "llvm.umin");
lower_binary_intrinsic_arith!(SMinOp => "llvm.smin");
lower_binary_intrinsic_arith!(UMaxOp => "llvm.umax");
lower_binary_intrinsic_arith!(SMaxOp => "llvm.smax");
lower_binary_intrinsic_arith!(FMaxOp => "llvm.maxnum");
lower_binary_intrinsic_arith!(SaturatingSAddOp => "llvm.sadd.sat");
lower_binary_intrinsic_arith!(SaturatingUAddOp => "llvm.uadd.sat");
lower_binary_intrinsic_arith!(SaturatingSSubOp => "llvm.ssub.sat");
lower_binary_intrinsic_arith!(SaturatingUSubOp => "llvm.usub.sat");

#[op_interface_impl]
impl ToLLVMDialect for LdexpOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let lhs = self.lhs(ctx);
        let rhs = self.rhs(ctx);
        let lhs_ty = lhs.get_type(ctx);
        let rhs_ty = rhs.get_type(ctx);
        let name = format!(
            "llvm.ldexp.{}.{}",
            llvm_mangled_ty(ctx, lhs_ty),
            llvm_mangled_ty(ctx, rhs_ty)
        );
        let res_ty = cube_type_to_llvm(ctx, self.get_result(ctx).get_type(ctx));
        let result = call_intrinsic(ctx, rewriter, &name, res_ty, vec![lhs, rhs]);
        rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![result]);
        Ok(())
    }
}

#[op_interface_impl]
impl ToLLVMDialect for FNegOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let input = self.input(ctx);
        let op = llvm::FNegOp::new_with_fast_math_flags(ctx, input, FastmathFlagsAttr::default());
        rewriter.insert_op(ctx, &op);
        rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![op.get_result(ctx)]);
        Ok(())
    }
}

#[op_interface_impl]
impl ToLLVMDialect for FmaOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let a = self.a(ctx);
        let b = self.b(ctx);
        let c = self.c(ctx);
        let a_ty = a.get_type(ctx);
        let b_ty = b.get_type(ctx);
        let c_ty = c.get_type(ctx);

        if self.result_type(ctx).scalar_ty(ctx).is_int(ctx) {
            let mul =
                llvm::MulOp::new_with_overflow_flag(ctx, a, b, IntegerOverflowFlagsAttr::default());
            rewriter.insert_op(ctx, &mul);
            let add = llvm::AddOp::new_with_overflow_flag(
                ctx,
                mul.get_result(ctx),
                c,
                IntegerOverflowFlagsAttr::default(),
            );
            rewriter.insert_op(ctx, &add);
            rewriter.replace_operation_with_values(
                ctx,
                self.get_operation(),
                vec![add.get_result(ctx)],
            );
            return Ok(());
        }

        let res_ty = cube_type_to_llvm(ctx, self.get_result(ctx).get_type(ctx));
        let intrinsic_type = FuncType::get(ctx, res_ty, vec![a_ty, b_ty, c_ty], false);

        let mut llvm_op = "llvm.fmuladd".to_string();
        llvm_op.push('.');
        llvm_op.push_str(llvm_mangled_ty(ctx, a_ty).as_str());

        let op = llvm::CallIntrinsicOp::new(ctx, llvm_op.into(), intrinsic_type, vec![a, b, c]);

        rewriter.insert_op(ctx, &op);
        rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![op.get_result(ctx)]);
        Ok(())
    }
}

lower_binary_intrinsic_arith!(FMinNanOp => "llvm.minimum");
lower_binary_intrinsic_arith!(FMaxNanOp => "llvm.maximum");
