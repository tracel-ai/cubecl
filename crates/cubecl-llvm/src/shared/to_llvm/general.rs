use crate::{prelude::*, shared::to_llvm::lower_by_target};
use cubecl_core::ir::dialect::general::{
    CastOp, CommentOp, CopyOp, FreeOp, PrintfOp, ReinterpretCastOp, SelectOp,
};
use pliron_llvm::{
    attributes::BytesAttr,
    function_call_utils::lookup_or_insert_function,
    ops::{FPExtOp, FPTruncOp, GepIndex},
    types::ArrayType,
};
use std::hash::{DefaultHasher, Hash, Hasher};

/// The width of an integer type, and whether it is signed.
fn int_repr(ctx: &Context, ty: TypeHandle) -> Option<(u32, bool)> {
    let ty = ty.deref(ctx);
    if let Some(int) = ty.downcast_ref::<IntegerType>() {
        Some((int.width(), int.signedness() == Signedness::Signed))
    } else if ty.is::<BoolType>() {
        Some((1, false))
    } else if ty.is::<IndexType>() {
        Some((index_width(ctx), false))
    } else {
        None
    }
}

fn cast_int_to_int(
    cast_op: &CastOp,
    (in_width, in_signed): (u32, bool),
    (out_width, out_signed): (u32, bool),
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
) -> Result<()> {
    let out_ty = cast_op.get_result(ctx).get_type(ctx);
    let input = cast_op.input(ctx);
    let old_op = cast_op.get_operation();

    let out_ty = cube_type_to_llvm(ctx, out_ty);

    // Any nonzero integer converts to true.
    if out_width == 1 && in_width > 1 {
        let zero = insert_zero(ctx, rewriter, input);
        let cmp = llvm::ICmpOp::new(ctx, ICmpPredicateAttr::NE, input, zero);
        rewriter.insert_op(ctx, &cmp);
        rewriter.replace_operation_with_values(ctx, old_op, vec![cmp.get_result(ctx)]);
    } else if in_width == out_width && in_signed == out_signed {
        rewriter.replace_operation_with_values(ctx, old_op, vec![input]);
    } else if in_width == out_width {
        // The result needs a value of its own. LLVM's integers have no sign, so later casts go by
        // the last type their operand had, and those of `input` would take the sign of the result.
        let op = llvm::BitcastOp::new(ctx, input, out_ty);
        rewriter.insert_op(ctx, &op);
        rewriter.replace_operation_with_values(ctx, old_op, vec![op.get_result(ctx)]);
    } else if out_width > in_width {
        let op: &dyn OneResultInterface = if in_signed {
            &llvm::SExtOp::new(ctx, input, out_ty)
        } else {
            &llvm::ZExtOp::new_with_nneg(ctx, input, out_ty, false)
        };
        rewriter.insert_op(ctx, op);
        rewriter.replace_operation_with_values(ctx, old_op, vec![op.get_result(ctx)]);
    } else {
        let op = llvm::TruncOp::new(ctx, input, out_ty);
        rewriter.insert_op(ctx, &op);
        rewriter.replace_operation_with_values(ctx, old_op, vec![op.get_result(ctx)]);
    }

    Ok(())
}

fn insert_zero(ctx: &mut Context, rewriter: &mut DialectConversionRewriter, value: Value) -> Value {
    let zero = constant_op(ctx, ZeroAttr::new(value.get_type(ctx)).into());
    rewriter.insert_op(ctx, &*zero.dyn_op(ctx));
    zero.deref(ctx).get_result(0)
}

fn cast_float_to_int(
    cast_op: &CastOp,
    is_signed: bool,
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
) {
    let res_ty = cube_type_to_llvm(ctx, cast_op.result_type(ctx));
    let input = cast_op.input(ctx);
    let old_op = cast_op.get_operation();

    // Any nonzero float, including NaN, converts to true.
    if cast_op.result_type(ctx).scalar_ty(ctx).is_bool(ctx) {
        let zero = insert_zero(ctx, rewriter, input);
        let cmp = llvm::FCmpOp::new(ctx, FCmpPredicateAttr::UNE, input, zero);
        cmp.set_fast_math_flags(ctx, FastmathFlagsAttr::default());
        rewriter.insert_op(ctx, &cmp);
        rewriter.replace_operation_with_values(ctx, old_op, vec![cmp.get_result(ctx)]);
        return;
    }

    let op: &dyn OneResultInterface = if is_signed {
        &llvm::FPToSIOp::new(ctx, input, res_ty)
    } else {
        &llvm::FPToUIOp::new(ctx, input, res_ty)
    };
    rewriter.insert_op(ctx, op);
    rewriter.replace_operation_with_values(ctx, old_op, vec![op.get_result(ctx)]);
}

fn cast_int_to_float(
    cast_op: &CastOp,
    is_signed: bool,
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
) {
    let res_ty = cube_type_to_llvm(ctx, cast_op.result_type(ctx));
    let input = cast_op.input(ctx);
    let old_op = cast_op.get_operation();

    let op: &dyn OneResultInterface = if is_signed {
        &llvm::SIToFPOp::new(ctx, input, res_ty)
    } else {
        &llvm::UIToFPOp::new_with_nneg(ctx, input, res_ty, false)
    };
    rewriter.insert_op(ctx, op);
    let value = finish_float_cast(ctx, rewriter, cast_op, op.get_result(ctx));
    rewriter.replace_operation_with_values(ctx, old_op, vec![value]);
}

fn finish_float_cast(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    cast_op: &CastOp,
    value: Value,
) -> Value {
    #[cfg(feature = "nvptx")]
    if ctx.target() == LlvmTarget::Nvptx && cast_op.result_type(ctx).scalar_ty(ctx).is_tfloat32(ctx)
    {
        return crate::nvptx::matrix::round_tf32(ctx, rewriter, value);
    }
    let _ = (ctx, rewriter, cast_op);
    value
}

fn cast_float_to_float(
    cast_op: &CastOp,
    in_ty: TypeHandle,
    out_ty: TypeHandle,
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
) {
    let res_ty = cube_type_to_llvm(ctx, cast_op.result_type(ctx));
    let input = cast_op.input(ctx);
    let old_op = cast_op.get_operation();
    // TF32 shares `f32`'s LLVM type: its rounding is `finish_float_cast`'s.
    let value = if cube_type_to_llvm(ctx, in_ty) != cube_type_to_llvm(ctx, out_ty) {
        convert_float(ctx, rewriter, input, res_ty)
    } else {
        input
    };
    let value = finish_float_cast(ctx, rewriter, cast_op, value);
    rewriter.replace_operation_with_values(ctx, old_op, vec![value]);
}

fn extract_elem_type(ctx: &Context, ty: TypeHandle) -> TypeHandle {
    if let Some(ty) = ty.deref(ctx).downcast_ref::<LlvmVectorType>() {
        ty.elem_type()
    } else if let Some(ty) = ty.deref(ctx).downcast_ref::<CubeVectorType>() {
        ty.scalar_type(ctx)
    } else {
        ty
    }
}

#[op_interface_impl]
impl ToLLVMDialect for CastOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        operands_info: &OperandsInfo,
    ) -> Result<()> {
        let in_ty = operands_info
            .lookup_most_recent_type(self.input(ctx))
            .unwrap_or(self.input(ctx).get_type(ctx));

        // Before the decode below, which takes the one minifloat this leaves it: `ue8m0`.
        #[cfg(feature = "amdgpu")]
        if ctx.target() == LlvmTarget::AmdGpu
            && let Some(value) = crate::amdgpu::fp8::cast(ctx, rewriter, self, in_ty)
        {
            rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![value]);
            return Ok(());
        }
        // A decode the pipeline left for the target: only one that decodes the format itself
        // has one ([`NativeDecode`](crate::shared::native_decode::NativeDecode)).
        #[cfg(feature = "nvptx")]
        if ctx.target() == LlvmTarget::Nvptx
            && let Some(format) = crate::shared::native_decode::NativeDecode::decoded_by(
                ctx,
                in_ty,
                self.result_type(ctx),
            )
        {
            let res_ty = cube_type_to_llvm(ctx, self.result_type(ctx));
            let input = self.input(ctx);
            let value = crate::nvptx::native_decode::decode(ctx, rewriter, format, input, res_ty);
            rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![value]);
            return Ok(());
        }
        #[cfg(feature = "amdgpu")]
        if ctx.target() == LlvmTarget::AmdGpu
            && let Some(format) = crate::shared::native_decode::NativeDecode::decoded_by(
                ctx,
                in_ty,
                self.result_type(ctx),
            )
        {
            let res_ty = cube_type_to_llvm(ctx, self.result_type(ctx));
            let input = self.input(ctx);
            let value = crate::amdgpu::native_decode::decode(ctx, rewriter, format, input, res_ty);
            rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![value]);
            return Ok(());
        }
        // An encode the pipeline left for the target, which converts `f32` to fp8 itself.
        #[cfg(feature = "nvptx")]
        if ctx.target() == LlvmTarget::Nvptx
            && let Some(format) = crate::shared::native_decode::NativeDecode::encoded_by(
                ctx,
                in_ty,
                self.result_type(ctx),
            )
        {
            let res_ty = cube_type_to_llvm(ctx, self.result_type(ctx));
            let input = self.input(ctx);
            let value = crate::nvptx::native_decode::encode(ctx, rewriter, format, input, res_ty);
            rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![value]);
            return Ok(());
        }
        let in_ty = extract_elem_type(ctx, in_ty);
        let out_ty = self.get_result(ctx).get_type(ctx);
        let out_ty = extract_elem_type(ctx, out_ty);

        if let (Some(in_repr), Some(out_repr)) = (int_repr(ctx, in_ty), int_repr(ctx, out_ty)) {
            return cast_int_to_int(self, in_repr, out_repr, ctx, rewriter);
        }

        if in_ty.is_float(ctx)
            && let Some((_, out_signed)) = int_repr(ctx, out_ty)
        {
            cast_float_to_int(self, out_signed, ctx, rewriter);
        }

        if let Some((_, out_signed)) = int_repr(ctx, in_ty)
            && out_ty.is_float(ctx)
        {
            cast_int_to_float(self, out_signed, ctx, rewriter);
        }

        if in_ty.is_float(ctx) && out_ty.is_float(ctx) {
            cast_float_to_float(self, in_ty, out_ty, ctx, rewriter);
        }

        Ok(())
    }
}

#[op_interface_impl]
impl ToLLVMDialect for CopyOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let value = self.value(ctx);
        rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![value]);
        Ok(())
    }
}

#[op_interface_impl]
impl ToLLVMDialect for ReinterpretCastOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let input = self.input(ctx);
        let out_ty = cube_type_to_llvm(ctx, self.get_result(ctx).get_type(ctx));
        let old_op = self.get_operation();

        if out_ty.deref(ctx).is::<LlvmPointerType>() {
            // GEP is needed to block promotion - promoting loads with differing types is illegal but
            // currently not checked upstream so mem2reg may incorrectly promote.
            let i8 = IntegerType::get(ctx, 8, Signedness::Signless).to_handle();
            let gep = llvm::GetElementPtrOp::new(ctx, input, vec![GepIndex::Constant(0)], i8);
            rewriter.insert_op(ctx, &gep);
            rewriter.replace_operation(ctx, old_op, gep.get_operation());
            return Ok(());
        }

        let bitcast = llvm::BitcastOp::new(ctx, input, out_ty);
        rewriter.insert_op(ctx, &bitcast);
        rewriter.replace_operation_with_values(ctx, old_op, vec![bitcast.get_result(ctx)]);
        Ok(())
    }
}

#[op_interface_impl]
impl ToLLVMDialect for SelectOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let new_op = llvm::SelectOp::new(
            ctx,
            self.condition(ctx),
            self.true_value(ctx),
            self.false_value(ctx),
        );
        rewriter.insert_op(ctx, &new_op);
        rewriter.replace_operation_with_values(
            ctx,
            self.get_operation(),
            vec![new_op.get_result(ctx)],
        );
        Ok(())
    }
}

const PRINTF: &str = "printf";

fn parent_module(ctx: &Context, op: Ptr<Operation>) -> Option<ModuleOp> {
    let mut current = Some(op);
    while let Some(op) = current {
        if let Some(module) = Operation::get_op::<ModuleOp>(op, ctx) {
            return Some(module);
        }
        current = op.deref(ctx).get_parent_op(ctx);
    }
    None
}

fn lookup_or_insert_format_string(
    ctx: &mut Context,
    symbol_tables: &mut SymbolTableCollection,
    module: ModuleOp,
    format_string: &str,
) -> Result<Identifier> {
    let mut hasher = DefaultHasher::new();
    format_string.hash(&mut hasher);
    let name: Identifier = format!("cube_printf_fmt_{:016x}", hasher.finish())
        .try_into()
        .expect("Generated name is a valid identifier");

    let symbol_table = symbol_tables.get_symbol_table(ctx, Box::new(module));
    if symbol_table.lookup(&name).is_some() {
        return Ok(name);
    }

    let mut bytes = format_string.as_bytes().to_vec();
    bytes.push(0);

    let byte_ty = IntegerType::get(ctx, 8, Signedness::Signless).into();
    let array_ty = ArrayType::get(ctx, byte_ty, bytes.len() as u64).into();
    let global = llvm::GlobalOp::new(ctx, name.clone(), array_ty);
    global.set_initializer_value(ctx, BytesAttr::new(bytes).into());
    global.set_attr_llvm_global_linkage(ctx, LinkageAttr::PrivateLinkage);
    symbol_tables
        .get_symbol_table(ctx, Box::new(module))
        .insert(ctx, Box::new(global), None)?;

    Ok(name)
}

/// Variadic C arguments require promotion to at least int or double.
fn promote_vararg(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    value: Value,
    ty: TypeHandle,
) -> Value {
    if ty.is_float(ctx) {
        if ty.is_float64(ctx) {
            return value;
        }
        let op = llvm::FPExtOp::new(ctx, value, FP64Type::get(ctx).into());
        op.set_fast_math_flags(ctx, FastmathFlagsAttr::default());
        rewriter.insert_op(ctx, &op);
        return op.get_result(ctx);
    }

    if let Some((width, is_signed)) = int_repr(ctx, ty)
        && width < I32_WIDTH
    {
        let i32_ty = IntegerType::get(ctx, I32_WIDTH, Signedness::Signless).into();
        let op: &dyn OneResultInterface = if is_signed {
            &llvm::SExtOp::new(ctx, value, i32_ty)
        } else {
            &llvm::ZExtOp::new_with_nneg(ctx, value, i32_ty, false)
        };
        rewriter.insert_op(ctx, op);
        return op.get_result(ctx);
    }

    value
}

#[op_interface_impl]
impl ToLLVMDialect for PrintfOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        operands_info: &OperandsInfo,
    ) -> Result<()> {
        let old_op = self.get_operation();
        let module = parent_module(ctx, old_op).expect("Printf op should be inside a module");
        let mut symbol_tables = SymbolTableCollection::new();

        let format_string = self.format_string(ctx).as_str().to_string();
        let global_name =
            lookup_or_insert_format_string(ctx, &mut symbol_tables, module, &format_string)?;

        let ptr_ty = LlvmPointerType::get(ctx, 0).into();
        let i32_ty = IntegerType::get(ctx, I32_WIDTH, Signedness::Signless).into();
        let printf = lookup_or_insert_function(
            ctx,
            &mut symbol_tables,
            Box::new(module),
            PRINTF.try_into().expect("`printf` is a valid identifier"),
            i32_ty,
            vec![ptr_ty],
            true,
        )?;

        let format_ptr = llvm::AddressOfOp::new(ctx, global_name, 0);
        rewriter.insert_op(ctx, &format_ptr);

        let mut args = vec![format_ptr.get_result(ctx)];
        for arg in self.args(ctx) {
            let ty = operands_info
                .lookup_most_recent_type(arg)
                .unwrap_or(arg.get_type(ctx));
            args.push(promote_vararg(ctx, rewriter, arg, ty));
        }

        let call = llvm::CallOp::new(
            ctx,
            CallOpCallable::Direct(printf.get_symbol_name(ctx)),
            printf.get_type(ctx),
            args,
        );
        rewriter.insert_op(ctx, &call);
        rewriter.erase_operation(ctx, old_op);

        Ok(())
    }
}

/// An operation that means nothing once lowered, on every target.
macro_rules! erase_op {
    ($cube_op:ty) => {
        lower_by_target!($cube_op, [], super::erase);
    };
}

erase_op!(CommentOp);
erase_op!(FreeOp);

/// `value`'s float lanes converted to the float lanes of `ty`, rounding to nearest even. `f16`
/// and `bf16` share a width and no instruction converts between them, so they go through the
/// `f32` that holds both exactly.
pub(crate) fn convert_float(
    ctx: &mut Context,
    rewriter: &mut DialectConversionRewriter,
    value: Value,
    ty: TypeHandle,
) -> Value {
    let from = value.get_type(ctx);
    let (from_bits, to_bits) = (float_bits(ctx, from), float_bits(ctx, ty));
    if from == ty {
        return value;
    }
    if from_bits == to_bits {
        let wide_ty = with_float_lanes(ctx, ty, FP32Type::get(ctx).into());
        let wide = convert_float(ctx, rewriter, value, wide_ty);
        return convert_float(ctx, rewriter, wide, ty);
    }
    let op = match from_bits < to_bits {
        true => {
            let op = FPExtOp::new(ctx, value, ty);
            op.set_fast_math_flags(ctx, FastmathFlagsAttr::default());
            op.get_operation()
        }
        false => {
            let op = FPTruncOp::new(ctx, value, ty);
            op.set_fast_math_flags(ctx, FastmathFlagsAttr::default());
            op.get_operation()
        }
    };
    rewriter.insert_operation(ctx, op);
    op.deref(ctx).get_result(0)
}

/// The width of an LLVM float type's lanes.
fn float_bits(ctx: &Context, ty: TypeHandle) -> u32 {
    let elem = ty
        .deref(ctx)
        .downcast_ref::<LlvmVectorType>()
        .map_or(ty, |vector| vector.elem_type());
    let elem = elem.deref(ctx);
    if elem.is::<FP16Type>() || elem.is::<BF16Type>() {
        16
    } else if elem.is::<FP32Type>() {
        32
    } else {
        64
    }
}

/// `ty`'s shape with `scalar` lanes.
fn with_float_lanes(ctx: &Context, ty: TypeHandle, scalar: TypeHandle) -> TypeHandle {
    match ty.deref(ctx).downcast_ref::<LlvmVectorType>() {
        Some(vector) => {
            LlvmVectorType::get(ctx, scalar, vector.num_elements(), VectorTypeKind::Fixed).into()
        }
        None => scalar,
    }
}
