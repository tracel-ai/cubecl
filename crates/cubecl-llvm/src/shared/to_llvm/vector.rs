use crate::prelude::*;
use cubecl_core::ir::dialect::vector::{
    self, CompositeConstructOp, CompositeExtractOp, CompositeInsertOp, VectorBroadcastOp,
    VectorExtractDynamicOp, VectorInsertDynamicOp,
};
use pliron::attribute::boxed_attr_cast;

fn is_vector(ctx: &Context, ty: impl Typed) -> bool {
    ty.get_type(ctx).deref(ctx).is::<LlvmVectorType>()
}

fn is_array(ctx: &Context, ty: impl Typed) -> bool {
    ty.get_type(ctx).deref(ctx).is::<LlvmArrayType>()
}

pub fn insert_splat(
    ctx: &mut Context,
    rewriter: &mut impl Inserter,
    vec_ty: TypeHandle,
    scalar: Value,
    num_lanes: usize,
) -> Value {
    let poison = llvm::PoisonOp::new(ctx, vec_ty);
    rewriter.insert_op(ctx, &poison);
    let zero = insert_i32_const(ctx, rewriter, 0);

    let inserted = llvm::InsertElementOp::new(ctx, poison.get_result(ctx), scalar, zero);
    rewriter.insert_op(ctx, &inserted);

    let mask = vec![0; num_lanes];
    let splat =
        llvm::ShuffleVectorOp::new(ctx, inserted.get_result(ctx), poison.get_result(ctx), mask);
    rewriter.insert_op(ctx, &splat);

    splat.get_result(ctx)
}

pub fn extract_lane(
    ctx: &mut Context,
    rw: &mut DialectConversionRewriter,
    vector: Value,
    i: usize,
) -> Value {
    let index = insert_i32_const(ctx, rw, i as i32);
    let op = llvm::ExtractElementOp::new(ctx, vector, index);
    insert(ctx, rw, &op)
}

/// The value of type `ty` whose each lane is `compute` of that lane of `operands`, or `compute` of
/// the operands themselves when `ty` is a scalar.
#[cfg(any(feature = "amdgpu", feature = "nvptx"))]
pub(crate) fn per_lane<const N: usize>(
    ctx: &mut Context,
    rw: &mut DialectConversionRewriter,
    ty: TypeHandle,
    operands: [Value; N],
    compute: impl Fn(&mut Context, &mut DialectConversionRewriter, [Value; N]) -> Value,
) -> Value {
    let lanes = ty
        .deref(ctx)
        .downcast_ref::<LlvmVectorType>()
        .map(|vector| vector.num_elements() as usize);
    let Some(lanes) = lanes else {
        return compute(ctx, rw, operands);
    };
    let values = (0..lanes)
        .map(|lane| {
            let operands = operands.map(|operand| extract_lane(ctx, rw, operand, lane));
            compute(ctx, rw, operands)
        })
        .collect();
    insert_vector_construct(ctx, rw, ty, values)
}

pub fn insert_vector_construct(
    ctx: &mut Context,
    rewriter: &mut impl Inserter,
    vec_ty: TypeHandle,
    values: Vec<Value>,
) -> Value {
    let poison = llvm::PoisonOp::new(ctx, vec_ty);
    rewriter.insert_op(ctx, &poison);

    let mut composite = poison.get_result(ctx);
    for (i, value) in values.into_iter().enumerate() {
        let i = insert_i32_const(ctx, rewriter, i as i32);
        let inserted = llvm::InsertElementOp::new(ctx, composite, value, i);
        rewriter.insert_op(ctx, &inserted);
        composite = inserted.get_result(ctx);
    }

    composite
}

pub fn insert_array_construct(
    ctx: &mut Context,
    rewriter: &mut impl Inserter,
    arr_ty: TypeHandle,
    values: Vec<Value>,
) -> Value {
    let poison = llvm::PoisonOp::new(ctx, arr_ty);
    rewriter.insert_op(ctx, &poison);

    let mut composite = poison.get_result(ctx);
    for (i, value) in values.into_iter().enumerate() {
        let i = vec![i as u32];
        let inserted = llvm::InsertValueOp::new(ctx, composite, value, i);
        rewriter.insert_op(ctx, &inserted);
        composite = inserted.get_result(ctx);
    }

    composite
}

#[op_interface_impl]
impl ToLLVMDialect for VectorBroadcastOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let res_ty = self.get_result(ctx).get_type(ctx);
        let num_lanes = res_ty.vector_size(ctx);
        let vec_ty = cube_type_to_llvm(ctx, res_ty);

        let scalar = self.input(ctx);
        let splat = insert_splat(ctx, rewriter, vec_ty, scalar, num_lanes);
        rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![splat]);

        Ok(())
    }
}

#[op_interface_impl]
impl ToLLVMDialect for CompositeConstructOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let res_ty = self.get_result(ctx).get_type(ctx);
        let ty = cube_type_to_llvm(ctx, res_ty);

        let values = self.values(ctx);
        let composite = if is_vector(ctx, ty) {
            insert_vector_construct(ctx, rewriter, ty, values)
        } else if is_array(ctx, ty) {
            insert_array_construct(ctx, rewriter, ty, values)
        } else {
            panic!("Unsupported type")
        };
        rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![composite]);

        Ok(())
    }
}

#[op_interface_impl]
impl ToLLVMDialect for CompositeInsertOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        assert!(is_vector(ctx, self.composite(ctx)));
        let index = self.index(ctx).0 as i32;
        let index = insert_i32_const(ctx, rewriter, index);

        let inserted = llvm::InsertElementOp::new(ctx, self.composite(ctx), self.value(ctx), index);
        rewriter.insert_op(ctx, &inserted);
        rewriter.replace_operation_with_values(
            ctx,
            self.get_operation(),
            vec![inserted.get_result(ctx)],
        );
        Ok(())
    }
}

#[op_interface_impl]
impl ToLLVMDialect for VectorInsertDynamicOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let inserted =
            llvm::InsertElementOp::new(ctx, self.vector(ctx), self.value(ctx), self.index(ctx));
        rewriter.insert_op(ctx, &inserted);
        rewriter.replace_operation_with_values(
            ctx,
            self.get_operation(),
            vec![inserted.get_result(ctx)],
        );
        Ok(())
    }
}

#[op_interface_impl]
impl ToLLVMDialect for CompositeExtractOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        assert!(is_vector(ctx, self.composite(ctx)));
        let index = self.index(ctx).0 as i32;
        let index = insert_i32_const(ctx, rewriter, index);

        let extracted = llvm::ExtractElementOp::new(ctx, self.composite(ctx), index);
        rewriter.insert_op(ctx, &extracted);
        rewriter.replace_operation_with_values(
            ctx,
            self.get_operation(),
            vec![extracted.get_result(ctx)],
        );
        Ok(())
    }
}

#[op_interface_impl]
impl ToLLVMDialect for VectorExtractDynamicOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let extracted = llvm::ExtractElementOp::new(ctx, self.vector(ctx), self.index(ctx));
        rewriter.insert_op(ctx, &extracted);
        rewriter.replace_operation_with_values(
            ctx,
            self.get_operation(),
            vec![extracted.get_result(ctx)],
        );
        Ok(())
    }
}

#[op_interface_impl]
impl ToLLVMDialect for vector::FSumOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let input = self.input(ctx);
        let elem_ty = input.get_type(ctx);
        let res_ty = self.get_result(ctx).get_type(ctx);
        // Floating-point reductions require an initial accumulator value. On the CPU it is the
        // identity `-0.0`, which is what lets the reduction be reassociated below.
        let start: f32 = if !ctx.target().is_gpu() { -0.0 } else { 0.0 };
        let attr = float_attr(ctx, res_ty, start.into())
            .unwrap_or_else(|| FPSingleAttr::from(start).into());
        let attr = boxed_attr_cast(attr).unwrap();

        let res_ty = cube_type_to_llvm(ctx, res_ty);

        let zero_const = llvm::ConstantOp::new(ctx, attr);
        rewriter.insert_op(ctx, &zero_const);

        let intrinsic_type = FuncType::get(ctx, res_ty, vec![res_ty, elem_ty], false);

        let name = format!("llvm.vector.reduce.fadd.{}", llvm_mangled_ty(ctx, elem_ty));
        let op = llvm::CallIntrinsicOp::new(
            ctx,
            name.into(),
            intrinsic_type,
            vec![zero_const.get_result(ctx), input],
        );
        if !ctx.target().is_gpu() {
            // A sum over a vector has no stated order, and the GPU targets reduce in whatever
            // order their hardware does. Reassociating lets the CPU backend use its pairwise
            // adds (NEON `faddp`) instead of a serial chain of scalar adds.
            op.set_attr_llvm_intrinsic_fastmath_flags(
                ctx,
                FastmathFlagsAttr(FastmathFlags::REASSOC),
            );
        }

        rewriter.insert_op(ctx, &op);
        rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![op.get_result(ctx)]);
        Ok(())
    }
}

#[op_interface_impl]
impl ToLLVMDialect for vector::ISumOp {
    fn rewrite(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let input = self.input(ctx);
        let elem_ty = input.get_type(ctx);
        let res_ty = self.get_result(ctx).get_type(ctx);

        let res_ty = cube_type_to_llvm(ctx, res_ty);

        let intrinsic_type = FuncType::get(ctx, res_ty, vec![elem_ty], false);

        let name = format!("llvm.vector.reduce.add.{}", llvm_mangled_ty(ctx, elem_ty));
        let op = llvm::CallIntrinsicOp::new(ctx, name.into(), intrinsic_type, vec![input]);

        rewriter.insert_op(ctx, &op);
        rewriter.replace_operation_with_values(ctx, self.get_operation(), vec![op.get_result(ctx)]);
        Ok(())
    }
}
