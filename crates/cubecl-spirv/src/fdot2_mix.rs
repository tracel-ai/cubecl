use cubecl_core::WgpuCompilationOptions;
use cubecl_ir::{
    ContextExt as _, NamedRewrite,
    dialect::{
        general::CastOp,
        math::FmaOp,
        vector::{CompositeConstructOp, CompositeExtractOp},
    },
    interfaces::TypedExt as _,
    prelude::{Inserter as _, Rewriter as _, *},
    rewrite::MatchRewritePass,
    settings::FloatContraction,
    types::VectorType,
};
use cubecl_opt::passes::uniformity::op_dyn_uniformity;
use pliron_spirv::ops::valve::FDot2MixAcc32Op;

use crate::{
    decorate_uniform, ops::to_spirv_dialect::ToSpirvDialectOp, types::ty_to_spirv_dialect,
};

/// Combine two chained `f32` FMAs over a pair of widened `f16` lanes into a single
/// `OpFDot2MixAcc32VALVE`, unless the kernel turned [float contraction](FloatContraction) off.
/// The device chooses the order and the rounding of the sums, so the last bits can differ from
/// those of the FMAs.
///
/// Both lanes of a pair must share a 32-bit word of their vector, since packing them from two
/// words costs as much as the FMA it saves.
pub type FDot2MixPass = MatchRewritePass<FDot2Mix>;

#[derive(Default, Clone, Copy, NamedRewrite)]
pub struct FDot2Mix;

/// A lane of an `f16` vector.
#[derive(Clone, Copy)]
struct Lane {
    vector: Value,
    index: usize,
}

impl Lane {
    fn shares_word_with(self, other: Self) -> bool {
        self.vector == other.vector && self.index ^ 1 == other.index
    }
}

/// `accumulator + lhs[0] * rhs[0] + lhs[1] * rhs[1]`, whose first product `inner` adds.
struct DotProduct {
    lhs: [Lane; 2],
    rhs: [Lane; 2],
    accumulator: Value,
    inner: FmaOp,
}

/// The `f16` lane that `value` widens to `f32`, whether it was extracted before or after the cast.
fn widened_lane(ctx: &Context, value: Value) -> Option<Lane> {
    if !value.is_float32(ctx) {
        return None;
    }
    let op = value.defining_op()?;
    let (vector, index) = if let Some(cast) = op.as_op::<CastOp>(ctx) {
        let input = cast.input(ctx).defining_op()?;
        let extract = input.as_op::<CompositeExtractOp>(ctx)?;
        (extract.composite(ctx), extract.index(ctx))
    } else {
        let extract = op.as_op::<CompositeExtractOp>(ctx)?;
        let composite = extract.composite(ctx).defining_op()?;
        let cast = composite.as_op::<CastOp>(ctx)?;
        (cast.input(ctx), extract.index(ctx))
    };
    let is_f16_vector = vector
        .get_type(ctx)
        .deref(ctx)
        .downcast_ref::<VectorType>()
        .is_some_and(|ty| ty.inner.is_float16(ctx));
    is_f16_vector.then_some(Lane {
        vector,
        index: index.0,
    })
}

fn as_dot_product(ctx: &Context, op: Ptr<Operation>) -> Option<DotProduct> {
    let outer = op.as_op::<FmaOp>(ctx)?;
    let inner = outer.c(ctx).defining_op()?.as_op::<FmaOp>(ctx)?;
    if inner.get_result(ctx).num_uses(ctx) != 1 {
        return None;
    }

    let [a0, b0] = [inner.a(ctx), inner.b(ctx)].map(|value| widened_lane(ctx, value));
    let [a1, b1] = [outer.a(ctx), outer.b(ctx)].map(|value| widened_lane(ctx, value));
    let (a0, b0, a1, b1) = (a0?, b0?, a1?, b1?);

    let (lhs, rhs) = [([a0, a1], [b0, b1]), ([a0, b1], [b0, a1])]
        .into_iter()
        .find(|(lhs, rhs)| lhs[0].shares_word_with(lhs[1]) && rhs[0].shares_word_with(rhs[1]))?;
    Some(DotProduct {
        lhs,
        rhs,
        accumulator: inner.c(ctx),
        inner,
    })
}

fn insert_pair(ctx: &mut Context, rewriter: &mut MatchRewriter, lanes: [Lane; 2]) -> Value {
    let values = lanes.map(|lane| {
        let extract = CompositeExtractOp::new(ctx, lane.vector, lane.index);
        rewriter.insert_op(ctx, &extract);
        extract.get_result(ctx)
    });
    let pair_ty = VectorType::get(ctx, values[0].get_type(ctx), 2).into();
    let pair = CompositeConstructOp::new(ctx, pair_ty, values.to_vec());
    rewriter.insert_op(ctx, &pair);
    pair.get_result(ctx)
}

impl MatchRewrite for FDot2Mix {
    fn r#match(&mut self, ctx: &Context, op: Ptr<Operation>) -> bool {
        ctx.aux_ty::<WgpuCompilationOptions>()
            .vulkan
            .supports_fdot2_mix
            && ctx.float_contraction() == FloatContraction::Allowed
            && as_dot_product(ctx, op).is_some()
    }

    fn rewrite(
        &mut self,
        ctx: &mut Context,
        rewriter: &mut MatchRewriter,
        op: Ptr<Operation>,
    ) -> Result<()> {
        let Some(product) = as_dot_product(ctx, op) else {
            return Ok(());
        };
        let lhs = insert_pair(ctx, rewriter, product.lhs);
        let rhs = insert_pair(ctx, rewriter, product.rhs);

        let result_ty = op.result(ctx).get_type(ctx);
        let dot = FDot2MixAcc32Op::new(ctx, result_ty, lhs, rhs, product.accumulator);
        decorate_uniform(ctx, dot.get_operation(), op_dyn_uniformity(ctx, op));
        rewriter.insert_op(ctx, &dot);
        rewriter.replace_operation(ctx, op, dot.get_operation());
        rewriter.erase_operation(ctx, product.inner.get_operation());
        Ok(())
    }
}

#[op_interface_impl]
impl ToSpirvDialectOp for FDot2MixAcc32Op {
    fn should_convert(&self, ctx: &Context) -> bool {
        ty_to_spirv_dialect(ctx, self.result_type(ctx)) != self.result_type(ctx)
    }

    fn to_spirv_dialect(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        let ty = ty_to_spirv_dialect(ctx, self.result_type(ctx));
        rewriter.set_value_type(ctx, self.get_result(ctx), ty);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use cubecl_core::{
        self as cubecl, Compiler, VulkanCompilationOptions, WgpuCompilationOptions,
        ir::features::TypeUsage, prelude::*, runtime_tests::offline::offline_device_properties,
    };
    use cubecl_runtime::kernel::CubeKernel;
    use half::f16;
    use rspirv::{
        dr::Module,
        spirv::{Capability, Op},
    };
    use std::sync::Arc;

    use crate::SpirvCompiler;

    #[cube(launch)]
    fn widened_dot(a: &[Vector<f16, Const<4>>], b: &[Vector<f16, Const<4>>], output: &mut [f32]) {
        let lhs = Vector::<f32, Const<4>>::cast_from(a[0]);
        let rhs = Vector::<f32, Const<4>>::cast_from(b[0]);
        let mut sum = output[0];
        #[unroll]
        for lane in 0..4usize {
            sum = fma(lhs.extract(lane), rhs.extract(lane), sum);
        }
        output[0] = sum;
    }

    fn settings() -> KernelSettings {
        KernelSettings::new(
            *CubeDim::new_1d(1),
            ExecutionMode::Checked,
            AddressType::U32,
        )
    }

    fn compile_widened_dot(settings: KernelSettings) -> Arc<Module> {
        let mut properties = offline_device_properties(32);
        properties.register_address_type(AddressType::U32);
        for ty in [
            ElemType::Index,
            ElemType::Bool,
            f16::elem_type_native(),
            f32::elem_type_native(),
        ] {
            properties.register_type_usage(ty, TypeUsage::all());
        }
        let buffer = || BufferCompilationArg { inplace: None };
        let kernel = widened_dot::WidenedDot::new(
            settings,
            properties.into(),
            Default::default(),
            buffer(),
            buffer(),
            buffer(),
        );
        let options = WgpuCompilationOptions {
            vulkan: VulkanCompilationOptions {
                supports_fdot2_mix: true,
                max_spirv_version: (1, 6),
                max_vector_size: 4,
                ..Default::default()
            },
            ..Default::default()
        };
        let compiled = SpirvCompiler.compile(kernel.define(), &options).unwrap();
        compiled.module.unwrap()
    }

    fn count(module: &Module, opcode: Op) -> usize {
        module
            .all_inst_iter()
            .filter(|inst| inst.class.opcode == opcode)
            .count()
    }

    #[test]
    fn unrolled_accumulation_takes_one_dot_product_per_word() {
        let module = compile_widened_dot(settings());
        assert_eq!(count(&module, Op::FDot2MixAcc32VALVE), 2);
        assert_eq!(count(&module, Op::ExtInst), 0);

        let has_capability = |capability| {
            module
                .capabilities
                .iter()
                .any(|inst| inst.operands[0].unwrap_capability() == capability)
        };
        assert!(has_capability(Capability::DotProductFloat16AccFloat32VALVE));
        assert!(!has_capability(Capability::DotProductBFloat16AccVALVE));
    }

    #[test]
    fn a_kernel_without_contraction_keeps_its_fmas() {
        let module = compile_widened_dot(settings().no_contraction());
        assert_eq!(count(&module, Op::FDot2MixAcc32VALVE), 0);
        assert_eq!(count(&module, Op::ExtInst), 4);
    }
}
