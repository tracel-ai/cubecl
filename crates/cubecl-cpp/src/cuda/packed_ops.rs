use cubecl_core::ir::{
    NamedRewrite,
    dialect::general::ReinterpretCastOp,
    interfaces::{TypedExt, ValueExt},
    prelude::*,
    rewrite::MatchRewritePass,
};

#[op_interface]
pub trait PackableOp: OneResultInterface {
    verify_op_succ!();
    fn should_pack(&self, ctx: &Context) -> bool;
}

macro_rules! packable {
    ($ty: ty) => {
        #[op_interface_impl]
        impl crate::cuda::packed_ops::PackableOp for $ty {
            fn should_pack(&self, ctx: &pliron::context::Context) -> bool {
                use crate::shared::ty::TypedExtCPP;
                self.get_result(ctx).can_pack(ctx)
            }
        }
    };
}
pub(crate) use packable;

macro_rules! packable_half {
    ($ty: ty) => {
        #[op_interface_impl]
        impl crate::cuda::packed_ops::PackableOp for $ty {
            fn should_pack(&self, ctx: &pliron::context::Context) -> bool {
                use crate::shared::ty::TypedExtCPP;
                let res = self.get_result(ctx);
                res.is_half(ctx) && res.can_pack(ctx)
            }
        }
    };
}
pub(crate) use packable_half;
use pliron::irbuild::inserter::Inserter;

use crate::shared::ty::TypedExtCPP;

pub type PackOpsPass = MatchRewritePass<PackOps>;

#[derive(Default, Clone, NamedRewrite)]
pub struct PackOps;

impl MatchRewrite for PackOps {
    fn r#match(&mut self, ctx: &Context, op: Ptr<Operation>) -> bool {
        op_cast::<dyn PackableOp>(&*op.dyn_op(ctx)).is_some_and(|it| it.should_pack(ctx))
    }

    fn rewrite(
        &mut self,
        ctx: &mut Context,
        rewriter: &mut MatchRewriter,
        op: Ptr<Operation>,
    ) -> Result<()> {
        let dyn_op = op.dyn_op(ctx);
        let unroll_op = op_cast::<dyn PackableOp>(&*dyn_op).unwrap();
        let res = unroll_op.get_result(ctx);
        let res_ty = res.get_type(ctx);

        for r#use in op.operands_as_uses(ctx) {
            let value = r#use.get_def(ctx);
            // Skip scalar arg in plane ops
            if value.vector_size(ctx) > 1 {
                let reinterpret = ReinterpretCastOp::new(ctx, value.packed_type(ctx), value);
                value.replace_use_with(ctx, r#use, &reinterpret.get_result(ctx));
                reinterpret.get_operation().insert_before(ctx, op);
            }
        }

        rewriter.set_value_type(ctx, res, res_ty.packed_type(ctx));
        rewriter.set_insertion_point_after_operation(op);
        let reinterpret_res = ReinterpretCastOp::new(ctx, res_ty, res);
        rewriter.insert_op(ctx, &reinterpret_res);
        let new_res = reinterpret_res.get_result(ctx);
        res.replace_all_uses_except_with(ctx, reinterpret_res.input_as_use(ctx), &new_res);

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        shared::{CompilationOptions, CppCompiler},
        target::Cuda,
    };
    use cubecl_core as cubecl;
    use cubecl_core::ir::{
        DeviceIdentity, HardwareProperties, MemoryDeviceProperties, features::Features,
    };
    use cubecl_core::prelude::*;
    use cubecl_runtime::{compiler::Compiler, kernel::CubeKernel};
    use half::{bf16, f16};
    use std::sync::Arc;

    #[cube(launch)]
    fn half_arith<T: Float, N: Size>(
        a: &[Vector<T, N>],
        b: &[Vector<T, N>],
        c: &[Vector<T, N>],
        out: &mut [Vector<T, N>],
    ) {
        let prod = a[0] * b[0];
        let sum = prod + c[0];
        let diff = sum - a[0];
        out[0] = fma(diff, b[0], c[0]);
    }

    #[cube(launch)]
    fn scalar_half_mul<T: Float>(a: &[T], b: &[T], out: &mut [T]) {
        out[0] = a[0] * b[0];
    }

    #[cube(launch)]
    fn half_cast<From: Float, To: Float, N: Size>(
        input: &[Vector<From, N>],
        out: &mut [Vector<To, N>],
    ) {
        out[0] = Vector::<To, N>::cast_from(input[0]);
    }

    #[cube(launch)]
    fn scalar_half_cast<From: Float, To: Float>(input: &[From], out: &mut [To]) {
        out[0] = To::cast_from(input[0]);
    }

    fn properties() -> Arc<DeviceProperties> {
        Arc::new(DeviceProperties::new(
            Features::default(),
            MemoryDeviceProperties::new(u64::MAX, 256),
            HardwareProperties {
                load_width: 128,
                vector_register_count: None,
                max_unit_register_count: None,
                plane_size_min: 32,
                plane_size_max: 32,
                max_bindings: 32,
                max_shared_memory_size: 65536,
                max_cube_count: (u32::MAX, u16::MAX as u32, u16::MAX as u32),
                max_units_per_cube: 1024,
                max_cube_dim: (1024, 1024, 1024),
                num_streaming_multiprocessors: None,
                num_tensor_cores: None,
                min_tensor_cores_dim: None,
                num_cpu_cores: None,
                num_cpu_physical_cores: None,
                last_level_cache_size: None,
                max_vector_size: VectorSize::MAX,
                cube_mma_reserved_shared_memory: 0,
            },
            cubecl_core::profile::TimingMethod::Device,
            DeviceIdentity {
                name: "offline".to_string(),
                fingerprint: "offline".to_string(),
                physical: None,
            },
        ))
    }

    fn settings() -> KernelSettings {
        KernelSettings::new(
            *CubeDim::new_1d(1),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
    }

    fn compile_cuda(kernel: impl CubeKernel) -> String {
        CppCompiler::<Cuda>::default()
            .compile(kernel.define(), &CompilationOptions::default())
            .expect("cuda kernel should compile")
            .source
    }

    fn buf() -> BufferCompilationArg {
        BufferCompilationArg { inplace: None }
    }

    #[test]
    fn even_f16_vector_arithmetic_packs_into_half2_ops() {
        let kernel = half_arith::HalfArith::<f16>::new(
            settings(),
            properties(),
            Arc::new(TargetProperties::default()),
            buf(),
            buf(),
            buf(),
            buf(),
            8,
        );
        let cpp = compile_cuda(kernel);
        assert!(cpp.contains("__half2 const "), "{cpp}");
        assert!(cpp.contains(" * "), "{cpp}");
        assert!(cpp.contains(" + "), "{cpp}");
        assert!(cpp.contains(" - "), "{cpp}");
        assert!(cpp.contains("__hfma2("), "{cpp}");
        assert!(!cpp.contains("__hfma("), "{cpp}");
    }

    #[test]
    fn even_bf16_vector_arithmetic_packs_into_bfloat162_ops() {
        let kernel = half_arith::HalfArith::<bf16>::new(
            settings(),
            properties(),
            Arc::new(TargetProperties::default()),
            buf(),
            buf(),
            buf(),
            buf(),
            8,
        );
        let cpp = compile_cuda(kernel);
        assert!(cpp.contains("__nv_bfloat162 const "), "{cpp}");
        assert!(cpp.contains("__hfma2("), "{cpp}");
        assert!(!cpp.contains("__hfma("), "{cpp}");
    }

    #[test]
    fn scalar_and_odd_half_vectors_stay_unpacked() {
        let scalar = scalar_half_mul::ScalarHalfMul::<f16>::new(
            settings(),
            properties(),
            Arc::new(TargetProperties::default()),
            buf(),
            buf(),
            buf(),
        );
        let scalar_cpp = compile_cuda(scalar);
        assert!(!scalar_cpp.contains("__half2"), "{scalar_cpp}");

        let odd = half_arith::HalfArith::<f16>::new(
            settings(),
            properties(),
            Arc::new(TargetProperties::default()),
            buf(),
            buf(),
            buf(),
            buf(),
            3,
        );
        let odd_cpp = compile_cuda(odd);
        assert!(!odd_cpp.contains("__half2"), "{odd_cpp}");
        assert!(odd_cpp.contains("__hfma("), "{odd_cpp}");
    }

    #[test]
    fn even_f16_bf16_casts_emit_packed_pair_conversions() {
        let to_bf16 = half_cast::HalfCast::<f16, bf16>::new(
            settings(),
            properties(),
            Arc::new(TargetProperties::default()),
            buf(),
            buf(),
            8,
        );
        let to_bf16_cpp = compile_cuda(to_bf16);
        assert!(
            to_bf16_cpp.contains("__float22bfloat162_rn(__half22float2("),
            "{to_bf16_cpp}"
        );
        assert!(
            !to_bf16_cpp.contains("__nv_bfloat16("),
            "expected packed conversion without scalar bf16 casts: {to_bf16_cpp}"
        );

        let to_f16 = half_cast::HalfCast::<bf16, f16>::new(
            settings(),
            properties(),
            Arc::new(TargetProperties::default()),
            buf(),
            buf(),
            8,
        );
        let to_f16_cpp = compile_cuda(to_f16);
        assert!(
            to_f16_cpp.contains("__float22half2_rn(__bfloat1622float2("),
            "{to_f16_cpp}"
        );
        assert!(
            !to_f16_cpp.contains("__half("),
            "expected packed conversion without scalar half casts: {to_f16_cpp}"
        );
    }

    #[test]
    fn scalar_and_odd_f16_bf16_casts_keep_scalar_f32_detour() {
        let scalar = scalar_half_cast::ScalarHalfCast::<f16, bf16>::new(
            settings(),
            properties(),
            Arc::new(TargetProperties::default()),
            buf(),
            buf(),
        );
        let scalar_cpp = compile_cuda(scalar);
        assert!(scalar_cpp.contains("float("), "{scalar_cpp}");
        assert!(!scalar_cpp.contains("__half22float2"), "{scalar_cpp}");

        let odd = half_cast::HalfCast::<f16, bf16>::new(
            settings(),
            properties(),
            Arc::new(TargetProperties::default()),
            buf(),
            buf(),
            3,
        );
        let odd_cpp = compile_cuda(odd);
        assert!(odd_cpp.contains("float("), "{odd_cpp}");
        assert!(!odd_cpp.contains("__half22float2"), "{odd_cpp}");
    }
}
