use cubecl_core::ir::{
    AddressSpace,
    dialect::{math::TanhOp, memory::LoadOp},
    interfaces::TypedExt,
    prelude::*,
    types::PointerType,
};

use crate::{
    cuda::cuda_op_with_out,
    shared::{
        CompilationOptions,
        ty::{TypedExtCPP, is_global_streaming_readonly},
        unary::{lower_target_unop, tanh_via_f32},
    },
    target::Cuda,
};

// CUDA headers before 12.8 lack htanh and h2tanh. Lower before packing.
lower_target_unop!(TanhOp, tanh_via_f32, Cuda, |op, ctx| {
    op.get_result(ctx).is_half(ctx)
        && !ctx
            .aux_ty::<CompilationOptions>()
            .supports_features
            .fast_tanh
});

/// The byte width of a streaming evict-first global load for `op`, when `op` reads a naturally
/// aligned 1-, 2-, 4-, 8-, or 16-byte value from a read-only non-peer streaming binding.
pub(crate) fn streaming_load_bytes(ctx: &Context, op: &LoadOp) -> Option<usize> {
    let ptr = op.ptr(ctx);
    let ptr_ty = ptr.get_type(ctx).deref(ctx);
    let PointerType {
        address_space: AddressSpace::Global(idx),
        ..
    } = *ptr_ty.downcast_ref::<PointerType>()?
    else {
        return None;
    };
    if !is_global_streaming_readonly(ctx, idx) {
        return None;
    }
    let result_ty = op.get_result(ctx).get_type(ctx);
    let size = result_ty.try_size(ctx)?;
    if result_ty.align(ctx) != size {
        return None;
    }
    matches!(size, 1 | 2 | 4 | 8 | 16).then_some(size)
}

cuda_op_with_out!(LoadOp, |op, ctx| {
    let ptr = op.ptr(ctx).name(ctx);
    match streaming_load_bytes(ctx, op) {
        Some(bytes) => format!("cubecl_ldcs_{bytes}({ptr})"),
        None => format!("*{ptr}"),
    }
});

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::CppCompiler;
    use cubecl_core as cubecl;
    use cubecl_core::ir::{
        DeviceIdentity, HardwareProperties, MemoryDeviceProperties, features::Features,
    };
    use cubecl_core::prelude::*;
    use cubecl_runtime::{compiler::Compiler, kernel::CubeKernel};
    use half::{bf16, f16};
    use std::sync::Arc;

    #[cube(launch)]
    fn scalar_tanh(input: &[f16], output: &mut [f16]) {
        output[0] = input[0].tanh();
    }

    #[cube(launch)]
    fn pair_tanh(input: &[Vector<f16, Const<2>>], output: &mut [Vector<f16, Const<2>>]) {
        output[0] = input[0].tanh();
    }

    #[cube(launch)]
    fn bf16_pair_tanh(input: &[Vector<bf16, Const<2>>], output: &mut [Vector<bf16, Const<2>>]) {
        output[0] = input[0].tanh();
    }

    fn source(kernel: impl CubeKernel, fast_tanh: bool) -> String {
        let mut options = CompilationOptions::default();
        options.supports_features.fast_tanh = fast_tanh;
        CppCompiler::<Cuda>::default()
            .compile(kernel.define(), &options)
            .unwrap()
            .source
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

    #[test]
    fn emitted_cuda_tanh_respects_toolkit_support_before_packing() {
        let settings = KernelSettings::new(
            *CubeDim::new_1d(1),
            ExecutionMode::Unchecked,
            AddressType::U32,
        );
        let scalar = || {
            scalar_tanh::ScalarTanh::new(
                settings.clone(),
                properties(),
                Arc::new(TargetProperties::default()),
                BufferCompilationArg { inplace: None },
                BufferCompilationArg { inplace: None },
            )
        };
        let pair = || {
            pair_tanh::PairTanh::new(
                settings.clone(),
                properties(),
                Arc::new(TargetProperties::default()),
                BufferCompilationArg { inplace: None },
                BufferCompilationArg { inplace: None },
            )
        };
        let bf16_pair = || {
            bf16_pair_tanh::Bf16PairTanh::new(
                settings.clone(),
                properties(),
                Arc::new(TargetProperties::default()),
                BufferCompilationArg { inplace: None },
                BufferCompilationArg { inplace: None },
            )
        };

        let scalar_fallback = source(scalar(), false);
        let pair_fallback = source(pair(), false);
        let bf16_fallback = source(bf16_pair(), false);
        for fallback in [scalar_fallback, pair_fallback, bf16_fallback] {
            assert!(fallback.contains("tanh("), "{fallback}");
            assert!(!fallback.contains("htanh("), "{fallback}");
            assert!(!fallback.contains("h2tanh("), "{fallback}");
        }

        let scalar_native = source(scalar(), true);
        let pair_native = source(pair(), true);
        let bf16_native = source(bf16_pair(), true);
        assert!(scalar_native.contains("htanh("), "{scalar_native}");
        assert!(pair_native.contains("h2tanh("), "{pair_native}");
        assert!(bf16_native.contains("h2tanh("), "{bf16_native}");
    }

    fn build_streaming_load_kernel(
        elem: cubecl_core::ir::ElemType,
        width: usize,
        mark_streaming: bool,
        write_back_to_input: bool,
    ) -> cubecl_core::prelude::KernelDefinition {
        use cubecl_core::{
            compute::KernelBuilder,
            ir::{
                dialect::memory::{IndexOp, LoadOp, StoreOp},
                types::VectorType,
            },
        };

        let settings = KernelSettings::new(
            *CubeDim::new_1d(1),
            ExecutionMode::Unchecked,
            AddressType::U32,
        );
        let mut builder = KernelBuilder::new(settings);
        let ty = {
            let scalar = elem.to_type(builder.scope.ctx());
            match width {
                1 => scalar,
                w => VectorType::get(builder.scope.ctx(), scalar, w).into(),
            }
        };
        let streamed_in = if mark_streaming {
            builder.streaming_buffer(ty)
        } else {
            builder.buffer(ty)
        };
        let regular_in = builder.buffer(ty);
        let out = builder.buffer(ty);

        let zero = builder.scope.const_usize(0);
        let ptr_s = {
            let op = IndexOp::new(builder.scope.ctx_mut(), streamed_in, zero, None);
            builder.scope.register_with_result(&op)
        };
        let ptr_r = {
            let op = IndexOp::new(builder.scope.ctx_mut(), regular_in, zero, None);
            builder.scope.register_with_result(&op)
        };
        let ptr_o = {
            let op = IndexOp::new(builder.scope.ctx_mut(), out, zero, None);
            builder.scope.register_with_result(&op)
        };
        let val_s = {
            let op = LoadOp::new(builder.scope.ctx_mut(), ptr_s);
            builder.scope.register_with_result(&op)
        };
        let val_r = {
            let op = LoadOp::new(builder.scope.ctx_mut(), ptr_r);
            builder.scope.register_with_result(&op)
        };
        let store_target = if write_back_to_input { ptr_s } else { ptr_o };
        let store_s = StoreOp::new(builder.scope.ctx_mut(), store_target, val_s);
        builder.scope.register(&store_s);
        let one = builder.scope.const_usize(1);
        let ptr_o1 = {
            let op = IndexOp::new(builder.scope.ctx_mut(), out, one, None);
            builder.scope.register_with_result(&op)
        };
        let store_r = StoreOp::new(builder.scope.ctx_mut(), ptr_o1, val_r);
        builder.scope.register(&store_r);
        builder.build()
    }

    fn compile_def(def: cubecl_core::prelude::KernelDefinition) -> String {
        CppCompiler::<Cuda>::default()
            .compile(def, &CompilationOptions::default())
            .expect("cuda kernel should compile")
            .source
    }

    #[test]
    fn streaming_global_loads_emit_ld_global_cs_for_supported_widths() {
        use cubecl_core::ir::{ElemType, FloatKind, UIntKind};

        let cases = [
            (
                ElemType::UInt(UIntKind::U8),
                1,
                "cubecl_ldcs_1(",
                "ld.global.cs.u8",
            ),
            (
                ElemType::Float(FloatKind::F16),
                1,
                "cubecl_ldcs_2(",
                "ld.global.cs.b16",
            ),
            (
                ElemType::UInt(UIntKind::U32),
                1,
                "cubecl_ldcs_4(",
                "ld.global.cs.b32",
            ),
            (
                ElemType::UInt(UIntKind::U32),
                2,
                "cubecl_ldcs_8(",
                "ld.global.cs.v2.b32",
            ),
            (
                ElemType::UInt(UIntKind::U32),
                4,
                "cubecl_ldcs_16(",
                "ld.global.cs.v4.b32",
            ),
            (
                ElemType::Float(FloatKind::BF16),
                8,
                "cubecl_ldcs_16(",
                "ld.global.cs.v4.b32",
            ),
        ];
        for (elem, width, call, ptx) in cases {
            let cpp = compile_def(build_streaming_load_kernel(elem, width, true, false));
            assert!(
                cpp.contains(call),
                "expected `{call}` for {elem}x{width}:\n{cpp}"
            );
            assert!(
                cpp.contains(ptx),
                "expected `{ptx}` for {elem}x{width}:\n{cpp}"
            );
            // The non-streaming second input must still load with plain dereference.
            let body = cpp
                .split("__global__")
                .nth(1)
                .expect("kernel body should exist");
            assert_eq!(
                body.matches(call).count(),
                1,
                "only the streaming buffer should use `{call}`:\n{body}"
            );
            assert!(
                body.contains("= *v"),
                "non-streaming buffer should keep plain dereference:\n{body}"
            );
        }
    }

    #[test]
    fn non_streaming_buffer_emits_no_ldcs_helpers() {
        use cubecl_core::ir::{ElemType, UIntKind};

        let plain = compile_def(build_streaming_load_kernel(
            ElemType::UInt(UIntKind::U32),
            4,
            false,
            false,
        ));
        assert!(!plain.contains("cubecl_ldcs"), "{plain}");
        assert!(!plain.contains("ld.global.cs"), "{plain}");
    }

    #[test]
    fn writable_streaming_buffer_emits_no_ldcs_helpers() {
        use cubecl_core::ir::{ElemType, UIntKind};

        let writable = compile_def(build_streaming_load_kernel(
            ElemType::UInt(UIntKind::U32),
            4,
            true,
            true,
        ));
        assert!(!writable.contains("cubecl_ldcs"), "{writable}");
        assert!(!writable.contains("ld.global.cs"), "{writable}");
    }
}
