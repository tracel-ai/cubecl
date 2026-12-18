use cubecl_core::{
    self as cubecl,
    frontend::barrier::Barrier,
    ir::{
        AddressSpace,
        dialect::barrier::{CommitCopyAsyncOp, CopyAsyncOp},
        prelude::*,
        types::PointerType,
    },
    prelude::*,
};
use pliron::{derive::op_interface_impl, value::Value};

use crate::{
    cuda::{cuda_op, ptx::barrier_native_handle},
    shared::{CppValue, lowering::LowerOp, ty::is_global_streaming_readonly},
    target::Cuda,
};

#[cube]
pub fn commit_copy_async(bar: &Barrier) {
    let bar_handle = barrier_native_handle(bar);
    gpu_asm!("cp.async.mbarrier.arrive.shared::cta.b64 [{}];", mem_inout(_) bar_handle, options(explicit_mem));
}

/// Whether `op` reads from a read-only non-peer streaming global binding, which uses an
/// `L2::evict_first` cache policy hint on `cp.async`.
fn is_streaming_copy_async(ctx: &Context, op: &CopyAsyncOp) -> bool {
    let src = op.source(ctx);
    let src_ty = src.get_type(ctx).deref(ctx);
    let Some(PointerType {
        address_space: AddressSpace::Global(idx),
        ..
    }) = src_ty.downcast_ref::<PointerType>()
    else {
        return false;
    };
    is_global_streaming_readonly(ctx, *idx)
}

/// Format a CUDA inline-PTX `cp.async` statement for `op`, adding an `L2::evict_first` cache
/// policy when `op` streams from a read-only streaming global binding.
fn emit_copy_async(ctx: &Context, op: &CopyAsyncOp) -> String {
    let copy_size = op.copy_length(ctx).0;
    let cache = if copy_size == 16 { "cg" } else { "ca" };
    let dst = op.destination(ctx).name(ctx);
    let src = op.source(ctx).name(ctx);
    let checked = op.checked(ctx).0;
    let streaming = is_streaming_copy_async(ctx, op);
    match (checked, streaming) {
        (false, false) => {
            format!(
                r#"asm volatile("cp.async.{cache}.shared::cta.global [%0], [%1], {copy_size}, {copy_size};" : : "r"(static_cast<uint32_t>(__cvta_generic_to_shared({dst}))), "l"({src}) : "memory");"#
            ) + "\n"
        }
        (true, false) => {
            let len = op.source_length(ctx).name(ctx);
            format!(
                r#"asm volatile("cp.async.{cache}.shared::cta.global [%0], [%1], {copy_size}, %2;" : : "r"(static_cast<uint32_t>(__cvta_generic_to_shared({dst}))), "l"({src}), "r"(static_cast<uint32_t>({len})) : "memory");"#
            ) + "\n"
        }
        (false, true) => format!(
            "#if __CUDACC_VER_MAJOR__ > 11 || (__CUDACC_VER_MAJOR__ == 11 && __CUDACC_VER_MINOR__ >= 4)\n\
             {{ uint64_t policy; asm(\"createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\" : \"=l\"(policy)); asm volatile(\"cp.async.{cache}.shared::cta.global.L2::cache_hint [%0], [%1], {copy_size}, %2;\" : : \"r\"(static_cast<uint32_t>(__cvta_generic_to_shared({dst}))), \"l\"({src}), \"l\"(policy) : \"memory\"); }}\n\
             #else\n\
             asm volatile(\"cp.async.{cache}.shared::cta.global [%0], [%1], {copy_size}, {copy_size};\" : : \"r\"(static_cast<uint32_t>(__cvta_generic_to_shared({dst}))), \"l\"({src}) : \"memory\");\n\
             #endif\n"
        ),
        (true, true) => {
            let len = op.source_length(ctx).name(ctx);
            format!(
                "#if __CUDACC_VER_MAJOR__ > 11 || (__CUDACC_VER_MAJOR__ == 11 && __CUDACC_VER_MINOR__ >= 4)\n\
                 {{ uint64_t policy; asm(\"createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\" : \"=l\"(policy)); asm volatile(\"cp.async.{cache}.shared::cta.global.L2::cache_hint [%0], [%1], {copy_size}, %2, %3;\" : : \"r\"(static_cast<uint32_t>(__cvta_generic_to_shared({dst}))), \"l\"({src}), \"r\"(static_cast<uint32_t>({len})), \"l\"(policy) : \"memory\"); }}\n\
                 #else\n\
                 asm volatile(\"cp.async.{cache}.shared::cta.global [%0], [%1], {copy_size}, %2;\" : : \"r\"(static_cast<uint32_t>(__cvta_generic_to_shared({dst}))), \"l\"({src}), \"r\"(static_cast<uint32_t>({len})) : \"memory\");\n\
                 #endif\n"
            )
        }
    }
}

cuda_op!(CopyAsyncOp, |op, ctx| emit_copy_async(ctx, op));

#[op_interface_impl]
impl LowerOp<Cuda> for CommitCopyAsyncOp {
    fn lower(&self, scope: &Scope) -> Vec<Value> {
        let bar = self.barrier(scope.ctx()).into();
        commit_copy_async::expand(scope, &bar);
        vec![]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::{CompilationOptions, CppCompiler};
    use cubecl_core::{
        compute::KernelBuilder,
        ir::{
            AddressType, ElemType, UIntKind,
            dialect::memory::{IndexOp, LoadOp, StoreOp},
            settings::{Dim3, ExecutionMode, KernelSettings},
            types::{ArrayType, VectorType},
        },
    };
    use cubecl_runtime::compiler::Compiler;

    fn build_copy_async_kernel(
        copy_bytes: usize,
        checked: bool,
        streaming: bool,
        write_src: bool,
    ) -> cubecl_core::prelude::KernelDefinition {
        let mut settings =
            KernelSettings::new(Dim3::new_1d(32), ExecutionMode::Unchecked, AddressType::U32);
        settings.kernel_name = "copy_async_test".to_string();
        let mut builder = KernelBuilder::new(settings);
        let u32_ty = ElemType::UInt(UIntKind::U32).to_type(builder.scope.ctx());
        let width = copy_bytes / 4;
        let ty = match width {
            1 => u32_ty,
            w => VectorType::get(builder.scope.ctx(), u32_ty, w).into(),
        };
        let src = if streaming {
            builder.streaming_buffer(ty)
        } else {
            builder.buffer(ty)
        };
        let out = builder.buffer(ty);
        let smem_ty = ArrayType::get(builder.scope.ctx(), ty, 4);
        let smem = builder.scope.create_shared(smem_ty, Some(16));
        let zero = builder.scope.const_usize(0);
        let src_ptr = {
            let op = IndexOp::new(builder.scope.ctx_mut(), src, zero, None);
            builder.scope.register_with_result(&op)
        };
        let smem_ptr = {
            let op = IndexOp::new(builder.scope.ctx_mut(), smem, zero, None);
            builder.scope.register_with_result(&op)
        };
        let src_len = builder.scope.const_usize(copy_bytes);
        let copy = CopyAsyncOp::new(
            builder.scope.ctx_mut(),
            src_ptr,
            smem_ptr,
            src_len,
            copy_bytes,
            checked,
        );
        builder.scope.register(&copy);

        // Read back from shared memory so DCE keeps the shared buffer and copy.
        let val = {
            let op = LoadOp::new(builder.scope.ctx_mut(), smem_ptr);
            builder.scope.register_with_result(&op)
        };
        let out_ptr = {
            let op = IndexOp::new(builder.scope.ctx_mut(), out, zero, None);
            builder.scope.register_with_result(&op)
        };
        let store_out = StoreOp::new(builder.scope.ctx_mut(), out_ptr, val);
        builder.scope.register(&store_out);
        if write_src {
            let store_src = StoreOp::new(builder.scope.ctx_mut(), src_ptr, val);
            builder.scope.register(&store_src);
        }
        builder.build()
    }

    fn compile_cuda(def: cubecl_core::prelude::KernelDefinition) -> String {
        CppCompiler::<Cuda>::default()
            .compile(def, &CompilationOptions::default())
            .expect("cuda kernel should compile")
            .source
    }

    #[test]
    fn non_streaming_copy_async_emits_unchanged_ptx() {
        for (bytes, cache) in [(16, "cg"), (8, "ca"), (4, "ca")] {
            let unchecked = compile_cuda(build_copy_async_kernel(bytes, false, false, false));
            assert!(
                unchecked.contains(&format!(
                    "cp.async.{cache}.shared::cta.global [%0], [%1], {bytes}, {bytes};"
                )),
                "{unchecked}"
            );
            assert!(!unchecked.contains("createpolicy"), "{unchecked}");
            assert!(!unchecked.contains("L2::cache_hint"), "{unchecked}");

            let checked = compile_cuda(build_copy_async_kernel(bytes, true, false, false));
            assert!(
                checked.contains(&format!(
                    "cp.async.{cache}.shared::cta.global [%0], [%1], {bytes}, %2;"
                )),
                "{checked}"
            );
            assert!(!checked.contains("createpolicy"), "{checked}");
            assert!(!checked.contains("L2::cache_hint"), "{checked}");
        }
    }

    #[test]
    fn streaming_copy_async_emits_l2_evict_first_cache_hint() {
        for (bytes, cache) in [(16, "cg"), (8, "ca"), (4, "ca")] {
            let unchecked = compile_cuda(build_copy_async_kernel(bytes, false, true, false));
            assert!(
                unchecked.contains("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;"),
                "{unchecked}"
            );
            assert!(
                unchecked.contains(&format!(
                    "cp.async.{cache}.shared::cta.global.L2::cache_hint [%0], [%1], {bytes}, %2;"
                )),
                "{unchecked}"
            );

            let checked = compile_cuda(build_copy_async_kernel(bytes, true, true, false));
            assert!(
                checked.contains("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;"),
                "{checked}"
            );
            assert!(
                checked.contains(&format!(
                    "cp.async.{cache}.shared::cta.global.L2::cache_hint [%0], [%1], {bytes}, %2, %3;"
                )),
                "{checked}"
            );
        }
    }

    #[test]
    fn writable_streaming_copy_async_omits_cache_hint() {
        let writable = compile_cuda(build_copy_async_kernel(16, false, true, true));
        assert!(!writable.contains("createpolicy"), "{writable}");
        assert!(!writable.contains("L2::cache_hint"), "{writable}");
        assert!(
            writable.contains("cp.async.cg.shared::cta.global [%0], [%1], 16, 16;"),
            "{writable}"
        );
    }
}
