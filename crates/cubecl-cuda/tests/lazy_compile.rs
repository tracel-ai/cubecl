//! Validates deferred cross-stream batch JIT compilation on the CUDA runtime.

cubecl_core::testgen_lazy_compile!(cubecl_cuda::CudaRuntime);
cubecl_core::testgen_lazy_compile_dynamic_count!(cubecl_cuda::CudaRuntime);
