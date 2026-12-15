//! Validates deferred cross-stream batch JIT compilation on the CPU runtime.

cubecl_core::testgen_lazy_compile!(cubecl_cpu::CpuRuntime);
cubecl_core::testgen_lazy_compile_dynamic_count!(cubecl_cpu::CpuRuntime);
