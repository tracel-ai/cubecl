#![cfg(any(target_os = "linux", target_os = "windows"))]

//! Validates deferred cross-stream batch JIT compilation on the HIP runtime.

cubecl_core::testgen_lazy_compile!(cubecl_hip::HipRuntime);
cubecl_core::testgen_lazy_compile_dynamic_count!(cubecl_hip::HipRuntime);
