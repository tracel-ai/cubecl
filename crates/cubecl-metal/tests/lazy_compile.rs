#![cfg(target_vendor = "apple")]

//! Validates deferred cross-stream batch JIT compilation on the Metal runtime.

cubecl_core::testgen_lazy_compile!(cubecl_metal::MetalRuntime);
cubecl_core::testgen_lazy_compile_dynamic_count!(cubecl_metal::MetalRuntime);
