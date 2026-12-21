#![cfg(not(target_family = "wasm"))]

//! Validates deferred cross-stream batch JIT compilation on the wgpu runtime.

cubecl_core::testgen_lazy_compile!(cubecl_wgpu::WgpuRuntime);
