//! AMDGPU target.

pub mod abi;
pub mod builtins;
pub mod code_object;
pub(crate) mod codegen;
pub mod device_libs;
pub(crate) mod fp8;
mod fragment;
pub mod intrinsic;
pub(crate) mod lld;
pub mod matrix;
pub mod mfma;
pub(crate) mod native_decode;
pub mod ocml;
#[cfg(test)]
mod offline_tests;
pub mod plane;
pub mod printf;
pub mod synchronization;
