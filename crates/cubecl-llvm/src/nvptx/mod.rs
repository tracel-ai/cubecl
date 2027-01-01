//! NVPTX target.

pub mod abi;
pub(crate) mod address;
pub(crate) mod approximate;
pub mod barrier;
pub mod builtins;
pub(crate) mod codegen;
pub(crate) mod inline_asm;
pub mod libdevice;
pub mod matrix;
pub(crate) mod native_decode;
#[cfg(test)]
mod offline_tests;
pub mod plane;
pub mod printf;
pub mod ptx_version;
pub(crate) mod registers;
pub mod synchronization;
pub(crate) mod tensor_map;
pub mod tma;
pub mod wgmma;
