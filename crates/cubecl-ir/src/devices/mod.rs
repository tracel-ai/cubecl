//! What a card offers the kernels compiled for it, computed from what its driver reports, with no
//! driver call.

mod codegen;

pub use codegen::*;

#[cfg(feature = "nvidia")]
pub mod cuda;
#[cfg(feature = "amd")]
pub mod hip;
#[cfg(feature = "amd")]
mod hip_matrix;
#[cfg(any(feature = "amd", feature = "nvidia"))]
pub mod llvm;
#[cfg(feature = "apple")]
pub mod metal;
