//! What a card offers the kernels compiled for it, computed from what its driver reports, with no
//! driver call.
//!
//! What is offered is a promise each backend makes before it compiles anything: a consumer picks
//! its kernels off it. It is declared here and kept by the backend, so a feature is added here
//! together with the code that lowers it.

mod codegen;

pub use codegen::*;

#[cfg(all(feature = "amd", feature = "nvidia", feature = "apple"))]
pub mod card;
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
