//! What the LLVM backend declares it lowers, and the instruction forms that declaration and the
//! lowering both read.

#[cfg(feature = "amd")]
pub mod instruction;
#[cfg(feature = "amd")]
mod matrix;
#[cfg(feature = "amd")]
mod mfma;
#[cfg(feature = "amd")]
mod quantized;
mod support;
#[cfg(feature = "amd")]
mod wmma;

#[cfg(feature = "amd")]
pub use matrix::*;
#[cfg(feature = "amd")]
pub use mfma::*;
#[cfg(feature = "amd")]
pub use quantized::*;
pub(super) use support::GpuTarget;
#[cfg(feature = "amd")]
pub use wmma::*;
