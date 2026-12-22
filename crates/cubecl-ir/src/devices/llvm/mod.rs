//! What the LLVM backend lowers: the filter narrowing a device's properties to it, and the
//! instruction forms its lowering and that filter both read.

mod filter;
#[cfg(feature = "amd")]
pub mod instruction;
#[cfg(feature = "amd")]
mod matrix;
#[cfg(feature = "amd")]
mod mfma;
#[cfg(feature = "amd")]
mod quantized;
#[cfg(feature = "amd")]
mod wmma;

pub(super) use filter::GpuTarget;
#[cfg(feature = "amd")]
pub use matrix::*;
#[cfg(feature = "amd")]
pub use mfma::*;
#[cfg(feature = "amd")]
pub use quantized::*;
#[cfg(feature = "amd")]
pub use wmma::*;
