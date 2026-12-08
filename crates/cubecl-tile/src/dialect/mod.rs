//! The tile ops in the IR, each lowered by every backend's `LowerOpsPass`.

mod copy;
mod dequantize;
mod drain;
mod level;
mod logsumexp;
mod mma;
mod reduce;
mod region;
#[cfg(feature = "sequential-levels")]
mod sequential;

pub use copy::CopyOp;
pub use dequantize::DequantizeOp;
pub use drain::DrainOp;
pub use level::LevelOp;
pub use logsumexp::LogsumexpOp;
pub use mma::MmaOp;
pub use reduce::ReduceOp;

use region::{inline_writes, trace_writes};
