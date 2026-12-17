//! Where a stage keeps each line of a block row ([`RowArrangement`]), swizzled or not.

pub(crate) mod base;
pub(crate) mod stage_order;
pub(crate) mod swizzle;

pub(crate) use base::LineBytes;
pub use base::RowChunks;
pub use stage_order::StageOrder;
pub(crate) use swizzle::ChunkSwizzle;
