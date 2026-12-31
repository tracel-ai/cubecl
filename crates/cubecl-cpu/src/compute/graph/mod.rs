//! Software graph capture and replay for the CPU runtime.

mod keeper;
mod recorder;
mod scratch;
mod types;

pub use keeper::GraphKeeper;
pub use recorder::GraphRecorder;
pub use scratch::{SharedScratch, cube_region_stride, fill_shared_memory_ptrs};
pub use types::{
    CUBE_COUNT_BYTES, CpuGraph, PendingRecordedKernel, RecordedCount, ReplayKernel, ReplayTask,
    SharedScratchLayout, decode_cube_count,
};
