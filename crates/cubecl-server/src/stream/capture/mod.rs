mod allocation_planner;
mod recorder;
mod stream_capture;

pub use allocation_planner::{Divergence, Placement};
pub use cubecl_runtime::server::CaptureEnd;
pub use stream_capture::{StreamCapture, TouchedPage};
