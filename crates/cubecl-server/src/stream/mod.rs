mod capture;
mod execute_scope;
mod factory;
mod memory;
mod pool;
mod pool_tainter;
mod scheduler;
mod tainter_lender;

#[cfg(test)]
mod test_harness;

#[cfg(multi_threading)]
mod event;

pub use capture::{CaptureEnd, Divergence, Placement, StreamCapture, TouchedPage};
pub use execute_scope::{ExecuteScope, ScopedOutcome, WriteScoped};
pub use factory::StreamFactory;
pub use memory::StreamMemory;
pub use scheduler::{
    SchedulerMultiStream, SchedulerMultiStreamOptions, SchedulerRelocation, SchedulerStrategy,
    SchedulerStreamBackend,
};

#[cfg(multi_threading)]
pub use event::{EventStreamBackend, MultiStream, ResolvedStreams};

use pool::StreamPool;
use pool_tainter::PoolTainter;
use tainter_lender::TainterLender;
