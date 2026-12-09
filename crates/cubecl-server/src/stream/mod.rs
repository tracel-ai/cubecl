mod capture;
mod execute_scope;
mod factory;
mod failure_store;
mod failures;
mod memory;
mod pool;
mod scheduler;

#[cfg(multi_threading)]
mod event;

pub use capture::{
    CaptureEnd, Divergence, Placement, PlannedAllocation, StreamCapture, TouchedPage,
};
pub use execute_scope::{ExecuteScope, ScopedOutcome, WriteScoped, failed_writing};
pub use factory::StreamFactory;
pub use failure_store::{FailureStore, ReadFailure};
pub use failures::Failures;
pub use memory::StreamMemory;
pub use pool::StreamPool;
pub use scheduler::{
    SchedulerMultiStream, SchedulerMultiStreamOptions, SchedulerRelocation, SchedulerStrategy,
    SchedulerStreamBackend,
};

#[cfg(multi_threading)]
pub use event::{EventStreamBackend, GcTask, MultiStream, ResolvedStreams};
