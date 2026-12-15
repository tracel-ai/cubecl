//! Cross-stream deferred batch JIT compilation for compute servers.
//!
//! Launches issued for the work whose kernels are not loaded wait together across streams so
//! their kernels compile in one parallel batch before the launches run and parked reads or syncs
//! are answered in arrival order.

mod deferred_launches;
#[cfg(multi_threading)]
mod deferrer;
mod runner;
#[cfg(multi_threading)]
mod shared_kernel;
#[cfg(multi_threading)]
mod types;

pub use deferred_launches::DeferredLaunches;
pub use runner::DeferredRunner;

#[cfg(multi_threading)]
use deferrer::LaunchDeferrer;
#[cfg(multi_threading)]
use shared_kernel::SharedKernel;
#[cfg(multi_threading)]
use types::{
    Backlog, MAX_PENDING_LAUNCH_COUNT, PARK_DELAY, ParkedWait, ParkedWaiter, PendingLaunch,
    Resolution,
};
