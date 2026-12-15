//! Cross-stream deferred batch JIT compilation for compute servers.
//!
//! [`DeferredServer`] wraps an eager [`DeferredRunner`] so launches issued for work whose kernels
//! are not loaded wait together across streams and compile in one parallel batch before launches
//! run and parked reads or syncs are answered in arrival order.

mod deferred_server;
#[cfg(multi_threading)]
mod deferrer;
#[cfg(test)]
mod fake_runner;
mod runner;
#[cfg(multi_threading)]
mod shared_kernel;
#[cfg(all(test, multi_threading))]
mod tests;
#[cfg(multi_threading)]
mod types;
#[cfg(multi_threading)]
mod waker;

pub use deferred_server::DeferredServer;
pub use runner::{DeferredRunner, LoadedOf};

#[cfg(multi_threading)]
use deferrer::LaunchDeferrer;
#[cfg(multi_threading)]
use shared_kernel::SharedKernel;
#[cfg(multi_threading)]
use types::{
    Backlog, MAX_PENDING_LAUNCH_COUNT, PARK_DELAY, ParkedWait, ParkedWaiter, PendingLaunch,
};
#[cfg(multi_threading)]
use waker::RunnerWaker;
