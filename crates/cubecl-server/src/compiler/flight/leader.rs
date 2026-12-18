//! Leader handle owning one claimed in-flight kernel compilation.

use crate::server::LaunchError;

#[cfg(multi_threading)]
use alloc::boxed::Box;
#[cfg(multi_threading)]
use alloc::sync::Arc;

#[cfg(multi_threading)]
use super::slot::{FlightKey, FlightSlot, FlightTable};

/// Handle held by the loader that claimed compilation of a kernel.
///
/// Publishes the compiled artifact or error as soon as compilation finishes so waiting peers wake
/// immediately, while keeping the entry registered until this handle drops (after the leader has
/// stored the artifact in the compilation store). Dropping without publishing marks the flight
/// abandoned so waiting peers compile locally instead of hanging.
pub struct FlightLeader {
    #[cfg(multi_threading)]
    table: Arc<FlightTable>,
    #[cfg(multi_threading)]
    key: FlightKey,
    #[cfg(multi_threading)]
    slot: Arc<FlightSlot>,
    #[cfg(multi_threading)]
    published: bool,
    #[cfg(multi_threading)]
    retired: bool,
}

#[cfg(multi_threading)]
impl FlightLeader {
    pub fn new(table: Arc<FlightTable>, key: FlightKey, slot: Arc<FlightSlot>) -> Self {
        Self {
            table,
            key,
            slot,
            published: false,
            retired: false,
        }
    }

    /// Publishes a shareable artifact to waiting followers while keeping the slot active until
    /// drop.
    pub fn publish_artifact<A: Send + 'static>(&mut self, artifact: A) {
        self.publish_boxed(Box::new(artifact));
    }

    /// Publishes a compilation failure to waiting followers while keeping the slot active until
    /// drop.
    pub fn publish_failure(&mut self, error: LaunchError) {
        self.publish_error(error);
    }

    /// Abandons sharing and retires this slot immediately so followers fall back to local
    /// compilation.
    pub fn abandon(&mut self) {
        self.abandon_slot();
    }
}

#[cfg(not(multi_threading))]
impl FlightLeader {
    /// Creates a no-op leader handle for single-threaded targets.
    pub fn new() -> Self {
        Self {}
    }

    /// No-op on single-threaded targets.
    pub fn publish_artifact<A: Send + 'static>(&mut self, artifact: A) {
        let _ = artifact;
    }

    /// No-op on single-threaded targets.
    pub fn publish_failure(&mut self, error: LaunchError) {
        let _ = error;
    }

    /// No-op on single-threaded targets.
    pub fn abandon(&mut self) {}
}

#[cfg(multi_threading)]
impl FlightLeader {
    fn publish_boxed(&mut self, artifact: Box<dyn core::any::Any + Send>) {
        self.published = true;
        self.slot.publish_ready(artifact);
    }

    fn publish_error(&mut self, error: LaunchError) {
        self.published = true;
        self.slot.publish_failed(error);
    }

    fn abandon_slot(&mut self) {
        self.retire_entry();
        self.slot.publish_abandoned();
    }

    fn retire_entry(&mut self) {
        if self.retired {
            return;
        }
        self.retired = true;
        self.table.retire(&self.key, &self.slot);
    }
}

#[cfg(multi_threading)]
impl Drop for FlightLeader {
    fn drop(&mut self) {
        self.retire_entry();
        if !self.published {
            self.slot.publish_abandoned();
        }
    }
}
