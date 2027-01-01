//! Cross-thread queue of retired CUDA module handles awaiting context synchronization and
//! `cuModuleUnload` on the owning device thread.

use cudarc::driver::sys::CUmodule;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};

/// Retires loaded CUDA module handles from any thread and drains them in place on the owning
/// device thread once context synchronization completes.
#[derive(Debug, Default)]
pub struct ModuleRetirer {
    has_retired: AtomicBool,
    /// Retired raw `CUmodule` handles awaiting `cuModuleUnload`. Arrival Usage: pushed on module
    /// drop, drained in place on device-thread sync.
    modules: Mutex<Vec<CUmodule>>,
}

// SAFETY: `CUmodule` is an opaque driver handle; `ModuleRetirer` only stores and drains handles
// under `Mutex` so the owning device thread can unload them after synchronizing the context.
unsafe impl Send for ModuleRetirer {}
// SAFETY: Shared references only mutate `modules` through `Mutex` and `has_retired` atomically.
unsafe impl Sync for ModuleRetirer {}

impl ModuleRetirer {
    /// Creates an empty retirement queue.
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether at least one `CUmodule` is awaiting unload.
    #[inline]
    pub fn has_retired(&self) -> bool {
        self.has_retired.load(Ordering::Acquire)
    }

    /// Records `module` to be unloaded on the device thread once no stream work or captured graph
    /// references it.
    pub fn retire_module(&self, module: CUmodule) {
        let mut modules = self.modules.lock().unwrap_or_else(PoisonError::into_inner);
        modules.push(module);
        self.has_retired.store(true, Ordering::Release);
    }

    /// Moves every currently retired `CUmodule` handle into `out`, emptying the queue in place.
    pub fn drain_into(&self, out: &mut Vec<CUmodule>) {
        let mut modules = self.modules.lock().unwrap_or_else(PoisonError::into_inner);
        self.has_retired.store(false, Ordering::Release);
        out.extend(modules.drain(..));
    }

    /// Discards every queued `CUmodule` handle in place without unloading, used when the CUDA
    /// context is poisoned and driver calls can no longer succeed.
    pub fn discard_all(&self) {
        let mut modules = self.modules.lock().unwrap_or_else(PoisonError::into_inner);
        self.has_retired.store(false, Ordering::Release);
        modules.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::ModuleRetirer;

    #[test]
    fn drain_into_moves_handles_and_clears_retired_flag() {
        let retirer = ModuleRetirer::new();
        assert!(!retirer.has_retired());

        let raw = std::ptr::without_provenance_mut(0x2000);
        retirer.retire_module(raw);
        assert!(retirer.has_retired());

        let mut drained = Vec::new();
        retirer.drain_into(&mut drained);
        assert_eq!(drained, vec![raw]);
        assert!(!retirer.has_retired());
    }

    #[test]
    fn discard_all_clears_queued_handles_and_flag() {
        let retirer = ModuleRetirer::new();
        retirer.retire_module(std::ptr::without_provenance_mut(0x3000));
        assert!(retirer.has_retired());

        retirer.discard_all();
        assert!(!retirer.has_retired());

        let mut drained = Vec::new();
        retirer.drain_into(&mut drained);
        assert!(drained.is_empty());
    }
}
