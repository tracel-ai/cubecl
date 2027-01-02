//! Deferred retirement queue for unloading `CUmodule` handles on the owning CUDA device thread.

use cudarc::driver::sys::CUmodule;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};

/// Collects retired `CUmodule` handles from any thread for batch unloading after context
/// synchronization.
#[derive(Debug, Default)]
pub struct ModuleRetirer {
    has_retired: AtomicBool,
    /// Arrival Usage: pushed on module retirement, drained in place on device-thread sync.
    modules: Mutex<Vec<CUmodule>>,
}

// SAFETY: `CUmodule` is an opaque driver handle; `ModuleRetirer` only stores and drains handles
// under `Mutex` so the owning device thread can unload them after synchronizing the context.
unsafe impl Send for ModuleRetirer {}
// SAFETY: Shared references only mutate `modules` through `Mutex` and `has_retired` atomically.
unsafe impl Sync for ModuleRetirer {}

impl ModuleRetirer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Lock-free atomic check pairing with [`retire_module`](Self::retire_module).
    #[inline]
    pub fn has_retired(&self) -> bool {
        self.has_retired.load(Ordering::Acquire)
    }

    /// Enqueues `module` for deferred `cuModuleUnload` on the owning device thread.
    ///
    /// # Safety
    ///
    /// `module` is a valid, uniquely owned `CUmodule` loaded in the owning CUDA context, and no
    /// stream work or captured graph will reference it after the next context synchronization.
    pub unsafe fn retire_module(&self, module: CUmodule) {
        let mut modules = self.modules.lock().unwrap_or_else(PoisonError::into_inner);
        modules.push(module);
        self.has_retired.store(true, Ordering::Release);
    }

    /// Clears the retired flag and appends all queued handles to `out`, emptying the queue in
    /// place.
    pub fn drain_into(&self, out: &mut Vec<CUmodule>) {
        let mut modules = self.modules.lock().unwrap_or_else(PoisonError::into_inner);
        self.has_retired.store(false, Ordering::Release);
        out.extend(modules.drain(..));
    }

    /// Clears the retired flag and drops queued handles without unloading, for poisoned contexts.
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
        // SAFETY: Test-only sentinel pointer; never passed to `cuModuleUnload`.
        unsafe {
            retirer.retire_module(raw);
        }
        assert!(retirer.has_retired());

        let mut drained = Vec::new();
        retirer.drain_into(&mut drained);
        assert_eq!(drained, vec![raw]);
        assert!(!retirer.has_retired());
    }

    #[test]
    fn discard_all_clears_queued_handles_and_flag() {
        let retirer = ModuleRetirer::new();
        // SAFETY: Test-only sentinel pointer; never passed to `cuModuleUnload`.
        unsafe {
            retirer.retire_module(std::ptr::without_provenance_mut(0x3000));
        }
        assert!(retirer.has_retired());

        retirer.discard_all();
        assert!(!retirer.has_retired());

        let mut drained = Vec::new();
        retirer.drain_into(&mut drained);
        assert!(drained.is_empty());
    }
}
