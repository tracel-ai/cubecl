//! Reference-counted handle deferring `CUmodule` unloading to the owning CUDA device thread.

use crate::compute::module_retirer::ModuleRetirer;
use cudarc::driver::sys::CUmodule;
use std::sync::Arc;

/// Retires its owned `CUmodule` into [`ModuleRetirer`] when the last cache and captured-graph
/// reference drops.
#[derive(Debug)]
pub struct CudaModule {
    module: CUmodule,
    retirer: Arc<ModuleRetirer>,
}

// SAFETY: `CUmodule` is an opaque driver handle whose unloading is deferred through
// `ModuleRetirer` to the owning CUDA device thread rather than performed directly in `Drop`.
unsafe impl Send for CudaModule {}
// SAFETY: Shared references never mutate or dereference `module`.
unsafe impl Sync for CudaModule {}

impl CudaModule {
    /// # Safety
    ///
    /// `module` is a valid, uniquely owned `CUmodule` loaded in the CUDA context drained by
    /// `retirer`, and will not be unloaded elsewhere.
    pub unsafe fn new(module: CUmodule, retirer: Arc<ModuleRetirer>) -> Self {
        Self { module, retirer }
    }
}

impl Drop for CudaModule {
    fn drop(&mut self) {
        // SAFETY: `CudaModule::new` requires `self.module` to be a valid, uniquely owned
        // `CUmodule` loaded in `self.retirer`'s context, and `Drop` runs only after the last
        // cache and captured-graph reference drops so no work after the next context sync can
        // reference it.
        unsafe {
            self.retirer.retire_module(self.module);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::CudaModule;
    use crate::compute::module_retirer::ModuleRetirer;
    use std::sync::Arc;

    #[test]
    fn cuda_module_retires_only_when_last_arc_drops() {
        let retirer = Arc::new(ModuleRetirer::new());
        let raw = std::ptr::without_provenance_mut(0x1000);
        // SAFETY: Test-only sentinel pointer; `retirer` is drained without calling
        // `cuModuleUnload`.
        let module = Arc::new(unsafe { CudaModule::new(raw, Arc::clone(&retirer)) });
        let graph_hold = Arc::clone(&module);

        drop(module);
        assert!(
            !retirer.has_retired(),
            "module should not retire while a captured graph still holds a reference"
        );

        drop(graph_hold);
        assert!(
            retirer.has_retired(),
            "module should retire once the last reference drops"
        );

        let mut drained = Vec::new();
        retirer.drain_into(&mut drained);
        assert_eq!(drained, vec![raw]);
    }
}
