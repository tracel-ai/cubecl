//! RAII handle for a loaded CUDA module whose raw `CUmodule` is retired for deferred unloading
//! once every cache and captured-graph reference drops.

use crate::compute::module_retirer::ModuleRetirer;
use cudarc::driver::sys::CUmodule;
use std::sync::Arc;

/// Owned handle to a loaded `CUmodule` that retires the raw handle into [`ModuleRetirer`] when
/// the last reference (in the kernel cache or any live captured graph) drops.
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
    /// Wraps a loaded `module` so dropping the last reference retires it into `retirer`.
    pub fn new(module: CUmodule, retirer: Arc<ModuleRetirer>) -> Self {
        Self { module, retirer }
    }
}

impl Drop for CudaModule {
    fn drop(&mut self) {
        self.retirer.retire_module(self.module);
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
        let module = Arc::new(CudaModule::new(raw, Arc::clone(&retirer)));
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
