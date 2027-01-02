//! Per-stream retainer holding loaded CUDA modules referenced by an active graph capture.

use crate::compute::cuda_module::CudaModule;
use std::sync::Arc;

/// Deduplicates and holds [`CudaModule`] references launched during an active stream capture
/// until capture ends and transfers ownership to the server's graph table.
#[derive(Debug, Default)]
pub struct CapturingModuleRetainer {
    /// Arrival Usage: pushed on launch during capture and drained in place when capture ends;
    /// Membership Usage: deduplicated via [`Arc::ptr_eq`] on [`retain`](Self::retain).
    modules: Vec<Arc<CudaModule>>,
}

impl CapturingModuleRetainer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Retains `module` when no pointer-equal reference is already held.
    pub fn retain(&mut self, module: &Arc<CudaModule>) {
        if self.modules.iter().any(|held| Arc::ptr_eq(held, module)) {
            return;
        }
        self.modules.push(Arc::clone(module));
    }

    /// Moves every retained module out of this retainer in place.
    pub fn drain(&mut self) -> Box<[Arc<CudaModule>]> {
        self.modules.drain(..).collect()
    }

    /// Drops every retained module reference in place.
    pub fn clear(&mut self) {
        self.modules.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::CapturingModuleRetainer;
    use crate::compute::cuda_module::CudaModule;
    use crate::compute::module_retirer::ModuleRetirer;
    use std::sync::Arc;

    fn test_module(addr: usize, retirer: &Arc<ModuleRetirer>) -> Arc<CudaModule> {
        let raw = std::ptr::without_provenance_mut(addr);
        // SAFETY: Test-only sentinel pointer; `retirer` is never passed to `cuModuleUnload`.
        Arc::new(unsafe { CudaModule::new(raw, Arc::clone(retirer)) })
    }

    #[test]
    fn retain_and_drain_returns_distinct_modules_and_empties_retainer() {
        let retirer = Arc::new(ModuleRetirer::new());
        let first = test_module(0x1000, &retirer);
        let second = test_module(0x2000, &retirer);

        let mut retainer = CapturingModuleRetainer::new();
        retainer.retain(&first);
        retainer.retain(&second);

        let drained = retainer.drain();
        assert_eq!(drained.len(), 2);
        assert!(Arc::ptr_eq(&drained[0], &first));
        assert!(Arc::ptr_eq(&drained[1], &second));
        assert!(retainer.drain().is_empty());
    }

    #[test]
    fn retain_deduplicates_pointer_equal_module_references() {
        let retirer = Arc::new(ModuleRetirer::new());
        let module = test_module(0x3000, &retirer);

        let mut retainer = CapturingModuleRetainer::new();
        retainer.retain(&module);
        retainer.retain(&module);

        let drained = retainer.drain();
        assert_eq!(drained.len(), 1);
        assert!(Arc::ptr_eq(&drained[0], &module));
    }

    #[test]
    fn clear_drops_retained_modules() {
        let retirer = Arc::new(ModuleRetirer::new());
        let module = test_module(0x4000, &retirer);

        let mut retainer = CapturingModuleRetainer::new();
        retainer.retain(&module);
        drop(module);
        assert!(
            !retirer.has_retired(),
            "retainer should keep module alive before clear"
        );

        retainer.clear();
        assert!(
            retirer.has_retired(),
            "clear should drop the last retained reference and retire the module"
        );
    }
}
