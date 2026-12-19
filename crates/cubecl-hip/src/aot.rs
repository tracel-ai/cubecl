//! Register native kernels produced outside the runtime.

use cubecl_core::prelude::KernelId;
use cubecl_server::kernel::{BufferIOAttr, CubeKernel};
use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

/// A HIP code object with the launch metadata for one kernel specialization.
#[derive(Clone, Debug)]
pub struct NativeImage {
    pub binary: Vec<u8>,
    pub entrypoint_name: String,
    pub shared_mem_bytes: usize,
    pub io: Option<Vec<BufferIOAttr>>,
}

type Registry = HashMap<(KernelId, String), NativeImage>;
static IMAGES: OnceLock<RwLock<Registry>> = OnceLock::new();

impl NativeImage {
    /// Register for the given HIP architecture name before the first launch.
    /// Already loaded modules are unaffected. Other targets use normal compilation.
    ///
    /// # Safety
    /// The caller must trust the machine code and ensure the target, entry point,
    /// argument ABI, buffer access modes and shared memory match this specialization.
    pub unsafe fn register(self, kernel: &dyn CubeKernel, target: String) {
        IMAGES
            .get_or_init(Default::default)
            .write()
            .unwrap()
            .insert((kernel.id(), target), self);
    }
}

pub(crate) fn lookup(id: &KernelId, target: String) -> Option<NativeImage> {
    IMAGES
        .get()?
        .read()
        .unwrap()
        .get(&(id.clone(), target))
        .cloned()
}

#[cfg(test)]
mod tests {
    use crate::aot::{IMAGES, NativeImage, lookup};
    use cubecl_core::ir::settings::DebugInfo;
    use cubecl_core::runtime_tests::offline::{nested_calls_kernel, offline_device_properties};
    use cubecl_server::kernel::KernelMetadata;

    #[test]
    fn lookup_is_scoped_to_target() {
        let kernel = nested_calls_kernel(offline_device_properties(32).into(), DebugInfo::None);
        let key = (kernel.id(), "gfx1100".into());
        let image = NativeImage {
            binary: vec![],
            entrypoint_name: "test".into(),
            shared_mem_bytes: 0,
            io: None,
        };
        let images = IMAGES.get_or_init(Default::default);
        images.write().unwrap().insert(key.clone(), image);
        assert!(lookup(&kernel.id(), "gfx1100".into()).is_some());
        assert!(lookup(&kernel.id(), "gfx1101".into()).is_none());
        images.write().unwrap().remove(&key);
    }
}
