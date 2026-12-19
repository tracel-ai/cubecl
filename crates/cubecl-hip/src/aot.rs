//! Register native kernels produced outside the runtime.

use cubecl_server::compiler::ImageRegistry;
use cubecl_server::kernel::{BufferIOAttr, CubeKernel};

/// A HIP code object with the launch metadata for one kernel specialization.
#[derive(Clone, Debug)]
pub struct NativeImage {
    pub binary: Vec<u8>,
    pub entrypoint_name: String,
    pub shared_mem_bytes: usize,
    pub io: Option<Vec<BufferIOAttr>>,
}

pub(crate) static IMAGES: ImageRegistry<String, NativeImage> = ImageRegistry::new();

impl NativeImage {
    /// Register for the given HIP architecture name before the first launch.
    /// Already loaded modules are unaffected. Other targets use normal compilation.
    ///
    /// # Safety
    /// The caller must trust the machine code and ensure the target, entry point,
    /// argument ABI, buffer access modes and shared memory match this specialization.
    pub unsafe fn register(self, kernel: &dyn CubeKernel, target: String) {
        IMAGES.insert(kernel.id(), target, self);
    }
}
