//! Register compiled Metal libraries without invoking the MSL source compiler.

use cubecl_server::compiler::ImageRegistry;
use cubecl_server::kernel::{BufferIOAttr, CubeKernel};
use std::sync::Arc;

/// A metallib with one kernel's entry point and buffer access modes.
pub struct NativeImage {
    pub binary: Vec<u8>,
    pub entrypoint_name: String,
    pub io: Option<Vec<BufferIOAttr>>,
}

pub(crate) static IMAGES: ImageRegistry<String, Arc<NativeImage>> = ImageRegistry::new();

impl NativeImage {
    /// Register before launch for the exact Metal device name.
    ///
    /// # Safety
    /// The metallib must be trusted and compiled for this kernel, target,
    /// argument ABI, threadgroup size and buffer access modes.
    pub unsafe fn register(self, kernel: &dyn CubeKernel, device_name: String) {
        IMAGES.insert(kernel.id(), device_name, Arc::new(self));
    }
}
