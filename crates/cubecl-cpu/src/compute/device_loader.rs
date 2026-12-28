//! Device-thread loading strategy for compiled CPU kernels.

use std::sync::Arc;

use cubecl_server::compiler::{ArtifactId, CompilationError, DeviceLoader, DirectPreparation};

use super::cpu_kernel::CpuCompiledKernel;
use super::kernel_compiler::{BufferAlignment, CpuArtifact, CpuArtifactCompiler};

/// Zero-sized device loader handing compiled CPU artifacts into dispatchable handles.
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuDeviceLoader;

impl CpuDeviceLoader {
    /// Creates a new CPU device loader.
    pub fn new() -> Self {
        Self
    }
}

impl DeviceLoader for CpuDeviceLoader {
    type Compiler = CpuArtifactCompiler;
    type Preparer = DirectPreparation<BufferAlignment, CpuArtifact>;
    type Loaded = CpuCompiledKernel;

    fn load(
        &mut self,
        _id: &ArtifactId<BufferAlignment>,
        _prepared: (),
        artifact: &CpuArtifact,
    ) -> Result<CpuCompiledKernel, CompilationError> {
        Ok(CpuCompiledKernel::new(Arc::clone(&artifact.kernel)))
    }
}
