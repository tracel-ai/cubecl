use std::fmt::Debug;
use std::sync::Arc;

use cubecl_server::kernel::CompiledKernel;

use cubecl_llvm::{PlironCompiler, PlironEngine};

/// A compiled cpu kernel.
#[derive(Clone)]
pub struct CpuCompiledKernel {
    pub(crate) mlir: Arc<CompiledKernel<PlironCompiler>>,
}

impl CpuCompiledKernel {
    pub fn new(kernel: Arc<CompiledKernel<PlironCompiler>>) -> Self {
        Self { mlir: kernel }
    }

    /// Compiled JIT engine backing this kernel.
    pub fn pliron_engine(&self) -> PlironEngine {
        self.mlir
            .repr
            .clone()
            .expect("the compiler should refuse a kernel without a representation")
            .expect_jit()
    }
}

impl Debug for CpuCompiledKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpuCompiledKernel")
            .field("entrypoint_name", &self.mlir.entrypoint_name)
            .field("debug_name", &self.mlir.debug_name)
            .finish()
    }
}
