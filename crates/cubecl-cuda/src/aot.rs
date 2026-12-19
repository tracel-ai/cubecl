use cubecl_common::backtrace::BackTrace;
use cubecl_core::prelude::*;
use cubecl_cpp::cuda::arch::CudaArchitecture;
use cubecl_cpp::shared::CompilationOptions;
use cubecl_runtime::{
    compiler::{CompilationError, CubeTask},
    kernel::KernelTask,
};
use std::{
    collections::HashMap,
    sync::{LazyLock, RwLock},
};

/// Device module and launch metadata. Target is a CUDA capability such as "80".
#[derive(Clone, Debug)]
pub struct KernelImage<B> {
    pub target: String,
    pub entrypoint: String,
    pub cube_dim: CubeDim,
    pub shared_mem_bytes: usize,
    pub bytes: B,
}
type Embedded = KernelImage<&'static [u8]>;
static IMAGES: LazyLock<RwLock<HashMap<KernelId, Embedded>>> = LazyLock::new(Default::default);
pub(crate) fn lookup(id: &KernelId) -> Option<Embedded> {
    IMAGES.read().unwrap().get(id).cloned()
}
fn invalid_target() -> CompilationError {
    CompilationError::Generic {
        reason: "Invalid device target".into(),
        backtrace: BackTrace::capture(),
    }
}

impl KernelImage<Vec<u8>> {
    /// Compile an offline specialization without initializing a compute client.
    pub fn compile<K: CubeKernel>(
        kernel: K,
        mode: ExecutionMode,
        target: &str,
    ) -> Result<Self, CompilationError> {
        let name = target.to_owned();
        let mut options = CompilationOptions::default();
        options.supports_features.fast_math = true;
        let version = target.parse::<u32>().map_err(|_| invalid_target())?;
        let target = CudaArchitecture { version };
        options.supports_features.grid_constants = version >= 70;
        options.supports_features.fast_tanh =
            version >= 75 && cudarc::driver::sys::CUDA_VERSION >= 12080;
        options.supports_features.clusters = version >= 90;
        options.supports_features.elect_sync = version >= 90;
        let task = KernelTask::<crate::runtime::CudaCompiler, _>::new(kernel);
        let compiled =
            task.compile(&mut Default::default(), &options, mode, task.address_type())?;
        let code = crate::compute::context::compile_source(&compiled.source, &target, true)?;
        Ok(Self {
            target: name,
            entrypoint: compiled.entrypoint_name,
            cube_dim: compiled.cube_dim,
            shared_mem_bytes: compiled.repr.unwrap().shared_memory_size(),
            bytes: code.into_iter().map(|b| b as u8).collect(),
        })
    }
}
impl KernelImage<&'static [u8]> {
    /// Register before launching. Unregistered specializations use the usual compiler.
    ///
    /// # Safety
    /// Bytes must be trusted output of compile for the same backend, kernel,
    /// mode, target and launch ABI, including the original launch metadata.
    pub unsafe fn register(self, kernel: &impl CubeKernel, mode: ExecutionMode) {
        let mut id = kernel.id();
        id.mode(mode);
        IMAGES.write().unwrap().insert(id, self);
    }
}
