//! Offline compilation and registration of native Cuda kernels.
//!
//! Serialize a compiled image at build time, embed it in the application and
//! register it against the same specialization before its first launch.
//! The build and application must use the same CubeCL revision and launch ABI.

use crate::compiler::{CudaBackend, CudaCompilationOptions, CudaCompiler, CudaRepresentation};
use crate::compute::artifact::CudaArtifact;
use cubecl_core::prelude::KernelId;
use cubecl_environment::backtrace::BackTrace;
use cubecl_server::compiler::CompilationError;
use cubecl_server::kernel::{CompiledKernel, CubeKernel, define_kernel};
use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

/// A native image, its device target and the metadata needed by the launcher.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct KernelImage {
    target: u32,
    artifact: CudaArtifact,
}

type Registry = HashMap<(KernelId, u32), CudaArtifact>;
static IMAGES: OnceLock<RwLock<Registry>> = OnceLock::new();

pub(crate) fn lookup(id: &KernelId, target: u32) -> Option<CudaArtifact> {
    IMAGES
        .get()?
        .read()
        .unwrap()
        .get(&(id.clone(), target))
        .cloned()
}

fn error(reason: impl ToString) -> CompilationError {
    CompilationError::Generic {
        reason: reason.to_string(),
        backtrace: BackTrace::capture(),
    }
}

impl KernelImage {
    /// Lower a CubeCL kernel with LLVM without initializing a GPU.
    /// Pass the CUDA compute capability (80 for SM80). Requires ptxas on PATH.
    pub fn compile(kernel: &dyn CubeKernel, target: u32) -> Result<Self, CompilationError> {
        let arch = cubecl_core::ir::nvidia::SmArch::new(target, true);
        let options = CudaCompilationOptions {
            arch: Some(arch),
            info_by_value: true,
            ..Default::default()
        };
        let compiled = CompiledKernel::compile(
            kernel,
            define_kernel(kernel)?,
            &mut CudaCompiler::new(CudaBackend::Llvm),
            &options,
        )?;
        let Some(CudaRepresentation::Llvm(module)) = compiled.repr else {
            return Err(error("offline compilation requires a CubeCL IR kernel"));
        };
        let dir = tempfile::tempdir().map_err(error)?;
        let source = dir.path().join("kernel.ptx");
        let binary = dir.path().join("kernel.cubin");
        let ptx = std::ffi::CStr::from_bytes_with_nul(
            // SAFETY: c_char is a byte, and the view only borrows the live PTX.
            unsafe {
                std::slice::from_raw_parts(module.ptx.as_ptr().cast::<u8>(), module.ptx.len())
            },
        )
        .map_err(error)?;
        std::fs::write(&source, ptx.to_bytes()).map_err(error)?;
        let output = std::process::Command::new("ptxas")
            .arg("-v")
            .arg(format!("-arch={}", arch.target_cpu()))
            .arg(&source)
            .arg("-o")
            .arg(&binary)
            .output()
            .map_err(error)?;
        let assembler_log = String::from_utf8_lossy(&output.stderr).into_owned();
        if !output.status.success() {
            return Err(error(format!("ptxas {}: {assembler_log}", output.status)));
        }
        let cubin = std::fs::read(binary).map_err(error)?;
        Ok(Self {
            target,
            artifact: CudaArtifact {
                entrypoint_name: compiled.entrypoint_name,
                shared_mem_bytes: module.shared_memory_size,
                io: compiled.io,
                ptx: module.ptx,
                cubin,
                assembler_log,
            },
        })
    }

    /// Register before the first launch. Other targets and specializations
    /// continue through the normal compiler.
    ///
    /// # Safety
    /// This must be trusted output of [Self::compile] for exactly this kernel,
    /// including its source, argument layout, device capabilities and settings.
    pub unsafe fn register(self, kernel: &dyn CubeKernel) {
        IMAGES
            .get_or_init(Default::default)
            .write()
            .unwrap()
            .insert((kernel.id(), self.target), self.artifact);
    }
}

#[cfg(test)]
mod tests {
    use crate::aot::{KernelImage, lookup};
    use cubecl_core::ir::settings::DebugInfo;
    use cubecl_core::runtime_tests::offline::{nested_calls_kernel, offline_device_properties};
    use cubecl_server::kernel::KernelMetadata;

    #[test]
    #[ignore = "requires ptxas on PATH"]
    fn compiled_image_is_scoped_to_its_target() {
        let kernel = nested_calls_kernel(offline_device_properties(32).into(), DebugInfo::None);
        let image = KernelImage::compile(&kernel, 80).unwrap();
        assert!(image.artifact.cubin.starts_with(b"\x7fELF"));
        let expected = image.artifact.clone();
        // SAFETY: the image was just built for this specialization.
        unsafe { image.register(&kernel) };
        assert_eq!(lookup(&kernel.id(), 80), Some(expected));
        assert!(lookup(&kernel.id(), 90).is_none());
    }
}
