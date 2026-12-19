//! Offline compilation and registration of native Hip kernels.
//!
//! Serialize a compiled image at build time, embed it in the application and
//! register it against the same specialization before its first launch.
//! The build and application must use the same CubeCL revision and launch ABI.

use crate::compiler::{HipBackend, HipCompilationOptions, HipCompiler, HipRepresentation};
use crate::compute::artifact::HipArtifact;
use cubecl_core::prelude::KernelId;
use cubecl_environment::backtrace::BackTrace;
use cubecl_server::compiler::CompilationError;
use cubecl_server::kernel::{CompiledKernel, CubeKernel, define_kernel};
use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

/// A native image, its device target and the metadata needed by the launcher.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct KernelImage {
    target: String,
    artifact: HipArtifact,
}

type Registry = HashMap<(KernelId, String), HipArtifact>;
static IMAGES: OnceLock<RwLock<Registry>> = OnceLock::new();

pub(crate) fn lookup(id: &KernelId, target: String) -> Option<HipArtifact> {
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
    /// Pass the HIP gcnArchName, including any target feature suffix.
    pub fn compile(kernel: &dyn CubeKernel, target: String) -> Result<Self, CompilationError> {
        let arch = cubecl_core::ir::amd::GfxArch::parse(&target);
        if arch.plane_dim().is_none() {
            return Err(error("unsupported HIP target"));
        }
        let options = HipCompilationOptions {
            arch: Some(arch),
            target: target.clone(),
            ..Default::default()
        };
        let compiled = CompiledKernel::compile(
            kernel,
            define_kernel(kernel)?,
            &mut HipCompiler::new(HipBackend::Llvm),
            &options,
        )?;
        let Some(HipRepresentation::Llvm(module)) = compiled.repr else {
            return Err(error("offline compilation requires a CubeCL IR kernel"));
        };

        Ok(Self {
            target,
            artifact: HipArtifact {
                entrypoint_name: compiled.entrypoint_name,
                shared_mem_bytes: module.shared_memory_size,
                io: compiled.io,
                binary: module.code_object.to_vec(),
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

    fn compiled_image_is_scoped_to_its_target() {
        let kernel = nested_calls_kernel(offline_device_properties(32).into(), DebugInfo::None);
        let image = KernelImage::compile(&kernel, "gfx1100".into()).unwrap();
        assert!(image.artifact.binary.starts_with(b"\x7fELF"));
        let expected = image.artifact.clone();
        // SAFETY: the image was just built for this specialization.
        unsafe { image.register(&kernel) };
        assert_eq!(lookup(&kernel.id(), "gfx1100".into()), Some(expected));
        assert!(lookup(&kernel.id(), "gfx1101".into()).is_none());
    }
}
