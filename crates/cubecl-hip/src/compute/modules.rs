//! The half of HIP's compilation that runs on the device thread: building the
//! sharing and persistence descriptor, and loading code objects into the active device.

use crate::compiler::HipBackend;
use crate::compute::artifact::{HipArtifact, HipArtifactCompiler};
use crate::compute::status::checked;
use cubecl_core::prelude::*;
use cubecl_server::compiler::{
    ArtifactId, ArtifactRoot, CompilationError, CompilationScope, DeviceLoader, DirectPreparation,
    KernelResourceAttributes, PersistenceSpec, StoreNames, TargetDescriptor,
};
use cubecl_server::config::compilation::OptimizationLevel;
use cubecl_server::kernel::BufferIOAttr;
use std::ffi::CString;
use std::sync::Arc;

/// Loads HIP modules on one device thread.
#[derive(Debug, Default, Clone, Copy)]
pub struct HipDeviceLoader;

/// A loaded HIP module and what launching its kernel needs.
#[derive(Debug, Clone)]
pub struct HipCompiledKernel {
    /// The module `func` belongs to. Never unloaded: see
    /// [`HipContext::new`](super::context::HipContext::new).
    #[allow(
        dead_code,
        reason = "kept beside the function it owns; nothing unloads it"
    )]
    pub module: cubecl_hip_sys::hipModule_t,
    pub func: cubecl_hip_sys::hipFunction_t,
    pub entrypoint_name: String,
    pub cube_dim: CubeDim,
    pub shared_mem_bytes: usize,
    /// Per-kernel register, local-memory, static shared-memory, and thread-count attributes
    /// reported by `hipFuncGetAttribute`.
    pub resources: KernelResourceAttributes,
    /// What the kernel does with each buffer binding, by buffer position --
    /// the compiler's answer, carried here because on a cache hit nothing
    /// else of the compilation survives. `None` for entries persisted before
    /// the answer existed, which the launch path reads as every buffer both
    /// read and written.
    pub io: Option<Arc<[BufferIOAttr]>>,
}

impl HipDeviceLoader {
    /// Creates a new HIP device loader.
    pub fn new() -> Self {
        Self
    }

    /// Builds the cross-device sharing scope and persistent store specification for a HIP target.
    ///
    /// `fingerprint` is the one the runtime already published on
    /// [`DeviceProperties::identity`], rather than one rebuilt here: the
    /// namespace a kernel is cached under and the identity a bundle is stamped
    /// with have to be the same string, and the only way to guarantee that is
    /// for there to be one string.
    ///
    /// `backend` is which one compiles here; see [`cache_namespace`].
    ///
    /// [`DeviceProperties::identity`]: cubecl_core::ir::DeviceProperties::identity
    ///
    /// # Assumptions
    ///
    /// `fingerprint` matches the compiler's device architecture and target options.
    pub fn target_descriptor(
        fingerprint: &str,
        backend: HipBackend,
        opt_level: OptimizationLevel,
    ) -> TargetDescriptor {
        let fingerprint = cache_namespace(fingerprint, backend, opt_level);
        let scope = CompilationScope::from_root(ArtifactRoot::Hip, &fingerprint);

        TargetDescriptor {
            scope: Some(scope),
            persistence: PersistenceSpec::ByKernelAndSource {
                names: StoreNames {
                    kernels: ArtifactRoot::Hip,
                    sources: ArtifactRoot::HipSources,
                },
                fingerprint,
            },
        }
    }
}

impl DeviceLoader for HipDeviceLoader {
    type Compiler = HipArtifactCompiler;
    type Preparer = DirectPreparation<(), HipArtifact>;
    type Loaded = HipCompiledKernel;

    fn load(
        &mut self,
        id: &ArtifactId<()>,
        _prepared: (),
        artifact: &HipArtifact,
    ) -> Result<HipCompiledKernel, CompilationError> {
        let func_name = CString::new(artifact.entrypoint_name.clone())
            .expect("kernel entrypoint name should not contain interior nul bytes");

        // Create the HIP module
        let mut module: cubecl_hip_sys::hipModule_t = std::ptr::null_mut();
        // SAFETY: `code` contains a valid compiled binary obtained from `hiprtcGetCode`.
        // `module` receives the loaded module handle on success.
        unsafe {
            let codeptr = artifact.binary.as_ptr();
            let status = cubecl_hip_sys::hipModuleLoadData(&mut module, codeptr as *const _);
            checked("hipModuleLoadData", status)?;
        }
        // Retrieve the HIP module function
        let mut func: cubecl_hip_sys::hipFunction_t = std::ptr::null_mut();
        // SAFETY: `module` is a valid loaded module from `hipModuleLoadData` above.
        // `func_name` is a null-terminated `CString` matching the kernel entry point.
        unsafe {
            let status =
                cubecl_hip_sys::hipModuleGetFunction(&mut func, module, func_name.as_ptr());
            checked("hipModuleGetFunction", status)?;
        }

        let resources = query_kernel_resources(func);
        log::debug!(
            "loaded HIP kernel `{}` ({resources})",
            artifact.entrypoint_name
        );
        resources.validate_cube_dim(&artifact.entrypoint_name, id.kernel.cube_dim())?;

        Ok(HipCompiledKernel {
            module,
            func,
            entrypoint_name: artifact.entrypoint_name.clone(),
            cube_dim: id.kernel.cube_dim().into(),
            shared_mem_bytes: artifact.shared_mem_bytes,
            resources,
            io: artifact.io.clone().map(Arc::from),
        })
    }
}

fn query_kernel_resources(func: cubecl_hip_sys::hipFunction_t) -> KernelResourceAttributes {
    let get = |attr: cubecl_hip_sys::hipFunction_attribute| {
        let mut value: core::ffi::c_int = 0;
        // SAFETY: `func` is a valid loaded `hipFunction_t` and `value` is a valid stack pointer.
        let status = unsafe { cubecl_hip_sys::hipFuncGetAttribute(&mut value, attr, func) };
        match checked("hipFuncGetAttribute", status) {
            Ok(()) => u32::try_from(value).unwrap_or(0),
            Err(_) => 0,
        }
    };
    KernelResourceAttributes {
        num_regs: get(cubecl_hip_sys::hipFunction_attribute_HIP_FUNC_ATTRIBUTE_NUM_REGS),
        local_size_bytes: get(
            cubecl_hip_sys::hipFunction_attribute_HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
        ) as usize,
        shared_size_bytes: get(
            cubecl_hip_sys::hipFunction_attribute_HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
        ) as usize,
        max_threads_per_block: get(
            cubecl_hip_sys::hipFunction_attribute_HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
        ),
    }
}

/// The namespace a backend's compiled artifacts live under.
///
/// Both backends emit AMD code objects, so without the backend in the key a stale
/// artifact from one would load and run happily under the other — tests passing
/// while measuring nothing. Non-default LLVM optimization levels get their own
/// namespace so lower-optimization binaries never serve default `O3` runs.
fn cache_namespace(fingerprint: &str, backend: HipBackend, opt_level: OptimizationLevel) -> String {
    match backend {
        #[cfg(feature = "cpp")]
        HipBackend::Cpp => format!("{fingerprint}-cpp"),
        HipBackend::Llvm => opt_level.tag_namespace(&format!("{fingerprint}-llvm"), '-'),
    }
}

#[cfg(test)]
mod tests {
    use cubecl_server::config::compilation::OptimizationLevel;

    /// See [`super::cache_namespace`] for why this must hold.
    #[cfg(feature = "cpp")]
    #[test]
    fn cache_namespace_separates_backends() {
        assert_ne!(
            super::cache_namespace(
                "gfx1201-abc",
                crate::compiler::HipBackend::Cpp,
                OptimizationLevel::O3
            ),
            super::cache_namespace(
                "gfx1201-abc",
                crate::compiler::HipBackend::Llvm,
                OptimizationLevel::O3
            ),
        );
    }

    #[test]
    fn cache_namespace_separates_opt_levels() {
        assert_eq!(
            super::cache_namespace(
                "gfx1201-abc",
                crate::compiler::HipBackend::Llvm,
                OptimizationLevel::O3
            ),
            "gfx1201-abc-llvm"
        );
        assert_ne!(
            super::cache_namespace(
                "gfx1201-abc",
                crate::compiler::HipBackend::Llvm,
                OptimizationLevel::O3
            ),
            super::cache_namespace(
                "gfx1201-abc",
                crate::compiler::HipBackend::Llvm,
                OptimizationLevel::O1
            ),
        );
    }

    #[cfg(feature = "cpp")]
    #[test]
    fn cpp_cache_namespace_ignores_opt_level() {
        let base = super::cache_namespace(
            "gfx1201-abc",
            crate::compiler::HipBackend::Cpp,
            OptimizationLevel::O3,
        );
        for level in [
            OptimizationLevel::O0,
            OptimizationLevel::O1,
            OptimizationLevel::O2,
        ] {
            assert_eq!(
                super::cache_namespace("gfx1201-abc", crate::compiler::HipBackend::Cpp, level),
                base,
                "{level}"
            );
        }
    }

    #[test]
    fn target_descriptor_sets_hip_persistence_and_scope() {
        let descriptor = super::HipDeviceLoader::target_descriptor(
            "gfx1201-abc",
            crate::compiler::HipBackend::Llvm,
            OptimizationLevel::O3,
        );
        assert_eq!(
            descriptor.scope,
            Some(cubecl_server::compiler::CompilationScope::from_root(
                cubecl_server::compiler::ArtifactRoot::Hip,
                "gfx1201-abc-llvm",
            )),
        );
        assert_eq!(
            descriptor.persistence,
            cubecl_server::compiler::PersistenceSpec::ByKernelAndSource {
                names: cubecl_server::compiler::StoreNames {
                    kernels: cubecl_server::compiler::ArtifactRoot::Hip,
                    sources: cubecl_server::compiler::ArtifactRoot::HipSources,
                },
                fingerprint: "gfx1201-abc-llvm".to_string(),
            }
        );
    }
}
