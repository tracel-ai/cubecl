//! The half of CUDA's compilation that runs on the device thread: building the
//! sharing and persistence descriptor, and loading modules into the active context.

use crate::compiler::CudaBackend;
use crate::compute::artifact::{CudaArtifact, CudaArtifactCompiler, CudaArtifactTarget};
use crate::compute::events::{driver_error, poisons_device};
use cubecl_core::{ir::settings::DebugInfo, prelude::*};
use cubecl_environment::backtrace::BackTrace;
use cubecl_llvm::nvptx::ptx_version::PtxVersion;
use cubecl_server::compiler::{
    ArtifactId, ArtifactRoot, CompilationError, CompilationScope, DeviceLoader, DirectPreparation,
    KernelResourceAttributes, PersistenceSpec, StoreNames, TargetDescriptor,
};
use cubecl_server::config::compilation::OptimizationLevel;
use cubecl_server::kernel::BufferIOAttr;
use cudarc::driver::sys::{CUfunc_st, CUfunction_attribute};
use std::ffi::{CStr, CString, c_char};
use std::sync::Arc;

/// Loads CUDA modules on one device thread, falling back to local PTX assembly when a persisted
/// cubin was produced by a newer driver than the one running here.
#[derive(Debug)]
pub struct CudaDeviceLoader {
    compiler: Arc<CudaArtifactCompiler>,
}

/// A loaded CUDA function and what launching it needs.
#[derive(Debug, Clone)]
pub struct CudaCompiledKernel {
    pub entrypoint_name: String,
    pub cube_dim: CubeDim,
    pub shared_mem_bytes: usize,
    pub func: *mut CUfunc_st,
    /// Per-kernel register, local-memory, static shared-memory, and thread-count attributes
    /// reported by `cuFuncGetAttribute`.
    pub resources: KernelResourceAttributes,
    /// What the kernel does with each buffer binding, by buffer position --
    /// the compiler's answer, carried here because on a cache hit nothing
    /// else of the compilation survives. `None` for entries persisted before
    /// the answer existed, which the launch path reads as every buffer both
    /// read and written.
    pub io: Option<Arc<[BufferIOAttr]>>,
}

impl CudaDeviceLoader {
    /// Creates a device loader backed by `compiler` for driver-downgrade PTX re-assembly.
    pub fn new(compiler: Arc<CudaArtifactCompiler>) -> Self {
        Self { compiler }
    }

    /// Builds the cross-device sharing scope and persistent store specification for `target` and
    /// `backend`; see [`cache_namespace`].
    ///
    /// # Assumptions
    ///
    /// `target.options.arch` and `target.options.cpp` match the active device and `backend`.
    pub fn target_descriptor(
        target: CudaArtifactTarget<'_>,
        backend: CudaBackend,
    ) -> TargetDescriptor {
        let fingerprint = cache_namespace(
            &format!("ptx_sm{}", target.arch.version()),
            backend,
            target.options.ptx_version,
            target.options.opt_level,
        );
        let base_scope = CompilationScope::from_root(ArtifactRoot::Cuda, &fingerprint);
        let scope = compilation_scope_for(
            base_scope.as_str(),
            target.arch,
            target.options.info_by_value,
        );

        TargetDescriptor {
            scope: Some(scope),
            persistence: PersistenceSpec::ByKernelAndSource {
                names: StoreNames {
                    kernels: ArtifactRoot::Cuda,
                    sources: ArtifactRoot::CudaSources,
                },
                fingerprint,
            },
        }
    }
}

impl DeviceLoader for CudaDeviceLoader {
    type Compiler = CudaArtifactCompiler;
    type Preparer = DirectPreparation<(), CudaArtifact>;
    type Loaded = CudaCompiledKernel;

    fn load(
        &mut self,
        id: &ArtifactId<()>,
        _prepared: (),
        artifact: &CudaArtifact,
    ) -> Result<CudaCompiledKernel, CompilationError> {
        dump_ptx(&id.kernel, &artifact.entrypoint_name, &artifact.ptx);

        let func_name = CString::new(artifact.entrypoint_name.clone())
            .expect("kernel entrypoint name should not contain interior nul bytes");
        let line_info = id.kernel.debug_info() != DebugInfo::None;
        // A stored environment may carry machine code from a newer driver than this one, which
        // refuses it: the PTX is then assembled again here, and the spills of what it assembles
        // are not checked again.
        // SAFETY: both are machine code a driver assembled: the artifact's, and the one assembled
        // again from its PTX.
        let module = unsafe {
            match load_cubin(&artifact.cubin) {
                Err(err) if !poisons_device(err.0) => {
                    load_cubin(&self.compiler.assemble(&artifact.ptx, line_info)?.cubin)
                }
                loaded => loaded,
            }
        }
        .map_err(module_error)?;
        // SAFETY: `module` is loaded, and `func_name` a null-terminated `CString` matching the
        // kernel entry point in it.
        let func = unsafe { cudarc::driver::result::module::get_function(module, func_name) }
            .map_err(|err| CompilationError::Generic {
                reason: format!("Unable to fetch the function from the module: {err:?}"),
                backtrace: BackTrace::capture(),
            })?;

        let resources = query_kernel_resources(func);
        log::debug!(
            "loaded CUDA kernel `{}` ({resources})",
            artifact.entrypoint_name
        );
        resources.validate_cube_dim(&artifact.entrypoint_name, id.kernel.cube_dim())?;

        Ok(CudaCompiledKernel {
            entrypoint_name: artifact.entrypoint_name.clone(),
            cube_dim: id.kernel.cube_dim().into(),
            shared_mem_bytes: artifact.shared_mem_bytes,
            func,
            resources,
            io: artifact.io.clone().map(Arc::from),
        })
    }
}

fn query_kernel_resources(func: *mut CUfunc_st) -> KernelResourceAttributes {
    let get = |attr| {
        // SAFETY: `func` is a valid loaded `CUfunction` in the active CUDA context.
        unsafe { cudarc::driver::result::function::get_function_attribute(func, attr) }
            .ok()
            .and_then(|value| u32::try_from(value).ok())
            .unwrap_or(0)
    };
    KernelResourceAttributes {
        num_regs: get(CUfunction_attribute::CU_FUNC_ATTRIBUTE_NUM_REGS),
        local_size_bytes: get(CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES) as usize,
        shared_size_bytes: get(CUfunction_attribute::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES) as usize,
        max_threads_per_block: get(CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK),
    }
}

/// Builds the cross-device compilation scope from `store_scope`, `arch`, and `info_by_value`,
/// distinguishing GPUs that share an SM version but differ in tensor-core support (such as
/// `sm_75` GTX vs RTX/Tesla) or metadata parameter passing layout.
fn compilation_scope_for(
    store_scope: &str,
    arch: cubecl_core::ir::nvidia::SmArch,
    info_by_value: bool,
) -> CompilationScope {
    let tc = match arch.tensor_cores() {
        true => "tc",
        false => "notc",
    };
    let info = match info_by_value {
        true => "ibv",
        false => "ibuf",
    };
    CompilationScope::new(format!("{store_scope}-{tc}-{info}"))
}

/// The namespace a backend's compiled artifacts live under.
///
/// Both backends emit PTX, so without the backend in the key a stale artifact from one would
/// load and run happily under the other -- tests passing while measuring nothing. The LLVM
/// backend's PTX version follows the driver, so it is in the key too: after a driver downgrade,
/// PTX newer than the driver loads would otherwise be read back and refused. Non-default LLVM
/// optimization levels get their own namespace so lower-optimization binaries never serve
/// default `O3` runs.
fn cache_namespace(
    fingerprint: &str,
    backend: CudaBackend,
    ptx_version: Option<PtxVersion>,
    opt_level: OptimizationLevel,
) -> String {
    let base = match (backend, ptx_version) {
        #[cfg(feature = "cpp")]
        (CudaBackend::Cpp, _) => return format!("{fingerprint}-cpp"),
        (CudaBackend::Llvm, None) => format!("{fingerprint}-llvm"),
        (CudaBackend::Llvm, Some(ptx_version)) => format!("{fingerprint}-llvm-{ptx_version}"),
    };
    opt_level.tag_namespace(&base, '-')
}

/// Loads the module of the machine code `cubin`. A driver older than the one that assembled it
/// refuses it with an error.
///
/// # Safety
///
/// `cubin` is machine code a CUDA driver assembled, an ELF image whose header states its size.
unsafe fn load_cubin(
    cubin: &[u8],
) -> Result<cudarc::driver::sys::CUmodule, cudarc::driver::DriverError> {
    // SAFETY: the caller's contract.
    unsafe { cudarc::driver::result::module::load_data(cubin.as_ptr().cast()) }
}

/// The error of a module that failed to load: the device's, when the failure poisoned it.
fn module_error(err: cudarc::driver::DriverError) -> CompilationError {
    match poisons_device(err.0) {
        true => driver_error("cuModuleLoadData", err).into(),
        false => CompilationError::Generic {
            reason: format!("Unable to load the machine code: {err}"),
            backtrace: BackTrace::capture(),
        },
    }
}

/// Writes the PTX for `kernel_id` under the directory named by `CUBECL_CUDA_DUMP_PTX`, if that
/// variable is set, in a file named by [`dump_file_name`].
///
/// Both backends end up here, so the two can be diffed instruction for instruction. That is the
/// comparison worth making: the PTX is deterministic, where a wall-clock measurement on a laptop
/// GPU is not.
fn dump_ptx(kernel_id: &KernelId, entrypoint: &str, ptx: &[c_char]) {
    let Some(dir) = std::env::var_os("CUBECL_CUDA_DUMP_PTX") else {
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }

    let bytes: &[u8] = bytemuck::cast_slice(ptx);
    let text = CStr::from_bytes_until_nul(bytes)
        .map(CStr::to_bytes)
        .unwrap_or(bytes);
    let name = dump_file_name(kernel_id, entrypoint);
    let _ = std::fs::write(dir.join(format!("{name}.ptx")), text);
}

/// The longest file name [`dump_file_name`] returns, the `.ptx` extension aside: well under
/// `NAME_MAX` (255 bytes on the usual Linux file systems).
const DUMP_NAME_MAX_BYTES: usize = 180;

/// The name, without extension, of the file the PTX of `kernel_id` is dumped to.
///
/// It is the kernel's entry point: its name (with any numeric/size generic suffixes), followed by
/// the discriminator of [`KernelId::entrypoint_name`], a hash of the whole id. Every comptime
/// variant of a kernel therefore gets its own file, named after the function the PTX defines. The
/// id's `Display` does not do: it leaves the kernel's name out and ends with the names of the
/// runtime arguments, which every variant shares.
///
/// The discriminator is added when the entry point does not already end with it, and shortening
/// truncates the end of the base name before the discriminator, so the head and hash survive.
fn dump_file_name(kernel_id: &KernelId, entrypoint: &str) -> String {
    let discriminator = kernel_id.entrypoint_name("");
    let base = entrypoint
        .strip_suffix(&discriminator)
        .unwrap_or(entrypoint);
    // An entry point is a C identifier, but sanitize anyway: a path must not escape the directory.
    let mut name: String = base
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .take(DUMP_NAME_MAX_BYTES.saturating_sub(discriminator.len()))
        .collect();
    name.push_str(&discriminator);
    name
}

#[cfg(test)]
mod tests {
    use super::{DUMP_NAME_MAX_BYTES, cache_namespace, compilation_scope_for, dump_file_name};
    use crate::compiler::CudaBackend;
    use cubecl_core::ir::nvidia::SmArch;
    use cubecl_core::prelude::KernelId;
    use cubecl_llvm::nvptx::ptx_version::PtxVersion;
    use cubecl_server::config::compilation::OptimizationLevel;

    /// See [`super::cache_namespace`] for why this must hold.
    #[cfg(feature = "cpp")]
    #[test]
    fn cache_namespace_separates_backends() {
        assert_ne!(
            cache_namespace("ptx_sm86", CudaBackend::Cpp, None, OptimizationLevel::O3),
            cache_namespace("ptx_sm86", CudaBackend::Llvm, None, OptimizationLevel::O3),
        );
    }

    /// See [`super::cache_namespace`] for why this must hold.
    #[test]
    fn cache_namespace_separates_the_llvm_backends_ptx_versions() {
        assert_ne!(
            cache_namespace(
                "ptx_sm86",
                CudaBackend::Llvm,
                PtxVersion::for_driver(12080),
                OptimizationLevel::O3,
            ),
            cache_namespace(
                "ptx_sm86",
                CudaBackend::Llvm,
                PtxVersion::for_driver(12090),
                OptimizationLevel::O3,
            ),
        );
    }

    #[test]
    fn cache_namespace_separates_opt_levels() {
        assert_eq!(
            cache_namespace("ptx_sm86", CudaBackend::Llvm, None, OptimizationLevel::O3),
            "ptx_sm86-llvm"
        );
        assert_ne!(
            cache_namespace("ptx_sm86", CudaBackend::Llvm, None, OptimizationLevel::O3),
            cache_namespace("ptx_sm86", CudaBackend::Llvm, None, OptimizationLevel::O1),
        );
    }

    #[cfg(feature = "cpp")]
    #[test]
    fn cpp_cache_namespace_ignores_opt_level() {
        let base = cache_namespace("ptx_sm86", CudaBackend::Cpp, None, OptimizationLevel::O3);
        for level in [
            OptimizationLevel::O0,
            OptimizationLevel::O1,
            OptimizationLevel::O2,
        ] {
            assert_eq!(
                cache_namespace("ptx_sm86", CudaBackend::Cpp, None, level),
                base,
                "{level}"
            );
        }
    }

    /// Comptime variants of one kernel share the id's runtime argument names; their dumps must
    /// not overwrite each other.
    #[test]
    fn dump_file_name_separates_comptime_variants() {
        struct Kernel;
        let a = KernelId::new::<Kernel>().with_info((1u32, "f32"));
        let b = KernelId::new::<Kernel>().with_info((2u32, "f32"));

        let name_a = dump_file_name(&a, &a.entrypoint_name("factor_kernel_f_f32"));
        let name_b = dump_file_name(&b, &b.entrypoint_name("factor_kernel_f_f32"));

        assert_ne!(name_a, name_b);
        assert_eq!(name_a, a.entrypoint_name("factor_kernel_f_f32"));
    }

    /// An entry point without the id's discriminator, such as a fixed name, still gets one.
    #[test]
    fn dump_file_name_adds_a_missing_discriminator() {
        struct Kernel;
        let id = KernelId::new::<Kernel>().with_info(1u32);

        assert_eq!(dump_file_name(&id, "main"), id.entrypoint_name("main"));
    }

    /// A long entry point is truncated at the end of its base name, keeping its head and
    /// discriminator.
    #[test]
    fn dump_file_name_keeps_the_discriminator_when_shortening() {
        struct Kernel;
        let id = KernelId::new::<Kernel>().with_info(7u32);
        let discriminator = id.entrypoint_name("");
        let long = id.entrypoint_name(&format!("head_{}", "k".repeat(400)));

        let name = dump_file_name(&id, &long);

        assert_eq!(name.len(), DUMP_NAME_MAX_BYTES);
        assert!(name.starts_with("head_"), "{name}");
        assert!(name.ends_with(&discriminator), "{name}");
    }

    /// Non-alphanumeric characters are replaced so an entry point cannot name another directory.
    #[test]
    fn dump_file_name_sanitizes_path_characters() {
        struct Kernel;
        let id = KernelId::new::<Kernel>().with_info(7u32);

        assert_eq!(
            dump_file_name(&id, "../dir/kernel.ptx"),
            id.entrypoint_name("___dir_kernel_ptx"),
        );
    }

    #[test]
    fn compilation_scope_separates_tensor_core_support() {
        assert_ne!(
            compilation_scope_for("cuda/ptx_sm75-llvm", SmArch::new(75, true), true),
            compilation_scope_for("cuda/ptx_sm75-llvm", SmArch::new(75, false), true),
        );
    }

    #[test]
    fn compilation_scope_separates_info_by_value() {
        assert_ne!(
            compilation_scope_for("cuda/ptx_sm86-llvm", SmArch::new(86, true), true),
            compilation_scope_for("cuda/ptx_sm86-llvm", SmArch::new(86, true), false),
        );
    }

    #[test]
    fn target_descriptor_sets_cuda_persistence_and_scope() {
        let options = crate::compiler::CudaCompilationOptions {
            info_by_value: true,
            ptx_version: None,
            opt_level: OptimizationLevel::O3,
            ..Default::default()
        };
        let target = crate::compute::artifact::CudaArtifactTarget {
            options: &options,
            arch: SmArch::new(86, true),
        };
        let descriptor = super::CudaDeviceLoader::target_descriptor(target, CudaBackend::Llvm);
        let expected_base = cubecl_server::compiler::CompilationScope::from_root(
            cubecl_server::compiler::ArtifactRoot::Cuda,
            "ptx_sm86-llvm",
        );
        assert_eq!(
            descriptor.scope,
            Some(compilation_scope_for(
                expected_base.as_str(),
                SmArch::new(86, true),
                true,
            )),
        );
        assert_eq!(
            descriptor.persistence,
            cubecl_server::compiler::PersistenceSpec::ByKernelAndSource {
                names: cubecl_server::compiler::StoreNames {
                    kernels: cubecl_server::compiler::ArtifactRoot::Cuda,
                    sources: cubecl_server::compiler::ArtifactRoot::CudaSources,
                },
                fingerprint: "ptx_sm86-llvm".to_string(),
            }
        );
    }
}
