//! Selecting between the CUDA C++ backend and the LLVM backend.

use cubecl_core::ir::{devices::Codegen, nvidia::SmArch};
use cubecl_core::prelude::KernelDefinition;
#[cfg(feature = "cpp")]
use cubecl_cpp::shared::CompilationOptions;
#[cfg(feature = "cpp")]
use cubecl_cpp::{ComputeKernel, shared::CppCompiler, target::Cuda};
use cubecl_llvm::nvptx::ptx_version::PtxVersion;
use cubecl_server::compiler::{CompilationError, Compiler};
use cubecl_server::config::compilation::OptimizationLevel;
use cubecl_server::kernel::BufferIOAttr;

/// Which backend turns a `KernelDefinition` into something the CUDA driver can load.
///
/// The `cpp` feature compiles in the CUDA C++ backend and makes it the default [`CudaCompiler`];
/// without it, only the LLVM backend is built.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CudaBackend {
    /// Transpile to CUDA C++ and hand the source to NVRTC.
    #[cfg(feature = "cpp")]
    #[default]
    Cpp,
    /// Lower through pliron and LLVM to PTX.
    #[cfg_attr(not(feature = "cpp"), default)]
    Llvm,
}

impl From<CudaBackend> for Codegen {
    fn from(backend: CudaBackend) -> Self {
        match backend {
            #[cfg(feature = "cpp")]
            CudaBackend::Cpp => Codegen::Cpp,
            CudaBackend::Llvm => Codegen::Llvm,
        }
    }
}

#[derive(Clone, Debug)]
pub enum CudaCompiler {
    #[cfg(feature = "cpp")]
    Cpp(CppCompiler<Cuda>),
    Llvm(cubecl_llvm::PlironCompiler),
}

impl CudaCompiler {
    pub fn new(backend: CudaBackend) -> Self {
        match backend {
            #[cfg(feature = "cpp")]
            CudaBackend::Cpp => CudaCompiler::Cpp(CppCompiler::default()),
            CudaBackend::Llvm => CudaCompiler::Llvm(cubecl_llvm::PlironCompiler {
                target: cubecl_llvm::LlvmTarget::Nvptx,
            }),
        }
    }
}

impl Default for CudaCompiler {
    fn default() -> Self {
        Self::new(CudaBackend::default())
    }
}

/// Options for whichever backend is selected. One struct rather than an enum: `arch` is a
/// device property, filled in regardless of which backend reads it.
#[derive(Debug, Default, Clone)]
pub struct CudaCompilationOptions {
    #[cfg(feature = "cpp")]
    pub cpp: CompilationOptions,
    /// Pass scalars and static metadata by value in the kernel parameter block rather than through
    /// a device buffer. Both backends and the launch path read this flag so they agree on layout.
    pub info_by_value: bool,
    /// The device, as the runtime read its compute capability.
    pub arch: Option<SmArch>,
    /// The newest PTX version the driver loads, which the LLVM backend emits.
    pub ptx_version: Option<PtxVersion>,
    /// LLVM JIT optimization level (`O0` through `O3`).
    pub opt_level: OptimizationLevel,
    /// Whether to retain textual LLVM IR on compiled modules.
    pub keep_ir: bool,
}

pub enum CudaRepresentation {
    #[cfg(feature = "cpp")]
    Cpp(ComputeKernel),
    Llvm(cubecl_llvm::NvptxModule),
}

// `ComputeKernel` does not implement `Debug` (only `Display`, for its rendered source), so
// this is written by hand rather than derived.
impl core::fmt::Debug for CudaRepresentation {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            #[cfg(feature = "cpp")]
            CudaRepresentation::Cpp(_) => f.write_str("CudaRepresentation::Cpp"),
            CudaRepresentation::Llvm(module) => f
                .debug_tuple("CudaRepresentation::Llvm")
                .field(module)
                .finish(),
        }
    }
}

impl CudaRepresentation {
    /// Shared memory the launch must reserve. Both backends give their kernels one block of
    /// dynamic shared memory, so this is what the launch passes as `sharedMemBytes`.
    pub fn shared_memory_size(&self) -> usize {
        match self {
            #[cfg(feature = "cpp")]
            CudaRepresentation::Cpp(kernel) => kernel.shared_memory_size,
            CudaRepresentation::Llvm(module) => module.shared_memory_size,
        }
    }
}

impl core::fmt::Display for CudaRepresentation {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            #[cfg(feature = "cpp")]
            CudaRepresentation::Cpp(kernel) => write!(f, "{kernel}"),
            CudaRepresentation::Llvm(module) => write!(f, "{module}"),
        }
    }
}

impl Compiler for CudaCompiler {
    type Representation = CudaRepresentation;
    type CompilationOptions = CudaCompilationOptions;

    /// Forwarded from the wrapped backend. The trait's default answers `None`, which reads as
    /// every buffer both read and written -- and that would make a pure output look like an
    /// input, so a relaunch repairing a tainted buffer would be skipped for reading what it
    /// only writes.
    fn buffer_io(repr: &Self::Representation) -> Option<Vec<BufferIOAttr>> {
        match repr {
            #[cfg(feature = "cpp")]
            CudaRepresentation::Cpp(kernel) => <CppCompiler<Cuda> as Compiler>::buffer_io(kernel),
            CudaRepresentation::Llvm(module) => Some(module.io.clone()),
        }
    }

    fn compile(
        &mut self,
        kernel: KernelDefinition,
        options: &Self::CompilationOptions,
    ) -> Result<Self::Representation, CompilationError> {
        match self {
            #[cfg(feature = "cpp")]
            CudaCompiler::Cpp(compiler) => compile_cpp(compiler, kernel, options),
            CudaCompiler::Llvm(compiler) => {
                let pliron_options = cubecl_llvm::PlironOptions {
                    sm_arch: options.arch,
                    ptx_version: options.ptx_version,
                    // Same flag the launch path reads, so both halves agree on the parameter shape.
                    grid_constants: options.info_by_value,
                    opt_level: options.opt_level,
                    keep_ir: options.keep_ir,
                    ..Default::default()
                };
                match compiler.compile(kernel, &pliron_options)? {
                    cubecl_llvm::PlironArtifact::NvptxCode(module) => {
                        Ok(CudaRepresentation::Llvm(module))
                    }
                    #[allow(unreachable_patterns)]
                    _ => unreachable!("the CUDA runtime always configures LlvmTarget::Nvptx"),
                }
            }
        }
    }

    fn extension(&self) -> &'static str {
        match self {
            #[cfg(feature = "cpp")]
            CudaCompiler::Cpp(compiler) => compiler.extension(),
            CudaCompiler::Llvm(_) => "ll",
        }
    }

    fn lang_tag(&self) -> &'static str {
        match self {
            #[cfg(feature = "cpp")]
            CudaCompiler::Cpp(compiler) => compiler.lang_tag(),
            CudaCompiler::Llvm(compiler) => compiler.lang_tag(),
        }
    }
}

#[cfg(feature = "cpp")]
fn compile_cpp(
    compiler: &mut CppCompiler<Cuda>,
    kernel: KernelDefinition,
    options: &CudaCompilationOptions,
) -> Result<CudaRepresentation, CompilationError> {
    let mut cpp = options.cpp;
    cpp.supports_features.info_by_value = options.info_by_value;
    Ok(CudaRepresentation::Cpp(compiler.compile(kernel, &cpp)?))
}
