//! Selecting between the HIP C++ backend and the LLVM backend.

use cubecl_core::ir::{amd::GfxArch, devices::Codegen};
use cubecl_core::prelude::KernelDefinition;
#[cfg(feature = "cpp")]
use cubecl_cpp::shared::CompilationOptions;
#[cfg(feature = "cpp")]
use cubecl_cpp::{ComputeKernel, shared::CppCompiler, target::Hip};
use cubecl_server::compiler::{CompilationError, Compiler};
use cubecl_server::config::compilation::OptimizationLevel;
use cubecl_server::kernel::BufferIOAttr;

/// Which backend turns a `KernelDefinition` into something the HIP driver can load.
///
/// The `cpp` feature compiles in the HIP C++ backend and makes it the default [`HipCompiler`];
/// without it, only the LLVM backend is built.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HipBackend {
    /// Transpile to HIP C++ and hand the source to HIP RTC.
    #[cfg(feature = "cpp")]
    #[default]
    Cpp,
    /// Lower through pliron and LLVM to a linked AMD code object.
    #[cfg_attr(not(feature = "cpp"), default)]
    Llvm,
}

impl From<HipBackend> for Codegen {
    fn from(backend: HipBackend) -> Self {
        match backend {
            #[cfg(feature = "cpp")]
            HipBackend::Cpp => Codegen::Cpp,
            HipBackend::Llvm => Codegen::Llvm,
        }
    }
}

#[derive(Clone, Debug)]
pub enum HipCompiler {
    #[cfg(feature = "cpp")]
    Cpp(CppCompiler<Hip>),
    Llvm(cubecl_llvm::PlironCompiler),
}

impl HipCompiler {
    pub fn new(backend: HipBackend) -> Self {
        match backend {
            #[cfg(feature = "cpp")]
            HipBackend::Cpp => HipCompiler::Cpp(CppCompiler::default()),
            HipBackend::Llvm => HipCompiler::Llvm(cubecl_llvm::PlironCompiler {
                target: cubecl_llvm::LlvmTarget::AmdGpu,
            }),
        }
    }
}

impl Default for HipCompiler {
    fn default() -> Self {
        Self::new(HipBackend::default())
    }
}

/// Options for whichever backend is selected. One struct rather than an enum:
/// `arch` is a device property, filled in regardless of which backend reads it.
#[derive(Debug, Default, Clone)]
pub struct HipCompilationOptions {
    #[cfg(feature = "cpp")]
    pub cpp: CompilationOptions,
    /// The device, as the runtime parsed it out of `gcnArchName`.
    pub arch: Option<GfxArch>,
    /// The full `gcnArchName`, target-feature suffix included, which HIP RTC
    /// compiles for as its `--offload-arch`. Without one it compiles for the
    /// calling thread's current device, and kernels compile on threads that
    /// never selected the server's.
    pub target: String,
    /// LLVM JIT optimization level (`O0` through `O3`).
    pub opt_level: OptimizationLevel,
    /// Whether to retain textual LLVM IR on compiled modules.
    pub keep_ir: bool,
}

pub enum HipRepresentation {
    #[cfg(feature = "cpp")]
    Cpp(ComputeKernel),
    Llvm(cubecl_llvm::AmdGpuModule),
}

// `ComputeKernel` does not implement `Debug` (only `Display`, for its rendered
// source), so this is written by hand rather than derived.
impl core::fmt::Debug for HipRepresentation {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            #[cfg(feature = "cpp")]
            HipRepresentation::Cpp(_) => f.write_str("HipRepresentation::Cpp"),
            HipRepresentation::Llvm(module) => f
                .debug_tuple("HipRepresentation::Llvm")
                .field(module)
                .finish(),
        }
    }
}

impl HipRepresentation {
    /// Shared memory the launch must reserve. Both backends give their kernels one block of
    /// dynamic shared memory, so this is what the launch passes as `sharedMemBytes`.
    pub fn shared_memory_size(&self) -> usize {
        match self {
            #[cfg(feature = "cpp")]
            HipRepresentation::Cpp(kernel) => kernel.shared_memory_size,
            HipRepresentation::Llvm(module) => module.shared_memory_size,
        }
    }
}

impl core::fmt::Display for HipRepresentation {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            #[cfg(feature = "cpp")]
            HipRepresentation::Cpp(kernel) => write!(f, "{kernel}"),
            HipRepresentation::Llvm(module) => write!(f, "{module}"),
        }
    }
}

impl Compiler for HipCompiler {
    type Representation = HipRepresentation;
    type CompilationOptions = HipCompilationOptions;

    /// Forwarded from the wrapped backend. The trait's default answers `None`,
    /// which reads as every buffer both read and written -- and that would make
    /// a pure output look like an input, so a relaunch repairing a tainted
    /// buffer would be skipped for reading what it only writes.
    fn buffer_io(repr: &Self::Representation) -> Option<Vec<BufferIOAttr>> {
        match repr {
            #[cfg(feature = "cpp")]
            HipRepresentation::Cpp(kernel) => <CppCompiler<Hip> as Compiler>::buffer_io(kernel),
            HipRepresentation::Llvm(module) => Some(module.io.clone()),
        }
    }

    fn compile(
        &mut self,
        kernel: KernelDefinition,
        options: &Self::CompilationOptions,
    ) -> Result<Self::Representation, CompilationError> {
        match self {
            #[cfg(feature = "cpp")]
            HipCompiler::Cpp(compiler) => Ok(HipRepresentation::Cpp(
                compiler.compile(kernel, &options.cpp)?,
            )),
            HipCompiler::Llvm(compiler) => {
                let pliron_options = cubecl_llvm::PlironOptions {
                    // The HIP entry ABI has no parameter block to put them in.
                    grid_constants: false,
                    arch: options.arch.clone(),
                    opt_level: options.opt_level,
                    keep_ir: options.keep_ir,
                    ..Default::default()
                };
                match compiler.compile(kernel, &pliron_options)? {
                    cubecl_llvm::PlironArtifact::AmdGpuCode(module) => {
                        Ok(HipRepresentation::Llvm(module))
                    }
                    #[allow(unreachable_patterns)]
                    _ => unreachable!("the HIP runtime always configures LlvmTarget::AmdGpu"),
                }
            }
        }
    }

    fn extension(&self) -> &'static str {
        match self {
            #[cfg(feature = "cpp")]
            HipCompiler::Cpp(compiler) => compiler.extension(),
            HipCompiler::Llvm(_) => "ll",
        }
    }

    fn lang_tag(&self) -> &'static str {
        match self {
            #[cfg(feature = "cpp")]
            HipCompiler::Cpp(compiler) => compiler.lang_tag(),
            HipCompiler::Llvm(compiler) => compiler.lang_tag(),
        }
    }
}
