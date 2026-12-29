//! Per-device Metal shader library and compute pipeline preparation executed on the compilation
//! server's worker pool.

use crate::compute::artifact::MslCacheEntry;
use crate::compute::pipelines::MetalCompiledKernel;
use cubecl_common::backtrace::BackTrace;
use cubecl_core::prelude::CubeDim;
use cubecl_server::compiler::{ArtifactId, CompilationError, DevicePreparer};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLCompileOptions, MTLComputePipelineDescriptor, MTLComputePipelineState, MTLDevice,
    MTLLibrary, MTLMathFloatingPointFunctions, MTLMathMode, MTLPipelineOption,
};

/// Builds Metal libraries and compute pipeline states for one Metal device on the compilation
/// server's worker pool.
///
/// The device is shared by every worker preparing pipelines at once: Metal's device and the
/// pipeline states it creates are thread-safe.
#[derive(Debug)]
pub struct MetalPipelinePreparer {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
}

impl MetalPipelinePreparer {
    /// Creates a pipeline preparer targeting `device`.
    pub fn new(device: Retained<ProtocolObject<dyn MTLDevice>>) -> Self {
        Self { device }
    }
}

impl DevicePreparer for MetalPipelinePreparer {
    type Variant = ();
    type Artifact = MslCacheEntry;
    type Prepared = MetalCompiledKernel;

    fn prepare(
        &self,
        _id: &ArtifactId<()>,
        artifact: &MslCacheEntry,
    ) -> Result<MetalCompiledKernel, CompilationError> {
        let cube_dim = artifact.cube_dim.into();
        let pipeline =
            self.create_pipeline(&artifact.source, &artifact.entrypoint_name, cube_dim)?;
        Ok(MetalCompiledKernel {
            pipeline,
            cube_dim,
            io: artifact.io.clone().map(std::sync::Arc::from),
        })
    }
}

impl MetalPipelinePreparer {
    /// Creates a compute pipeline from MSL source code.
    fn create_pipeline(
        &self,
        source: &str,
        entrypoint_name: &str,
        cube_dim: CubeDim,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, CompilationError> {
        objc2::rc::autoreleasepool(|_| {
            self.create_pipeline_inner(source, entrypoint_name, cube_dim)
        })
    }

    fn create_pipeline_inner(
        &self,
        source: &str,
        entrypoint_name: &str,
        cube_dim: CubeDim,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, CompilationError> {
        let source_ns = NSString::from_str(source);

        // Safe math with precise functions, as CUDA, HIP and the CPU runtime compile: a product
        // fuses where the source calls `fma`, not wherever the driver finds one, and NaN and Inf
        // are kept. Fast math is the driver's default.
        let options = MTLCompileOptions::new();
        configure_safe_math(&options);
        let library = self
            .device
            .newLibraryWithSource_options_error(&source_ns, Some(&options))
            .map_err(|err| CompilationError::Generic {
                reason: format!("Failed to compile MSL: {:?}", err.localizedDescription()),
                backtrace: BackTrace::capture(),
            })?;

        let entrypoint_ns = NSString::from_str(entrypoint_name);
        let function = library.newFunctionWithName(&entrypoint_ns).ok_or_else(|| {
            CompilationError::Generic {
                reason: format!("Function '{}' not found in library", entrypoint_name),
                backtrace: BackTrace::capture(),
            }
        })?;

        // Every pipeline can be replayed from an indirect command buffer, which
        // is what a captured graph is: whether a launch ends up in one is not
        // known when its kernel is compiled.
        let descriptor = MTLComputePipelineDescriptor::new();
        descriptor.setComputeFunction(Some(&function));
        descriptor.setSupportIndirectCommandBuffers(true);
        let pipeline = self
            .device
            .newComputePipelineStateWithDescriptor_options_reflection_error(
                &descriptor,
                MTLPipelineOption::None,
                None,
            )
            .map_err(|err| CompilationError::Generic {
                reason: format!(
                    "Failed to create compute pipeline: {:?}",
                    err.localizedDescription()
                ),
                backtrace: BackTrace::capture(),
            })?;

        // A kernel's register and shared-memory use can cap its threadgroup size below the
        // device limit; exceeding it fails the dispatch on the GPU, so reject it at compile time.
        let max_units = pipeline.maxTotalThreadsPerThreadgroup();
        let requested = (cube_dim.x as usize) * (cube_dim.y as usize) * (cube_dim.z as usize);
        if requested > max_units {
            return Err(CompilationError::Generic {
                reason: format!(
                    "Cube dim {}x{}x{} ({requested} units) exceeds this kernel's limit of \
                     {max_units} threads per threadgroup",
                    cube_dim.x, cube_dim.y, cube_dim.z
                ),
                backtrace: BackTrace::capture(),
            });
        }

        Ok(pipeline)
    }
}

/// Configures Metal compilation options for safe math with precise floating-point functions.
fn configure_safe_math(options: &MTLCompileOptions) {
    if objc2::available!(macos = 15.0, ios = 18.0, tvos = 18.0, visionos = 2.0) {
        enable_safe_math_modern(options);
    } else {
        disable_fast_math_legacy(options);
    }
}

fn enable_safe_math_modern(options: &MTLCompileOptions) {
    options.setMathMode(MTLMathMode::Safe);
    options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
}

#[allow(deprecated)]
fn disable_fast_math_legacy(options: &MTLCompileOptions) {
    options.setFastMathEnabled(false);
}
