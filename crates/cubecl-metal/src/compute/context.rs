//! The device's compiled pipelines, behind the one type the server holds.

use std::sync::Arc;

use crate::compute::artifact::MetalArtifactCompiler;
use crate::compute::pipelines::{MetalCompiledKernel, MetalDeviceLoader};
use crate::compute::preparer::MetalPipelinePreparer;
use cubecl_core::ir::DeviceProperties;
use cubecl_core::server::LaunchError;
use cubecl_server::compiler::{ArtifactId, KernelLoader, SharedKernel};
use cubecl_server::kernel::CubeKernel;
use cubecl_server::logging::ServerLogger;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLDevice;

/// Compiles `CubeCL` IR to MSL and on to `MTLComputePipelineState`, caching results.
#[derive(Debug)]
pub struct MetalContext {
    kernels: KernelLoader<MetalDeviceLoader>,
}

impl MetalContext {
    /// Creates a compilation context for `device` with `properties`, `compilation_options`, and
    /// `logger`.
    pub fn new(
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        properties: DeviceProperties,
        compilation_options: cubecl_cpp::shared::CompilationOptions,
        logger: Arc<ServerLogger>,
    ) -> Self {
        let device_key = device.name().to_string();
        let compiler = Arc::new(MetalArtifactCompiler::new(properties, compilation_options));
        let preparer = Arc::new(MetalPipelinePreparer::new(device));
        let target = MetalDeviceLoader::target_descriptor(&device_key);
        Self {
            kernels: KernelLoader::open(
                compiler,
                preparer,
                MetalDeviceLoader::new(),
                target,
                logger,
            ),
        }
    }

    /// The loader every pipeline of the device loads through.
    pub(crate) fn kernels_mut(&mut self) -> &mut KernelLoader<MetalDeviceLoader> {
        &mut self.kernels
    }

    /// The pipeline for `kernel`, whose id is `id`, compiling it first when
    /// no store holds it.
    pub fn load(
        &mut self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<()>,
    ) -> Result<MetalCompiledKernel, LaunchError> {
        self.kernels.load(kernel, id)
    }

    /// The pipeline for an owned `kernel`, whose id is `id`, compiling it on
    /// the compilation service when no store holds it.
    pub fn load_owned(
        &mut self,
        kernel: SharedKernel,
        id: &ArtifactId<()>,
    ) -> Result<MetalCompiledKernel, LaunchError> {
        self.kernels.load_owned(kernel, id)
    }

    /// Compiles every queued kernel now, rather than inside the next launch.
    pub fn compile_queued(&mut self) {
        self.kernels.compile_queued();
    }
}
