//! Device-thread loader for Metal compute pipelines and target descriptor construction.

use crate::compute::artifact::{MetalArtifactCompiler, MslCacheEntry};
use crate::compute::preparer::MetalPipelinePreparer;
use cubecl_core::prelude::CubeDim;
use cubecl_server::compiler::{
    ArtifactId, ArtifactRoot, CompilationError, CompilationScope, DeviceLoader, PersistenceSpec,
    TargetDescriptor,
};
use cubecl_server::kernel::BufferIOAttr;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLComputePipelineState, MTLSize};

/// A compute pipeline and what launching it needs.
#[derive(Debug, Clone)]
pub struct MetalCompiledKernel {
    pub(crate) pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(crate) cube_dim: CubeDim,
    /// What the kernel does with each buffer binding, by buffer position --
    /// the compiler's answer, carried here because on a cache hit nothing
    /// else of the compilation survives. `None` for entries persisted before
    /// the answer existed, which the launch path reads as every buffer both
    /// read and written.
    pub(crate) io: Option<std::sync::Arc<[BufferIOAttr]>>,
}

impl MetalCompiledKernel {
    /// The threadgroup every dispatch of the kernel runs: its cube dim.
    pub(crate) fn threads_per_threadgroup(&self) -> MTLSize {
        MTLSize {
            width: self.cube_dim.x as usize,
            height: self.cube_dim.y as usize,
            depth: self.cube_dim.z as usize,
        }
    }
}

/// Device-thread loader receiving Metal compute pipelines prepared by [`MetalPipelinePreparer`].
#[derive(Debug, Default)]
pub struct MetalDeviceLoader;

impl MetalDeviceLoader {
    /// Creates a new Metal device loader.
    pub fn new() -> Self {
        Self
    }

    /// Builds the compilation target descriptor scoped to `device_key`.
    ///
    /// The MSL is emitted from device-derived compilation options and validated against the
    /// device's shared-memory limit, so the device name keeps artifacts compiled for another GPU
    /// isolated across both cross-device sharing and persistent storage.
    pub fn target_descriptor(device_key: &str) -> TargetDescriptor {
        let fingerprint = format!("msl_{device_key}");
        TargetDescriptor {
            scope: Some(CompilationScope::from_root(
                ArtifactRoot::Metal,
                &fingerprint,
            )),
            persistence: PersistenceSpec::ByKernel {
                root: ArtifactRoot::Metal,
                fingerprint,
            },
        }
    }
}

impl DeviceLoader for MetalDeviceLoader {
    type Compiler = MetalArtifactCompiler;
    type Preparer = MetalPipelinePreparer;
    type Loaded = MetalCompiledKernel;

    fn load(
        &mut self,
        _id: &ArtifactId<()>,
        prepared: MetalCompiledKernel,
        _artifact: &MslCacheEntry,
    ) -> Result<MetalCompiledKernel, CompilationError> {
        Ok(prepared)
    }
}
