//! Device-independent wgpu compilation from a kernel to a shareable shader artifact.

use alloc::sync::Arc;
use core::marker::PhantomData;

use crate::{AutoRepresentation, CompilerInfo, WgpuCompiler};
use cubecl_core::{WgpuCompilationOptions, prelude::*};
use cubecl_environment::environment::BuildStamp;
use cubecl_ir::DeviceProperties;
use cubecl_server::compiler::{ArtifactCompiler, ArtifactId, CompilationRecording, KernelCacheKey};
use cubecl_server::kernel::{BufferIOAttr, CompiledKernel, CubeKernel, DebugInformation};
use cubecl_server::logging::ServerLogger;
use cubecl_server::validation::{validate_cube_dim, validate_units};

use super::pipelines::MetadataLayout;

/// Compiles kernels to a device-independent shader using `C`, the shader language configured for a
/// wgpu backend and option set.
#[derive(Debug)]
pub struct WgpuArtifactCompiler<C> {
    properties: DeviceProperties,
    options: WgpuCompilationOptions,
    backend: wgpu::Backend,
    #[cfg(feature = "spirv")]
    properties_hash: u64,
    _compiler: PhantomData<fn() -> C>,
}

impl<C> WgpuArtifactCompiler<C> {
    /// Creates a device-independent compiler for `backend` with `properties` and `options`.
    pub fn new(
        properties: DeviceProperties,
        options: WgpuCompilationOptions,
        backend: wgpu::Backend,
        #[cfg(feature = "spirv")] properties_hash: u64,
    ) -> Self {
        Self {
            properties,
            options,
            backend,
            #[cfg(feature = "spirv")]
            properties_hash,
            _compiler: PhantomData,
        }
    }

    /// Returns the Vulkan compilation options when `C` compiles to SPIR-V for this compiler's
    /// backend and compilation options, or `None` when another shader language is selected.
    #[cfg(feature = "spirv")]
    pub fn spirv_options(&self) -> Option<&cubecl_core::VulkanCompilationOptions>
    where
        C: WgpuCompiler,
    {
        use cubecl_core::Compiler;

        (C::init(self.backend, &self.options).lang_tag() == cubecl_spirv::SpirvCompiler.lang_tag())
            .then_some(&self.options.vulkan)
    }
}

/// Device-independent compiled shader and metadata required to build and dispatch a pipeline.
pub struct WgpuShader {
    pub entrypoint_name: String,
    /// The shader's text: what a module is built from unless `repr` says
    /// the device takes something else.
    pub source: String,
    /// The tag of the language `source` is written in.
    pub lang: &'static str,
    pub repr: Option<AutoRepresentation>,
    pub compiler_info: CompilerInfo,
    pub io: Option<Arc<[BufferIOAttr]>>,
}

impl<C: WgpuCompiler> ArtifactCompiler for WgpuArtifactCompiler<C> {
    type Variant = MetadataLayout;
    type Lowered = CompiledKernel<C>;
    type Artifact = WgpuShader;
    #[cfg(feature = "spirv")]
    type Stored = cubecl_spirv::SpirvCacheEntry;
    #[cfg(not(feature = "spirv"))]
    type Stored = ();

    fn compile_ir(
        &self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<MetadataLayout>,
        recording: &mut CompilationRecording,
        logger: &ServerLogger,
    ) -> Result<Self::Lowered, LaunchError> {
        validate_cube_dim(&self.properties, &id.kernel)?;
        validate_units(&self.properties, &id.kernel)?;

        let mut compiler = C::init(self.backend, &self.options);
        let mut lowered = CompiledKernel::lower(kernel, recording, |definition| {
            compiler.compile_kernel(kernel, definition, &self.options)
        })?;

        if logger.compilation_source_activated() {
            lowered.debug_info = Some(DebugInformation::new(
                compiler.lang_tag(),
                id.kernel.clone(),
            ));
        }
        logger.log_compilation(&lowered);

        compiler.validate_ir(&lowered.repr, &self.properties)?;

        Ok(lowered)
    }

    fn compile_artifact(
        &self,
        _id: &ArtifactId<MetadataLayout>,
        mut lowered: Self::Lowered,
    ) -> Result<WgpuShader, LaunchError> {
        let compiler = C::init(self.backend, &self.options);
        // The compiled kernel's per-buffer answer, before the repr is
        // consumed: what the write scope stages from.
        let io = lowered.io.take().map(Arc::from);
        let (compiler_info, repr) = compiler.normalize_repr(lowered.repr);

        Ok(WgpuShader {
            entrypoint_name: lowered.entrypoint_name,
            source: lowered.source,
            lang: compiler.lang_tag(),
            repr,
            compiler_info,
            io,
        })
    }

    fn store_key(&self, id: &ArtifactId<MetadataLayout>, built_by: BuildStamp) -> KernelCacheKey {
        #[cfg(feature = "spirv")]
        {
            KernelCacheKey::new(&id.kernel, built_by).in_variant(self.properties_hash.into())
        }
        #[cfg(not(feature = "spirv"))]
        {
            KernelCacheKey::from_artifact_id(id, built_by)
        }
    }

    fn encode_stored(&self, artifact: &WgpuShader) -> Option<Self::Stored> {
        #[cfg(feature = "spirv")]
        {
            match &artifact.repr {
                Some(AutoRepresentation::SpirV(kernel)) => {
                    Some(cubecl_spirv::SpirvCacheEntry::new(
                        artifact.entrypoint_name.clone(),
                        kernel.clone(),
                    ))
                }
                _ => None,
            }
        }
        #[cfg(not(feature = "spirv"))]
        {
            let _ = artifact;
            None
        }
    }

    fn decode_stored(
        &self,
        _id: &ArtifactId<MetadataLayout>,
        #[cfg_attr(not(feature = "spirv"), allow(unused_variables))] stored: Self::Stored,
    ) -> Option<WgpuShader> {
        #[cfg(feature = "spirv")]
        {
            use crate::ParamsTransfer;

            log::trace!("Using SPIR-V cache");

            let params_transfer = match stored.kernel.immediate_size {
                Some(_) => ParamsTransfer::Immediate,
                None => ParamsTransfer::Uniform,
            };
            Some(WgpuShader {
                entrypoint_name: stored.entrypoint_name,
                // SPIR-V reaches the device as an assembled module, never as text.
                source: String::new(),
                lang: "spv",
                io: stored.kernel.io.clone().map(Arc::from),
                repr: Some(AutoRepresentation::SpirV(stored.kernel)),
                compiler_info: CompilerInfo::Vulkan { params_transfer },
            })
        }
        #[cfg(not(feature = "spirv"))]
        {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl_common::profile::TimingMethod;
    use cubecl_ir::{
        DeviceIdentity, HardwareProperties, MemoryDeviceProperties, features::Features,
    };

    fn test_compiler() -> WgpuArtifactCompiler<crate::AutoCompiler> {
        let properties = DeviceProperties::new(
            Features::default(),
            MemoryDeviceProperties::new(1024, 4),
            HardwareProperties {
                load_width: 128,
                vector_register_count: None,
                max_unit_register_count: None,
                plane_size_min: 32,
                plane_size_max: 32,
                max_bindings: 16,
                max_shared_memory_size: 16384,
                max_cube_count: (65535, 65535, 65535),
                max_units_per_cube: 256,
                max_cube_dim: (256, 256, 64),
                num_streaming_multiprocessors: None,
                num_tensor_cores: None,
                min_tensor_cores_dim: None,
                num_cpu_cores: None,
                num_cpu_physical_cores: None,
                last_level_cache_size: None,
                max_vector_size: 4,
                cube_mma_reserved_shared_memory: 0,
            },
            TimingMethod::System,
            DeviceIdentity::default(),
        );
        WgpuArtifactCompiler::new(
            properties,
            WgpuCompilationOptions::default(),
            wgpu::Backend::Vulkan,
            #[cfg(feature = "spirv")]
            0x1234_5678,
        )
    }

    fn test_shader(repr: Option<AutoRepresentation>) -> WgpuShader {
        WgpuShader {
            entrypoint_name: String::from("test_kernel"),
            source: String::from("// shader"),
            lang: "spv",
            repr,
            compiler_info: CompilerInfo::WGSL,
            io: Some(Arc::from([BufferIOAttr::ReadWrite])),
        }
    }

    #[test]
    fn encode_stored_returns_none_without_repr() {
        let compiler = test_compiler();
        let shader = test_shader(None);
        assert!(compiler.encode_stored(&shader).is_none());
    }

    #[cfg(not(feature = "spirv"))]
    #[test]
    fn decode_stored_returns_none_without_spirv() {
        let compiler = test_compiler();
        let id = ArtifactId {
            kernel: KernelId::new::<()>(),
            variant: MetadataLayout::Absent,
        };
        assert!(compiler.decode_stored(&id, ()).is_none());
    }

    #[cfg(feature = "spirv")]
    #[test]
    fn encode_and_decode_stored_round_trips_spirv_shader() {
        let compiler = test_compiler();
        let kernel = cubecl_spirv::SpirvKernel {
            module: None,
            assembled_module: vec![0x0723_0203, 0x0001_0500],
            bindings: vec![Visibility::ReadWrite],
            io: Some(vec![BufferIOAttr::ReadWrite]),
            shared_size: 64,
            immediate_size: Some(16),
            info_visibility: Visibility::Uniform,
        };
        let mut shader = test_shader(Some(AutoRepresentation::SpirV(kernel.clone())));
        shader.compiler_info = CompilerInfo::Vulkan {
            params_transfer: crate::ParamsTransfer::Immediate,
        };

        let stored = compiler
            .encode_stored(&shader)
            .expect("SPIR-V shader should encode for storage");
        let id = ArtifactId {
            kernel: KernelId::new::<()>(),
            variant: MetadataLayout::Static,
        };
        let decoded = compiler
            .decode_stored(&id, stored)
            .expect("stored SPIR-V entry should decode back into a shader");

        assert_eq!(decoded.entrypoint_name, shader.entrypoint_name);
        assert!(decoded.source.is_empty());
        assert_eq!(decoded.lang, "spv");
        assert_eq!(decoded.compiler_info, shader.compiler_info);
        assert_eq!(decoded.io, shader.io);
        assert_eq!(
            decoded.repr.as_ref().and_then(AutoRepresentation::as_spirv),
            Some(&kernel)
        );
    }

    #[cfg(feature = "spirv")]
    #[test]
    fn decode_stored_selects_uniform_transfer_without_immediate_size() {
        let compiler = test_compiler();
        let kernel = cubecl_spirv::SpirvKernel {
            module: None,
            assembled_module: vec![0x0723_0203],
            bindings: vec![Visibility::Read],
            io: None,
            shared_size: 0,
            immediate_size: None,
            info_visibility: Visibility::Uniform,
        };
        let stored = cubecl_spirv::SpirvCacheEntry::new(String::from("uniform_kernel"), kernel);
        let id = ArtifactId {
            kernel: KernelId::new::<()>(),
            variant: MetadataLayout::Dynamic,
        };

        let decoded = compiler
            .decode_stored(&id, stored)
            .expect("stored SPIR-V entry should decode");

        assert_eq!(
            decoded.compiler_info,
            CompilerInfo::Vulkan {
                params_transfer: crate::ParamsTransfer::Uniform,
            }
        );
        assert!(decoded.io.is_none());
    }

    #[cfg(feature = "spirv")]
    #[test]
    fn store_key_scopes_by_properties_hash() {
        let compiler = test_compiler();
        let built_by = BuildStamp { hash: 99 };
        let id = ArtifactId {
            kernel: KernelId::new::<()>(),
            variant: MetadataLayout::Dynamic,
        };

        assert_eq!(
            compiler.store_key(&id, built_by),
            KernelCacheKey::new(&id.kernel, built_by).in_variant(0x1234_5678u64.into())
        );
    }
}
