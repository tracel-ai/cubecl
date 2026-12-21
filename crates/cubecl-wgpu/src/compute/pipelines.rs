//! The half of wgpu's compilation that needs the server: the SPIR-V store,
//! and the pipelines it hands out.

#[cfg(feature = "spirv")]
use alloc::sync::Arc;

use crate::{WgpuCompiledKernel, WgpuCompiler};
use cubecl_core::server::MetadataBindingInfo;
#[cfg(feature = "spirv")]
use cubecl_environment::persistence::Store;
use cubecl_server::compiler::{ArtifactId, CompilationError, CompilationTarget, TargetInfo};
#[cfg(feature = "spirv")]
use cubecl_server::compiler::{KernelCacheKey, store_compiled};

use super::artifact::{WgpuArtifact, WgpuArtifactCompiler};

/// What a launch's metadata binding is, as far as the pipeline layout that
/// receives it is concerned: the part of a launch, beyond its kernel, that a
/// pipeline is built for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetadataLayout {
    /// The launch passes no metadata, so the layout has no binding for it.
    Absent,
    /// Every value is known when the kernel is compiled; a backend that can
    /// may bind it as a uniform.
    Static,
    /// Part of it is sized at launch, so it is bound as a storage buffer.
    Dynamic,
}

/// The layout `info` is bound with.
impl From<&MetadataBindingInfo> for MetadataLayout {
    fn from(info: &MetadataBindingInfo) -> Self {
        if info.data.is_empty() {
            Self::Absent
        } else if info.dynamic_metadata_offset >= info.data.len() {
            Self::Static
        } else {
            Self::Dynamic
        }
    }
}

/// Builds wgpu pipelines for one device, from the SPIR-V store when it holds
/// the kernel and from [`WgpuArtifactCompiler`] when it does not.
#[derive(Debug)]
pub struct WgpuPipelines<C> {
    compiler: WgpuArtifactCompiler<C>,
    #[cfg(feature = "spirv")]
    spirv_store: Option<Store<KernelCacheKey, cubecl_spirv::SpirvCacheEntry>>,
    /// What the SPIR-V store's keys are scoped by beside the kernel: SPIR-V
    /// compiled for one set of device properties is not valid for another.
    #[cfg(feature = "spirv")]
    properties_hash: u64,
    #[cfg(feature = "spirv")]
    built_by: cubecl_environment::environment::BuildStamp,
    /// Stable scope identifying compatible SPIR-V targets across devices, or `None` when the
    /// compiler does not emit SPIR-V.
    #[cfg(feature = "spirv")]
    scope: Option<alloc::string::String>,
}

impl<C: WgpuCompiler> WgpuPipelines<C> {
    /// Pipelines built by `compiler`'s device, with nothing built yet.
    ///
    /// # Assumptions
    ///
    /// When SPIR-V is enabled, `fingerprint` and `properties_hash` describe `compiler`'s adapter
    /// and device properties.
    pub fn new(
        compiler: WgpuArtifactCompiler<C>,
        #[cfg(feature = "spirv")] spirv_store: Option<
            Store<KernelCacheKey, cubecl_spirv::SpirvCacheEntry>,
        >,
        #[cfg(feature = "spirv")] fingerprint: alloc::string::String,
        #[cfg(feature = "spirv")] properties_hash: u64,
    ) -> Self {
        #[cfg(feature = "spirv")]
        let scope = compiler
            .spirv_options()
            .map(|vulkan| spirv_scope(&fingerprint, properties_hash, vulkan));
        Self {
            compiler,
            #[cfg(feature = "spirv")]
            spirv_store,
            #[cfg(feature = "spirv")]
            properties_hash,
            #[cfg(feature = "spirv")]
            built_by: cubecl_environment::environment::BuildStamp::current(),
            #[cfg(feature = "spirv")]
            scope,
        }
    }
}

impl<C: WgpuCompiler> CompilationTarget for WgpuPipelines<C> {
    type Compiler = WgpuArtifactCompiler<C>;
    type Loaded = WgpuCompiledKernel;

    /// WGSL is compiled by the driver on every run, so without the SPIR-V
    /// store there is nothing persisted for a switch to invalidate.
    fn info(&self) -> TargetInfo<'_, WgpuArtifactCompiler<C>> {
        #[cfg(feature = "spirv")]
        let (persists, compilation_scope) = (self.spirv_store.is_some(), self.scope.as_deref());
        #[cfg(not(feature = "spirv"))]
        let (persists, compilation_scope) = (false, None);
        TargetInfo {
            compiler: &self.compiler,
            persists,
            compilation_scope,
        }
    }

    #[allow(unused_variables)]
    fn stored(&mut self, id: &ArtifactId<MetadataLayout>) -> Option<WgpuArtifact> {
        #[cfg(not(feature = "spirv"))]
        return None;

        #[cfg(feature = "spirv")]
        {
            use crate::{AutoRepresentation, CompilerInfo, ParamsTransfer};

            let key = KernelCacheKey::new(&id.kernel, self.built_by)
                .in_variant(self.properties_hash.into());
            let entry = self.spirv_store.as_mut()?.remove(&key)?;
            log::trace!("Using SPIR-V cache");

            let params_transfer = match entry.kernel.immediate_size {
                Some(_) => ParamsTransfer::Immediate,
                None => ParamsTransfer::Uniform,
            };
            Some(WgpuArtifact {
                entrypoint_name: entry.entrypoint_name,
                // SPIR-V reaches the device as an assembled module, never as text.
                source: String::new(),
                lang: "spv",
                io: entry.kernel.io.clone().map(Arc::from),
                repr: Some(AutoRepresentation::SpirV(entry.kernel)),
                compiler_info: CompilerInfo::Vulkan { params_transfer },
                pipeline: None,
            })
        }
    }

    /// The pipeline finalizing built, or, for an artifact read from the
    /// store, the one built now.
    fn load(
        &mut self,
        id: &ArtifactId<MetadataLayout>,
        artifact: &WgpuArtifact,
    ) -> Result<WgpuCompiledKernel, CompilationError> {
        match &artifact.pipeline {
            Some(pipeline) => Ok(pipeline.clone()),
            None => self.compiler.build(id, artifact),
        }
    }

    /// Only a SPIR-V kernel is stored: any other build changes nothing.
    #[allow(unused_variables)]
    fn store(
        &mut self,
        id: &ArtifactId<MetadataLayout>,
        artifact: WgpuArtifact,
        _source: Option<&str>,
    ) -> bool {
        #[cfg(not(feature = "spirv"))]
        return false;

        #[cfg(feature = "spirv")]
        {
            let (Some(store), Some(crate::AutoRepresentation::SpirV(kernel))) =
                (self.spirv_store.as_mut(), artifact.repr)
            else {
                return false;
            };
            let key = KernelCacheKey::new(&id.kernel, self.built_by)
                .in_variant(self.properties_hash.into());
            store_compiled(
                store,
                key,
                cubecl_spirv::SpirvCacheEntry::new(artifact.entrypoint_name, kernel),
            )
        }
    }
}

/// Builds a stable SPIR-V compilation scope covering adapter identity, device properties, and
/// Vulkan compilation options, even when persistent caching is disabled.
#[cfg(feature = "spirv")]
fn spirv_scope(
    fingerprint: &str,
    properties_hash: u64,
    vulkan: &cubecl_core::VulkanCompilationOptions,
) -> alloc::string::String {
    use cubecl_environment::persistence::Namespace;
    use cubecl_server::compiler::ArtifactRoot;

    let options_hash = vulkan_options_hash(vulkan);
    let namespace = Namespace::scoped(ArtifactRoot::Vulkan.as_str(), fingerprint);
    alloc::format!(
        "{}/{properties_hash:016x}/{options_hash:032x}",
        namespace.as_str()
    )
}

/// Exhaustively hashes every field of [`cubecl_core::VulkanCompilationOptions`] so targets with
/// incompatible SPIR-V feature flags or limits never share compiled modules.
#[cfg(feature = "spirv")]
fn vulkan_options_hash(vulkan: &cubecl_core::VulkanCompilationOptions) -> u128 {
    let cubecl_core::VulkanCompilationOptions {
        supports_fp_fast_math,
        supports_f64_signed_zero_inf_nan_preserve,
        supports_explicit_smem,
        supports_long_vectors,
        supports_arbitrary_bitwise,
        supports_uniform_standard_layout,
        supports_uniform_unsized_array,
        supports_float8,
        supports_dp4a,
        supports_non_semantic_info,
        max_spirv_version,
        max_vector_size,
        push_constant_size,
    } = *vulkan;
    cubecl_common::hash::StableHasher::hash_one(&(
        [
            supports_fp_fast_math,
            supports_f64_signed_zero_inf_nan_preserve,
            supports_explicit_smem,
            supports_long_vectors,
            supports_arbitrary_bitwise,
            supports_uniform_standard_layout,
            supports_uniform_unsized_array,
            supports_float8,
            supports_dp4a,
            supports_non_semantic_info,
        ],
        max_spirv_version,
        max_vector_size,
        push_constant_size,
    ))
}

#[cfg(all(test, feature = "spirv"))]
mod tests {
    use super::spirv_scope;
    use crate::{AutoCompiler, WgpuCompiler, WgslCompiler};
    use cubecl_core::{Compiler, VulkanCompilationOptions, WgpuCompilationOptions};

    #[test]
    fn spirv_scope_separates_adapter_fingerprints() {
        let vulkan = VulkanCompilationOptions::default();
        assert_ne!(
            spirv_scope("spirv_4098_29772", 0x1234, &vulkan),
            spirv_scope("spirv_4318_9999", 0x1234, &vulkan),
        );
    }

    #[test]
    fn spirv_scope_separates_vulkan_compilation_options() {
        let base = VulkanCompilationOptions::default();
        let with_dp4a = VulkanCompilationOptions {
            supports_dp4a: true,
            ..base
        };
        assert_ne!(
            spirv_scope("spirv_4098_29772", 0x1234, &base),
            spirv_scope("spirv_4098_29772", 0x1234, &with_dp4a),
        );
    }

    #[test]
    fn spirv_scope_separates_properties_hashes() {
        let vulkan = VulkanCompilationOptions::default();
        assert_ne!(
            spirv_scope("spirv_4098_29772", 0x1234, &vulkan),
            spirv_scope("spirv_4098_29772", 0x5678, &vulkan),
        );
    }

    #[test]
    fn wgsl_compiler_on_vulkan_does_not_select_spirv() {
        let options = WgpuCompilationOptions {
            supports_vulkan_compiler: true,
            ..Default::default()
        };
        let spirv_tag = cubecl_spirv::SpirvCompiler.lang_tag();
        assert_eq!(
            AutoCompiler::init(wgpu::Backend::Vulkan, &options).lang_tag(),
            spirv_tag
        );
        assert_ne!(
            WgslCompiler::init(wgpu::Backend::Vulkan, &options).lang_tag(),
            spirv_tag
        );
    }
}
