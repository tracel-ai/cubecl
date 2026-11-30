//! Device-thread loader for wgpu compute pipelines, metadata layout specialization, and SPIR-V
//! target descriptor construction.

use core::marker::PhantomData;

use crate::{WgpuCompiledKernel, WgpuCompiler};
use cubecl_core::server::MetadataBindingInfo;
use cubecl_server::compiler::{ArtifactId, CompilationError, DeviceLoader, TargetDescriptor};
#[cfg(feature = "spirv")]
use cubecl_server::compiler::{ArtifactRoot, CompilationScope, PersistenceSpec};

use super::artifact::{WgpuArtifactCompiler, WgpuShader};
use super::preparer::WgpuPipelinePreparer;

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

/// Device-thread loader receiving wgpu compute pipelines prepared by [`WgpuPipelinePreparer`].
#[derive(Debug)]
pub struct WgpuDeviceLoader<C> {
    _compiler: PhantomData<fn() -> C>,
}

impl<C: WgpuCompiler> WgpuDeviceLoader<C> {
    /// Creates a new wgpu device loader.
    pub fn new() -> Self {
        Self {
            _compiler: PhantomData,
        }
    }

    /// Builds the compilation target descriptor for `compiler`.
    ///
    /// Targets emitting SPIR-V share a compilation scope keyed on adapter identity, device
    /// properties, and Vulkan compilation options and persist under [`ArtifactRoot::Vulkan`].
    /// All other targets run in an isolated unshared scope with persistence disabled.
    #[allow(unused_variables)]
    pub fn target_descriptor(
        compiler: &WgpuArtifactCompiler<C>,
        #[cfg(feature = "spirv")] fingerprint: alloc::string::String,
        #[cfg(feature = "spirv")] properties_hash: u64,
    ) -> TargetDescriptor {
        #[cfg(feature = "spirv")]
        if let Some(vulkan_options) = compiler.spirv_options() {
            return TargetDescriptor {
                scope: Some(CompilationScope::new(spirv_scope(
                    &fingerprint,
                    properties_hash,
                    vulkan_options,
                ))),
                persistence: PersistenceSpec::ByKernel {
                    root: ArtifactRoot::Vulkan,
                    fingerprint,
                },
            };
        }
        TargetDescriptor::unshared()
    }
}

impl<C: WgpuCompiler> Default for WgpuDeviceLoader<C> {
    fn default() -> Self {
        Self::new()
    }
}

impl<C: WgpuCompiler> DeviceLoader for WgpuDeviceLoader<C> {
    type Compiler = WgpuArtifactCompiler<C>;
    type Preparer = WgpuPipelinePreparer;
    type Loaded = WgpuCompiledKernel;

    fn load(
        &mut self,
        _id: &ArtifactId<MetadataLayout>,
        prepared: WgpuCompiledKernel,
        _artifact: &WgpuShader,
    ) -> Result<WgpuCompiledKernel, CompilationError> {
        Ok(prepared)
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
        supports_signed_zero_inf_nan_preserve_f16,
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
            supports_signed_zero_inf_nan_preserve_f16,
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
