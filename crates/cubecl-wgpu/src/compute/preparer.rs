//! Per-device wgpu shader module and compute pipeline preparation executed on the compilation
//! server's worker pool.

use alloc::sync::Arc;
use std::borrow::Cow;

#[cfg(all(feature = "msl", target_os = "macos"))]
use crate::backend::metal;
#[cfg(feature = "spirv")]
use crate::backend::vulkan;
use crate::backend::{ModuleSource, wgsl};
use crate::{AutoRepresentationRef, WgpuCompiledKernel};
use cubecl_core::{ExecutionMode, prelude::*};
use cubecl_server::compiler::{ArtifactId, CompilationError, DevicePreparer};
use wgpu::{
    BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingType, BufferBindingType,
    ComputePipeline, PipelineLayoutDescriptor, ShaderModule, ShaderModuleDescriptor, ShaderStages,
};

use super::artifact::WgpuShader;
use super::pipelines::MetadataLayout;

/// Builds shader modules and compute pipelines for one wgpu device on the compilation server's
/// worker pool.
///
/// The device is shared by every worker preparing pipelines at once: wgpu's device is `Sync`, and
/// the error scopes [`validated`](Self::validated) reads a creation's refusal from are per thread.
#[derive(Debug)]
pub struct WgpuPipelinePreparer {
    device: wgpu::Device,
}

impl WgpuPipelinePreparer {
    /// Creates a pipeline preparer targeting `device`.
    pub fn new(device: wgpu::Device) -> Self {
        Self { device }
    }
}

impl DevicePreparer for WgpuPipelinePreparer {
    type Variant = MetadataLayout;
    type Artifact = WgpuShader;
    type Prepared = WgpuCompiledKernel;

    fn prepare(
        &self,
        id: &ArtifactId<MetadataLayout>,
        artifact: &WgpuShader,
    ) -> Result<WgpuCompiledKernel, CompilationError> {
        let repr = artifact.repr.as_ref().map(|repr| repr.as_ref());
        let module = self.create_module(
            &artifact.entrypoint_name,
            id.kernel.cube_dim().into(),
            ModuleSource::resolve(repr, artifact.lang, &artifact.source)?,
            id.kernel.mode(),
        )?;
        let pipeline = self.create_pipeline(&artifact.entrypoint_name, repr, module, id.variant)?;
        Ok(WgpuCompiledKernel {
            pipeline,
            compiler_info: artifact.compiler_info,
            io: artifact.io.clone(),
        })
    }
}

impl WgpuPipelinePreparer {
    #[allow(unused_variables)]
    fn create_module(
        &self,
        entrypoint_name: &str,
        cube_dim: CubeDim,
        source: ModuleSource<'_>,
        mode: ExecutionMode,
    ) -> Result<ShaderModule, CompilationError> {
        match source {
            #[cfg(feature = "spirv")]
            ModuleSource::SpirV(repr) => self
                .validated(|| unsafe {
                    self.device.create_shader_module_passthrough(
                        wgpu::ShaderModuleDescriptorPassthrough {
                            label: Some(entrypoint_name),
                            spirv: Some(Cow::Borrowed(&repr.assembled_module)),
                            entry_points: Cow::Borrowed(&[wgpu::PassthroughShaderEntryPoint {
                                name: entrypoint_name.into(),
                                workgroup_size: cube_dim.into(),
                            }]),
                            ..Default::default()
                        },
                    )
                })
                .map_err(|err| refused("SPIR-V module", entrypoint_name, err)),
            #[cfg(all(feature = "msl", target_os = "macos"))]
            ModuleSource::Msl(source) => self
                .validated(|| unsafe {
                    let source = with_safe_msl_math(source);
                    self.device.create_shader_module_passthrough(
                        wgpu::ShaderModuleDescriptorPassthrough {
                            label: Some(entrypoint_name),
                            msl: Some(source),
                            entry_points: Cow::Borrowed(&[wgpu::PassthroughShaderEntryPoint {
                                name: entrypoint_name.into(),
                                workgroup_size: cube_dim.into(),
                            }]),
                            ..Default::default()
                        },
                    )
                })
                .map_err(|err| refused("MSL module", entrypoint_name, err)),
            ModuleSource::Wgsl(source) => self.create_wgsl_module(entrypoint_name, source, mode),
        }
    }

    fn create_wgsl_module(
        &self,
        entrypoint_name: &str,
        source: &str,
        mode: ExecutionMode,
    ) -> Result<ShaderModule, CompilationError> {
        let checks = wgpu::ShaderRuntimeChecks {
            // Cube does not need wgpu bounds checks - OOB behaviour is instead
            // checked by cube (if enabled).
            // This is because the WebGPU specification only makes loose guarantees that Cube can't rely on.
            bounds_checks: false,
            // Loop bounds are only checked in checked mode.
            force_loop_bounding: mode == ExecutionMode::Checked,
            ..wgpu::ShaderRuntimeChecks::unchecked()
        };

        log::trace!("[cubecl-wgpu] compiling WGSL module `{entrypoint_name}`\n{source}");

        let error_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);

        // SAFETY: Cube guarantees OOB safety when launching in checked mode. Launching in unchecked mode
        // is only available through the use of unsafe code.
        let module = unsafe {
            self.device.create_shader_module_trusted(
                ShaderModuleDescriptor {
                    label: Some(entrypoint_name),
                    source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(source)),
                },
                checks,
            )
        };

        // `pop()` detaches from the LIFO stack immediately; only the
        // result is async. Safe to interleave with other push/pops.
        let err_future = error_scope.pop();

        #[cfg(not(target_family = "wasm"))]
        if let Some(err) = cubecl_environment::future::block_on(err_future) {
            log::error!(
                "[cubecl-wgpu] WGSL compilation failed for kernel `{entrypoint_name}`:\n{err}\n--- shader source ({} bytes) ---\n{source}\n--- end shader ---",
                source.len()
            );
            return Err(CompilationError::Generic {
                reason: format!("WGSL compilation failed for kernel `{entrypoint_name}`: {err}"),
                backtrace: cubecl_environment::backtrace::BackTrace::capture(),
            });
        }

        // On wasm we can't block; spawn a task that awaits the pop
        // future and logs.
        #[cfg(target_family = "wasm")]
        {
            let entrypoint_name = entrypoint_name.to_string();
            let source = source.to_string();
            wasm_bindgen_futures::spawn_local(async move {
                if let Some(err) = err_future.await {
                    log::error!(
                        "[cubecl-wgpu] WGSL compilation failed for kernel `{entrypoint_name}`:\n{err}\n--- shader source ({} bytes) ---\n{source}\n--- end shader ---",
                        source.len()
                    );
                }
            });
        }

        Ok(module)
    }

    #[allow(unused_variables)]
    fn create_pipeline(
        &self,
        entrypoint_name: &str,
        repr: Option<AutoRepresentationRef<'_>>,
        module: ShaderModule,
        metadata: MetadataLayout,
    ) -> Result<Arc<ComputePipeline>, CompilationError> {
        let bindings_info = match repr {
            Some(AutoRepresentationRef::Wgsl(repr)) => Some(wgsl::bindings(repr, metadata)),
            #[cfg(all(feature = "msl", target_os = "macos"))]
            Some(AutoRepresentationRef::Msl(repr)) => Some(metal::bindings(repr, metadata)),
            #[cfg(feature = "spirv")]
            Some(AutoRepresentationRef::SpirV(repr)) => Some(vulkan::bindings(repr)),
            _ => None,
        };

        let create = || {
            let layout = bindings_info.map(|(bindings, immediate_size)| {
                self.create_pipeline_layout(bindings, immediate_size)
            });

            let pipeline = self
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entrypoint_name),
                    layout: layout.as_ref(),
                    module: &module,
                    entry_point: Some(entrypoint_name),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        zero_initialize_workgroup_memory: false,
                        ..Default::default()
                    },
                    cache: None,
                });
            Arc::new(pipeline)
        };
        self.validated(create)
            .map_err(|err| refused("pipeline", entrypoint_name, err))
    }

    fn create_pipeline_layout(
        &self,
        bindings: Vec<Visibility>,
        immediate_size: usize,
    ) -> wgpu::PipelineLayout {
        if !bindings.is_empty() {
            self.create_bound_pipeline_layout(bindings, immediate_size)
        } else {
            self.create_empty_pipeline_layout(immediate_size)
        }
    }

    fn create_bound_pipeline_layout(
        &self,
        bindings: Vec<Visibility>,
        immediate_size: usize,
    ) -> wgpu::PipelineLayout {
        let entries = bindings
            .into_iter()
            .map(|visibility| match visibility {
                Visibility::Uniform => BufferBindingType::Uniform,
                Visibility::Read => BufferBindingType::Storage { read_only: true },
                Visibility::ReadWrite => BufferBindingType::Storage { read_only: false },
            })
            .enumerate()
            .map(|(i, ty)| BindGroupLayoutEntry {
                binding: i as u32,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::Buffer {
                    ty,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect::<Vec<_>>();
        let layout = self
            .device
            .create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: None,
                entries: &entries,
            });
        self.device
            .create_pipeline_layout(&PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&layout)],
                immediate_size: immediate_size as u32,
            })
    }

    fn create_empty_pipeline_layout(&self, immediate_size: usize) -> wgpu::PipelineLayout {
        self.device
            .create_pipeline_layout(&PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[],
                immediate_size: immediate_size as u32,
            })
    }

    /// Creates a device object under validation and internal error scopes, and returns what the
    /// device reported against it.
    ///
    /// wgpu reports a creation it refuses as an uncaptured device error, which panics the thread
    /// polling the device and leaves a read of the launch's outputs returning whatever they held.
    /// The scopes make the refusal the launch's error, which the outputs then carry. Blocks until
    /// the device has validated the creation; on wasm, which cannot block, the creation is
    /// unchecked.
    fn validated<T>(&self, create: impl FnOnce() -> T) -> Result<T, wgpu::Error> {
        #[cfg(target_family = "wasm")]
        return Ok(create());

        #[cfg(not(target_family = "wasm"))]
        {
            // A passthrough module the backend fails to compile is reported as internal, a
            // layout past the device's limits as validation. Both are refusals.
            let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let internal = self.device.push_error_scope(wgpu::ErrorFilter::Internal);
            let created = create();
            let internal = internal.pop();
            let validation = validation.pop();
            let refusal =
                cubecl_environment::future::block_on(async { internal.await.or(validation.await) });
            match refusal {
                Some(err) => Err(err),
                None => Ok(created),
            }
        }
    }
}

/// The error a launch returns when the device refuses to create one of its objects.
fn refused(object: &str, entrypoint_name: &str, err: wgpu::Error) -> CompilationError {
    log::error!(
        "[cubecl-wgpu] the device refused the {object} of kernel `{entrypoint_name}`: {err}"
    );
    CompilationError::Generic {
        reason: format!("the device refused the {object} of kernel `{entrypoint_name}`: {err}"),
        backtrace: cubecl_environment::backtrace::BackTrace::capture(),
    }
}

#[cfg(any(test, all(feature = "msl", target_os = "macos")))]
const MSL_SAFE_MATH_PRAGMA: &str = "#if __METAL_VERSION__ >= 320\n\
#pragma METAL fp math_mode(safe)\n\
#else\n\
#pragma clang fp reassociate(off)\n\
#endif\n";

/// Prepends the Metal safe floating-point math pragma to passthrough MSL sources (#2637).
///
/// `wgpu-hal` compiles passthrough MSL with a default `MTLCompileOptions`, leaving Apple's
/// default `fast` math mode active (`cubecl-metal` sets `MTLMathMode::Safe`). Prepending the
/// pragma aligns both Metal runtimes without modifying `wgpu`, while falling back to disabling
/// algebraic reassociation on Metal Shading Language versions older than 3.2.
#[cfg(any(test, all(feature = "msl", target_os = "macos")))]
fn with_safe_msl_math(source: &str) -> Cow<'_, str> {
    if source.contains("#pragma METAL fp math_mode") {
        return Cow::Borrowed(source);
    }
    let mut patched = String::with_capacity(MSL_SAFE_MATH_PRAGMA.len() + source.len());
    patched.push_str(MSL_SAFE_MATH_PRAGMA);
    patched.push_str(source);
    Cow::Owned(patched)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepends_safe_math_pragma_to_msl_source() {
        let msl = "#include <metal_stdlib>\nusing namespace metal;\n";
        let patched = with_safe_msl_math(msl);
        assert!(matches!(patched, Cow::Owned(_)));
        assert!(patched.starts_with(MSL_SAFE_MATH_PRAGMA));
        assert!(patched.ends_with(msl));
        assert!(patched.contains("#pragma METAL fp math_mode(safe)"));
    }

    #[test]
    fn preserves_existing_msl_math_mode_pragma() {
        let msl = "#pragma METAL fp math_mode(safe)\n#include <metal_stdlib>\n";
        let patched = with_safe_msl_math(msl);
        assert!(matches!(patched, Cow::Borrowed(_)));
        assert_eq!(patched, msl);

        let once = with_safe_msl_math("#include <metal_stdlib>\n");
        let guard_patched = with_safe_msl_math(&once);
        assert!(matches!(guard_patched, Cow::Borrowed(_)));
    }
}
