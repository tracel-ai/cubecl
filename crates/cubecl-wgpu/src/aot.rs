//! Register shaders for the active wgpu API and compiler. The driver still builds the pipeline.

use crate::CompilerInfo;
use crate::compute::artifact::WgpuArtifact;
use cubecl_core::prelude::Visibility;
use cubecl_server::compiler::ImageRegistry;
use cubecl_server::kernel::{BufferIOAttr, CubeKernel};

pub use crate::compute::pipelines::MetadataLayout;

/// Text backends require the final binding layout including the metadata buffer.
/// The SPIR-V representation already contains the bindings and immediate size.
#[derive(Clone)]
pub enum Shader {
    Wgsl(String, Vec<Visibility>),
    #[cfg(all(feature = "msl", target_os = "macos"))]
    Msl(String, Vec<Visibility>),
    #[cfg(feature = "spirv")]
    SpirV(cubecl_spirv::SpirvKernel),
}

/// A shader and the buffer access modes in launch order.
#[derive(Clone)]
pub struct NativeImage {
    pub entrypoint_name: String,
    pub shader: Shader,
    pub io: Option<Vec<BufferIOAttr>>,
}

type Target = (wgpu::Backend, String, &'static str, MetadataLayout);
pub(crate) static IMAGES: ImageRegistry<Target, NativeImage> = ImageRegistry::new();

impl NativeImage {
    /// Use the adapter API and the fingerprint from the client's device properties.
    ///
    /// # Safety
    /// The shader must be trusted and match the kernel, target features, binding
    /// layout, access modes and execution mode. Native shaders bypass validation.
    pub unsafe fn register(
        self,
        kernel: &dyn CubeKernel,
        backend: wgpu::Backend,
        fingerprint: String,
        layout: MetadataLayout,
    ) {
        let lang = match &self.shader {
            Shader::Wgsl(..) => "wgsl",
            #[cfg(all(feature = "msl", target_os = "macos"))]
            Shader::Msl(..) => "msl",
            #[cfg(feature = "spirv")]
            Shader::SpirV(_) => "spirv",
        };
        IMAGES.insert(kernel.id(), (backend, fingerprint, lang, layout), self);
    }

    pub(crate) fn artifact(self) -> WgpuArtifact {
        let (source, bindings, lang, compiler_info, repr) = match self.shader {
            Shader::Wgsl(text, bindings) => {
                (text, Some(bindings), "wgsl", CompilerInfo::WGSL, None)
            }
            #[cfg(all(feature = "msl", target_os = "macos"))]
            Shader::Msl(text, bindings) => (text, Some(bindings), "msl", CompilerInfo::Metal, None),
            #[cfg(feature = "spirv")]
            Shader::SpirV(kernel) => {
                let params_transfer = if kernel.immediate_size.is_some() {
                    crate::ParamsTransfer::Immediate
                } else {
                    crate::ParamsTransfer::Uniform
                };
                (
                    String::new(),
                    None,
                    "spirv",
                    CompilerInfo::Vulkan { params_transfer },
                    Some(crate::AutoRepresentation::SpirV(kernel)),
                )
            }
        };
        WgpuArtifact {
            entrypoint_name: self.entrypoint_name,
            source,
            bindings,
            lang,
            repr,
            compiler_info,
            io: self.io.map(Into::into),
            pipeline: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::aot::{MetadataLayout, NativeImage, Shader};
    use crate::{WgpuBackend, WgpuDevice, WgpuRuntime, WgslCompiler};
    use cubecl_core::prelude::*;
    use cubecl_ir::UIntKind;
    use cubecl_server::kernel::{KernelDefinition, KernelMetadata};
    use cubecl_server::runtime::Runtime;
    use cubecl_server::server::KernelArguments;

    struct Registered;

    impl KernelMetadata for Registered {
        fn id(&self) -> KernelId {
            KernelId::new::<Self>()
        }
        fn address_type(&self) -> ElemType {
            ElemType::UInt(UIntKind::U32)
        }
    }

    impl CubeKernel for Registered {
        fn define(&self) -> KernelDefinition {
            panic!("unexpected JIT fallback")
        }
    }

    #[test]
    #[ignore = "requires a Vulkan adapter"]
    fn registered_wgsl_launches_without_lowering() {
        let device = WgpuDevice::default().on(WgpuBackend::Vulkan);
        let client = WgpuRuntime::<WgslCompiler>::client(&device);
        let shader = "@group(0) @binding(0) var<storage, read_write> data: array<u32>;
                      @compute @workgroup_size(1) fn write_value() { data[0] = 42u; }";
        let image = NativeImage {
            entrypoint_name: "write_value".into(),
            shader: Shader::Wgsl(shader.to_owned(), vec![Visibility::ReadWrite]),
            io: None,
        };
        // SAFETY: the only launch below binds one writable u32 and no metadata.
        unsafe {
            image.register(
                &Registered,
                wgpu::Backend::Vulkan,
                client.properties().identity.fingerprint.clone(),
                MetadataLayout::Absent,
            )
        };
        let handle = client.create_from_slice(&[0u8; 4]);
        client.launch(
            Box::new(Registered),
            CubeCount::Static(1, 1, 1),
            KernelArguments::new().with_buffer(handle.clone().binding()),
        );
        let bytes = client.read_one(handle).unwrap();
        assert_eq!(&bytes[..], &42u32.to_ne_bytes());
    }
}
