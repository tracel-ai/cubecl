//! Register host object files compiled with `CubeCL`'s CPU ABI.

use crate::compute::kernel_compiler::BufferAlignment;
use cubecl_server::compiler::ImageRegistry;
use cubecl_server::kernel::{BufferIOAttr, CubeKernel};
use std::sync::{Arc, OnceLock};

pub use cubecl_llvm::KernelRequirements;

/// An LLVM object and its launch requirements, before linking into the host process.
pub struct NativeImage {
    pub binary: Vec<u8>,
    pub entrypoint_name: String,
    pub requirements: KernelRequirements,
    pub io: Vec<BufferIOAttr>,
}

pub(crate) static IMAGES: ImageRegistry<(String, BufferAlignment), Arc<NativeImage>> =
    ImageRegistry::new();

impl NativeImage {
    /// Record this on the build host for objects compiled with LLVM's native target.
    pub fn host_target() -> &'static str {
        static HOST: OnceLock<String> = OnceLock::new();
        HOST.get_or_init(|| {
            let (cpu, features) = cubecl_llvm::host_cpu_target();
            format!(
                "{}-{}-{cpu}-{features}",
                std::env::consts::ARCH,
                std::env::consts::OS
            )
        })
    }

    /// Install for a specific host target and exact buffer alignment in bytes.
    ///
    /// # Safety
    /// The object must be trusted and compiled for this kernel, platform ABI, CPU
    /// features, alignment, buffer access modes and launch requirements.
    pub unsafe fn register(self, kernel: &dyn CubeKernel, target: String, alignment: u32) {
        assert!(alignment.is_power_of_two());
        IMAGES.insert(
            kernel.id(),
            (target, BufferAlignment(alignment)),
            Arc::new(self),
        );
    }
}

#[cfg(test)]
mod tests {
    use crate::aot::NativeImage;
    use crate::compute::kernel_compiler::{BufferAlignment, CpuKernelCompiler};
    use cubecl_core::ir::settings::DebugInfo;
    use cubecl_core::prelude::{BufferArg, CubeCount, CubeDim};
    use cubecl_core::runtime_tests::offline::nested_calls;
    use cubecl_core::runtime_tests::offline::{nested_calls_kernel, offline_device_properties};
    use cubecl_llvm::{PlironCompiler, PlironOptions};
    use cubecl_server::compiler::{ArtifactId, CompilationTarget};
    use cubecl_server::kernel::{CompiledKernel, KernelMetadata, define_kernel};
    use cubecl_server::runtime::Runtime;

    #[test]
    fn registered_object_links_only_at_its_alignment() {
        let kernel = nested_calls_kernel(offline_device_properties(1).into(), DebugInfo::None);
        let options = PlironOptions {
            cpu_buffer_alignment: Some(64),
            keep_object: true,
            ..Default::default()
        };
        let compiled = CompiledKernel::compile(
            &kernel,
            define_kernel(&kernel).unwrap(),
            &mut PlironCompiler::default(),
            &options,
        )
        .unwrap();
        let engine = compiled.repr.unwrap().expect_jit();
        let image = NativeImage {
            binary: engine.take_object_bytes().unwrap().to_vec(),
            entrypoint_name: compiled.entrypoint_name,
            requirements: engine.requirements().clone(),
            io: engine.buffer_io().to_vec(),
        };
        // SAFETY: the object and metadata were just produced for this host and alignment.
        unsafe { image.register(&kernel, NativeImage::host_target().to_owned(), 64) };
        let compiler = CpuKernelCompiler::new(
            options,
            #[cfg(compilation_cache)]
            cubecl_server::compiler::ArtifactStore::new(
                cubecl_server::compiler::ArtifactRoot::Cpu,
                "aot-test",
            ),
        );
        let id = |alignment| ArtifactId {
            kernel: kernel.id(),
            variant: BufferAlignment(alignment),
        };
        assert!(compiler.registered(&id(32)).unwrap().is_none());
        let artifact = compiler.registered(&id(64)).unwrap().unwrap();
        assert_eq!(artifact.io.as_deref(), Some(engine.buffer_io()));

        let client = crate::CpuRuntime::client(&Default::default());
        let input = client.create_from_slice(bytemuck::cast_slice(&[3.0f32, 6.0]));
        let output = client.empty(8);
        // SAFETY: both buffers contain two contiguous f32 elements.
        unsafe {
            nested_calls::launch(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(64),
                BufferArg::from_raw_parts(input, 2),
                BufferArg::from_raw_parts(output.clone(), 2),
            );
        }
        let bytes = client.read_one(output).unwrap();
        assert_eq!(bytemuck::cast_slice::<_, f32>(&bytes), &[6.0, 24.0]);
    }
}
