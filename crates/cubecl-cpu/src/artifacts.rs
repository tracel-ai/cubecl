//! Exchange CPU objects together with their launch requirements.
pub use crate::compute::cache::CpuCacheEntry;
pub use crate::compute::kernel_compiler::BufferAlignment;
use cubecl_server::compiler::ArtifactCache;
use std::sync::OnceLock;

/// Keyed by host CPU features and exact buffer alignment.
pub static CACHE: ArtifactCache<(String, BufferAlignment), CpuCacheEntry> = ArtifactCache::new();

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

#[cfg(test)]
mod tests {
    use crate::artifacts::{CACHE, CpuCacheEntry, host_target};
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
    fn imported_object_links_only_at_its_alignment() {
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
        let entry = CpuCacheEntry {
            object: engine.take_object_bytes().unwrap(),
            entrypoint_name: compiled.entrypoint_name,
            cube_dim: compiled.cube_dim,
            shared_memories: (&engine.requirements().shared_memories).into(),
            needs_parallelism: engine.requirements().needs_parallelism,
            io: Some(engine.buffer_io().to_vec()),
        };
        let target = (host_target().to_owned(), BufferAlignment(64));
        let bytes = CACHE
            .export_artifact(&kernel.id(), &target, &entry)
            .unwrap();
        // SAFETY: the object was compiled above for this host, kernel and alignment.
        unsafe { CACHE.import_artifact(&kernel.id(), target, &bytes).unwrap() };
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
        assert!(compiler.imported(&id(32)).unwrap().is_none());
        let artifact = compiler.imported(&id(64)).unwrap().unwrap();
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
