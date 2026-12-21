//! How the CPU runtime compiles a kernel: through pliron and LLVM to a JIT
//! engine, specialized for the alignment of the buffers it is launched on.

use std::sync::Arc;

use cubecl_common::backtrace::BackTrace;
#[cfg(compilation_cache)]
use cubecl_common::bytes::Bytes;
use cubecl_core::server::{KernelArguments, KernelResource, LaunchError};
use cubecl_llvm::{PlironCompiler, PlironOptions};
#[cfg(compilation_cache)]
use cubecl_server::compiler::ArtifactStore;
use cubecl_server::compiler::{
    ArtifactCompiler, ArtifactId, CompilationError, CompilationRecording, CompilationTarget,
    TargetInfo,
};
use cubecl_server::kernel::{CompiledKernel, CubeKernel};
use cubecl_server::logging::ServerLogger;
use cubecl_server::storage::BytesStorage;

use crate::CpuCompiler;
#[cfg(compilation_cache)]
use crate::compute::cache::CpuCacheEntry;
use crate::compute::cpu_kernel::CpuCompiledKernel;

/// The alignment, in bytes, every buffer of a launch is known to start on.
///
/// Storage bases and pool offsets are 64-byte aligned, but a view can weaken
/// that, so a kernel is compiled once per alignment its launches guarantee.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferAlignment(pub u32);

impl BufferAlignment {
    /// The alignment every buffer `arguments` binds starts on: the storage's own, weakened to
    /// the largest power of two dividing every buffer's start offset.
    ///
    /// Reads only the descriptors, so a discarded launch materializes no buffer.
    pub fn from_arguments(arguments: &KernelArguments) -> Self {
        Self::from_offsets(
            arguments
                .resources
                .iter()
                .filter_map(|resource| match resource {
                    KernelResource::Buffer(binding) => Some(binding.offset_start.unwrap_or(0)),
                    _ => None,
                }),
        )
    }
}

impl BufferAlignment {
    /// The storage's alignment, weakened by each of `offsets`.
    fn from_offsets(offsets: impl Iterator<Item = u64>) -> Self {
        Self(
            offsets.fold(BytesStorage::ALIGNMENT as u32, |align, offset| {
                1u32 << offset.trailing_zeros().min(align.trailing_zeros())
            }),
        )
    }
}

/// Compiled CPU kernel together with optional precompiled object bytes for persistent caching.
#[derive(Clone)]
pub struct CpuArtifact {
    /// Compiled kernel holding the JIT engine ready to load.
    pub kernel: Arc<CompiledKernel<PlironCompiler>>,
    /// Precompiled object bytes retained independently of the engine for store persistence.
    #[cfg(compilation_cache)]
    pub object_bytes: Option<Bytes>,
}

/// The compiler half that lowers kernels and may run on worker threads.
#[derive(Debug, Clone)]
pub struct CpuArtifactCompiler {
    options: PlironOptions,
}

impl CpuArtifactCompiler {
    pub fn new(options: PlironOptions) -> Self {
        Self { options }
    }
}

impl ArtifactCompiler for CpuArtifactCompiler {
    type Variant = BufferAlignment;
    type Lowered = CompiledKernel<PlironCompiler>;
    type Artifact = CpuArtifact;

    fn lower(
        &self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<BufferAlignment>,
        recording: &mut CompilationRecording,
        _logger: &ServerLogger,
    ) -> Result<Self::Lowered, LaunchError> {
        let options = PlironOptions {
            cpu_buffer_alignment: Some(id.variant.0),
            ..self.options.clone()
        };
        let compiled = CompiledKernel::lower(kernel, recording, |definition| {
            CompiledKernel::compile(kernel, definition, &mut CpuCompiler::default(), &options)
        })?;
        // The executable artifact here is the JIT engine the compiler built,
        // not the text. A precompiled kernel brings text and no engine.
        if compiled.repr.is_none() {
            return Err(CompilationError::Generic {
                reason: format!(
                    "the CPU runtime cannot load the precompiled kernel `{}`: it runs compiled IR, not source text",
                    kernel.name()
                ),
                backtrace: BackTrace::capture(),
            }
            .into());
        }
        Ok(compiled)
    }

    fn finalize(
        &self,
        _id: &ArtifactId<Self::Variant>,
        lowered: Self::Lowered,
    ) -> Result<Self::Artifact, LaunchError> {
        #[cfg(compilation_cache)]
        let object_bytes = match lowered.repr.as_ref() {
            Some(cubecl_llvm::PlironArtifact::Jit(engine)) => engine.take_object_bytes(),
            _ => None,
        };
        Ok(CpuArtifact {
            kernel: Arc::new(lowered),
            #[cfg(compilation_cache)]
            object_bytes,
        })
    }

    fn share_artifact(artifact: &Self::Artifact) -> Option<Self::Artifact> {
        Some(artifact.clone())
    }
}

/// Compiles kernels for the CPU and loads them.
#[derive(Debug)]
pub struct CpuKernelCompiler {
    compiler: CpuArtifactCompiler,
    #[cfg(compilation_cache)]
    store: ArtifactStore<CpuCacheEntry>,
}

impl CpuKernelCompiler {
    /// Creates a CPU kernel compiler configured with `options`.
    ///
    /// # Assumptions
    ///
    /// When persistent compilation caching is enabled, `store` was opened with a namespace
    /// covering `options.f16_evaluation` and `options.opt_level`.
    pub fn new(
        options: PlironOptions,
        #[cfg(compilation_cache)] store: ArtifactStore<CpuCacheEntry>,
    ) -> Self {
        #[cfg(compilation_cache)]
        let mut options = options;
        #[cfg(compilation_cache)]
        {
            options.keep_object = store.is_enabled();
        }
        Self {
            compiler: CpuArtifactCompiler::new(options),
            #[cfg(compilation_cache)]
            store,
        }
    }
}

impl CompilationTarget for CpuKernelCompiler {
    type Compiler = CpuArtifactCompiler;
    type Loaded = CpuCompiledKernel;

    fn info(&self) -> TargetInfo<'_, Self::Compiler> {
        #[cfg(compilation_cache)]
        let (persists, compilation_scope) = (self.store.persists(), Some(self.store.scope()));
        #[cfg(not(compilation_cache))]
        let (persists, compilation_scope) = (false, None);
        TargetInfo {
            compiler: &self.compiler,
            persists,
            compilation_scope,
        }
    }

    fn stored(
        &mut self,
        id: &ArtifactId<BufferAlignment>,
    ) -> Option<<Self::Compiler as ArtifactCompiler>::Artifact> {
        #[cfg(compilation_cache)]
        {
            let entry = self.store.take_variant(id)?;

            let requirements = cubecl_llvm::KernelRequirements {
                needs_parallelism: entry.needs_parallelism,
                shared_memories: entry.shared_memories.clone().into(),
            };

            // SAFETY: the store holds only objects this compiler emitted for the entry's
            // requirements and io, under a namespace that names the LLVM build and opt level.
            match unsafe {
                cubecl_llvm::PlironEngine::from_object(
                    &entry.object,
                    &entry.entrypoint_name,
                    requirements,
                    entry.io.clone().unwrap_or_default(),
                )
            } {
                Ok(engine) => {
                    log::trace!("Using the compilation store for CPU kernel {:?}", id.kernel);
                    let compiled = CompiledKernel {
                        entrypoint_name: entry.entrypoint_name.clone(),
                        debug_name: None,
                        source: String::new(),
                        repr: Some(cubecl_llvm::PlironArtifact::Jit(engine)),
                        cube_dim: entry.cube_dim,
                        io: entry.io.clone(),
                        debug_info: None,
                    };
                    Some(CpuArtifact {
                        kernel: Arc::new(compiled),
                        object_bytes: Some(entry.object),
                    })
                }
                Err(err) => {
                    log::warn!(
                        "Corrupted or invalid CPU cache entry for kernel {:?}: {err}. Purging entry and recompiling.",
                        id.kernel
                    );
                    self.store.purge_variant(id);
                    None
                }
            }
        }
        #[cfg(not(compilation_cache))]
        {
            let _ = id;
            None
        }
    }

    fn load(
        &mut self,
        _id: &ArtifactId<BufferAlignment>,
        artifact: &<Self::Compiler as ArtifactCompiler>::Artifact,
    ) -> Result<CpuCompiledKernel, CompilationError> {
        Ok(CpuCompiledKernel::new(Arc::clone(&artifact.kernel)))
    }

    fn store(
        &mut self,
        id: &ArtifactId<BufferAlignment>,
        artifact: <Self::Compiler as ArtifactCompiler>::Artifact,
        _source: Option<&str>,
    ) -> bool {
        #[cfg(compilation_cache)]
        {
            if !self.store.is_enabled() {
                return false;
            }

            let Some(object) = artifact.object_bytes else {
                return false;
            };

            let Some(cubecl_llvm::PlironArtifact::Jit(engine)) = artifact.kernel.repr.as_ref()
            else {
                return false;
            };

            let entry = CpuCacheEntry {
                object,
                entrypoint_name: artifact.kernel.entrypoint_name.clone(),
                cube_dim: artifact.kernel.cube_dim,
                io: artifact.kernel.io.clone(),
                shared_memories: (&engine.requirements().shared_memories).into(),
                needs_parallelism: engine.requirements().needs_parallelism,
            };

            self.store.store_variant(id, entry)
        }
        #[cfg(not(compilation_cache))]
        {
            let _ = (id, artifact);
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The weakest start offset decides, and an offset of zero keeps the storage's alignment.
    #[test]
    fn alignment_is_the_weakest_offset() {
        let storage = BytesStorage::ALIGNMENT as u32;
        assert_eq!(
            BufferAlignment::from_offsets([0, 0].into_iter()),
            BufferAlignment(storage)
        );
        assert_eq!(
            BufferAlignment::from_offsets([0, 32, 8].into_iter()),
            BufferAlignment(8)
        );
    }

    #[test]
    fn share_artifact_preserves_independent_object_bytes() {
        let compiled = CompiledKernel {
            entrypoint_name: String::from("test_kernel"),
            debug_name: None,
            source: String::new(),
            repr: None,
            cube_dim: cubecl_core::CubeDim::new_1d(1),
            io: None,
            debug_info: None,
        };
        let artifact = CpuArtifact {
            kernel: Arc::new(compiled),
            #[cfg(compilation_cache)]
            object_bytes: Some(Bytes::from_bytes_vec(vec![1u8, 2, 3, 4])),
        };

        let mut shared = CpuArtifactCompiler::share_artifact(&artifact)
            .expect("CPU artifact should be shareable");
        assert!(Arc::ptr_eq(&artifact.kernel, &shared.kernel));

        #[cfg(compilation_cache)]
        {
            let taken = shared.object_bytes.take();
            assert_eq!(taken.as_deref(), Some(&[1u8, 2, 3, 4][..]));
            assert_eq!(artifact.object_bytes.as_deref(), Some(&[1u8, 2, 3, 4][..]));
        }
        #[cfg(not(compilation_cache))]
        let _ = &mut shared;
    }
}
