//! How the CPU runtime compiles a kernel: through pliron and LLVM to a JIT
//! engine, specialized for the alignment of the buffers it is launched on.

use std::sync::Arc;

use cubecl_common::backtrace::BackTrace;
#[cfg(compilation_cache)]
use cubecl_common::bytes::Bytes;
use cubecl_core::server::{KernelArguments, KernelResource, LaunchError};
use cubecl_llvm::{PlironCompiler, PlironOptions};
use cubecl_server::compiler::{
    ArtifactCompiler, ArtifactId, CompilationError, CompilationRecording,
};
use cubecl_server::kernel::{CompiledKernel, CubeKernel};
use cubecl_server::logging::ServerLogger;
use cubecl_server::storage::BytesStorage;

use crate::CpuCompiler;
#[cfg(compilation_cache)]
use crate::compute::cache::CpuCacheEntry;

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

/// Device-independent CPU compiler lowering kernels through pliron and LLVM to a JIT engine.
#[derive(Debug, Clone)]
pub struct CpuArtifactCompiler {
    options: PlironOptions,
}

impl CpuArtifactCompiler {
    /// Creates a CPU artifact compiler configured with `options`.
    pub fn new(options: PlironOptions) -> Self {
        Self { options }
    }
}

impl ArtifactCompiler for CpuArtifactCompiler {
    type Variant = BufferAlignment;
    type Lowered = CompiledKernel<PlironCompiler>;
    type Artifact = CpuArtifact;
    #[cfg(compilation_cache)]
    type Stored = CpuCacheEntry;
    #[cfg(not(compilation_cache))]
    type Stored = ();

    fn compile_ir(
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

    fn compile_artifact(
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

    fn encode_stored(&self, artifact: &Self::Artifact) -> Option<Self::Stored> {
        #[cfg(compilation_cache)]
        {
            let object = artifact.object_bytes.clone()?;
            let Some(cubecl_llvm::PlironArtifact::Jit(engine)) = artifact.kernel.repr.as_ref()
            else {
                return None;
            };
            Some(CpuCacheEntry {
                object,
                entrypoint_name: artifact.kernel.entrypoint_name.clone(),
                cube_dim: artifact.kernel.cube_dim,
                io: artifact.kernel.io.clone(),
                shared_memories: (&engine.requirements().shared_memories).into(),
                needs_parallelism: engine.requirements().needs_parallelism,
            })
        }
        #[cfg(not(compilation_cache))]
        {
            let _ = artifact;
            None
        }
    }

    fn decode_stored(
        &self,
        id: &ArtifactId<Self::Variant>,
        entry: Self::Stored,
    ) -> Option<Self::Artifact> {
        #[cfg(compilation_cache)]
        {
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
                Ok(engine) => Some(reconstructed_artifact(id, engine, entry)),
                Err(err) => report_corrupted_entry(id, &err),
            }
        }
        #[cfg(not(compilation_cache))]
        {
            let _ = (id, entry);
            None
        }
    }
}

/// Wraps a warm-loaded JIT `engine` and its persisted `entry` into a [`CpuArtifact`].
#[cfg(compilation_cache)]
fn reconstructed_artifact(
    id: &ArtifactId<BufferAlignment>,
    engine: cubecl_llvm::PlironEngine,
    entry: CpuCacheEntry,
) -> CpuArtifact {
    log::trace!("Using the compilation store for CPU kernel {:?}", id.kernel);
    let compiled = CompiledKernel {
        entrypoint_name: entry.entrypoint_name,
        debug_name: None,
        source: String::new(),
        repr: Some(cubecl_llvm::PlironArtifact::Jit(engine)),
        cube_dim: entry.cube_dim,
        io: entry.io,
        debug_info: None,
    };
    CpuArtifact {
        kernel: Arc::new(compiled),
        object_bytes: Some(entry.object),
    }
}

/// Logs a corrupted persisted CPU cache entry and returns `None` so the compilation server
/// purges and recompiles it.
#[cfg(compilation_cache)]
fn report_corrupted_entry(
    id: &ArtifactId<BufferAlignment>,
    err: &dyn core::fmt::Display,
) -> Option<CpuArtifact> {
    log::warn!(
        "Corrupted or invalid CPU cache entry for kernel {:?}: {err}. Purging entry and recompiling.",
        id.kernel
    );
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl_core::ir::{
        AddressType, ElemType, Scope, UIntKind,
        metadata::Info,
        settings::{ExecutionMode, KernelSettings},
    };
    use cubecl_server::id::KernelId;
    use cubecl_server::kernel::{KernelDefinition, KernelMetadata};

    struct NoopKernel;

    impl KernelMetadata for NoopKernel {
        fn id(&self) -> KernelId {
            KernelId::new::<Self>()
        }

        fn address_type(&self) -> ElemType {
            ElemType::UInt(UIntKind::U32)
        }
    }

    impl CubeKernel for NoopKernel {
        fn define(&self) -> KernelDefinition {
            let settings = KernelSettings::new(
                *cubecl_core::CubeDim::new_1d(1),
                ExecutionMode::Checked,
                AddressType::U32,
            )
            .kernel_name("noop_encode_stored_test");
            KernelDefinition {
                body: Scope::root(settings.clone()),
                info: Info::default(),
                settings,
            }
        }
    }

    fn compile_noop_artifact(
        keep_object: bool,
    ) -> (
        CpuArtifactCompiler,
        ArtifactId<BufferAlignment>,
        CpuArtifact,
    ) {
        let compiler = CpuArtifactCompiler::new(PlironOptions {
            keep_object,
            ..Default::default()
        });
        let id = ArtifactId {
            kernel: NoopKernel.id(),
            variant: BufferAlignment(BytesStorage::ALIGNMENT as u32),
        };
        let logger = ServerLogger::default();
        let mut recording = CompilationRecording::open(&id.kernel);
        let lowered = compiler
            .compile_ir(&NoopKernel, &id, &mut recording, &logger)
            .expect("noop kernel IR compilation should succeed");
        let artifact = compiler
            .compile_artifact(&id, lowered)
            .expect("noop kernel artifact compilation should succeed");
        (compiler, id, artifact)
    }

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
    fn encode_stored_preserves_independent_object_bytes() {
        let (compiler, _id, artifact) = compile_noop_artifact(true);

        #[cfg(compilation_cache)]
        {
            let first = compiler
                .encode_stored(&artifact)
                .expect("first encode_stored should produce a cache entry");
            let second = compiler
                .encode_stored(&artifact)
                .expect("second encode_stored should preserve independent object bytes");
            assert!(!first.object.is_empty());
            assert_eq!(first, second);
            assert_eq!(
                artifact.object_bytes.as_deref(),
                Some(first.object.as_ref())
            );
        }
        #[cfg(not(compilation_cache))]
        assert!(compiler.encode_stored(&artifact).is_none());
    }

    #[cfg(compilation_cache)]
    #[test]
    fn decode_stored_returns_none_on_corrupted_bytes() {
        let (compiler, id, artifact) = compile_noop_artifact(true);
        let mut entry = compiler
            .encode_stored(&artifact)
            .expect("encode_stored should produce a cache entry");
        entry.object = Bytes::from_bytes_vec(vec![0xDE, 0xAD, 0xBE, 0xEF]);

        assert!(compiler.decode_stored(&id, entry).is_none());
    }
}
