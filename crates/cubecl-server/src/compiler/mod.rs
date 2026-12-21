//! Compilation for a runtime: the process-wide compilation service, the device-local kernel
//! loader and its three backend roles ([`ArtifactCompiler`], [`DevicePreparer`], [`DeviceLoader`]),
//! persistent artifact specifications, and compilation environment records. The
//! [`Compiler`](cubecl_runtime::compiler::Compiler) contract itself lives in `cubecl-runtime` and
//! is re-exported here.

mod artifact_compiler;
mod artifact_id;
mod base;
mod batch_recorder;
mod cache_key;
mod device_loader;
mod device_preparer;
mod direct_preparation;
mod kernel_cacher;
mod kernel_queuer;
mod kernel_resolver;
mod loader;
mod persistence_spec;
mod record;
mod recorder;
mod recording;
mod scope;
mod server;
mod service;
mod shared_kernel;
mod target_descriptor;
mod trace;

pub use artifact_compiler::ArtifactCompiler;
pub use artifact_id::ArtifactId;
pub use base::*;
pub use cache_key::KernelCacheKey;
pub use device_loader::{
    ArtifactOf, CompilerOf, DeviceLoader, PreparedOf, PreparerOf, StoredOf, VariantOf,
};
pub use device_preparer::DevicePreparer;
pub use direct_preparation::DirectPreparation;
pub use loader::{KernelLoader, LoaderQueueState};
pub use persistence_spec::{PersistenceSpec, StoreNames};
pub use record::{CompilationBatchRecord, CompilationOutcome, CompilationRecord};
pub use recording::CompilationRecording;
pub use scope::CompilationScope;
pub use service::CompilationService;
pub use shared_kernel::SharedKernel;
pub use target_descriptor::TargetDescriptor;

pub use cubecl_environment::persistence::{ArtifactRoot, NamespaceRoot};

use batch_recorder::{BatchOutcome, BatchRecorder};
use kernel_cacher::{KernelCacher, LoadedKernel};
use kernel_queuer::{KernelQueuer, QueuedKernel};
use kernel_resolver::KernelResolver;
use recorder::CompilationRecorder;
use trace::{CompilationTrace, SpillRefusal};
