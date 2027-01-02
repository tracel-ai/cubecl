//! Public device kernel cache and compilation facade backed by the compilation service.

use alloc::boxed::Box;
use alloc::sync::Arc;

use super::{
    ArtifactId, CompilationService, CompilerOf, DeviceLoader, KernelResolver, PreparerOf,
    SharedKernel, TargetDescriptor, VariantOf,
};
use crate::kernel::CubeKernel;
use crate::logging::ServerLogger;
use crate::server::LaunchError;

/// Pending compilation backlog and concurrency configuration of a [`KernelLoader`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoaderQueueState {
    /// Unique unloaded kernels currently waiting to compile.
    pub queued_count: usize,
    /// Concurrent compilation workers configured on the backing [`CompilationService`].
    pub parallelism_count: usize,
}

/// Device-local cache of loaded kernels in front of a shared [`CompilationService`].
///
/// # Assumptions
///
/// - Calls arrive serialized on the owning device thread with the device's driver context current.
/// - For [`try_load_loaded`](Self::try_load_loaded), [`load`](Self::load),
///   [`load_owned`](Self::load_owned), [`enqueue_with_id`](Self::enqueue_with_id), and
///   [`enqueue_shared`](Self::enqueue_shared), `id.kernel` equals `kernel.id()`.
///
/// # Guarantees
///
/// - A warm hit with an empty queue completes in one cache lookup with zero locks, zero heap
///   allocations, and zero compilation service calls.
/// - Every queued kernel compiles before any subsequent [`load`](Self::load) or
///   [`load_owned`](Self::load_owned) executes.
/// - `Race` and `RaceWarmup` launches never record work uses.
/// - Work launch failures (and never `Race`, `RaceWarmup`, or `Provisional`) are reported to the
///   active statistics collector.
/// - Artifacts refused by register-spill policy or [`DeviceLoader::load`] are never persisted.
/// - Loaded kernels drop on environment switch when persistent storage is active.
pub struct KernelLoader<L: DeviceLoader> {
    resolver: KernelResolver<L>,
}

impl<L: DeviceLoader> KernelLoader<L> {
    /// Opens a loader connected to the runtime's default [`CompilationService`].
    pub fn open(
        compiler: Arc<CompilerOf<L>>,
        preparer: Arc<PreparerOf<L>>,
        loader: L,
        target: TargetDescriptor,
        logger: Arc<ServerLogger>,
    ) -> Self {
        Self::open_with_service(
            compiler,
            preparer,
            loader,
            target,
            logger,
            CompilationService::for_runtime(),
        )
    }

    /// Opens a loader connected to an explicit `service`.
    pub fn open_with_service(
        compiler: Arc<CompilerOf<L>>,
        preparer: Arc<PreparerOf<L>>,
        loader: L,
        target: TargetDescriptor,
        logger: Arc<ServerLogger>,
        service: CompilationService,
    ) -> Self {
        Self {
            resolver: KernelResolver::open(compiler, preparer, loader, target, logger, service),
        }
    }

    /// Snapshot of this loader's pending compilation backlog and concurrency configuration.
    #[inline]
    pub fn queue_state(&self) -> LoaderQueueState {
        self.resolver.queue_state()
    }

    /// Returns the already-loaded kernel for `id` when nothing is queued, or `None` when the
    /// kernel must compile or queued kernels must compile first.
    ///
    /// # Errors
    ///
    /// Returns [`CompilationError::RegisterSpill`](super::CompilationError::RegisterSpill) when
    /// the loaded kernel spills registers and the launch is a race warmup refusing spills.
    #[inline]
    pub fn try_load_loaded(
        &mut self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<VariantOf<L>>,
    ) -> Option<Result<L::Loaded, LaunchError>> {
        self.resolver.try_resolve_loaded(kernel, id)
    }

    /// Returns the loaded kernel for `kernel` under `id`, compiling any queued kernels and
    /// `kernel` first when needed.
    ///
    /// # Errors
    ///
    /// Returns a [`LaunchError`] when validation, compilation, preparation, spill refusal, or
    /// device loading fails.
    pub fn load(
        &mut self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<VariantOf<L>>,
    ) -> Result<L::Loaded, LaunchError> {
        self.resolver.resolve(kernel, id)
    }

    /// Returns the loaded kernel for an owned `kernel` under `id`, compiling on the service
    /// worker pool when needed.
    ///
    /// # Errors
    ///
    /// Returns a [`LaunchError`] when validation, compilation, preparation, spill refusal, or
    /// device loading fails.
    pub fn load_owned(
        &mut self,
        kernel: SharedKernel,
        id: &ArtifactId<VariantOf<L>>,
    ) -> Result<L::Loaded, LaunchError> {
        self.resolver.resolve_owned(kernel, id)
    }

    /// Queues a boxed `kernel` under `variant` to compile with the next batch.
    pub fn enqueue(&mut self, kernel: Box<dyn CubeKernel>, variant: VariantOf<L>) {
        self.resolver.enqueue_kernel(kernel, variant);
    }

    /// Queues a boxed `kernel` under an already-built `id` to compile with the next batch.
    pub fn enqueue_with_id(&mut self, kernel: Box<dyn CubeKernel>, id: ArtifactId<VariantOf<L>>) {
        self.resolver.enqueue(SharedKernel::from(kernel), id);
    }

    /// Queues a shared `kernel` under an already-built `id` without re-boxing it.
    pub fn enqueue_shared(&mut self, kernel: SharedKernel, id: ArtifactId<VariantOf<L>>) {
        self.resolver.enqueue(kernel, id);
    }

    /// Compiles every currently queued kernel in one pipelined batch.
    pub fn compile_queued(&mut self) {
        self.resolver.resolve_queued();
    }

    /// Drops loaded kernels that were never launched by real work while keeping work-launched
    /// kernels resident.
    pub fn evict_unrecorded(&mut self) {
        self.resolver.evict_unrecorded();
    }

    /// Drops every loaded kernel from the in-memory cache.
    pub fn clear(&mut self) {
        self.resolver.clear();
    }
}

#[cfg(test)]
impl<L: DeviceLoader> KernelLoader<L> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_for_test(
        compiler: Arc<CompilerOf<L>>,
        preparer: Arc<PreparerOf<L>>,
        loader: L,
        scope: Option<super::CompilationScope>,
        storer: super::server::ArtifactStorer<super::StoredOf<L>>,
        work: Option<cubecl_environment::environment::WorkUses<cubecl_common::hash::StableHash>>,
        spill_refusal: super::SpillRefusal,
        logger: Arc<ServerLogger>,
        service: CompilationService,
    ) -> Self {
        Self {
            resolver: KernelResolver::open_for_test(
                compiler,
                preparer,
                loader,
                scope,
                storer,
                work,
                spill_refusal,
                logger,
                service,
            ),
        }
    }

    pub(crate) fn get(&mut self, id: &ArtifactId<VariantOf<L>>) -> Option<&L::Loaded> {
        self.resolver.loaded_kernel(id)
    }

    pub(crate) fn loader_mut(&mut self) -> &mut L {
        self.resolver.loader_mut()
    }

    pub(crate) fn set_spill_refusal(&mut self, spill_refusal: super::SpillRefusal) {
        self.resolver.set_spill_refusal(spill_refusal);
    }

    #[cfg(multi_threading)]
    pub(crate) fn set_parallelism_count(&mut self, count: usize) {
        self.resolver.set_parallelism_count(count);
    }
}

impl<L: DeviceLoader + core::fmt::Debug> core::fmt::Debug for KernelLoader<L> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("KernelLoader")
            .field("resolver", &self.resolver)
            .finish()
    }
}

#[cfg(test)]
#[path = "loader_tests.rs"]
mod loader_tests;

#[cfg(all(test, multi_threading))]
#[path = "loader_concurrency_tests.rs"]
mod concurrency_tests;
