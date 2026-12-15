//! The inner compute server interface driven by [`DeferredServer`](super::DeferredServer).

use alloc::boxed::Box;
use core::fmt::Debug;
use core::hash::Hash;

use cubecl_common::device::{DeviceId, ServiceId};
use cubecl_environment::stream::StreamId;

use crate::compiler::ArtifactId;
use crate::id::KernelId;
use crate::kernel::CubeKernel;
use crate::memory_management::ManagedMemoryHandle;
use crate::server::{CubeCount, KernelArguments, LaunchError, ServerError, ServerStorage};

/// An eager compute server wrapped by [`DeferredServer`](super::DeferredServer) to gain lazy
/// cross-stream batch JIT compilation.
///
/// Implementations provide eager [`Server`](crate::server::Server) operations with no deferral
/// logic of their own; [`DeferredServer`](super::DeferredServer) coordinates deferral, batch
/// compilation, parked reads/syncs, profile-window tracking, and teardown ordering.
///
/// # Assumptions
///
/// When `DeviceHandle::<DeferredServer<Self>>::is_blocking()` is false, calls reach the
/// implementor serialized on one runner thread.
pub trait DeferredRunner: ServerStorage + 'static {
    /// Backend-specific specialization variant carried in [`ArtifactId`].
    type Variant: Clone + Eq + Hash + Debug + Send + 'static;

    /// Backend-specific loaded kernel handle produced by [`try_load_loaded`](Self::try_load_loaded)
    /// and [`load_kernel`](Self::load_kernel).
    type Loaded;

    /// Initializes an eager server for `device_id` whose allocated handles carry `service`.
    ///
    /// # Guarantees
    ///
    /// `self.utilities().service` equals `service`.
    fn init_for_service(device_id: DeviceId, service: ServiceId) -> Self;

    /// Computes the backend-specific artifact specialization variant for `bindings`.
    fn variant_for(&self, bindings: &KernelArguments) -> Self::Variant;

    /// Returns the already-loaded kernel for `id` when nothing is queued, or `None` when
    /// compilation or deferral is needed.
    ///
    /// # Guarantees
    ///
    /// Performs at most one kernel-cache lookup and never compiles, loads modules, or mutates
    /// device context.
    fn try_load_loaded(
        &mut self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<Self::Variant>,
    ) -> Option<Result<Self::Loaded, LaunchError>>;

    /// Compiles and loads `kernel` under `id`, returning the loaded kernel or why loading failed.
    ///
    /// # Guarantees
    ///
    /// Ensures any required driver context is current before driver calls.
    fn load_kernel(
        &mut self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<Self::Variant>,
    ) -> Result<Self::Loaded, LaunchError>;

    /// Dispatches `loaded` for `LaunchMode::Execute`, or claims declared outputs on load error.
    ///
    /// # Guarantees
    ///
    /// Runs every unit of device work inside an `ExecuteScope` and claims only declared outputs on
    /// load failure.
    fn run_loaded(
        &mut self,
        loaded: Result<Self::Loaded, LaunchError>,
        kernel_id: KernelId,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
    );

    /// Queues `kernel` under `id` in the server's kernel loader for batch compilation.
    ///
    /// # Guarantees
    ///
    /// Deduplicates already-loaded and already-queued artifacts so the next
    /// [`Server::compile_queued`](crate::server::Server::compile_queued) compiles every missing
    /// queued artifact once.
    fn enqueue_kernel(&mut self, kernel: Box<dyn CubeKernel>, id: ArtifactId<Self::Variant>);

    /// Initializes `memory` while deferred launches hold buffer bindings, invoking `resolve` once
    /// to release those bindings when allocation fails with a reclaimable out-of-memory error.
    ///
    /// The default forwards directly to
    /// [`Server::initialize_memory`](crate::server::Server::initialize_memory).
    ///
    /// # Errors
    ///
    /// Returns the [`ServerError`] from memory initialization after any reclaim retry.
    fn initialize_memory_with_reclaim(
        &mut self,
        memory: ManagedMemoryHandle,
        size: u64,
        stream_id: StreamId,
        resolve: &mut dyn FnMut(&mut Self),
    ) -> Result<(), ServerError> {
        let _ = resolve;
        self.initialize_memory(memory, size, stream_id)
    }
}
