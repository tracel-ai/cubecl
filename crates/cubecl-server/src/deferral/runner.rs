//! The server interface driven by [`DeferredLaunches`](super::DeferredLaunches).

use alloc::{boxed::Box, vec::Vec};
use core::fmt::Debug;
use core::hash::Hash;

use cubecl_common::bytes::Bytes;
use cubecl_common::device::DeviceService;
use cubecl_environment::{future::DynFut, stream::StreamId};

use super::DeferredLaunches;
use crate::compiler::ArtifactId;
use crate::kernel::CubeKernel;
use crate::server::{BufferBinding, CopyDescriptor, CubeCount, KernelArguments, ServerError};

/// A compute server that delegates lazy cross-stream batch compilation to [`DeferredLaunches`].
///
/// # Assumptions
///
/// When `DeviceHandle::<Self>::is_blocking()` is false, calls reach the implementor serialized on
/// one runner thread.
pub trait DeferredRunner: DeviceService + 'static {
    /// Backend-specific specialization variant carried in [`ArtifactId`].
    type Variant: Clone + Eq + Hash + Debug + Send + 'static;

    /// Borrows this server's deferred launch state.
    ///
    /// # Guarantees
    ///
    /// Always references the same [`DeferredLaunches`] instance as
    /// [`deferred_launches_mut`](Self::deferred_launches_mut).
    fn deferred_launches(&self) -> &DeferredLaunches<Self::Variant>;

    /// Exclusive access to this server's deferred launch state.
    ///
    /// # Guarantees
    ///
    /// Always references the same [`DeferredLaunches`] instance as
    /// [`deferred_launches`](Self::deferred_launches).
    fn deferred_launches_mut(&mut self) -> &mut DeferredLaunches<Self::Variant>;

    /// Whether launches on `stream_id` may wait for batch compilation right now.
    ///
    /// # Guarantees
    ///
    /// Returns `false` whenever any stream on the device is actively recording a graph capture,
    /// whenever `stream_id` is preparing a graph capture, or whenever any profiling window is open
    /// on the device.
    fn can_defer(&self, stream_id: StreamId) -> bool;

    /// Whether `id` is already loaded in memory under the active environment.
    ///
    /// # Guarantees
    ///
    /// Side-effect-free: returns `true` only when `id` is loaded for the active environment
    /// generation.
    fn is_kernel_loaded(&self, id: &ArtifactId<Self::Variant>) -> bool;

    /// Queues `kernel` under `variant` in the server's kernel loader for batch compilation.
    fn enqueue_kernel(&mut self, kernel: Box<dyn CubeKernel>, variant: Self::Variant);

    /// Prepares the device before a batch compiles at least one unloaded kernel.
    ///
    /// A no-op by default; overridden by runtimes whose kernel execution competes with compilation
    /// threads for CPU cores.
    fn prepare_compile(&mut self) {}

    /// Compiles every kernel currently queued in the server's kernel loader.
    ///
    /// # Guarantees
    ///
    /// Ensures any required driver context is current on the calling thread before loading
    /// compiled modules.
    fn compile_queued(&mut self);

    /// Loads `kernel` and dispatches one launch immediately, or claims its declared outputs on
    /// failure.
    ///
    /// # Guarantees
    ///
    /// Runs every unit of device work inside an `ExecuteScope` and claims only declared outputs on
    /// compilation failure.
    fn run_launch(
        &mut self,
        kernel: &dyn CubeKernel,
        id: ArtifactId<Self::Variant>,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
    );

    /// Enqueues a read without parking behind pending launches.
    ///
    /// # Guarantees
    ///
    /// Never parks the read in [`DeferredLaunches`].
    fn run_read(
        &mut self,
        descriptors: Vec<CopyDescriptor>,
        stream_id: StreamId,
    ) -> DynFut<Result<Vec<Bytes>, ServerError>>;

    /// Enqueues a sync without parking behind pending launches.
    ///
    /// # Guarantees
    ///
    /// Never parks the sync in [`DeferredLaunches`].
    fn run_sync(
        &mut self,
        handles: Vec<BufferBinding>,
        stream_id: StreamId,
    ) -> DynFut<Result<(), ServerError>>;
}
