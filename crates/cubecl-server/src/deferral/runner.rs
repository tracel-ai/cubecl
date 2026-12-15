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

    /// Dispatches one launch immediately when `launch`'s artifact is already loaded in memory with
    /// nothing queued, returning `true` after taking `launch`, or returning `false` with `launch`
    /// untouched when compilation or deferral is needed.
    ///
    /// # Assumptions
    ///
    /// `launch` is `Some((id, count, bindings))` on entry.
    ///
    /// # Guarantees
    ///
    /// - Performs at most one kernel-cache lookup and never compiles or re-defers.
    /// - On a cache hit (including a register-spill refusal), takes `launch`, produces the exact
    ///   same observable effect as [`run_launch`](Self::run_launch), and returns `true`.
    /// - On a cache miss or non-empty loader queue, mutates nothing and returns `false` leaving
    ///   `launch` intact.
    fn try_run_loaded(
        &mut self,
        kernel: &dyn CubeKernel,
        launch: &mut Option<(ArtifactId<Self::Variant>, CubeCount, KernelArguments)>,
        stream_id: StreamId,
    ) -> bool;

    /// Queues `kernel` under `id` in the server's kernel loader for batch compilation.
    ///
    /// # Guarantees
    ///
    /// Deduplicates already-loaded and already-queued artifacts so the next
    /// [`compile_queued`](Self::compile_queued) compiles every missing queued artifact once.
    fn enqueue_kernel(&mut self, kernel: Box<dyn CubeKernel>, id: ArtifactId<Self::Variant>);

    /// Compiles every kernel currently queued in the server's kernel loader.
    ///
    /// # Guarantees
    ///
    /// - Ensures any required driver context is current on the calling thread before loading
    ///   compiled modules.
    /// - On runtimes whose kernel execution competes with compilation threads for CPU cores,
    ///   pauses execution whenever the loader queue is non-empty.
    fn compile_queued(&mut self);

    /// Loads `kernel` and dispatches one launch immediately, or claims its declared outputs on
    /// failure.
    ///
    /// # Guarantees
    ///
    /// - Never re-defers into [`DeferredLaunches`].
    /// - Ensures any required driver context is current before driver calls.
    /// - Runs every unit of device work inside an `ExecuteScope` and claims only declared outputs
    ///   on compilation failure.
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
