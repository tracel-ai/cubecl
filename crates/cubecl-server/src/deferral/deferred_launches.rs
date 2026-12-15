//! Public facade for cross-stream deferred batch JIT compilation.

use alloc::{boxed::Box, vec::Vec};
#[cfg(not(multi_threading))]
use core::marker::PhantomData;

use cubecl_common::bytes::Bytes;
use cubecl_common::device::DeviceId;
use cubecl_environment::{future::DynFut, stream::StreamId};

use super::DeferredRunner;
#[cfg(multi_threading)]
use super::LaunchDeferrer;
use crate::compiler::ArtifactId;
use crate::kernel::CubeKernel;
use crate::server::{BufferBinding, CopyDescriptor, CubeCount, KernelArguments, ServerError};

/// Cross-stream deferred launch queue and parked-waiter coordinator for a compute server.
///
/// Launches issued for the work whose kernels are not loaded wait together across streams while
/// reads and syncs park behind them. Once every expected stream parks, a waiter reaches the park
/// delay, the backlog fills, or an observing call arrives, all waiting kernels compile in one
/// parallel batch and the launches and waiters execute in arrival order.
///
/// On single-threaded or blocking-handle builds, every call executes immediately with no deferral.
///
/// # Assumptions
///
/// - `device_id` passed to [`new`](Self::new) names the server's own registered `DeviceService`
///   instance.
/// - Every server entry point that observes or mutates work affected by pending launches (`write`
///   into bound memory, `flush`, `check`, `get_resource`, `memory_cleanup`, `memory_report`,
///   profiling, graph capture/replay/destroy, discarded launches, collectives, and reclaimable OOM
///   recovery in `initialize_memory`) resolves pending launches first via
///   [`resolve_pending`](Self::resolve_pending) or [`resolve_for_write`](Self::resolve_for_write).
/// - Internal server waits running on the device thread call [`DeferredRunner::run_sync`] directly
///   after [`resolve_pending`](Self::resolve_pending) rather than re-entering [`sync`](Self::sync).
///
/// # Guarantees
///
/// - Every deferred launch has the observable effect of one compiled and dispatched on arrival:
///   the same outputs, the same failure claims, and the same ordering against reads, syncs, and
///   host writes to shared allocations (including dynamic cube count buffers).
/// - A launch of an already-loaded kernel issued while no launch waits runs immediately.
/// - A launch issued while any stream records a graph capture, while its own stream prepares a
///   capture, while any profiling window is open, while holding peer bindings, during a race or
///   provisional run, or under an open statistics override resolves pending launches and runs
///   eagerly.
/// - A parked read or sync is answered in arrival order once its batch resolves, resumes any
///   device-thread panic raised during timeout resolution, and returns a [`ServerError`] if the
///   server drops or closes while it remains parked.
#[derive(Debug)]
pub struct DeferredLaunches<V = ()> {
    #[cfg(multi_threading)]
    deferrer: LaunchDeferrer<V>,
    #[cfg(not(multi_threading))]
    _variant: PhantomData<V>,
}

impl<V> DeferredLaunches<V> {
    /// Creates an empty deferred-launch coordinator for `device_id` and `backend`.
    pub fn new(device_id: DeviceId, backend: &'static str) -> Self {
        #[cfg(multi_threading)]
        {
            Self {
                deferrer: LaunchDeferrer::new(device_id, backend),
            }
        }
        #[cfg(not(multi_threading))]
        {
            let _ = (device_id, backend);
            Self {
                _variant: PhantomData,
            }
        }
    }

    /// Whether any deferred launches are currently waiting to compile and run.
    pub fn has_pending<S: DeferredRunner<Variant = V>>(server: &S) -> bool {
        #[cfg(multi_threading)]
        {
            server.deferred_launches().deferrer().has_pending()
        }
        #[cfg(not(multi_threading))]
        {
            let _ = server;
            false
        }
    }

    /// Runs `kernel` now or defers it behind pending launches for parallel batch compilation.
    pub fn launch<S: DeferredRunner<Variant = V>>(
        server: &mut S,
        kernel: Box<dyn CubeKernel>,
        id: ArtifactId<V>,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
    ) where
        V: Clone,
    {
        #[cfg(multi_threading)]
        LaunchDeferrer::defer_or_run(server, kernel, id, count, bindings, stream_id);
        #[cfg(not(multi_threading))]
        server.run_launch(kernel.as_ref(), id, count, bindings, stream_id);
    }

    /// Runs a read immediately, or parks it behind pending launches.
    pub fn read<S: DeferredRunner<Variant = V>>(
        server: &mut S,
        descriptors: Vec<CopyDescriptor>,
        stream_id: StreamId,
    ) -> DynFut<Result<Vec<Bytes>, ServerError>> {
        #[cfg(multi_threading)]
        {
            LaunchDeferrer::read(server, descriptors, stream_id)
        }
        #[cfg(not(multi_threading))]
        {
            server.run_read(descriptors, stream_id)
        }
    }

    /// Runs a sync immediately, or parks it behind pending launches.
    pub fn sync<S: DeferredRunner<Variant = V>>(
        server: &mut S,
        handles: Vec<BufferBinding>,
        stream_id: StreamId,
    ) -> DynFut<Result<(), ServerError>> {
        #[cfg(multi_threading)]
        {
            LaunchDeferrer::sync(server, handles, stream_id)
        }
        #[cfg(not(multi_threading))]
        {
            server.run_sync(handles, stream_id)
        }
    }

    /// Compiles every waiting launch's kernel in one batch and runs all waiting launches and
    /// parked waiters in arrival order.
    pub fn resolve_pending<S: DeferredRunner<Variant = V>>(server: &mut S) {
        #[cfg(multi_threading)]
        LaunchDeferrer::resolve_pending(server);
        #[cfg(not(multi_threading))]
        let _ = server;
    }

    /// Resolves pending launches when `binding` names an allocation bound by a waiting launch or
    /// parked waiter.
    pub fn resolve_for_write<S: DeferredRunner<Variant = V>>(
        server: &mut S,
        binding: &BufferBinding,
    ) {
        #[cfg(multi_threading)]
        LaunchDeferrer::resolve_for_write(server, binding);
        #[cfg(not(multi_threading))]
        let _ = (server, binding);
    }
}

#[cfg(multi_threading)]
impl<V> DeferredLaunches<V> {
    pub(crate) fn deferrer(&self) -> &LaunchDeferrer<V> {
        &self.deferrer
    }

    pub(crate) fn deferrer_mut(&mut self) -> &mut LaunchDeferrer<V> {
        &mut self.deferrer
    }
}
