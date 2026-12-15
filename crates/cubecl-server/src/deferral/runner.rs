//! The inner compute server interface driven by [`DeferredServer`](super::DeferredServer).

use cubecl_environment::stream::StreamId;

use crate::compiler::{ArtifactId, CompilationTarget, KernelLoader, VariantOf};
use crate::id::KernelId;
use crate::kernel::CubeKernel;
use crate::memory_management::{AllocationFailure, AllocationRetry, ManagedMemoryHandle};
use crate::server::{CubeCount, KernelArguments, LaunchError, ServerError, ServerStorage};

/// What a [`DeferredRunner`]'s launch dispatches.
pub type LoadedOf<S> = <<S as DeferredRunner>::Target as CompilationTarget>::Loaded;

/// An eager compute server wrapped by [`DeferredServer`](super::DeferredServer) to gain lazy
/// cross-stream batch JIT compilation.
///
/// Implementations provide eager [`Server`](crate::server::Server) operations with no deferral
/// logic of their own; [`DeferredServer`](super::DeferredServer) coordinates deferral, batch
/// compilation, parked reads/syncs, profile-window tracking, and teardown ordering.
///
/// # Assumptions
///
/// Calls reach the implementor serialized on one runner thread.
///
/// # Guarantees
///
/// - [`DeviceService::init`](cubecl_common::device::DeviceService::init) yields a server whose
///   [`utilities`](crate::server::Server::utilities) serve
///   `ServiceId::of::<DeferredServer<Self>>(device_id)`.
/// - [`kernels`](Self::kernels) answers the same loader on every call.
pub trait DeferredRunner: ServerStorage + 'static {
    /// How the server compiles and loads its kernels.
    type Target: CompilationTarget;

    /// The loader every launch of this server loads its kernel through.
    fn kernels(&mut self) -> &mut KernelLoader<Self::Target>;

    /// The specialization `bindings` select for a kernel's artifact.
    fn variant_for(&self, bindings: &KernelArguments) -> VariantOf<Self::Target>;

    /// Loads `kernel` under `id` through [`kernels`](Self::kernels), compiling it first when it
    /// is not loaded.
    ///
    /// # Guarantees
    ///
    /// Makes any driver context the load needs current first.
    ///
    /// # Errors
    ///
    /// Why `kernel` failed to validate, compile or load, as
    /// [`KernelLoader::load`] reports it.
    fn load_kernel(
        &mut self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<VariantOf<Self::Target>>,
    ) -> Result<LoadedOf<Self>, LaunchError>;

    /// Dispatches `loaded`, the kernel `kernel_id` loaded, over `count` with `bindings` on
    /// `stream_id`.
    ///
    /// # Guarantees
    ///
    /// Runs every unit of device work inside an `ExecuteScope`.
    ///
    /// # Safety
    ///
    /// As [`Server::launch`](crate::server::Server::launch).
    unsafe fn dispatch_loaded(
        &mut self,
        loaded: LoadedOf<Self>,
        kernel_id: KernelId,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
    );

    /// Leaves the outputs `bindings` declare carrying `error`, the reason their launch's kernel
    /// failed to load.
    ///
    /// # Guarantees
    ///
    /// Claims only the declared outputs, never the buffers the kernel only reads.
    fn fail_launch(&mut self, error: LaunchError, bindings: &KernelArguments, stream_id: StreamId);

    /// Gives `memory` `size` bytes of device memory on `stream_id`, never making room when the
    /// reservation is refused.
    ///
    /// A recording that refused a page update answers `Ok`: the recording already failed on it.
    ///
    /// The caller hands a returned [`AllocationRetry`] back to
    /// [`reclaim_and_initialize`](Self::reclaim_and_initialize) rather than drop it: dropped, the
    /// handle is left neither bound nor failed.
    ///
    /// # Errors
    ///
    /// [`AllocationFailure::Reclaimable`], with the handle neither bound nor failed, exactly when
    /// the stream's pages may update and making room may let the reservation succeed.
    /// [`AllocationFailure::Failed`] otherwise, with the handle already carrying the error.
    fn try_initialize_memory(
        &mut self,
        memory: ManagedMemoryHandle,
        size: u64,
        stream_id: StreamId,
    ) -> Result<(), AllocationFailure>;

    /// Makes room for the reservation [`try_initialize_memory`](Self::try_initialize_memory)
    /// refused, then retries it once where it was placed, on the stream it was asked on.
    ///
    /// # Assumptions
    ///
    /// `retry` is the one a [`try_initialize_memory`](Self::try_initialize_memory) of this
    /// server returned.
    ///
    /// # Guarantees
    ///
    /// Every task registered before the call runs before room is made.
    ///
    /// # Errors
    ///
    /// Why the retry was refused, which the handle then carries.
    fn reclaim_and_initialize(&mut self, retry: AllocationRetry) -> Result<(), ServerError>;

    /// The artifact a launch of `kernel` with `bindings` runs.
    #[inline]
    fn artifact_id(
        &self,
        kernel: &dyn CubeKernel,
        bindings: &KernelArguments,
    ) -> ArtifactId<VariantOf<Self::Target>> {
        ArtifactId {
            kernel: kernel.id(),
            variant: self.variant_for(bindings),
        }
    }

    /// Dispatches `loaded` when it loaded, or leaves the outputs `bindings` declare carrying why
    /// it did not.
    ///
    /// # Safety
    ///
    /// As [`Server::launch`](crate::server::Server::launch).
    #[inline]
    unsafe fn run_loaded(
        &mut self,
        loaded: Result<LoadedOf<Self>, LaunchError>,
        kernel_id: KernelId,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
    ) {
        match loaded {
            // SAFETY: forwarded from the caller.
            Ok(loaded) => unsafe {
                self.dispatch_loaded(loaded, kernel_id, count, bindings, stream_id)
            },
            Err(error) => self.fail_launch(error, &bindings, stream_id),
        }
    }

    /// Loads `kernel` under `id`, then [runs](Self::run_loaded) the launch: a launch executed on
    /// arrival.
    ///
    /// # Safety
    ///
    /// As [`Server::launch`](crate::server::Server::launch).
    unsafe fn load_and_run(
        &mut self,
        kernel: &dyn CubeKernel,
        id: ArtifactId<VariantOf<Self::Target>>,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
    ) {
        let loaded = self.load_kernel(kernel, &id);
        // SAFETY: forwarded from the caller.
        unsafe { self.run_loaded(loaded, id.kernel, count, bindings, stream_id) }
    }

    /// Gives `memory` `size` bytes of device memory on `stream_id`, making room and retrying
    /// once when that may help: an allocation with no launch waiting for its kernel.
    ///
    /// # Errors
    ///
    /// Why the reservation was refused, after the retry when there was one, which the handle
    /// then carries.
    fn initialize_memory_eagerly(
        &mut self,
        memory: ManagedMemoryHandle,
        size: u64,
        stream_id: StreamId,
    ) -> Result<(), ServerError> {
        match self.try_initialize_memory(memory, size, stream_id) {
            Ok(()) => Ok(()),
            Err(AllocationFailure::Reclaimable(retry)) => self.reclaim_and_initialize(retry),
            Err(AllocationFailure::Failed(error)) => Err(error),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deferral::fake_runner::{
        AllocationRefusal, Event, FakeServer, failing_kernel, kernel,
    };
    use crate::execution::{IssuedLaunch, LaunchPurpose};
    use crate::server::{Handle, KernelResource};
    use cubecl_common::device::{DeviceId, ServiceId};

    fn server() -> FakeServer {
        FakeServer::new(ServiceId::of::<()>(DeviceId::new(0, 0)))
    }

    /// Runs the launch in `server` as an unrecorded launch of the work, as one a client issued
    /// would, so no override open in another test counts it.
    fn run(server: &mut FakeServer, kernel: &dyn CubeKernel, tag: u32, bindings: KernelArguments) {
        let id = server.artifact_id(kernel, &bindings);
        IssuedLaunch::unrecorded(LaunchPurpose::Work).run(|| {
            let loaded = server.load_kernel(kernel, &id);
            // SAFETY: the fake server dispatches nothing to a device.
            unsafe {
                server.run_loaded(
                    loaded,
                    id.kernel,
                    CubeCount::Static(tag, 1, 1),
                    bindings,
                    StreamId { value: 1 },
                );
            }
        });
    }

    #[test]
    fn run_loaded_dispatches_a_loaded_kernel() {
        let mut server = server();

        run(
            &mut server,
            kernel(1).as_ref(),
            1,
            KernelArguments::default(),
        );

        assert_eq!(
            server.events,
            [Event::Launch(1, LaunchPurpose::Work, false)]
        );
    }

    #[test]
    fn run_loaded_fails_the_outputs_of_a_kernel_that_failed() {
        let mut server = server();
        let output = Handle::new(server.service(), StreamId { value: 1 }, 64);
        let mut bindings = KernelArguments::default();
        bindings
            .resources
            .push(KernelResource::Buffer(output.to_binding()));

        run(&mut server, failing_kernel().as_ref(), 2, bindings);

        assert_eq!(
            server.events,
            [Event::Failed(alloc::vec![output.to_binding().memory.id()])]
        );
    }

    fn allocation(server: &FakeServer) -> ManagedMemoryHandle {
        Handle::new(server.service(), StreamId { value: 1 }, 64).memory
    }

    #[test]
    fn an_eager_allocation_granted_at_once_makes_no_room() {
        let mut server = server();
        let memory = allocation(&server);

        server
            .initialize_memory_eagerly(memory, 64, StreamId { value: 1 })
            .expect("the allocation should be granted");

        assert!(server.events.is_empty());
    }

    #[test]
    fn an_eager_allocation_refused_for_want_of_room_makes_room_and_retries() {
        let mut server = server();
        server.refusal = Some(AllocationRefusal::Reclaimable);
        let memory = allocation(&server);

        server
            .initialize_memory_eagerly(memory, 64, StreamId { value: 1 })
            .expect("the retry should be granted");

        assert_eq!(server.events, [Event::Reclaim]);
    }

    #[test]
    fn an_eager_allocation_refused_for_good_reports_without_making_room() {
        let mut server = server();
        server.refusal = Some(AllocationRefusal::Final);
        let memory = allocation(&server);

        server
            .initialize_memory_eagerly(memory, 64, StreamId { value: 1 })
            .expect_err("a refusal no room fixes should be reported");

        assert!(server.events.is_empty());
    }
}
