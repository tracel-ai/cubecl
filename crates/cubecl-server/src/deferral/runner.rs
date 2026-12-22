//! The inner compute server interface driven by [`DeferredServer`](super::DeferredServer).

use alloc::boxed::Box;
use cubecl_environment::stream::StreamId;

use crate::compiler::{ArtifactId, DeviceLoader, KernelLoader, SharedKernel, VariantOf};
use crate::execution::LaunchMode;
use crate::id::KernelId;
use crate::kernel::CubeKernel;
use crate::memory_management::{AllocationFailure, AllocationRetry, ManagedMemoryHandle};
use crate::server::{CubeCount, KernelArguments, LaunchError, ServerError, ServerStorage};

/// What a [`DeferredRunner`]'s launch dispatches.
pub type LoadedOf<S> = <<S as DeferredRunner>::Target as DeviceLoader>::Loaded;

/// An eager compute server wrapped by [`DeferredServer`](super::DeferredServer) to gain lazy
/// cross-stream batch JIT compilation.
///
/// Implementations provide eager [`Server`](crate::server::Server) operations with no deferral
/// logic of their own; [`DeferredServer`](super::DeferredServer) coordinates deferral, batch
/// compilation, parked reads/syncs/checks, profile-window tracking, and teardown ordering.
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
    type Target: DeviceLoader;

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

    /// Loads an owned `kernel` under `id` through [`kernels`](Self::kernels), compiling it on the
    /// compilation service when it is not loaded.
    ///
    /// # Guarantees
    ///
    /// Makes any driver context the load needs current first.
    ///
    /// # Errors
    ///
    /// Why `kernel` failed to validate, compile, prepare, or load, as
    /// [`KernelLoader::load_owned`] reports it.
    fn load_owned_kernel(
        &mut self,
        kernel: SharedKernel,
        id: &ArtifactId<VariantOf<Self::Target>>,
    ) -> Result<LoadedOf<Self>, LaunchError> {
        self.load_kernel(kernel.as_kernel(), id)
    }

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

    /// Reports a compilation failure for a discarded launch on `stream_id` to any active
    /// measurement without claiming any buffer. Defaults to doing nothing.
    ///
    /// # Guarantees
    ///
    /// Claims no buffers.
    #[allow(unused_variables)]
    fn on_compile_failure(&mut self, stream_id: StreamId, error: &ServerError) {}

    /// Loads `kernel` under `id` for a discarded launch, reporting any compilation failure on
    /// `stream_id` without claiming any buffer.
    ///
    /// # Guarantees
    ///
    /// Claims no buffers on failure, and reports any load error through
    /// [`on_compile_failure`](Self::on_compile_failure) before returning `None`.
    fn compile_discarded(
        &mut self,
        kernel: &dyn CubeKernel,
        id: &ArtifactId<VariantOf<Self::Target>>,
        stream_id: StreamId,
    ) -> Option<LoadedOf<Self>> {
        self.load_kernel(kernel, id)
            .map_err(|error| self.on_compile_failure(stream_id, &ServerError::Launch(error)))
            .ok()
    }

    /// Handles a [`LaunchMode::Resolve`] launch, defaulting to compiling `kernel` without touching
    /// buffers via [`compile_discarded`](Self::compile_discarded).
    ///
    /// # Guarantees
    ///
    /// Dispatches no device kernel and claims no buffers on compilation failure.
    #[allow(unused_variables)]
    fn resolve_launch(
        &mut self,
        kernel: &dyn CubeKernel,
        id: ArtifactId<VariantOf<Self::Target>>,
        bindings: KernelArguments,
        stream_id: StreamId,
    ) {
        drop(self.compile_discarded(kernel, &id, stream_id));
    }

    /// Handles a launch whose `launch_mode` does not execute on the device.
    ///
    /// # Assumptions
    ///
    /// `launch_mode` is [`LaunchMode::Queue`], [`LaunchMode::Compile`], or
    /// [`LaunchMode::Resolve`].
    ///
    /// # Guarantees
    ///
    /// Dispatches no device kernel: enqueues `kernel` under `id` for [`LaunchMode::Queue`],
    /// compiles it via [`compile_discarded`](Self::compile_discarded) for [`LaunchMode::Compile`],
    /// and resolves it via [`resolve_launch`](Self::resolve_launch) for [`LaunchMode::Resolve`].
    ///
    /// # Panics
    ///
    /// When `launch_mode` is [`LaunchMode::Execute`], violating the Assumption that it is a
    /// non-execute mode.
    fn run_non_execute(
        &mut self,
        kernel: Box<dyn CubeKernel>,
        id: ArtifactId<VariantOf<Self::Target>>,
        bindings: KernelArguments,
        stream_id: StreamId,
        launch_mode: LaunchMode,
    ) {
        match launch_mode {
            LaunchMode::Queue => self.kernels().enqueue_with_id(kernel, id),
            LaunchMode::Compile => drop(self.compile_discarded(kernel.as_ref(), &id, stream_id)),
            LaunchMode::Resolve => self.resolve_launch(kernel.as_ref(), id, bindings, stream_id),
            LaunchMode::Execute => {
                unreachable!("execute launches should run via dispatch_loaded")
            }
        }
    }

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

    /// Executes an eager launch of `kernel` over `count` with `bindings` on `stream_id`.
    ///
    /// # Guarantees
    ///
    /// Never defers the launch: non-execute modes forward to
    /// [`run_non_execute`](Self::run_non_execute), while [`LaunchMode::Execute`] loads `kernel`
    /// and either dispatches it via [`dispatch_loaded`](Self::dispatch_loaded) or leaves its
    /// declared outputs carrying the load error via [`fail_launch`](Self::fail_launch).
    ///
    /// # Safety
    ///
    /// As [`Server::launch`](crate::server::Server::launch).
    unsafe fn launch_eager(
        &mut self,
        kernel: Box<dyn CubeKernel>,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
        launch_mode: LaunchMode,
    ) {
        let id = self.artifact_id(kernel.as_ref(), &bindings);
        if launch_mode != LaunchMode::Execute {
            self.run_non_execute(kernel, id, bindings, stream_id, launch_mode);
            return;
        }
        let loaded = match self.load_kernel(kernel.as_ref(), &id) {
            Ok(loaded) => loaded,
            Err(error) => return self.fail_launch(error, &bindings, stream_id),
        };
        // SAFETY: forwarded from the caller.
        unsafe { self.dispatch_loaded(loaded, id.kernel, count, bindings, stream_id) }
    }

    /// Gives `memory` `size` bytes of device memory on `stream_id`, handing a reclaimable refusal
    /// to `reclaim`.
    ///
    /// # Assumptions
    ///
    /// `reclaim` consumes `retry` by binding `retry.memory` when it returns `Ok` and recording
    /// the returned error on `retry.memory` when it returns `Err`, as
    /// [`reclaim_and_initialize`](Self::reclaim_and_initialize) does.
    ///
    /// # Guarantees
    ///
    /// Invokes `reclaim` only when [`try_initialize_memory`](Self::try_initialize_memory) returns
    /// [`AllocationFailure::Reclaimable`], never on `Ok` or [`AllocationFailure::Failed`].
    ///
    /// # Errors
    ///
    /// Why the reservation was refused, after `reclaim` when it ran, which the handle then
    /// carries.
    #[inline]
    fn initialize_memory_with(
        &mut self,
        memory: ManagedMemoryHandle,
        size: u64,
        stream_id: StreamId,
        reclaim: impl FnOnce(&mut Self, AllocationRetry) -> Result<(), ServerError>,
    ) -> Result<(), ServerError> {
        match self.try_initialize_memory(memory, size, stream_id) {
            Ok(()) => Ok(()),
            Err(AllocationFailure::Reclaimable(retry)) => reclaim(self, retry),
            Err(AllocationFailure::Failed(error)) => Err(error),
        }
    }

    /// Gives `memory` `size` bytes of device memory on `stream_id`, making room and retrying
    /// once when that may help: an allocation with no launch waiting for its kernel.
    ///
    /// # Errors
    ///
    /// Why the reservation was refused, after the retry when there was one, which the handle
    /// then carries.
    #[inline]
    fn initialize_memory_eagerly(
        &mut self,
        memory: ManagedMemoryHandle,
        size: u64,
        stream_id: StreamId,
    ) -> Result<(), ServerError> {
        self.initialize_memory_with(memory, size, stream_id, Self::reclaim_and_initialize)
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
    fn run(
        server: &mut FakeServer,
        kernel: Box<dyn CubeKernel>,
        tag: u32,
        bindings: KernelArguments,
    ) {
        IssuedLaunch::unrecorded(LaunchPurpose::Work).run(|| {
            // SAFETY: the fake server dispatches nothing to a device.
            unsafe {
                server.launch_eager(
                    kernel,
                    CubeCount::Static(tag, 1, 1),
                    bindings,
                    StreamId { value: 1 },
                    LaunchMode::Execute,
                );
            }
        });
    }

    #[test]
    fn launch_eager_dispatches_a_loaded_kernel() {
        let mut server = server();

        run(&mut server, kernel(1), 1, KernelArguments::default());

        assert_eq!(
            server.events,
            [Event::Launch(1, LaunchPurpose::Work, false)]
        );
    }

    #[test]
    fn launch_eager_fails_the_outputs_of_a_kernel_that_failed() {
        let mut server = server();
        let output = Handle::new(server.service(), StreamId { value: 1 }, 64);
        let mut bindings = KernelArguments::default();
        bindings
            .resources
            .push(KernelResource::Buffer(output.to_binding()));

        run(&mut server, failing_kernel(), 2, bindings);

        assert_eq!(
            server.events,
            [Event::Failed(alloc::vec![output.to_binding().memory.id()])]
        );
    }

    #[test]
    fn launch_eager_forwards_non_execute_mode() {
        let mut server = server();

        // SAFETY: the fake server dispatches nothing to a device.
        unsafe {
            server.launch_eager(
                kernel(1),
                CubeCount::Static(1, 1, 1),
                KernelArguments::default(),
                StreamId { value: 1 },
                LaunchMode::Queue,
            );
        }

        assert_eq!(server.events, [Event::NonExecute(LaunchMode::Queue)]);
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
