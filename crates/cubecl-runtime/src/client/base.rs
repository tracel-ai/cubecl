use super::{
    buffer_creator::{BufferCreator, bytes_of},
    call::exclusive_failed,
    capturer::{CaptureStage, GraphCapturer},
    collective_queuer::CollectiveQueuer,
    graph::Graph,
    launcher::Launcher,
    memory_reporter::MemoryReporter,
    peer_binder::PeerBinder,
    profiler::{ProfileWindow, Profiler, WindowStart},
    reader::Reader,
    transferrer::Transferrer,
};
use crate::{
    device::HardwareIdentity,
    execution::ServiceStream,
    kernel::CubeKernel,
    logging::TimingRequest,
    memory_management::{MemoryAllocationMode, MemoryReport, MemoryScope},
    server::{
        CommunicationSkips, CopyDescriptor, CubeCount, Handle, KernelArguments, MemoryLayout,
        MemoryLayoutDescriptor, PeerAccess, ProfileError, ReduceOperation, Server, ServerError,
        ServerStorage, ServerUtilities, UnregisterExternalError,
    },
    storage::{HostImport, ManagedResource, StorageAllocator},
    throughput::{ThroughputError, ThroughputKey, ThroughputValue},
};
use alloc::{boxed::Box, sync::Arc, vec::Vec};
use core::any::Any;
use cubecl_common::{
    bytes::Bytes,
    device::{DeviceId, ServiceId},
    device_handle::{DeviceHandle, ServiceCreationError},
    profile::ProfileDuration,
};
use cubecl_environment::{future::DynFut, stream::StreamId};
use cubecl_ir::{DeviceProperties, ElemType, TargetProperties, VectorSize, features::Features};
use cubecl_zspace::Shape;

/// The one way into a device: it allocates, reads and writes the device's memory, launches
/// kernels, captures graphs, profiles and moves data between devices.
///
/// A `Client` is cheap to clone.
///
/// # Assumptions
///
/// - Every [`Handle`] or [`CopyDescriptor`] handed to a call that returns no [`ServerError`]
///   addresses this client's device ([`service_id`](Self::service_id)).
/// - A call that returns no error is made while the device's service is open, before the
///   process exits.
/// - The device handle runs work on a thread of its own, for the calls that run collectives
///   or wait on their stream.
///
/// # Guarantees
///
/// - Every clone reaches the same device.
/// - A call that returns a [`ServerError`] answers a handle of another device with
///   [`ServerError::ForeignHandle`].
/// - Work a call queues on a stream goes out on the stream [`set_stream`](Self::set_stream)
///   pinned the client to, or else on the calling thread's stream. A call that works on other
///   streams says so.
/// - A blocking call that returns an error answers one on a device whose service closed as the
///   process exits, rather than panicking. The `# Errors` sections below leave that error out.
/// - A failure of work already queued, such as a kernel that failed to compile, is carried by
///   the buffers the work left unwritten, and surfaces at the calls that answer for those
///   buffers, each naming it in its `# Errors`, never where the work was queued. Two calls with
///   no error to return panic on it instead: [`to_client`](Self::to_client) through the host,
///   on a source it cannot read, and a first access to the bytes of
///   [`read_lazy`](Self::read_lazy) that copies them into a buffer of the caller's.
#[derive(Clone)]
pub struct Client {
    device: DeviceHandle<dyn Server>,
    utilities: Arc<ServerUtilities>,
    stream_id: Option<StreamId>,
    /// Loads the client of another device of the same runtime.
    load_peer: fn(DeviceId) -> Client,
}

/// The state a `DeviceHandle` reaches, seen as the server it is. A client
/// keeps this cast, not the server type, so every operation reads the same
/// whatever backend is underneath.
fn as_server<S: Server>(state: &mut dyn Any) -> &mut dyn Server {
    state
        .downcast_mut::<S>()
        .expect("the state of a device should be the server type it was registered with")
}

impl Client {
    /// The runtime name on this device, as logs and cache keys show it.
    pub fn name(&self) -> &'static str {
        self.utilities.name
    }

    /// Create a new client with a new server.
    ///
    /// # Assumptions
    ///
    /// No server is registered for `device_id` yet.
    ///
    /// # Panics
    ///
    /// When a server is already registered for `device_id`, which breaks the Assumption.
    pub fn init<S: ServerStorage>(device_id: DeviceId, server: S) -> Self {
        Self::try_init(device_id, server).expect("the device should have no server registered yet")
    }

    /// Register a server, returning an error if its device is already registered.
    ///
    /// # Errors
    ///
    /// [`ServiceCreationError`] when a server is already registered for `device_id`.
    pub fn try_init<S: ServerStorage>(
        device_id: DeviceId,
        server: S,
    ) -> Result<Self, ServiceCreationError> {
        let utilities = Server::utilities(&server);
        let context = DeviceHandle::<S>::insert(device_id, server)?.seen_as(as_server::<S>);

        Ok(Self {
            device: context,
            utilities,
            stream_id: None,
            load_peer: Self::load::<S>,
        })
    }

    /// Load the client for the given device, starting a server of type `S`
    /// there if none runs yet.
    ///
    /// # Assumptions
    ///
    /// A server already running on `device_id` is an `S`.
    ///
    /// # Panics
    ///
    /// When a server of another type than `S` runs on `device_id`, which breaks the Assumption.
    pub fn load<S: ServerStorage>(device_id: DeviceId) -> Self {
        let context = DeviceHandle::<S>::new(device_id).seen_as(as_server::<S>);
        let utilities = context
            .utilities()
            .downcast::<ServerUtilities>()
            .expect("a device's utilities should be the `ServerUtilities` its server made");

        Self {
            device: context,
            utilities,
            stream_id: None,
            load_peer: Self::load::<S>,
        }
    }

    /// The service this client reaches: what its handles are stamped with.
    pub fn service_id(&self) -> ServiceId {
        self.device.service_id()
    }

    /// Pin the client to `stream_id`: its work goes out there, whichever thread calls it.
    ///
    /// # Safety
    ///
    /// The caller orders the pinned stream against every other stream that reads or writes the
    /// buffers it uses: nothing orders work across streams but a sync.
    pub unsafe fn set_stream(&mut self, stream_id: StreamId) {
        self.stream_id = Some(stream_id);
    }

    /// The bytes behind `handles`, read to the host, each as a flat run of bytes.
    ///
    /// # Errors
    ///
    /// [`ServerError::ForeignHandle`] for a handle of another device, and the failure a buffer
    /// carries.
    pub fn read_async(
        &self,
        handles: Vec<Handle>,
    ) -> impl Future<Output = Result<Vec<Bytes>, ServerError>> + Send + use<> {
        Reader::new(self).read_handles(handles)
    }

    /// [`read_async`](Self::read_async), waiting for the bytes.
    ///
    /// # Errors
    ///
    /// As [`read_async`](Self::read_async).
    pub fn read(&self, handles: Vec<Handle>) -> Result<Vec<Bytes>, ServerError> {
        cubecl_environment::future::reader::read_sync(self.read_async(handles))
    }

    /// [`read`](Self::read) of one handle.
    ///
    /// # Errors
    ///
    /// As [`read_async`](Self::read_async).
    pub fn read_one(&self, handle: Handle) -> Result<Bytes, ServerError> {
        Reader::new(self).read_one(handle)
    }

    /// [`read_one`](Self::read_one), for a caller with no error to handle, such as a test.
    ///
    /// # Assumptions
    ///
    /// The read succeeds: `handle` is this device's and carries no failure.
    ///
    /// # Panics
    ///
    /// When the read fails, which breaks the Assumption.
    pub fn read_one_unchecked(&self, handle: Handle) -> Bytes {
        Reader::new(self).read_one_unchecked(handle)
    }

    /// The bytes `descriptors` lay out, read to the host.
    ///
    /// # Assumptions
    ///
    /// Each tensor is in the layout the runtime created it with, or a stricter one: contiguous,
    /// or strided like the runtime's own layout, padded on its last dimension only.
    ///
    /// # Errors
    ///
    /// As [`read_async`](Self::read_async).
    pub fn read_tensor_async(
        &self,
        descriptors: Vec<CopyDescriptor>,
    ) -> impl Future<Output = Result<Vec<Bytes>, ServerError>> + Send + use<> {
        Reader::new(self).read_descriptors(descriptors)
    }

    /// [`read_tensor_async`](Self::read_tensor_async), waiting for the bytes.
    ///
    /// Also see [`Client::create_tensor`].
    ///
    /// # Assumptions
    ///
    /// As [`read_tensor_async`](Self::read_tensor_async).
    ///
    /// # Errors
    ///
    /// As [`read_async`](Self::read_async).
    pub fn read_tensor(&self, descriptors: Vec<CopyDescriptor>) -> Result<Vec<Bytes>, ServerError> {
        cubecl_environment::future::reader::read_sync(self.read_tensor_async(descriptors))
    }

    /// [`read_tensor_async`](Self::read_tensor_async) of one tensor.
    ///
    /// # Assumptions
    ///
    /// As [`read_tensor_async`](Self::read_tensor_async).
    ///
    /// # Errors
    ///
    /// As [`read_async`](Self::read_async).
    pub fn read_one_tensor_async(
        &self,
        descriptor: CopyDescriptor,
    ) -> impl Future<Output = Result<Bytes, ServerError>> + Send + use<> {
        Reader::new(self).read_one_descriptor(descriptor)
    }

    /// [`read_tensor`](Self::read_tensor) of one tensor, for a caller with no error to handle.
    ///
    /// # Assumptions
    ///
    /// As [`read_tensor_async`](Self::read_tensor_async), and the read succeeds: `descriptor` is
    /// this device's and carries no failure.
    ///
    /// # Panics
    ///
    /// When the read fails, which breaks the Assumption.
    pub fn read_one_unchecked_tensor(&self, descriptor: CopyDescriptor) -> Bytes {
        Reader::new(self).read_one_descriptor_unchecked(descriptor)
    }

    /// Reads the buffer `source` describes lazily.
    ///
    /// This lets a large number of device tensors be serialized without materializing them all
    /// in host memory at once: drain the [`Bytes`] sequentially rather than holding them all
    /// alive.
    ///
    /// # Guarantees
    ///
    /// - The returned [`Bytes`] only performs the device-to-host copy on first access.
    /// - Until that first access the [`Bytes`] hold `source`'s handle, so [`Handle::can_mut`] is
    ///   false for it and a caller that honours it does not write the buffer in place: the data
    ///   read is the data as it was at this call. A zero-copy host read keeps holding the source
    ///   until dropped or copied for mutation.
    ///
    /// - A failed read surfaces at the first access to the returned [`Bytes`]: as an
    ///   [`AccessError::Read`](cubecl_common::bytes::AccessError::Read) where the access returns
    ///   one, and as a panic where it copies into a buffer of the caller's.
    ///
    /// # Panics
    ///
    /// When `source` is of another device, which breaks the type's Assumption.
    #[cfg(not(target_family = "wasm"))]
    #[track_caller]
    pub fn read_lazy(&self, source: CopyDescriptor<Handle>) -> Bytes {
        Reader::new(self).read_lazy(source)
    }

    /// Reads the buffer `source` describes lazily, async variant.
    ///
    /// # Guarantees
    ///
    /// - Submits the check when called with no device barrier (ordering against subsequent
    ///   launches and writes) and awaits any deferred launches queued ahead of `source`.
    /// - Dropping the returned future before resolution skips the check without cancelling
    ///   preceding launches.
    /// - Yields a lazy [`Bytes`] carrying [`read_lazy`](Self::read_lazy)'s deferred-copy and
    ///   handle-retention guarantees.
    ///
    /// # Errors
    ///
    /// [`ServerError::ForeignHandle`] for a source of another device, the failure the source
    /// carries once preceding launches have been checked, or a [`ServerError`] if the server drops
    /// or a preceding batch panics while waiting. A device fault is not detected here: the copy is
    /// deferred, so it surfaces as an error on first access to the returned [`Bytes`].
    #[cfg(not(target_family = "wasm"))]
    pub fn read_lazy_async(
        &self,
        source: CopyDescriptor<Handle>,
    ) -> impl Future<Output = Result<Bytes, ServerError>> + Send + use<> {
        Reader::new(self).read_lazy_async(source)
    }

    /// Reads the buffer `source` describes lazily, async variant.
    ///
    /// On `wasm` the deferred copy cannot run inside the synchronous access path, so awaiting
    /// performs the read eagerly and yields a materialized [`Bytes`]. Awaiting one tensor at a
    /// time still bounds peak host memory, which is the point of the lazy API.
    ///
    /// # Errors
    ///
    /// As [`read_async`](Self::read_async).
    #[cfg(target_family = "wasm")]
    pub fn read_lazy_async(
        &self,
        source: CopyDescriptor<Handle>,
    ) -> impl Future<Output = Result<Bytes, ServerError>> + Send + use<> {
        Reader::new(self).read_lazy_async(source)
    }

    /// The storage resource behind `handle`, on a server of type `S`.
    ///
    /// # Errors
    ///
    /// [`ServerError::ForeignHandle`] for a handle of another device,
    /// [`ServerError::ServiceMismatch`] when the server is not an `S`,
    /// [`IoError::HostMemoryRefused`](crate::server::IoError::HostMemoryRefused) for
    /// [imported](Self::import_host_memory) host memory, which whoever holds the raw resource
    /// could write, and the failure the buffer carries.
    pub fn get_resource<S: ServerStorage>(
        &self,
        handle: Handle,
    ) -> Result<ManagedResource<<S::Storage as StorageAllocator>::Resource>, ServerError> {
        Reader::new(self).resource::<S>(handle)
    }

    /// Returns a resource handle containing the given data. [`create`](Self::create) takes
    /// [`Bytes`] it can keep without copying them.
    pub fn create_from_slice(&self, slice: &[u8]) -> Handle {
        self.create(bytes_of(slice))
    }

    /// Run `task` with this device to itself, so nothing else is scheduled
    /// against it for the duration.
    ///
    /// # Errors
    ///
    /// The device could not be taken exclusively, because another holder has it or its runner
    /// is gone, and nothing ran, so the caller may retry. On a device handle that runs work on a
    /// thread of its own, also when `task` panicked, with the panic's message.
    pub fn exclusive<'a, Re: Send + 'static, F: FnOnce() -> Re + Send + 'a>(
        &'a self,
        task: F,
    ) -> Result<Re, ServerError> {
        self.device.exclusive(task).map_err(exclusive_failed)
    }

    /// Run `task` with every allocation it makes on this client's stream routed to the
    /// persistent pool, then restore the mode that was in force before.
    ///
    /// Persistent slices are exact-fit and are not reclaimed by the ordinary
    /// sweep, which is what weights want: allocated once, alive for the
    /// process, and stable enough for a graph capture to record against.
    ///
    /// # Guarantees
    ///
    /// The mode is restored however `task` ends, a panic included.
    pub fn memory_persistent_allocation<
        'a,
        Re: Send,
        Input: Send,
        F: FnOnce(Input) -> Re + Send + 'a,
    >(
        &'a self,
        input: Input,
        task: F,
    ) -> Re {
        BufferCreator::new(self).create_in_window(MemoryAllocationMode::Persistent, input, task)
    }

    /// Run `task` with every allocation it makes on this client's stream given its own device
    /// allocation outside every pool, returned to the driver once freed, then restore the mode
    /// that was in force before.
    ///
    /// For buffers that exist for one measurement and nothing after it: they
    /// stay out of the pools' reservations and out of the statistics an
    /// adaptive pool sizes its pages from.
    ///
    /// # Guarantees
    ///
    /// The mode is restored however `task` ends, a panic included.
    pub fn memory_dedicated_allocation<
        'a,
        Re: Send,
        Input: Send,
        F: FnOnce(Input) -> Re + Send + 'a,
    >(
        &'a self,
        input: Input,
        task: F,
    ) -> Re {
        BufferCreator::new(self).create_in_window(MemoryAllocationMode::Dedicated, input, task)
    }

    /// Write `data` into an existing allocation, in place (same device pointer).
    ///
    /// This is how a captured [`Graph`]'s inputs are refreshed between replays:
    /// the graph records raw device pointers, so new input bytes must land in
    /// the very buffer the capture read from. Issue it from the capture stream
    /// (see the stream-ordering notes on [`Graph`]) so the write orders against
    /// the replays instead of racing them.
    ///
    /// Non-blocking.
    ///
    /// # Panics
    ///
    /// When `handle` is of another device.
    #[track_caller]
    pub fn write(&self, handle: &Handle, data: Bytes) {
        BufferCreator::new(self).write(handle, data);
    }

    /// Returns a resource handle containing the given [Bytes].
    pub fn create(&self, data: Bytes) -> Handle {
        BufferCreator::new(self).create_contiguous(data)
    }

    /// [`create_tensor`](Self::create_tensor), from a slice it copies. `create_tensor` takes
    /// [`Bytes`] it can keep without copying them.
    pub fn create_tensor_from_slice(
        &self,
        slice: &[u8],
        shape: Shape,
        elem_size: usize,
    ) -> MemoryLayout {
        self.create_tensor(bytes_of(slice), shape, elem_size)
    }

    /// Given a resource and shape, stores it and returns the tensor handle and strides.
    /// The layout is up to the runtime, and care should be taken when indexing.
    ///
    /// The stride must be taken into account when indexing and reading the tensor
    /// (also see [`Client::read_tensor`]).
    ///
    /// # Guarantees
    ///
    /// The tensor is either contiguous, or "pitched", to use the CUDA terminology: its last
    /// (contiguous) dimension is padded to an alignment of at least 16 bytes, the maximum load
    /// width, and its strides say so. Aligned rows let the device load as much data as possible
    /// in a single instruction.
    pub fn create_tensor(&self, bytes: Bytes, shape: Shape, elem_size: usize) -> MemoryLayout {
        BufferCreator::new(self).create_optimized(bytes, shape, elem_size)
    }

    /// [`create_tensors`](Self::create_tensors), from slices it copies. `create_tensors` takes
    /// [`Bytes`] it can keep without copying them.
    pub fn create_tensors_from_slices(
        &self,
        descriptors: Vec<(MemoryLayoutDescriptor, &[u8])>,
    ) -> Vec<MemoryLayout> {
        BufferCreator::new(self).create_from_slices(descriptors)
    }

    /// Reserves all `descriptors` in a single storage buffer, copies the corresponding data into
    /// each handle, and returns the handles for them.
    /// See [`Client::create_tensor`].
    pub fn create_tensors(
        &self,
        descriptors: Vec<(MemoryLayoutDescriptor, Bytes)>,
    ) -> Vec<MemoryLayout> {
        BufferCreator::new(self).create_pairs(descriptors)
    }

    /// Reserves `size` bytes in the storage, and returns a handle over them.
    pub fn empty(&self, size: usize) -> Handle {
        BufferCreator::new(self).empty_contiguous(size)
    }

    /// A handle to `host`, a [`HostRange`](crate::storage::HostRange) or a
    /// [`HostAtomicRange`](crate::storage::HostAtomicRange) this device's kernels read in place:
    /// nothing is copied to the device.
    ///
    /// One device may import several ranges of a memory, and each device imports on its own:
    /// [sharing](Self::share_with_peers) an import and collectives refuse it.
    ///
    /// A range is contiguous, so a device that reads only its shard of a table imports it alone
    /// when the table is laid out shard by shard, each padded to
    /// [`HOST_MEMORY_ALIGNMENT_BYTES`](crate::storage::HOST_MEMORY_ALIGNMENT_BYTES). On a host
    /// with several sockets, a device reading memory of the other socket crosses the link between
    /// them: one memory per socket, each device importing the nearest, avoids it.
    ///
    /// # Assumptions
    ///
    /// - For a [`HostAtomicRange`](crate::storage::HostAtomicRange), those of the type.
    ///
    /// # Guarantees
    ///
    /// - `host` stays pinned and alive until the last work reading the handle completes. Once
    ///   nothing holds the handle, a binding of it or a graph reading it, an import on the stream
    ///   that imported it queues the release behind that work, and a later import or cleanup lets
    ///   go of `host` once the release completes; a [cleanup](Self::memory_cleanup) waits for
    ///   that work and lets go of it itself. Letting go unpins `host` when no other device still
    ///   imports it. A driver that refuses the unpin, or cannot say whether the work completed on
    ///   a device that still runs, leaks `host` pinned. Dropping the caller's own `host` frees
    ///   nothing the devices still read.
    /// - The handle is never [mutable in place](Handle::can_mut), and a [write](Self::write) to
    ///   it, or a launch that may write it, fails the handle.
    /// - A graph records kernels reading an import made before the recording.
    ///
    /// # Errors
    ///
    /// [`IoError::HostMemoryRefused`](crate::server::IoError::HostMemoryRefused) when the device
    /// lacks [`Features::host_memory_import`], when a stream of the device records a graph, when
    /// the driver refuses it, such as past a limit on the memory it pins, or for a
    /// [`HostAtomicRange`](crate::storage::HostAtomicRange) on a runtime that imports none.
    pub fn import_host_memory(&self, host: impl Into<HostImport>) -> Result<Handle, ServerError> {
        BufferCreator::new(self).import_host_memory(host.into())
    }

    /// A handle to `resource`, storage allocated outside the runtime on this client's device, on
    /// a server of type `S`: kernels use it in place, nothing is copied.
    ///
    /// # Guarantees
    ///
    /// - The handle is used like any other: bound to kernels, read, written and sliced. But no
    ///   handle of it, not even one held alone, is
    ///   [mutable in place](crate::server::Handle::can_mut), so an operation never puts its
    ///   output over the owner's data, while a [write](Self::write) or a launch aimed at the
    ///   handle writes the owner's memory.
    /// - The runtime never moves `resource`, never hands it to another allocation and never
    ///   counts it among the bytes it allocated.
    /// - The runtime holds `resource` until [`unregister_external`](Self::unregister_external)
    ///   hands it back or, once the handle and every binding of it are dropped, an explicit
    ///   cleanup releases it, which [`memory_cleanup`](Self::memory_cleanup) and an out-of-memory
    ///   retry both run. A periodic cleanup leaves it alone.
    ///
    /// # Errors
    ///
    /// [`ServerError::ServiceMismatch`] when the server is not an `S`, and
    /// [`IoError::ExternalResourceRefused`](crate::server::IoError::ExternalResourceRefused) on a
    /// runtime that registers none, while a stream records a graph, or for a resource the server
    /// refuses.
    pub fn register_external<S: ServerStorage>(
        &self,
        resource: <S::Storage as StorageAllocator>::Resource,
    ) -> Result<Handle, ServerError> {
        BufferCreator::new(self).register_external::<S>(resource)
    }

    /// Hand back the resource `handle` was [registered](Self::register_external) with, on a
    /// server of type `S`, once no other handle or binding holds it: a release of this one
    /// registration, where a [memory cleanup](Self::memory_cleanup) releases every pool.
    ///
    /// # Guarantees
    ///
    /// The work queued on `handle`, on any stream, is submitted before the resource comes back.
    /// Every refusal gives `handle` back, still registered and as usable as before, to retry once
    /// nothing else holds its memory.
    ///
    /// # Errors
    ///
    /// `handle`, back, in an [`UnregisterExternalError`] with
    /// [`ServerError::ServiceMismatch`] when the server is not an `S`,
    /// [`ServerError::ForeignHandle`] for a handle of another device, and
    /// [`IoError::ExternalResourceRefused`](crate::server::IoError::ExternalResourceRefused) on a
    /// runtime that registers none, for a handle not registered from outside, while another
    /// handle or binding holds its memory, or while a stream records a graph.
    pub fn unregister_external<S: ServerStorage>(
        &self,
        handle: Handle,
    ) -> Result<<S::Storage as StorageAllocator>::Resource, UnregisterExternalError> {
        BufferCreator::new(self).unregister_external::<S>(handle)
    }

    /// Reserves `shape` in the storage, and returns a tensor handle for it.
    /// See [`Client::create_tensor`].
    pub fn empty_tensor(&self, shape: Shape, elem_size: usize) -> MemoryLayout {
        BufferCreator::new(self).empty_optimized(shape, elem_size)
    }

    /// Reserves all `descriptors` in a single storage buffer, and returns the handles for them.
    /// See [`Client::create_tensor`].
    pub fn empty_tensors(&self, descriptors: Vec<MemoryLayoutDescriptor>) -> Vec<MemoryLayout> {
        BufferCreator::new(self).empty(descriptors)
    }

    /// Moves each of `bytes` that would gain from it into a staging buffer, pinned memory the
    /// device copies from faster. With `file_only`, only bytes backed by a file move.
    ///
    /// It waits on the device's queue for the staging buffers, which stalls the device.
    ///
    /// # Guarantees
    ///
    /// When the device answers no staging buffers, every one of `bytes` is left as it was.
    pub fn staging<'a, I>(&self, bytes: I, file_only: bool)
    where
        I: Iterator<Item = &'a mut Bytes>,
    {
        BufferCreator::new(self).stage(bytes, file_only);
    }

    /// What kernels launched through this client can do with memory `peer`
    /// [shared](Self::share_with_peers): none for itself or another runtime.
    pub fn peer_access(&self, peer: &Self) -> PeerAccess {
        PeerBinder::new(self).access(peer)
    }

    /// `handle`, shared with the other devices of this runtime, which bind it
    /// through a `Peer` kernel parameter. The memory stays in place while the
    /// returned handle lives.
    ///
    /// Nothing orders a peer's accesses against this device's work: sync the
    /// writing device first, or hand off inside the kernels with system-scope
    /// atomics.
    ///
    /// # Errors
    ///
    /// [`ServerError::NoDeviceTransport`] on a runtime without peer access,
    /// [`ServerError::ForeignHandle`] for a handle of another client,
    /// [`IoError::HostMemoryRefused`](crate::server::IoError::HostMemoryRefused) for
    /// [imported](Self::import_host_memory) host memory, and the failure the buffer carries.
    pub fn share_with_peers(&self, handle: &Handle) -> Result<Handle, ServerError> {
        PeerBinder::new(self).share(handle)
    }

    /// Transfer data from one client to another.
    ///
    /// On CUDA, transfers run on a communicator and stream of their own, so neither waits in
    /// NCCL's queue behind a collective; a stream [`sync_collective`](Self::sync_collective) made
    /// wait on one still does.
    ///
    /// # Assumptions
    ///
    /// A transfer through the host reads its source, unless the destination carries the failure
    /// of an [imported](Self::import_host_memory) source.
    ///
    /// # Guarantees
    ///
    /// The bytes go device to device when both clients are of the same runtime, on distinct
    /// devices, and it has a collective transport. Otherwise, and always across runtimes or from
    /// imported host memory, they go through the host.
    ///
    /// # Panics
    ///
    /// When `src` is of another device than this client's, which breaks the type's Assumption,
    /// and when a transfer through the host fails to read its source, which breaks this call's.
    #[track_caller]
    pub fn to_client(&mut self, src: Handle, dst_server: &Self) -> Handle {
        Transferrer::new(self, dst_server).transfer(src)
    }

    /// Sets up the group over `device_ids` on every one of its devices, unless it already is.
    ///
    /// # Assumptions
    ///
    /// The runtime has a transport between its devices, and no device appears twice among
    /// `device_ids`.
    ///
    /// # Guarantees
    ///
    /// A setup that fails on a device is logged and not retried: the group counts as set up, so
    /// its collectives fail on their own.
    ///
    /// # Panics
    ///
    /// When `device_ids` or the runtime break the Assumptions.
    pub fn ensure_init_collective(&self, device_ids: Vec<DeviceId>) {
        CollectiveQueuer::new(self).init_group(device_ids);
    }

    /// Whether this runtime moves data between its devices itself. Without it, `to_client`
    /// copies through the host and the collectives refuse.
    pub fn has_device_transport(&self) -> bool {
        self.utilities.device_transport.is_some()
    }

    /// Whether a [`CommunicationSkipGuard`](crate::benchmark::CommunicationSkipGuard) holds the device, so
    /// its collectives queue nothing.
    pub fn skips_communication(&self) -> bool {
        self.utilities.communication_skips.any()
    }

    /// Whether a collective issued now queues nothing: the device skips communication, or the
    /// process discards its launches to gather, compile or tune kernels. A stream's own mode
    /// never decides it: stream modes are per device and per thread, and a member that queues
    /// its part waits on its peers forever.
    pub fn discards_communication(&self) -> bool {
        CollectiveQueuer::new(self).discards()
    }

    /// Whether launches now wait for their kernel to end, to read its duration back for the
    /// installed observer. Metal waits for every timed launch, read or not.
    ///
    /// # Assumptions
    ///
    /// The observer's answer, and whether one is installed, do not change between this call and
    /// the launches it predicts.
    ///
    /// # Guarantees
    ///
    /// True exactly when the installed observer asks for
    /// [`Resolved`](TimingRequest::Resolved): the answer is the process's, not this device's. A
    /// launch may still read none: a discarded one, or one whose profile the device refuses.
    pub fn launches_read_timing(&self) -> bool {
        crate::logging::timing_requested() == TimingRequest::Resolved
    }

    /// Wait on the communication stream.
    ///
    /// Call it once every device has queued its part of the `all_reduce` calls it waits for: a
    /// transfer from this device queued in between would wait on a part not queued yet. A
    /// [`ClientGroup`](super::ClientGroup)'s collectives need none: each one's stream waits for
    /// it at once.
    ///
    /// # Panics
    ///
    /// On a blocking device handle, which breaks the type's Assumption.
    pub fn sync_collective(&self) {
        CollectiveQueuer::new(self).sync();
    }

    /// Perform an `all_reduce` operation on the given devices.
    ///
    /// Every device has to queue the `all_reduce` calls over a group in one order. Queue each
    /// call on every device before the next: a device waiting in NCCL for its peers stops taking
    /// work after about a thousand calls, or as soon as it relocates memory, and the thread
    /// queueing them stops with it. It queues nothing while this client discards communication
    /// ([`discards_communication`](Self::discards_communication)), whatever its peers do, since
    /// reading theirs would load their clients on every call.
    ///
    /// # Assumptions
    ///
    /// - `src` is a whole number of `dtype` elements, and `dst` holds as many bytes.
    /// - The runtime has a transport between its devices, which reduces `dtype`.
    /// - No device appears twice among `device_ids`.
    ///
    /// # Guarantees
    ///
    /// A reduction queued with [imported](Self::import_host_memory) host memory fails: `dst`
    /// carries [`IoError::HostMemoryRefused`](crate::server::IoError::HostMemoryRefused).
    ///
    /// # Panics
    ///
    /// When the sizes of `src` and `dst` break the Assumptions, before this device queues its
    /// part; peers already queued are left waiting. While this client queues its part, also when
    /// `src` or `dst` is of another device or the device handle blocks, which break the type's
    /// Assumptions, and when the transport, `dtype` or `device_ids` break this call's. A client
    /// that [discards communication](Self::discards_communication) checks only the sizes.
    pub fn all_reduce(
        &mut self,
        src: Handle,
        dst: Handle,
        dtype: ElemType,
        device_ids: Vec<DeviceId>,
        op: ReduceOperation,
    ) {
        CollectiveQueuer::new(self).all_reduce(src, dst, dtype, device_ids, op);
    }

    /// Transfer data from one client to another, device to device.
    ///
    /// # Assumptions
    ///
    /// - The runtime has a transport between its devices.
    /// - The source can be read in a contiguous manner, and is not
    ///   [imported](Self::import_host_memory) host memory, which the destination's device imports
    ///   on its own.
    /// - `dst_server` is of the same runtime, on another device.
    /// - The call is not made inside the destination's [`exclusive`](Self::exclusive): the
    ///   receive waits on the source, whose queue may hold a transfer waiting on the
    ///   destination's.
    ///
    /// # Panics
    ///
    /// Before anything is queued, when the runtime has no transport, when the source is
    /// imported host memory, and when `dst_server` is not another device of this runtime.
    #[track_caller]
    pub fn to_client_tensor(
        &mut self,
        src_descriptor: CopyDescriptor,
        dst_server: &Self,
    ) -> Handle {
        Transferrer::new(self, dst_server).transfer_on_device(src_descriptor)
    }

    /// Launches the `kernel` with the given `bindings`.
    ///
    /// # Assumptions
    ///
    /// A peer binding is of another device of this runtime, whose memory this device has the
    /// [access](Self::peer_access) its parameter needs.
    ///
    /// # Guarantees
    ///
    /// - A grid with no cube queues nothing.
    /// - A kernel with a `Peer` parameter reaches the device before the call returns.
    /// - A launch whose timing the device refuses still runs, untimed.
    ///
    /// # Panics
    ///
    /// When a binding or a dynamic count is of another device, which breaks the type's
    /// Assumption, and when a peer binding breaks this call's.
    #[track_caller]
    pub fn launch(&self, kernel: Box<dyn CubeKernel>, count: CubeCount, bindings: KernelArguments) {
        unsafe { Launcher::new(self).launch(kernel, count, bindings) }
    }

    /// Whether the bytes behind `handles` can be trusted, right now and with
    /// no barrier: the claim check a read makes, without the read. One lookup
    /// per handle, so a fusion layer or an autotuner can recover per tensor
    /// instead of tearing down a device.
    ///
    /// Instant means enqueue-time failures only — a compile or binding
    /// failure is visible here immediately, a device fault is not until the
    /// queue drains. [`sync_buffers`](Self::sync_buffers) is the complete
    /// answer; [`read_one`](Self::read_one) is that plus the copy.
    ///
    /// # Errors
    ///
    /// [`ServerError::Several`] naming every failure these buffers carry, each
    /// once however many carry it. The bytes are gone, so there is nothing to
    /// retry: this is the answer, not a hint. [`ServerError::ForeignHandle`] for a handle of
    /// another device.
    pub fn check<'a>(
        &self,
        handles: impl IntoIterator<Item = &'a Handle>,
    ) -> Result<(), ServerError> {
        Reader::new(self).check(handles)
    }

    /// Flush all outstanding commands.
    ///
    /// # Errors
    ///
    /// What the server reports flushing.
    pub fn flush(&self) -> Result<(), ServerError> {
        Launcher::new(self).flush()
    }

    /// Compile every kernel queued for compilation (see
    /// [`Server::compile_queued`]), before the work submitted after it.
    ///
    /// Every measurement starts with it — a tune, a throughput probe — so a
    /// queue a `CompileOnly` override left is not timed as part of the first
    /// launch measured.
    pub fn compile_queued(&self) {
        self.device.submit(move |server| server.compile_queued());
    }

    /// Record `work` into a graph on this client's stream, and hand back the graph and what
    /// the recorded run of `work` returned.
    ///
    /// `work` runs several times. First as planning runs, with its launches discarded: kernels
    /// compile and tunes measure, and the pools grow to what it allocates, so the recorded run
    /// needs no fresh memory. The planning runs repeat until two runs in a row keep the same
    /// buffers, since a first run can take another path than the steady state (a tune, a fused
    /// optimization being built). Then once more, recorded. What the last planning run left
    /// allocated is the work's output, and the recorded run places it on room no other graph of
    /// the stream writes, so the output outlives every replay but its own graph's.
    ///
    /// Its temporaries may differ from run to run, as a framework's do when it writes in place
    /// into a buffer only while nothing else holds it: they sit on room every graph of the
    /// stream overwrites, so which ones a run allocates is its own business. A recording can
    /// still place a buffer it keeps as a temporary — one allocated just before an output of its
    /// size takes the output's room — and is then refused. So is a recording whose launches
    /// build more distinct infos (shapes and scalars) than its last planning run did, since the
    /// window allocates nothing. The work then runs once more as a planning run placed by the
    /// refused recording's allocations, and is recorded again, up to three recordings in all.
    ///
    /// A tune first met in a planning run measures its candidates on inputs nothing wrote, so a
    /// kernel whose speed depends on its data is better tuned before the capture. A temporary
    /// still held when a run returns, as a lazily released handle is, counts as an output: it
    /// takes room of its own rather than the shared room, which is safe and only costs memory.
    ///
    /// # Assumptions
    ///
    /// - `work` keeps the same buffers on every run, allocated in the same order.
    /// - `work` does not read the device: a planning run's launches never ran.
    ///
    /// # Guarantees
    ///
    /// - The capture this call prepared is over when it returns, whatever it returns, and when
    ///   `work` panics: left prepared, the stream would discard every launch that follows.
    /// - The graphs captured on one stream share the pages their captures pinned: a capture's
    ///   temporaries reuse the room earlier graphs' temporaries left free, so the stream holds
    ///   the largest graph's working set, and a smaller graph captured after the largest fits in
    ///   what it pinned.
    /// - What `work` leaves allocated, its outputs, sits on room of its own: the work is planned
    ///   first and the recorded run places each output it found apart, so no other graph's
    ///   replay writes over it.
    ///
    /// # Errors
    ///
    /// When the backend has no graph support, a capture is already under way on the stream,
    /// every recording kept a buffer it placed as a temporary, or anything the window could not
    /// record (see [`start_capture`](Self::start_capture)).
    pub fn capture<T>(&self, work: impl FnMut() -> T) -> Result<(Graph, T), ServerError> {
        GraphCapturer::new(self).capture(work)
    }

    /// Prepare this client's stream for a graph capture and start planning the work it will
    /// record: until [`start_capture`](Self::start_capture), the stream's launches do their host
    /// side and are discarded (see [`LaunchMode::Resolve`](crate::execution::LaunchMode)). The
    /// first run of the work starts here, each run ends with
    /// [`graph_end_run`](Self::graph_end_run), and the next starts with
    /// [`graph_start_run`](Self::graph_start_run). [`capture`](Self::capture) is the whole
    /// sequence; these are its steps, for a caller that runs the work itself.
    ///
    /// # Errors
    ///
    /// When a capture is already under way on the stream.
    pub fn graph_prepare(&self) -> Result<(), ServerError> {
        GraphCapturer::new(self).prepare()
    }

    /// End one planning run of the work, with what it returned still held, and answer whether it
    /// kept the buffers the run before it kept: the work has reached its steady state, and the
    /// recording can follow it (see [`Server::graph_end_run`]).
    ///
    /// # Guarantees
    ///
    /// A capture this stream was planning is over when it fails, so the stream runs its
    /// launches again.
    ///
    /// # Errors
    ///
    /// When the stream is not planning: no capture is prepared, its window is open, another
    /// logical stream sharing the backend stream ended it, or that other stream prepared it.
    pub fn graph_end_run(&self) -> Result<bool, ServerError> {
        GraphCapturer::new(self).end_run()
    }

    /// Start the next planning run of the work, once the last one ended with
    /// [`graph_end_run`](Self::graph_end_run): the first starts with
    /// [`graph_prepare`](Self::graph_prepare). Between two runs, what the stream allocates, a
    /// fresh input say, is not the work's: it is left out of the plan, and kept off the room
    /// other graphs' replays write (see [`Server::graph_start_run`]).
    ///
    /// # Guarantees
    ///
    /// A capture this stream was planning is over when it fails.
    ///
    /// # Errors
    ///
    /// When the stream is not planning, or a run is already under way.
    pub fn graph_start_run(&self) -> Result<(), ServerError> {
        GraphCapturer::new(self).start_run()
    }

    /// Begin recording launches on this client's stream into a graph rather
    /// than executing them (see [`Server::begin_capture`]). Pin the
    /// client to a dedicated stream with [`set_stream`](Self::set_stream), and
    /// plan the work first ([`graph_prepare`](Self::graph_prepare) and
    /// [`graph_end_run`](Self::graph_end_run)).
    ///
    /// Between this and [`stop_capture`](Self::stop_capture) the window records
    /// launches and nothing else: reading, syncing or profiling the stream is
    /// refused, and so is writing to a handle — a recorded graph cannot carry a
    /// host copy, so feed fresh inputs by writing *between* replays instead. A
    /// refused write is reported late, by failing `stop_capture`, rather than
    /// handing back a graph that silently skips it. Nothing is allocated inside
    /// the window: a request the pools cannot serve from what the planning run
    /// left fails the capture, which is what planning exists to avoid.
    ///
    /// On HIP, opening can block until the work the stream already queued on memory of other
    /// streams is done, and any such work other streams queued before it.
    ///
    /// # Guarantees
    ///
    /// A capture that was prepared is over when it fails.
    ///
    /// # Errors
    ///
    /// On backends without graph support, and when the work was not planned.
    pub fn start_capture(&self) -> Result<(), ServerError> {
        GraphCapturer::new(self).start()
    }

    /// Whether this client's stream is capturing a graph: from
    /// [`graph_prepare`](Self::graph_prepare), through the planning runs and the recorded run, until
    /// the capture ends. It ends with [`stop_capture`](Self::stop_capture), whether the window
    /// opened or the capture was only prepared, and also when another logical stream sharing
    /// the same backend stream stops it, or when opening the window fails once
    /// [`start_capture`](Self::start_capture) is accepted. A `start_capture` refused up front,
    /// e.g. while a capture already records, leaves the capture as it was. Always `false` on a
    /// backend without graph support.
    ///
    /// Answered without reaching the device thread, so code whose buffer decisions have to
    /// match between the planning runs and the recording can ask before every launch.
    pub fn is_capturing(&self) -> bool {
        matches!(
            GraphCapturer::new(self).phase(),
            CaptureStage::Planning | CaptureStage::Recording
        )
    }

    /// Stop recording and return the captured graph, ready to
    /// [`replay`](Graph::replay).
    ///
    /// # Errors
    ///
    /// When no capture is under way on the stream, and when the window refused something it was
    /// asked to record, such as a write.
    pub fn stop_capture(&self) -> Result<Graph, ServerError> {
        GraphCapturer::new(self).stop()
    }

    /// Wait for the completion of every task in the server.
    ///
    /// The barrier alone, which also reports a device fault — the only failure
    /// left that no buffer can report. A launch failure is not this sync's to
    /// report: it lives on the buffers the launch never wrote and surfaces on
    /// any read, [`check`](Self::check) or
    /// [`sync_buffers`](Self::sync_buffers) of those.
    ///
    /// # Errors
    ///
    /// The device fault the barrier found.
    pub fn sync(&self) -> DynFut<Result<(), ServerError>> {
        self.sync_buffers([])
    }

    /// The barrier, and then an answer for `handles`.
    ///
    /// [`sync`](Self::sync) first, so a device fault counts, and then the
    /// claim check a read would have made — a read without the read, for the
    /// caller that needs to know its work produced something trustworthy and
    /// does not want to pull it to the host to find out.
    ///
    /// # Errors
    ///
    /// The device fault the barrier found, [`ServerError::Several`] naming
    /// every failure these buffers carry, and [`ServerError::ForeignHandle`] for a handle of
    /// another device.
    pub fn sync_buffers<'a>(
        &self,
        handles: impl IntoIterator<Item = &'a Handle>,
    ) -> DynFut<Result<(), ServerError>> {
        Reader::new(self).sync_buffers(handles)
    }

    /// The properties of the device: its features, limits and memory layout.
    pub fn properties(&self) -> &DeviceProperties {
        &self.utilities.properties
    }

    /// Get the features supported by the compute server.
    pub fn features(&self) -> &Features {
        &self.utilities.properties.features
    }

    /// Which hardware this device is: what a measurement on it holds for.
    pub fn hardware_identity(&self) -> HardwareIdentity {
        HardwareIdentity::new(self.utilities.name, &self.utilities.properties)
    }

    /// The device properties, shared: what a kernel keeps to expand itself
    /// on the device thread without holding the client.
    pub fn properties_shared(&self) -> Arc<DeviceProperties> {
        self.utilities.properties.clone()
    }

    /// What the target this client compiles for guarantees about its own
    /// instructions, resolved once when the device came up.
    pub fn target_properties(&self) -> &TargetProperties {
        &self.utilities.target_properties
    }

    /// The target properties, shared: the other half of what a kernel keeps to
    /// expand itself on the device thread without naming a runtime.
    ///
    /// Cloning this is one atomic increment, which is why the generated launch
    /// functions can afford to do it per launch where calling
    /// [`Runtime::target_properties`] again would not be.
    ///
    /// [`Runtime::target_properties`]: crate::runtime::Runtime::target_properties
    pub fn target_properties_shared(&self) -> Arc<TargetProperties> {
        self.utilities.target_properties.clone()
    }

    /// Everything the memory of `scope` holds, stream by stream: each pool's
    /// shape, usage and high-water marks. [`MemoryReport::usage`] sums them.
    ///
    /// Pools are per stream: a plan measured for a workload reads
    /// [`CurrentStream`](MemoryScope::CurrentStream), the stream that runs it,
    /// and a caller asking how much the device holds reads
    /// [`Device`](MemoryScope::Device).
    ///
    /// # Panics
    ///
    /// When the device's service closed, as the process exits, which breaks the type's
    /// Assumption.
    pub fn memory_report(&self, scope: MemoryScope) -> MemoryReport {
        MemoryReporter::new(self).report(scope)
    }

    /// Bytes the device could still allocate, as its driver reports them at
    /// the moment of the call, so a caller can size its work to what is
    /// there. What the [memory report](Self::memory_report) counts is
    /// reserved already: the pools serve an allocation from what they hold
    /// before the device is asked for more, so a caller sizing its work reads
    /// both.
    ///
    /// # Guarantees
    ///
    /// - The figure counts what other processes, the driver and the display
    ///   hold as used.
    /// - `Some(0)` means the device is full; `None` means the runtime has no
    ///   figure. CUDA answers one; wgpu answers one on Vulkan when the driver
    ///   reports a memory budget, which wgpu turns off on Mesa's RADV.
    ///
    /// # Panics
    ///
    /// When the device's service closed, as the process exits, which breaks the type's
    /// Assumption.
    pub fn memory_available(&self) -> Option<u64> {
        MemoryReporter::new(self).available()
    }

    /// Write a snapshot of the device's [memory report](Self::memory_report),
    /// every stream of it, to the environment's records under `label`.
    /// Nothing is read when the environment records nothing.
    pub fn record_memory(&self, label: &str) {
        MemoryReporter::new(self).record(label);
    }

    /// Change the memory allocation mode of this client's stream, until a later call changes it
    /// again.
    ///
    /// # Safety
    ///
    /// No other thread changes the mode of the same stream meanwhile, and the caller restores
    /// the mode once it is done: buffers allocated in a mode that is never left are never
    /// reclaimed by the ordinary sweep.
    pub unsafe fn allocation_mode(&self, mode: MemoryAllocationMode) {
        BufferCreator::new(self).set_mode(mode);
    }

    /// Ask the client to release memory that it can release, on every stream of the device.
    ///
    /// Results vary with what the memory allocator deems beneficial, so no memory is
    /// guaranteed to be freed.
    ///
    /// # Errors
    ///
    /// Refused while a stream records a graph: releasing memory waits on the
    /// device, and a wait on a stream that records aborts its capture. The
    /// driver's failure to wait for the work before a host memory import's release.
    pub fn memory_cleanup(&self) -> Result<(), ServerError> {
        BufferCreator::new(self).cleanup()
    }

    /// Open a profiling window at the current position of this client's stream.
    ///
    /// Prefer the bracketed [`profile`](Self::profile), which also holds the
    /// device for the closure. This pair is for a caller that cannot bracket the
    /// work in a closure — a lazy queue drained on another thread, say — and
    /// only knows *when* on the stream its window opens and closes.
    ///
    /// The window keeps the stream it was opened on, and
    /// [`profile_end`](Self::profile_end) closes it there whichever thread
    /// calls it. Nothing keeps other streams' work out of the window.
    ///
    /// An open window costs something on every backend and stays open until it
    /// is ended or [abandoned](Self::profile_abandon), so a caller that bails
    /// out between the two calls has to abandon it.
    ///
    /// # Errors
    ///
    /// When the stream refuses a window, such as while it records a graph.
    pub fn profile_start(&self) -> Result<ProfileWindow, ProfileError> {
        Profiler::new(self).start(WindowStart::Now)
    }

    /// Close `window` at the current position of the stream it was opened on.
    ///
    /// # Errors
    ///
    /// When the server knows no such window.
    pub fn profile_end(&self, window: ProfileWindow) -> Result<ProfileDuration, ProfileError> {
        Profiler::new(self).end(window)
    }

    /// Drop `window` without measuring it, for a caller that will never reach
    /// [`profile_end`](Self::profile_end), such as an error path between the
    /// two calls.
    ///
    /// Does not wait for the server to drop it, but does flush, because this
    /// is usually a caller's last word: an abandon left sitting in the queue
    /// holds the window open for exactly as long as it is the only thing in
    /// there, which is the case it exists for.
    pub fn profile_abandon(&self, window: ProfileWindow) {
        Profiler::new(self).abandon(window);
    }

    /// Measure the execution time of some inner operations.
    ///
    /// # Assumptions
    ///
    /// The device can be taken exclusively: no other holder has it, and its runner runs.
    ///
    /// # Guarantees
    ///
    /// The window is abandoned when `func` panics. On a device handle that runs work on a thread
    /// of its own, the abandon reaches the device at once.
    ///
    /// # Errors
    ///
    /// When the window could not be opened or closed.
    ///
    /// # Panics
    ///
    /// When the device could not be taken, which breaks the Assumption, and when `func` panics:
    /// its panic is raised again on the caller, after the window is abandoned.
    #[track_caller]
    pub fn profile<O: Send + 'static>(
        &self,
        func: impl FnOnce() -> O + Send,
        func_name: &str,
    ) -> Result<(O, ProfileDuration), ProfileError> {
        Profiler::new(self).profile(WindowStart::Now, func, func_name)
    }

    /// Returns all vector sizes that are useful to perform optimal IO operation on the given element.
    pub fn io_optimized_vector_sizes(
        &self,
        size: usize,
    ) -> impl Iterator<Item = VectorSize> + Clone {
        self.utilities.properties.io_optimized_vector_sizes(size)
    }

    /// Calculates the maximum throughput of the device given the given config (like tensor core with certain sizes and dtypes, or just arithmetic by dtype)
    ///
    /// `probe` runs on the device runner thread with the device to itself,
    /// since one sharing it measures its share rather than the peak. A cached
    /// answer takes neither, and [`ThroughputCache`](crate::throughput::ThroughputCache) says
    /// how long an answer is kept.
    ///
    /// # Errors
    ///
    /// Whatever `probe` reports, [`Disabled`](ThroughputError::Disabled) where live probes are
    /// disabled by configuration or suppressed on the calling thread (as during candidate planning
    /// with `autotune.disable_races`) and nothing is cached for `key`, or
    /// [`Launch`](ThroughputError::Launch) where the device could not be taken, or, on a device
    /// handle that runs work on a thread of its own, where `probe` panicked.
    pub fn measure_throughput(
        &self,
        key: ThroughputKey,
        probe: impl FnOnce() -> Result<ThroughputValue, ThroughputError> + Send,
    ) -> Result<ThroughputValue, ThroughputError> {
        crate::throughput::ThroughputMeasurer::new(self).measure(key, probe)
    }
}

impl Client {
    /// The device this client reaches.
    pub(crate) fn device(&self) -> &DeviceHandle<dyn Server> {
        &self.device
    }

    /// What the device's server shares with its clients.
    pub(crate) fn utilities(&self) -> &ServerUtilities {
        &self.utilities
    }

    /// The stream this client's work goes out on: the pinned one, else the calling thread's.
    pub(crate) fn stream_id(&self) -> StreamId {
        self.stream_id.unwrap_or_else(StreamId::current)
    }

    /// The client of `device_id`, of this client's runtime.
    pub(crate) fn load_peer(&self, device_id: DeviceId) -> Client {
        (self.load_peer)(device_id)
    }

    /// The stream its launches go out on, on its device's service: what a
    /// [`StreamModeOverride`](crate::execution::StreamModeOverride) sets the
    /// mode of.
    pub(crate) fn service_stream(&self) -> ServiceStream {
        ServiceStream {
            service: self.device.service_id(),
            stream: self.stream_id(),
        }
    }

    /// The guards that make the device skip communication.
    pub(crate) fn communication_skips(&self) -> &CommunicationSkips {
        &self.utilities.communication_skips
    }
}
