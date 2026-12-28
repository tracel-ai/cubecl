//! Medium tests for [`Reader::read_lazy_async`] behind a registered device service.

use alloc::{boxed::Box, sync::Arc, vec::Vec};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use cubecl_common::bytes::Bytes;
use cubecl_common::device::{DeviceId, DeviceService, ServerUtilitiesHandle, ServiceId};
use cubecl_common::device_handle::DeviceHandle;
use cubecl_common::profile::{Instant as ProfileInstant, ProfileDuration, TimingMethod};
use cubecl_environment::backtrace::BackTrace;
use cubecl_environment::future::{DynFut, block_on};
use cubecl_environment::stream::StreamId;
use cubecl_ir::{
    DeviceIdentity, DeviceProperties, HardwareProperties, MemoryDeviceProperties, TargetProperties,
    features::Features,
};

use super::{Client, locality::flat_bytes, reader::Reader};
use crate::execution::LaunchMode;
use crate::kernel::CubeKernel;
use crate::logging::ServerLogger;
use crate::memory_management::{ManagedMemoryHandle, MemoryAllocationMode, StreamMemoryReport};
use crate::server::{
    BufferBinding, CopyDescriptor, CubeCount, Handle, IoError, KernelArguments, MemoryLayout,
    MemoryLayoutDescriptor, MemoryLayoutPolicy, ProfileError, ProfilingToken, Server,
    ServerCommunication, ServerError, ServerStorage, ServerUtilities,
};
use crate::storage::{ManagedResource, StorageAllocator, StorageHandle, StorageId};

/// Dedicated device type so these tests never collide with runtime or server test devices.
const TEST_DEVICE_TYPE: u16 = u16::MAX - 2;
/// Distinct device type for fabricating foreign handles.
const FOREIGN_DEVICE_TYPE: u16 = u16::MAX - 3;
/// Byte length of every synthetic test buffer.
const STUB_BUFFER_BYTES: u64 = 4;
/// Maximum allocation chunk reported by the stub device.
const STUB_MAX_CHUNK_BYTES: u64 = 1024;
/// Allocation alignment reported by the stub device.
const STUB_ALIGNMENT_BYTES: u64 = 4;
/// Error reason returned by an immediate failing `check_async`.
const IMMEDIATE_ERROR_REASON: &str = "immediate check failed";
/// Error reason surfaced by a parked failing `check_async`.
const PARKED_ERROR_REASON: &str = "parked check failed";

/// Outcome [`StubServer::check_async`] returns in a test.
#[derive(Debug, Clone, Copy)]
enum CheckOutcome {
    ImmediateOk,
    ImmediateErr,
    ParkedOk,
    ParkedErr,
}

/// Minimal layout policy for [`StubServer`] utilities.
struct StubMemoryLayoutPolicy;

impl MemoryLayoutPolicy for StubMemoryLayoutPolicy {
    fn apply(
        &self,
        _service: ServiceId,
        _stream_id: StreamId,
        _descriptors: &[MemoryLayoutDescriptor],
    ) -> (Handle, Vec<MemoryLayout>) {
        unreachable!("the reader tests should never apply a memory layout")
    }
}

/// Minimal storage allocator for [`StubServer`].
struct StubStorageAllocator;

impl StorageAllocator for StubStorageAllocator {
    type Resource = ();

    fn get(&mut self, _handle: &StorageHandle) -> Self::Resource {
        unreachable!("the reader tests should never access storage")
    }

    fn allocate_bytes(&mut self, _size: u64) -> Result<StorageHandle, IoError> {
        unreachable!("the reader tests should never allocate storage")
    }

    fn deallocate(&mut self, _id: StorageId) {}

    fn flush(&mut self) {}

    fn bytes_allocated(&self) -> u64 {
        0
    }
}

/// Stub compute server controlling [`Server::check_async`] and counting [`Server::read`] calls.
#[derive(Debug)]
struct StubServer {
    utilities: Arc<ServerUtilities>,
    check_outcome: CheckOutcome,
    read_count: Arc<AtomicUsize>,
    parked_check_polled: Arc<AtomicBool>,
}

impl StubServer {
    fn new(
        device_id: DeviceId,
        check_outcome: CheckOutcome,
        read_count: Arc<AtomicUsize>,
        parked_check_polled: Arc<AtomicBool>,
    ) -> Self {
        let mem_props = MemoryDeviceProperties::new(STUB_MAX_CHUNK_BYTES, STUB_ALIGNMENT_BYTES);
        let hardware_props = HardwareProperties {
            load_width: 128,
            vector_register_count: None,
            max_unit_register_count: None,
            plane_size_min: 1,
            plane_size_max: 1,
            max_bindings: 16,
            max_shared_memory_size: 0,
            max_cube_count: (1, 1, 1),
            max_units_per_cube: 1,
            max_cube_dim: (1, 1, 1),
            num_streaming_multiprocessors: None,
            num_tensor_cores: None,
            min_tensor_cores_dim: None,
            num_cpu_cores: None,
            num_cpu_physical_cores: None,
            last_level_cache_size: None,
            max_vector_size: 4,
            cube_mma_reserved_shared_memory: 0,
        };
        let device_props = DeviceProperties::new(
            Features::default(),
            mem_props,
            hardware_props,
            TimingMethod::System,
            DeviceIdentity::default(),
        );
        let (utilities, _captures) = ServerUtilities::init(
            ServiceId::of::<Self>(device_id),
            "stub",
            device_props,
            TargetProperties::default(),
            Arc::new(ServerLogger::default()),
            StubMemoryLayoutPolicy,
        );
        Self {
            utilities: Arc::new(utilities),
            check_outcome,
            read_count,
            parked_check_polled,
        }
    }

    fn parked_ok_future(&self) -> DynFut<Result<(), ServerError>> {
        let polled = self.parked_check_polled.clone();
        Box::pin(async move {
            polled.store(true, Ordering::SeqCst);
            Ok(())
        })
    }
}

impl DeviceService for StubServer {
    fn init(device_id: DeviceId) -> Self {
        Self::new(
            device_id,
            CheckOutcome::ImmediateOk,
            Arc::default(),
            Arc::default(),
        )
    }

    fn utilities(&self) -> ServerUtilitiesHandle {
        self.utilities.clone() as ServerUtilitiesHandle
    }
}

impl ServerCommunication for StubServer {}

impl ServerStorage for StubServer {
    type Storage = StubStorageAllocator;

    fn get_resource(
        &mut self,
        _binding: BufferBinding,
        _stream_id: StreamId,
    ) -> Result<ManagedResource<()>, ServerError> {
        unreachable!("the reader tests should never read a storage resource")
    }
}

impl Server for StubServer {
    fn initialize_memory(
        &mut self,
        _memory: ManagedMemoryHandle,
        _size: u64,
        _stream_id: StreamId,
    ) -> Result<(), ServerError> {
        Ok(())
    }

    fn logger(&self) -> Arc<ServerLogger> {
        self.utilities.logger.clone()
    }

    fn utilities(&self) -> Arc<ServerUtilities> {
        self.utilities.clone()
    }

    fn read(
        &mut self,
        _descriptors: Vec<CopyDescriptor>,
        _stream_id: StreamId,
    ) -> DynFut<Result<Vec<Bytes>, ServerError>> {
        self.read_count.fetch_add(1, Ordering::SeqCst);
        Box::pin(core::future::ready(Ok(Vec::new())))
    }

    fn write(&mut self, _descriptors: Vec<(CopyDescriptor, Bytes)>, _stream_id: StreamId) {}

    fn sync(
        &mut self,
        _handles: Vec<BufferBinding>,
        _stream_id: StreamId,
    ) -> DynFut<Result<(), ServerError>> {
        Box::pin(core::future::ready(Ok(())))
    }

    fn check(
        &mut self,
        _handles: Vec<BufferBinding>,
        _stream_id: StreamId,
    ) -> Result<(), ServerError> {
        Ok(())
    }

    fn check_async(
        &mut self,
        _handles: Vec<BufferBinding>,
        _stream_id: StreamId,
    ) -> Result<Option<DynFut<Result<(), ServerError>>>, ServerError> {
        match self.check_outcome {
            CheckOutcome::ImmediateOk => Ok(None),
            CheckOutcome::ImmediateErr => Err(server_error_with_reason(IMMEDIATE_ERROR_REASON)),
            CheckOutcome::ParkedOk => Ok(Some(self.parked_ok_future())),
            CheckOutcome::ParkedErr => Ok(Some(Box::pin(core::future::ready(Err(
                server_error_with_reason(PARKED_ERROR_REASON),
            ))))),
        }
    }

    unsafe fn launch(
        &mut self,
        _kernel: Box<dyn CubeKernel>,
        _count: CubeCount,
        _bindings: KernelArguments,
        _stream_id: StreamId,
        _launch_mode: LaunchMode,
    ) {
    }

    fn flush(&mut self, _stream_id: StreamId) -> Result<(), ServerError> {
        Ok(())
    }

    fn memory_report(&mut self, _stream_id: StreamId) -> Option<StreamMemoryReport> {
        None
    }

    fn memory_cleanup(&mut self, _stream_id: StreamId) -> Result<(), ServerError> {
        Ok(())
    }

    fn start_profile(&mut self, _stream_id: StreamId) -> Result<ProfilingToken, ServerError> {
        Ok(ProfilingToken { id: 0 })
    }

    fn end_profile(
        &mut self,
        _stream_id: StreamId,
        _token: ProfilingToken,
    ) -> Result<ProfileDuration, ProfileError> {
        let now = ProfileInstant::now();
        Ok(ProfileDuration::new_system_time(now, now))
    }

    fn allocation_mode(&mut self, _mode: MemoryAllocationMode, _stream_id: StreamId) {}
}

/// Registered stub device for one test, closing its service on drop.
struct Device {
    id: DeviceId,
    client: Client,
    read_count: Arc<AtomicUsize>,
    parked_check_polled: Arc<AtomicBool>,
}

impl Device {
    fn new(index: u16, check_outcome: CheckOutcome) -> Self {
        let id = DeviceId::new(TEST_DEVICE_TYPE, index);
        let read_count = Arc::new(AtomicUsize::new(0));
        let parked_check_polled = Arc::new(AtomicBool::new(false));
        let server = StubServer::new(
            id,
            check_outcome,
            read_count.clone(),
            parked_check_polled.clone(),
        );
        let client = Client::try_init(id, server)
            .expect("the test device should have no server registered yet");
        Self {
            id,
            client,
            read_count,
            parked_check_polled,
        }
    }

    fn client(&self) -> &Client {
        &self.client
    }

    fn read_count(&self) -> usize {
        self.read_count.load(Ordering::SeqCst)
    }

    fn parked_check_polled(&self) -> bool {
        self.parked_check_polled.load(Ordering::SeqCst)
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            drop(DeviceHandle::<StubServer>::close(self.id));
        }
    }
}

/// Synthetic flat descriptor stamped with `service`.
fn source_for(service: ServiceId) -> CopyDescriptor<Handle> {
    let handle = Handle::new(service, StreamId::current(), STUB_BUFFER_BYTES);
    flat_bytes(handle, STUB_BUFFER_BYTES as usize)
}

/// Generic server error carrying `reason`.
fn server_error_with_reason(reason: &str) -> ServerError {
    ServerError::Generic {
        reason: reason.into(),
        backtrace: BackTrace::capture(),
    }
}

#[test]
fn read_lazy_async_rejects_foreign_handle() {
    let device = Device::new(1, CheckOutcome::ImmediateOk);
    let foreign_service = ServiceId::of::<StubServer>(DeviceId::new(FOREIGN_DEVICE_TYPE, 1));
    let result =
        block_on(Reader::new(device.client()).read_lazy_async(source_for(foreign_service)));

    assert!(
        matches!(result, Err(ServerError::ForeignHandle { .. })),
        "foreign handle should be rejected with ForeignHandle, got {result:?}"
    );
}

#[test]
fn read_lazy_async_surfaces_immediate_check_error() {
    let device = Device::new(2, CheckOutcome::ImmediateErr);
    let source = source_for(device.client().service_id());
    let result = block_on(Reader::new(device.client()).read_lazy_async(source));

    assert!(
        matches!(
            result,
            Err(ServerError::Generic { ref reason, .. }) if reason == IMMEDIATE_ERROR_REASON
        ),
        "immediate check error should surface, got {result:?}"
    );
}

#[test]
fn read_lazy_async_immediate_ok_returns_lazy_bytes_without_reading() {
    let device = Device::new(3, CheckOutcome::ImmediateOk);
    let source = source_for(device.client().service_id());
    let bytes = block_on(Reader::new(device.client()).read_lazy_async(source))
        .expect("immediate ok check should yield lazy bytes");

    assert_eq!(bytes.len(), STUB_BUFFER_BYTES as usize);
    assert_eq!(device.read_count(), 0);
}

#[test]
fn read_lazy_async_parked_ok_awaits_check_and_returns_lazy_bytes_without_reading() {
    let device = Device::new(4, CheckOutcome::ParkedOk);
    let source = source_for(device.client().service_id());
    let bytes = block_on(Reader::new(device.client()).read_lazy_async(source))
        .expect("parked ok check should yield lazy bytes");

    assert!(device.parked_check_polled());
    assert_eq!(bytes.len(), STUB_BUFFER_BYTES as usize);
    assert_eq!(device.read_count(), 0);
}

#[test]
fn read_lazy_async_surfaces_parked_check_error() {
    let device = Device::new(5, CheckOutcome::ParkedErr);
    let source = source_for(device.client().service_id());
    let result = block_on(Reader::new(device.client()).read_lazy_async(source));

    assert!(
        matches!(
            result,
            Err(ServerError::Generic { ref reason, .. }) if reason == PARKED_ERROR_REASON
        ),
        "parked check error should surface, got {result:?}"
    );
}
