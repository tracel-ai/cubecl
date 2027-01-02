//! A driver whose device memory is host bytes, for tests of what a command does with memory:
//! nothing is copied, launched or staged, and the device can be told to refuse an allocation.
//!
//! A test file adds what it needs on top, a server and any other driver trait.

use cubecl_common::bytes::Bytes;
use cubecl_environment::backtrace::BackTrace;
use cubecl_ir::MemoryDeviceProperties;
use cubecl_server::{
    command::{
        CopyLayout, DeviceResource, DeviceStream, Driver, GraphDriver, GraphUpdateResult,
        HostResource,
    },
    id::KernelId,
    info_memory::{InfoMemory, SlotReuse},
    logging::ServerLogger,
    memory_management::{
        ErrorGraph, FailureId, ManagedMemoryBinding, MemoryConfiguration, MemoryManagement,
        MemoryManagementOptions,
        drop_queue::{PendingDropQueue, StreamSyncer},
    },
    server::{BufferBinding, DeviceCaptures, IoError, LaunchError, ServerError},
    storage::{BytesStorage, StorageAllocator, StorageHandle, StorageId},
    stream::{EventStreamSyncer, StreamCapture, Tainter},
};
use std::cell::Cell;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

const MIB: u64 = 1024 * 1024;

std::thread_local! {
    /// How many of this thread's next device allocations [`FlakyStorage`] refuses, as a full
    /// device would: set it to have the device refuse, and read it to see the refusals spent.
    pub static REFUSALS: Cell<usize> = const { Cell::new(0) };
    /// Next executable handle id allocated by [`Fake`]'s [`GraphDriver`] impl.
    pub static NEXT_EXEC_ID: Cell<u32> = const { Cell::new(1) };
    /// When `true`, [`Fake`]'s [`GraphDriver::prepare_update`] returns `Ok(None)` (in-place update).
    pub static UPDATE_IN_PLACE: Cell<bool> = const { Cell::new(true) };
    /// Number of times [`Fake`]'s [`GraphDriver::upload`] was called on this thread.
    pub static UPLOADS: Cell<usize> = const { Cell::new(0) };
}

/// Host bytes standing in for device memory, out of memory whenever [`REFUSALS`] says.
#[derive(Default)]
pub struct FlakyStorage {
    bytes: BytesStorage,
}

impl StorageAllocator for FlakyStorage {
    type Resource = <BytesStorage as StorageAllocator>::Resource;

    fn get(&mut self, handle: &StorageHandle) -> Self::Resource {
        self.bytes.get(handle)
    }

    fn allocate_bytes(&mut self, size: u64) -> Result<StorageHandle, IoError> {
        let refused = REFUSALS.with(|refusals| refusals.replace(refusals.get().saturating_sub(1)));
        if refused > 0 {
            return Err(IoError::OutOfMemory {
                size,
                backtrace: BackTrace::capture(),
            });
        }
        self.bytes.allocate_bytes(size)
    }

    fn deallocate(&mut self, id: StorageId) {
        self.bytes.deallocate(id)
    }

    fn flush(&mut self) {
        self.bytes.flush()
    }

    fn bytes_allocated(&self) -> u64 {
        self.bytes.bytes_allocated()
    }
}

#[derive(Debug)]
pub struct Fake;

/// The fake's streams, which share one record of the device's captures, as a real backend's do.
#[derive(Debug, Default)]
pub struct FakeEventStreamSyncer {
    captures: DeviceCaptures,
}

pub struct FakeFence;

impl StreamSyncer for FakeFence {
    fn sync_host(self) -> Result<(), ServerError> {
        Ok(())
    }

    /// The fake device runs nothing asynchronously, so every fence is passed.
    fn is_reached(&self) -> Result<bool, ServerError> {
        Ok(true)
    }
}

pub struct FakeStream {
    device_memory: MemoryManagement<FlakyStorage>,
    host_memory: MemoryManagement<BytesStorage>,
    drop_queue: PendingDropQueue<FakeFence>,
    capturing: StreamCapture,
    info_memory: InfoMemory<FlakyStorage>,
    /// Holds back the events this stream records until it opens.
    pub release_gate: Option<Arc<AtomicBool>>,
}

impl fmt::Debug for FakeStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("FakeStream")
    }
}

impl Tainter for FakeStream {
    fn failure(&self, binding: &BufferBinding) -> Option<FailureId> {
        self.device_memory.failure(&binding.memory, binding.range())
    }

    fn taint(&mut self, binding: &BufferBinding, failure: FailureId, failures: &mut ErrorGraph) {
        self.device_memory
            .taint(&binding.memory, binding.range(), failure, failures)
    }

    fn written(&mut self, binding: &BufferBinding, failures: &mut ErrorGraph) {
        self.device_memory
            .written(&binding.memory, binding.range(), failures)
    }
}

impl DeviceStream for FakeStream {
    type Fence = FakeFence;
    type DeviceStorage = FlakyStorage;
    type HostStorage = BytesStorage;
    type Signal = ();

    fn device_memory(&self) -> &MemoryManagement<Self::DeviceStorage> {
        &self.device_memory
    }

    fn device_memory_mut(&mut self) -> &mut MemoryManagement<Self::DeviceStorage> {
        &mut self.device_memory
    }

    fn host_memory(&mut self) -> &mut MemoryManagement<Self::HostStorage> {
        &mut self.host_memory
    }

    fn drop_queue(&mut self) -> &mut PendingDropQueue<Self::Fence> {
        &mut self.drop_queue
    }

    fn capturing(&self) -> &StreamCapture {
        &self.capturing
    }

    fn capturing_mut(&mut self) -> &mut StreamCapture {
        &mut self.capturing
    }

    fn info_memory(&self) -> &InfoMemory<FlakyStorage> {
        &self.info_memory
    }

    fn info_memory_mut(&mut self) -> &mut InfoMemory<FlakyStorage> {
        &mut self.info_memory
    }

    fn signal(&self) -> Self::Signal {}

    fn fence(_signal: Self::Signal) -> Self::Fence {
        FakeFence
    }
}

fn memory<S: StorageAllocator + Default>(name: &'static str) -> MemoryManagement<S> {
    #[cfg(not(exclusive_memory_only))]
    let config = MemoryConfiguration::Adaptive;
    #[cfg(exclusive_memory_only)]
    let config = MemoryConfiguration::ExclusivePages;
    MemoryManagement::from_configuration(
        S::default(),
        &MemoryDeviceProperties::new(512 * MIB, 32),
        config,
        Arc::new(ServerLogger::default()),
        MemoryManagementOptions::new(name),
    )
}

impl EventStreamSyncer for FakeEventStreamSyncer {
    type Stream = FakeStream;
    type Event = Option<Arc<AtomicBool>>;

    fn create_stream(&self) -> Result<Self::Stream, ServerError> {
        Ok(FakeStream {
            device_memory: memory("device"),
            host_memory: memory("host"),
            drop_queue: Default::default(),
            capturing: StreamCapture::new(&self.captures),
            release_gate: None,
            info_memory: InfoMemory::new(
                FlakyStorage::default(),
                &MemoryDeviceProperties::new(512 * MIB, 32),
                SlotReuse::StreamOrdered,
            ),
        })
    }

    fn handle_cursor(_stream: &Self::Stream, _handle: &BufferBinding) -> u64 {
        0
    }

    fn flush(stream: &mut Self::Stream) -> Self::Event {
        stream.release_gate.clone()
    }

    fn sync_device(_stream: &mut Self::Stream, _event: Self::Event) -> Result<(), ServerError> {
        Ok(())
    }

    fn sync_host(event: Self::Event) -> Result<(), ServerError> {
        event.iter().for_each(|gate| {
            while !gate.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
        });
        Ok(())
    }

    fn capturing_mut(stream: &mut Self::Stream) -> &mut StreamCapture {
        &mut stream.capturing
    }
}

impl Driver for Fake {
    type Backend = FakeEventStreamSyncer;
    type Stream = FakeStream;
    type Context = ();
    type LaunchArgs = ();
    type Loaded = ();

    unsafe fn pinned_bytes(
        _binding: ManagedMemoryBinding,
        _resource: HostResource<Self>,
        _size: usize,
    ) -> Bytes {
        unreachable!("the work stages nothing")
    }

    unsafe fn copy_to_host(
        _resource: &DeviceResource<Self>,
        _layout: &CopyLayout<'_>,
        _bytes: &mut Bytes,
        _stream: &Self::Stream,
    ) -> Result<(), IoError> {
        unreachable!("the work reads nothing")
    }

    unsafe fn copy_to_device(
        _resource: &DeviceResource<Self>,
        _layout: &CopyLayout<'_>,
        _data: &[u8],
        _stream: &Self::Stream,
    ) -> Result<(), IoError> {
        unreachable!("the work writes nothing from the host")
    }

    unsafe fn copy_on_device(
        source: &DeviceResource<Self>,
        target: &DeviceResource<Self>,
        _queue: (),
    ) -> Result<(), IoError> {
        let (from, len) = source.get_write_ptr_and_length();
        let (into, room) = target.get_write_ptr_and_length();
        assert_eq!(
            len, room,
            "a relocation copies between storages of one size"
        );
        // SAFETY: both resources are live slices of host bytes, `len` long, and a relocation
        // never copies a slice onto itself.
        unsafe { core::ptr::copy_nonoverlapping(from, into, len) };
        Ok(())
    }

    fn launch(
        _ctx: &mut Self::Context,
        _stream: &mut Self::Stream,
        _id: &KernelId,
        _kernel: &Self::Loaded,
        _count: (u32, u32, u32),
        _args: &mut Self::LaunchArgs,
    ) -> Result<(), LaunchError> {
        unreachable!("the work launches nothing")
    }
}

impl GraphDriver for Fake {
    type Executable = u32;

    const HOST_WAIT_VOIDS_CAPTURE: bool = true;

    fn begin(_stream: &mut Self::Stream) -> Result<(), ServerError> {
        Ok(())
    }

    fn instantiate(
        _stream: &mut Self::Stream,
        doomed: Option<ServerError>,
    ) -> Result<Self::Executable, ServerError> {
        if let Some(err) = doomed {
            return Err(err);
        }
        Ok(NEXT_EXEC_ID.with(|next| {
            let id = next.get();
            next.set(id + 1);
            id
        }))
    }

    fn prepare_update(
        _stream: &mut Self::Stream,
        doomed: Option<ServerError>,
    ) -> Result<
        impl FnOnce(&Self::Executable) -> GraphUpdateResult<Self::Executable> + use<>,
        ServerError,
    > {
        if let Some(err) = doomed {
            return Err(err);
        }
        Ok(|_: &Self::Executable| {
            if UPDATE_IN_PLACE.with(Cell::get) {
                return Ok(None);
            }
            Ok(Some(NEXT_EXEC_ID.with(|next| {
                let id = next.get();
                next.set(id + 1);
                id
            })))
        })
    }

    fn upload(_exec: &Self::Executable, _stream: &mut Self::Stream) {
        UPLOADS.with(|uploads| uploads.set(uploads.get() + 1));
    }

    fn replay(_exec: &Self::Executable, _stream: &mut Self::Stream) -> Result<(), ServerError> {
        Ok(())
    }
}
