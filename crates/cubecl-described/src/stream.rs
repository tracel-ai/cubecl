use std::sync::Arc;

use cubecl_ir::MemoryDeviceProperties;
use cubecl_server::{
    command::DeviceStream,
    info_memory::{InfoMemory, SlotReuse},
    logging::ServerLogger,
    memory_management::{
        ErrorGraph, FailureId, MemoryConfiguration, MemoryManagement, MemoryManagementOptions,
        drop_queue::{FlushingPolicy, PendingDropQueue, StreamSyncer},
    },
    server::{BufferBinding, DeviceCaptures, ServerError},
    stream::{EventStreamSyncer, StreamCapture, Tainter},
};

use crate::{counter::CardCounter, refusals::RefusalKeeper, storage::CountingStorageAllocator};

/// The fence of a stream that runs nothing: always reached.
#[derive(Debug)]
pub struct IdleStreamSyncer;

impl StreamSyncer for IdleStreamSyncer {
    fn sync_host(self) -> Result<(), ServerError> {
        Ok(())
    }

    fn is_reached(&self) -> Result<bool, ServerError> {
        Ok(true)
    }
}

/// What one stream of a described card holds.
#[derive(Debug)]
pub struct DescribedStream {
    pub device_memory: MemoryManagement<CountingStorageAllocator>,
    /// Counted apart from the card: staging memory is the host's.
    pub host_memory: MemoryManagement<CountingStorageAllocator>,
    pub drop_queue: PendingDropQueue<IdleStreamSyncer>,
    pub capturing: StreamCapture,
    pub info_memory: InfoMemory<CountingStorageAllocator>,
    /// Apart from the memory, since a failed allocation leaves no buffer to carry its error to
    /// the sync.
    pub refusals: RefusalKeeper,
}

impl Tainter for DescribedStream {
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

impl DeviceStream for DescribedStream {
    type Fence = IdleStreamSyncer;
    type DeviceStorage = CountingStorageAllocator;
    type HostStorage = CountingStorageAllocator;
    type Signal = ();

    fn device_memory(&self) -> &MemoryManagement<CountingStorageAllocator> {
        &self.device_memory
    }

    fn device_memory_mut(&mut self) -> &mut MemoryManagement<CountingStorageAllocator> {
        &mut self.device_memory
    }

    fn host_memory(&mut self) -> &mut MemoryManagement<CountingStorageAllocator> {
        &mut self.host_memory
    }

    fn drop_queue(&mut self) -> &mut PendingDropQueue<IdleStreamSyncer> {
        &mut self.drop_queue
    }

    fn capturing(&self) -> &StreamCapture {
        &self.capturing
    }

    fn capturing_mut(&mut self) -> &mut StreamCapture {
        &mut self.capturing
    }

    fn info_memory(&self) -> &InfoMemory<CountingStorageAllocator> {
        &self.info_memory
    }

    fn info_memory_mut(&mut self) -> &mut InfoMemory<CountingStorageAllocator> {
        &mut self.info_memory
    }

    fn signal(&self) {}

    fn fence(_signal: ()) -> IdleStreamSyncer {
        IdleStreamSyncer
    }
}

/// Creates the streams of a described card, over one count of the card's bytes.
pub struct DescribedEventStreamSyncer {
    name: &'static str,
    properties: MemoryDeviceProperties,
    logger: Arc<ServerLogger>,
    card: Arc<CardCounter>,
    captures: DeviceCaptures,
    releases_at_flush: bool,
}

impl DescribedEventStreamSyncer {
    pub fn new(
        name: &'static str,
        properties: MemoryDeviceProperties,
        logger: Arc<ServerLogger>,
        captures: DeviceCaptures,
        card: Arc<CardCounter>,
        releases_at_flush: bool,
    ) -> Self {
        Self {
            name,
            properties,
            logger,
            card,
            captures,
            releases_at_flush,
        }
    }
}

impl EventStreamSyncer for DescribedEventStreamSyncer {
    type Stream = DescribedStream;
    type Event = ();

    fn create_stream(&self) -> Result<DescribedStream, ServerError> {
        let storage = || CountingStorageAllocator::new(self.card.clone(), self.releases_at_flush);

        Ok(DescribedStream {
            device_memory: MemoryManagement::from_configuration(
                storage(),
                &self.properties,
                MemoryConfiguration::default(),
                self.logger.clone(),
                MemoryManagementOptions::new(self.name),
            ),
            host_memory: MemoryManagement::staging(
                CountingStorageAllocator::new(
                    Arc::new(CardCounter::with_capacity_bytes(u64::MAX)),
                    false,
                ),
                &MemoryDeviceProperties::new(
                    self.properties.max_page_size,
                    self.properties.alignment,
                ),
                self.logger.clone(),
                "Pinned CPU Memory",
            ),
            drop_queue: PendingDropQueue::new(FlushingPolicy::default()),
            capturing: StreamCapture::new(&self.captures),
            info_memory: InfoMemory::new(storage(), &self.properties, SlotReuse::StreamOrdered),
            refusals: RefusalKeeper::default(),
        })
    }

    fn handle_cursor(stream: &DescribedStream, binding: &BufferBinding) -> u64 {
        stream
            .device_memory
            .get_cursor(binding.memory.clone())
            .unwrap_or(u64::MAX)
    }

    fn flush(_stream: &mut DescribedStream) {}

    fn sync_device(_stream: &mut DescribedStream, _event: ()) -> Result<(), ServerError> {
        Ok(())
    }

    fn sync_host(_event: ()) -> Result<(), ServerError> {
        Ok(())
    }

    fn capturing_mut(stream: &mut DescribedStream) -> &mut StreamCapture {
        &mut stream.capturing
    }
}
