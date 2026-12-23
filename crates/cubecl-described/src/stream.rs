use std::{
    collections::BTreeMap,
    sync::{Arc, atomic::AtomicU64},
};

use cubecl_environment::stream::StreamId;
use cubecl_ir::MemoryDeviceProperties;
use cubecl_server::{
    config::{CubeClRuntimeConfig, RuntimeConfig},
    info_memory::{InfoMemory, SlotReuse},
    logging::ServerLogger,
    memory_management::{MemoryConfiguration, MemoryManagement, MemoryManagementOptions},
    server::ServerError,
};

use crate::storage::CountingStorage;

/// What one stream slot of a described card holds.
pub struct DescribedStream {
    pub memory: MemoryManagement<CountingStorage>,
    pub info: InfoMemory<CountingStorage>,
    /// What was refused since the slot's last sync, in arrival order.
    pub refusals: Vec<ServerError>,
}

/// The streams of a described card: one memory per slot, created on first use, as a real card's
/// server pools its streams, over one count of the card's bytes.
pub struct DescribedStreams {
    name: &'static str,
    properties: MemoryDeviceProperties,
    logger: Arc<ServerLogger>,
    card_bytes: Arc<AtomicU64>,
    /// Keyed by slot, iterated in slot order.
    slots: BTreeMap<u64, DescribedStream>,
}

impl DescribedStreams {
    pub fn new(
        name: &'static str,
        properties: MemoryDeviceProperties,
        logger: Arc<ServerLogger>,
    ) -> Self {
        Self {
            name,
            properties,
            logger,
            card_bytes: Arc::default(),
            slots: BTreeMap::new(),
        }
    }

    /// The stream of the slot `stream_id` falls in.
    pub fn stream(&mut self, stream_id: StreamId) -> &mut DescribedStream {
        let slot = slot_of(stream_id);
        let storage = || {
            // The whole card, or Metal's recommended working set: no driver reserves any of it.
            let capacity_bytes = self.properties.max_memory().unwrap_or(u64::MAX);
            CountingStorage::new(capacity_bytes, self.card_bytes.clone())
        };
        self.slots.entry(slot).or_insert_with(|| DescribedStream {
            memory: MemoryManagement::from_configuration(
                storage(),
                &self.properties,
                MemoryConfiguration::default(),
                self.logger.clone(),
                MemoryManagementOptions::new(self.name),
            ),
            info: InfoMemory::new(storage(), &self.properties, SlotReuse::StreamOrdered),
            refusals: Vec::new(),
        })
    }

    /// The stream of the slot `stream_id` falls in, when it was created.
    pub fn get_mut(&mut self, stream_id: StreamId) -> Option<&mut DescribedStream> {
        self.slots.get_mut(&slot_of(stream_id))
    }

    pub fn all(&self) -> impl Iterator<Item = &DescribedStream> {
        self.slots.values()
    }

    /// One id per slot created.
    pub fn ids(&self) -> impl Iterator<Item = StreamId> {
        self.slots.keys().map(|&value| StreamId { value })
    }
}

fn slot_of(stream_id: StreamId) -> u64 {
    let slot_count = CubeClRuntimeConfig::get().streaming.max_stream_count;
    stream_id.value % u64::from(slot_count)
}
