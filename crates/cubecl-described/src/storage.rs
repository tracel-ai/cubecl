use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

use cubecl_environment::{backtrace::BackTrace, collections::HashMap};
use cubecl_server::{
    server::IoError,
    storage::{HostImport, StorageAllocator, StorageHandle, StorageId, StorageUtilization},
};

/// What every storage of one card shares.
#[derive(Debug, Default)]
pub struct CardBytes {
    pub held: AtomicU64,
    /// The most held at once since it was last taken.
    pub peak: AtomicU64,
    /// The address the next allocation starts at.
    pub next_address: AtomicU64,
}

/// Counts the bytes a card would hold, and holds none.
#[derive(Debug)]
pub struct CountingStorage {
    capacity_bytes: u64,
    /// Shared with the card's other storages.
    card_bytes: Arc<CardBytes>,
    allocated_bytes: u64,
    /// Keyed by allocation.
    sizes: HashMap<StorageId, u64>,
    /// Where each allocation starts, which a peer's kernel is handed and nothing reads.
    addresses: HashMap<StorageId, u64>,
    /// The host memory each import keeps alive, which takes none of the card.
    imports: HashMap<StorageId, HostImport>,
    /// HIP and CUDA give a page back at the next flush, Metal at once.
    releases_at_flush: bool,
    /// Deallocated and not yet given back.
    deallocations: Vec<StorageId>,
}

impl CountingStorage {
    pub(crate) fn new(
        capacity_bytes: u64,
        card_bytes: Arc<CardBytes>,
        releases_at_flush: bool,
    ) -> Self {
        Self {
            capacity_bytes,
            card_bytes,
            allocated_bytes: 0,
            sizes: HashMap::default(),
            addresses: HashMap::default(),
            imports: HashMap::default(),
            releases_at_flush,
            deallocations: Vec::new(),
        }
    }

    fn handle(id: StorageId, size_bytes: u64) -> StorageHandle {
        StorageHandle::new(
            id,
            StorageUtilization {
                offset_bytes: 0,
                size_bytes,
            },
        )
    }
}

impl StorageAllocator for CountingStorage {
    /// The address of the handle's first byte.
    type Resource = u64;

    fn get(&mut self, handle: &StorageHandle) -> u64 {
        let start = self.addresses.get(&handle.id);
        start.map_or(0, |start| start + handle.offset())
    }

    fn allocate_bytes(&mut self, size: u64) -> Result<StorageHandle, IoError> {
        // Pages a discarding process mode leaves unbacked never get here, so it can miss an out
        // of memory. One thread runs a server, so nothing allocates between the check and the count.
        let held_bytes = self.card_bytes.held.load(Ordering::Relaxed);
        if size > self.capacity_bytes.saturating_sub(held_bytes) {
            return Err(IoError::OutOfMemory {
                size,
                backtrace: BackTrace::capture(),
            });
        }
        let id = StorageId::new();
        self.card_bytes.held.fetch_add(size, Ordering::Relaxed);
        (self.card_bytes.peak).fetch_max(held_bytes + size, Ordering::Relaxed);
        self.allocated_bytes += size;
        self.sizes.insert(id, size);
        let address = self
            .card_bytes
            .next_address
            .fetch_add(size, Ordering::Relaxed);
        self.addresses.insert(id, address);

        Ok(Self::handle(id, size))
    }

    fn import_host_memory(&mut self, host: &HostImport) -> Result<StorageHandle, IoError> {
        let id = StorageId::new();
        self.imports.insert(id, host.clone());

        Ok(Self::handle(id, host.size_bytes()))
    }

    fn deallocate(&mut self, id: StorageId) {
        self.deallocations.push(id);
        if !self.releases_at_flush {
            self.flush();
        }
    }

    fn flush(&mut self) {
        for id in self.deallocations.drain(..) {
            self.imports.remove(&id);
            self.addresses.remove(&id);
            let size = self.sizes.remove(&id).unwrap_or(0);
            self.card_bytes.held.fetch_sub(size, Ordering::Relaxed);
            self.allocated_bytes -= size;
        }
    }

    fn bytes_allocated(&self) -> u64 {
        self.allocated_bytes
    }
}
