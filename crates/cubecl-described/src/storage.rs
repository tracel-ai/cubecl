use std::sync::Arc;

use cubecl_environment::{backtrace::BackTrace, collections::HashMap};
use cubecl_server::{
    server::IoError,
    storage::{HostImport, StorageAllocator, StorageHandle, StorageId, StorageUtilization},
};

use crate::counter::CardCounter;

/// Counts the bytes a card would hold, and holds none.
#[derive(Debug)]
pub struct CountingStorageAllocator {
    /// Shared with the card's other storages.
    card: Arc<CardCounter>,
    allocated_bytes: u64,
    /// Keyed by allocation.
    sizes: HashMap<StorageId, u64>,
    /// The host memory each import keeps alive, which takes none of the card. Keyed by
    /// allocation.
    imports: HashMap<StorageId, HostImport>,
    /// HIP and CUDA give a page back at the next flush, Metal at once.
    releases_at_flush: bool,
    /// Deallocated and not yet given back, in arrival order.
    deallocations: Vec<StorageId>,
}

impl CountingStorageAllocator {
    pub fn new(card: Arc<CardCounter>, releases_at_flush: bool) -> Self {
        Self {
            card,
            allocated_bytes: 0,
            sizes: HashMap::default(),
            imports: HashMap::default(),
            releases_at_flush,
            deallocations: Vec::new(),
        }
    }
}

impl CountingStorageAllocator {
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

impl StorageAllocator for CountingStorageAllocator {
    type Resource = ();

    fn get(&mut self, _handle: &StorageHandle) -> Self::Resource {}

    fn allocate_bytes(&mut self, size: u64) -> Result<StorageHandle, IoError> {
        // Pages a discarding process mode leaves unbacked never get here, so it can miss an out
        // of memory.
        if !self.card.hold_bytes(size) {
            return Err(IoError::OutOfMemory {
                size,
                backtrace: BackTrace::capture(),
            });
        }
        let id = StorageId::new();
        self.allocated_bytes += size;
        self.sizes.insert(id, size);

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
            let size = self.sizes.remove(&id).unwrap_or(0);
            self.card.release_bytes(size);
            self.allocated_bytes -= size;
        }
    }

    fn bytes_allocated(&self) -> u64 {
        self.allocated_bytes
    }
}
