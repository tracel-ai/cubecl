use super::class_slot_reserver::ClassSlotReserver;
use crate::memory_management::{MemoryPoolReport, PageUpdate};
use crate::server::IoError;
use crate::storage::StorageAllocator;
use alloc::vec::Vec;

/// The bytes a class page holds at least.
const PAGE_BYTES: u64 = 256 * 1024;
/// The smallest slot, whatever the device's alignment.
const MIN_SLOT_BYTES: u64 = 64;

/// A slot of launch info memory: its class, and where in the class it sits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SlotId {
    /// The class, whose slots hold `base << class` bytes.
    class: u8,
    /// The page of the class.
    page: u32,
    /// The slot of the page.
    slot: u32,
}

/// Reserves slots of device memory by size class, on a storage of its own.
///
/// Class `k` holds slots of `base << k` bytes, `base` being the device's
/// alignment rounded up to a power of two: a reservation takes the smallest
/// class whose slot holds it, made the first time a size needs it.
pub(crate) struct SlotReserver<S> {
    storage: S,
    base_bytes: u64,
    /// The classes, read by the index a slot carries (Position).
    classes: Vec<ClassSlotReserver>,
}

impl<S: StorageAllocator> SlotReserver<S> {
    /// Slots on `storage`, aligned to `alignment_bytes`.
    pub(crate) fn new(storage: S, alignment_bytes: u64) -> Self {
        Self {
            storage,
            base_bytes: alignment_bytes.max(MIN_SLOT_BYTES).next_power_of_two(),
            classes: Vec::new(),
        }
    }

    /// Reserve a slot of at least `size_bytes`, adding a page when its class
    /// has no slot free and `update` allows it.
    ///
    /// # Errors
    ///
    /// [`IoError::PageUpdateForbidden`] when no slot is free and `update`
    /// forbids a page, and whatever the storage refuses.
    pub(crate) fn reserve(
        &mut self,
        size_bytes: u64,
        update: PageUpdate,
    ) -> Result<SlotId, IoError> {
        let class = self.class_of_bytes(size_bytes);
        self.make_classes_up_to(class);
        let (page, slot) = self.classes[class as usize].reserve(&mut self.storage, update)?;
        Ok(SlotId { class, page, slot })
    }

    /// Hand back `slot`, for the next reservation of its class.
    pub(crate) fn release(&mut self, slot: SlotId) {
        self.classes[slot.class as usize].release(slot.page, slot.slot);
    }

    /// The device memory of `slot`, resolved by the storage.
    pub(crate) fn resolve(&mut self, slot: SlotId) -> S::Resource {
        let handle = self.classes[slot.class as usize].storage_of(slot.page, slot.slot);
        self.storage.get(&handle)
    }

    /// Add pages to `class` until `count` of its slots are free.
    ///
    /// # Errors
    ///
    /// As [`reserve`](Self::reserve).
    pub(crate) fn ensure_free(
        &mut self,
        class: u8,
        count: usize,
        update: PageUpdate,
    ) -> Result<(), IoError> {
        self.make_classes_up_to(class);
        self.classes[class as usize].ensure_free(&mut self.storage, count, update)
    }

    /// Give back every page no slot of is held; the storage frees them at its
    /// next flush.
    pub(crate) fn release_empty(&mut self) {
        for class in self.classes.iter_mut() {
            class.release_empty(&mut self.storage);
        }
    }

    /// Free what the storage deferred.
    pub(crate) fn flush(&mut self) {
        self.storage.flush();
    }

    /// The bytes the storage holds from the device.
    pub(crate) fn bytes_allocated(&self) -> u64 {
        self.storage.bytes_allocated()
    }

    /// The smallest class whose slot holds `size_bytes`.
    pub(crate) fn class_of_bytes(&self, size_bytes: u64) -> u8 {
        let slots = size_bytes.div_ceil(self.base_bytes).max(1);
        slots.next_power_of_two().trailing_zeros() as u8
    }

    /// One report per class, smallest first.
    pub(crate) fn report(&self) -> Vec<MemoryPoolReport> {
        self.classes.iter().map(ClassSlotReserver::report).collect()
    }
}

impl<S> SlotReserver<S> {
    /// Make `class`, with every smaller one, the first time it is needed.
    fn make_classes_up_to(&mut self, class: u8) {
        while self.classes.len() <= class as usize {
            let slot_bytes = self.base_bytes << self.classes.len();
            self.classes.push(ClassSlotReserver::new(
                slot_bytes,
                PAGE_BYTES.max(slot_bytes),
            ));
        }
    }
}

#[cfg(all(test, feature = "storage-bytes"))]
mod tests {
    use super::*;
    use crate::storage::BytesStorage;

    fn slots() -> SlotReserver<BytesStorage> {
        SlotReserver::new(BytesStorage::default(), 32)
    }

    #[test]
    fn a_size_goes_to_the_smallest_class_holding_it() {
        let slots = slots();

        assert_eq!(slots.class_of_bytes(1), 0);
        assert_eq!(slots.class_of_bytes(64), 0);
        assert_eq!(slots.class_of_bytes(65), 1);
        assert_eq!(slots.class_of_bytes(512), 3);
    }

    #[test]
    fn a_large_size_gets_a_class_of_its_own() {
        let mut slots = slots();

        let slot = slots.reserve(1024 * 1024, PageUpdate::Allow).unwrap();

        let report = slots.report();
        assert_eq!(report.len(), slot.class as usize + 1);
        assert_eq!(
            report[slot.class as usize].usage.reserved_bytes,
            1024 * 1024,
            "a slot past the page size gets a page its size"
        );
    }
}
