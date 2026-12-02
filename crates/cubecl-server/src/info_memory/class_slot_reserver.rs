use crate::memory_management::{MemoryPoolKind, MemoryPoolReport, MemoryUsage, PageUpdate};
use crate::server::IoError;
use crate::storage::{StorageAllocator, StorageHandle, StorageUtilization};
use alloc::vec::Vec;
use cubecl_environment::backtrace::BackTrace;

/// A page of one class, and how many of its slots are handed out.
#[derive(Debug)]
struct ClassPage {
    storage: StorageHandle,
    live_count: u32,
}

/// Reserves the slots of one size: pages of equal slots, and a free list of
/// the slots no one holds.
///
/// A slot released stays on its page for the next reservation of its size,
/// so a page goes back to the storage only on
/// [`release_empty`](Self::release_empty).
#[derive(Debug)]
pub(crate) struct ClassSlotReserver {
    slot_bytes: u64,
    slots_per_page_count: u32,
    /// The pages, read by the index a slot carries (Position). A page given
    /// back leaves a hole, so the index of every other page holds.
    pages: Vec<Option<ClassPage>>,
    /// The slots no one holds as `(page, slot)`, the last released taken
    /// first (Arrival).
    free: Vec<(u32, u32)>,
}

impl ClassSlotReserver {
    /// The slots of `slot_bytes` bytes, on pages of at least `page_bytes`.
    pub(crate) fn new(slot_bytes: u64, page_bytes: u64) -> Self {
        let slots_per_page_count = u32::try_from((page_bytes / slot_bytes).max(1))
            .expect("a page should hold no more slots than a u32 counts");
        Self {
            slot_bytes,
            slots_per_page_count,
            pages: Vec::new(),
            free: Vec::new(),
        }
    }

    /// Reserve a slot, adding a page when none is free and `update` allows it.
    ///
    /// # Errors
    ///
    /// [`IoError::PageUpdateForbidden`] when no slot is free and `update`
    /// forbids a page, and whatever the storage refuses.
    pub(crate) fn reserve<S: StorageAllocator>(
        &mut self,
        storage: &mut S,
        update: PageUpdate,
    ) -> Result<(u32, u32), IoError> {
        if self.free.is_empty() {
            self.add_page(storage, update)?;
        }
        let (page, slot) = self
            .free
            .pop()
            .expect("a page was just added, so a slot should be free");
        self.page_mut(page).live_count += 1;
        Ok((page, slot))
    }

    /// Hand back the slot `(page, slot)`, for the next reservation to take.
    pub(crate) fn release(&mut self, page: u32, slot: u32) {
        self.page_mut(page).live_count -= 1;
        self.free.push((page, slot));
    }

    /// Add pages until `count` slots are free.
    ///
    /// # Errors
    ///
    /// As [`reserve`](Self::reserve).
    pub(crate) fn ensure_free<S: StorageAllocator>(
        &mut self,
        storage: &mut S,
        count: usize,
        update: PageUpdate,
    ) -> Result<(), IoError> {
        while self.free.len() < count {
            self.add_page(storage, update)?;
        }
        Ok(())
    }

    /// Give back to `storage` every page no slot of is held.
    pub(crate) fn release_empty<S: StorageAllocator>(&mut self, storage: &mut S) {
        for page in self.pages.iter_mut() {
            if let Some(held) = page.take_if(|held| held.live_count == 0) {
                storage.deallocate(held.storage.id);
            }
        }
        let pages = &self.pages;
        self.free
            .retain(|(page, _)| pages[*page as usize].is_some());
    }

    /// The storage of the slot `(page, slot)`.
    pub(crate) fn storage_of(&self, page: u32, slot: u32) -> StorageHandle {
        let held = self.pages[page as usize]
            .as_ref()
            .expect("a slot handed out should sit on a page held");
        StorageHandle {
            id: held.storage.id,
            utilization: StorageUtilization {
                offset_bytes: held.storage.offset() + u64::from(slot) * self.slot_bytes,
                size_bytes: self.slot_bytes,
            },
        }
    }

    /// What the class holds, as a pool of slices of its size.
    pub(crate) fn report(&self) -> MemoryPoolReport {
        let page_count = self.pages.iter().flatten().count() as u64;
        let allocation_count: u64 = self
            .pages
            .iter()
            .flatten()
            .map(|page| u64::from(page.live_count))
            .sum();
        let page_bytes = self.page_bytes();
        MemoryPoolReport {
            kind: MemoryPoolKind::Sliced {
                page_size: page_bytes,
                max_slice_size: self.slot_bytes,
            },
            usage: MemoryUsage {
                allocation_count,
                in_use_bytes: allocation_count * self.slot_bytes,
                padding_bytes: 0,
                reserved_bytes: page_count * page_bytes,
            },
            page_count,
            peak_page_count: self.pages.len() as u64,
            unmapped_page_count: 0,
            largest_alloc_bytes: self.slot_bytes,
        }
    }
}

impl ClassSlotReserver {
    fn page_bytes(&self) -> u64 {
        self.slot_bytes * u64::from(self.slots_per_page_count)
    }

    fn page_mut(&mut self, page: u32) -> &mut ClassPage {
        self.pages[page as usize]
            .as_mut()
            .expect("a slot handed out should sit on a page held")
    }

    /// Allocate a page, in the first hole a release left or past the last
    /// page, and free its slots, the first on top.
    fn add_page<S: StorageAllocator>(
        &mut self,
        storage: &mut S,
        update: PageUpdate,
    ) -> Result<(), IoError> {
        if update == PageUpdate::Forbidden {
            return Err(IoError::PageUpdateForbidden {
                size: self.slot_bytes,
                backtrace: BackTrace::capture(),
            });
        }
        let handle = storage.allocate_bytes(self.page_bytes())?;
        let held = ClassPage {
            storage: handle,
            live_count: 0,
        };
        let index = match self.pages.iter().position(Option::is_none) {
            Some(hole) => {
                self.pages[hole] = Some(held);
                hole
            }
            None => {
                self.pages.push(Some(held));
                self.pages.len() - 1
            }
        };
        let page =
            u32::try_from(index).expect("a class should hold no more pages than a u32 counts");
        self.free.extend(
            (0..self.slots_per_page_count)
                .rev()
                .map(|slot| (page, slot)),
        );
        Ok(())
    }
}

#[cfg(all(test, feature = "storage-bytes"))]
mod tests {
    use super::*;
    use crate::storage::BytesStorage;

    fn class() -> ClassSlotReserver {
        ClassSlotReserver::new(512, 2048)
    }

    #[test]
    fn a_released_slot_is_reused() {
        let mut storage = BytesStorage::default();
        let mut class = class();
        let first = class.reserve(&mut storage, PageUpdate::Allow).unwrap();
        class.release(first.0, first.1);

        let again = class.reserve(&mut storage, PageUpdate::Forbidden).unwrap();

        assert_eq!(again, first);
    }

    #[test]
    fn a_full_class_adds_a_page() {
        let mut storage = BytesStorage::default();
        let mut class = class();
        for _ in 0..4 {
            class.reserve(&mut storage, PageUpdate::Allow).unwrap();
        }

        let fifth = class.reserve(&mut storage, PageUpdate::Allow).unwrap();

        assert_eq!(
            fifth.0, 1,
            "the fifth slot of a four-slot page is on a new page"
        );
        assert_eq!(class.report().page_count, 2);
    }

    #[test]
    fn forbidden_refuses_a_new_page() {
        let mut storage = BytesStorage::default();
        let mut class = class();

        let refused = class.reserve(&mut storage, PageUpdate::Forbidden);

        assert!(matches!(refused, Err(IoError::PageUpdateForbidden { .. })));
        assert_eq!(class.report().page_count, 0);
    }

    #[test]
    fn release_empty_keeps_a_page_with_a_live_slot() {
        let mut storage = BytesStorage::default();
        let mut class = class();
        let held = class.reserve(&mut storage, PageUpdate::Allow).unwrap();
        let slots: Vec<_> = (0..4)
            .map(|_| class.reserve(&mut storage, PageUpdate::Allow).unwrap())
            .collect();
        for (page, slot) in slots {
            class.release(page, slot);
        }

        class.release_empty(&mut storage);

        assert_eq!(class.report().page_count, 1, "only the empty page goes");
        assert_eq!(class.storage_of(held.0, held.1).size(), 512);
    }

    #[test]
    fn ensure_free_grows_to_the_count() {
        let mut storage = BytesStorage::default();
        let mut class = class();

        class
            .ensure_free(&mut storage, 6, PageUpdate::Allow)
            .unwrap();

        for _ in 0..6 {
            class.reserve(&mut storage, PageUpdate::Forbidden).unwrap();
        }
    }
}
