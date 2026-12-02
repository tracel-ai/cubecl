use super::slot_reserver::{SlotId, SlotReserver};
use crate::id::GraphId;
use crate::memory_management::{
    AuxiliaryMemoryReport, MemoryPoolKind, MemoryPoolReport, MemoryPoolsReport, MemoryUsage,
    PageUpdate,
};
use crate::metadata_cache::{CacheMode, Lookup, MetadataCachePolicy, MetadataInfoCache};
use crate::server::IoError;
use crate::storage::StorageAllocator;
use alloc::string::ToString;
use alloc::vec::Vec;
use cubecl_ir::MemoryDeviceProperties;

/// The name a stream's launch info memory reports under.
const NAME: &str = "Launch Info GPU Memory";

/// Where a launch's info is, once staged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StagedInfo {
    /// A slot that already holds the info.
    Hit(SlotId),
    /// A slot reserved for the info, which the caller uploads, then keeps or
    /// releases.
    Miss {
        /// The slot to upload into.
        slot: SlotId,
        /// Whether the cache keeps it once uploaded.
        keep: bool,
    },
}

/// When a slot given back may be handed out again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotReuse {
    /// At once: work is read in the order it is enqueued on the stream, so a
    /// slot's next upload runs after every launch enqueued before it (CUDA,
    /// HIP).
    StreamOrdered,
    /// Once the work enqueued so far was submitted: an upload runs at the next
    /// submit, ahead of every launch still waiting to be submitted (wgpu).
    AfterSubmit,
}

/// The device memory one stream's launches read their info from: shapes,
/// strides and scalars, uploaded once per distinct info and reused by every
/// launch that has the same, on a storage of its own, apart from the memory
/// tensors are carved from.
///
/// A launch [stages](Self::stage) its words. A hit is a slot already
/// uploaded; a miss is a slot the caller uploads, then [keeps](Self::keep) or
/// [releases](Self::release), as the [cache](MetadataInfoCache) says.
///
/// A graph capture pins every slot its planning runs and its recording touch,
/// since the graph replays against their addresses: from
/// [`capture_commit`](Self::capture_commit) to
/// [`graph_release`](Self::graph_release), refcounted across graphs.
///
/// # Assumptions
///
/// - One stream uses it, and a slot it hands out is read only by work
///   enqueued on that stream after the slot's upload.
/// - Under [`SlotReuse::AfterSubmit`], [`release_retired`](Self::release_retired)
///   is called only once every launch enqueued before was submitted.
/// - [`keep`](Self::keep), [`release`](Self::release) and
///   [`resolve`](Self::resolve) are given only slots [`stage`](Self::stage)
///   handed out and not released since.
///
/// # Guarantees
///
/// - A slot a kept info holds is never handed out again, moved or given back
///   to the storage while it is kept, and a slot a live graph pinned is kept.
/// - A released slot is handed out again only to a later stage, so its next
///   upload is ordered after every launch enqueued before: at once under
///   [`SlotReuse::StreamOrdered`], and after the next
///   [`release_retired`](Self::release_retired) under
///   [`SlotReuse::AfterSubmit`].
/// - Under [`PageUpdate::Forbidden`] nothing is allocated.
/// - The memory tensors are carved from is never touched.
pub struct InfoMemory<S> {
    cache: MetadataInfoCache<SlotId>,
    slots: SlotReserver<S>,
    reuse: SlotReuse,
    /// The slots given back under [`SlotReuse::AfterSubmit`] since the last
    /// submit (Arrival: all handed back together).
    retired: Vec<SlotId>,
    /// The slots the cache let go of in one call (Scratch).
    let_go: Vec<SlotId>,
    /// The misses the current planning run or recording made, by class
    /// (Position).
    run_misses: Vec<usize>,
    /// The most misses a recording refused for room made, by class, since the
    /// last graph sealed (Position).
    refused_misses: Vec<usize>,
    /// Whether the recording under way, or the last, found no slot for a miss.
    refused: bool,
}

impl<S: StorageAllocator> InfoMemory<S> {
    /// The launch info memory of a stream of a device with `properties`, on
    /// `storage`, which no other memory allocates from, handing a slot given
    /// back out again as `reuse` says.
    pub fn new(storage: S, properties: &MemoryDeviceProperties, reuse: SlotReuse) -> Self {
        Self::with_policy(
            storage,
            properties.alignment,
            MetadataCachePolicy::default(),
            reuse,
        )
    }

    fn with_policy(
        storage: S,
        alignment_bytes: u64,
        policy: MetadataCachePolicy,
        reuse: SlotReuse,
    ) -> Self {
        Self {
            cache: MetadataInfoCache::new(policy),
            slots: SlotReserver::new(storage, alignment_bytes),
            reuse,
            retired: Vec::new(),
            let_go: Vec::new(),
            run_misses: Vec::new(),
            refused_misses: Vec::new(),
            refused: false,
        }
    }

    /// The slot that holds `words`, or one reserved for them, under the
    /// cache's `mode`, adding a page only as far as `update` allows.
    ///
    /// # Errors
    ///
    /// [`IoError::PageUpdateForbidden`] when a slot is missing and `update`
    /// forbids a page, and whatever the storage refuses.
    pub fn stage(
        &mut self,
        words: &[u64],
        mode: CacheMode,
        update: PageUpdate,
    ) -> Result<StagedInfo, IoError> {
        let keep = match self.cache.lookup(mode, words) {
            Lookup::Hit(slot) => return Ok(StagedInfo::Hit(slot)),
            Lookup::Build { store } => store,
        };
        let size_bytes = core::mem::size_of_val(words) as u64;
        // Counted before the reservation, so a refused recording still says
        // how much room it needed.
        self.count_miss(self.slots.class_of_bytes(size_bytes));
        let slot = self.slots.reserve(size_bytes, update);
        self.refused |= matches!(slot, Err(IoError::PageUpdateForbidden { .. }));
        Ok(StagedInfo::Miss { slot: slot?, keep })
    }

    /// Keep `slot`, uploaded with `words`, for the launches that have the
    /// same: what the cache evicts for it is released.
    pub fn keep(&mut self, words: Vec<u64>, slot: SlotId) {
        self.cache
            .store(words, slot, |evicted| self.let_go.push(evicted));
        self.release_let_go();
    }

    /// Hand back `slot`, not kept, or whose upload failed.
    pub fn release(&mut self, slot: SlotId) {
        match self.reuse {
            SlotReuse::StreamOrdered => self.slots.release(slot),
            SlotReuse::AfterSubmit => self.retired.push(slot),
        }
    }

    /// Hand out again the slots given back under [`SlotReuse::AfterSubmit`]
    /// since the last call: the work that read them was submitted.
    pub fn release_retired(&mut self) {
        for slot in self.retired.drain(..) {
            self.slots.release(slot);
        }
    }

    /// The device memory of `slot`, resolved again on every call: a resource
    /// may point into storage state the next resolution rewrites.
    pub fn resolve(&mut self, slot: SlotId) -> S::Resource {
        self.slots.resolve(slot)
    }

    /// Start counting the misses of a planning run, and forget a refusal not
    /// taken.
    pub fn start_run(&mut self) {
        self.run_misses.fill(0);
        self.refused = false;
    }

    /// Whether the last recording was refused because a miss found no slot,
    /// forgetting it: the misses that recording made then count towards the
    /// headroom of every recording until a graph seals.
    pub fn take_refusal(&mut self) -> bool {
        if !self.refused {
            return false;
        }
        self.refused = false;
        grow_to_max(&mut self.refused_misses, &self.run_misses);
        true
    }

    /// Make room for as many misses of each size as the last planning run
    /// made, or a recording refused for room since the last graph sealed,
    /// before a recording that may allocate nothing. Then start counting the
    /// recording's own misses.
    ///
    /// # Guarantees
    ///
    /// Once it returns, every miss of the last planning run, and of the
    /// recordings refused since the last graph sealed, could be staged again
    /// under [`PageUpdate::Forbidden`].
    ///
    /// # Errors
    ///
    /// As [`stage`](Self::stage).
    pub fn ensure_headroom(&mut self, update: PageUpdate) -> Result<(), IoError> {
        grow_to_max(&mut self.run_misses, &self.refused_misses);
        for (class, &count) in self.run_misses.iter().enumerate() {
            if count > 0 {
                self.slots.ensure_free(class as u8, count, update)?;
            }
        }
        // From here the recording's own misses are counted.
        self.run_misses.fill(0);
        Ok(())
    }

    /// Seal the slots the finished capture touched under `graph`.
    pub fn capture_commit(&mut self, graph: GraphId) {
        self.cache.capture_commit(graph);
        self.refused_misses.clear();
    }

    /// Unpin the slots of a capture that sealed no graph; they stay cached.
    pub fn capture_discard(&mut self) {
        self.cache.capture_discard();
    }

    /// Unpin what the destroyed `graph` pinned, releasing every slot no live
    /// graph pins anymore.
    pub fn graph_release(&mut self, graph: GraphId) {
        self.cache
            .graph_release(graph, |released| self.let_go.push(released));
        self.release_let_go();
    }

    /// Drop every info no live graph pins, and give back the pages left with
    /// no slot held.
    ///
    /// # Assumptions
    ///
    /// Every launch enqueued before was submitted.
    pub fn clear_unpinned(&mut self) {
        // Everything enqueued was submitted, so no slot waits on a submit.
        self.cache
            .clear_unpinned(|released| self.retired.push(released));
        self.release_retired();
        self.slots.release_empty();
    }

    /// Free what the storage deferred.
    ///
    /// # Assumptions
    ///
    /// No stream of the device records: a free waits on the device.
    pub fn flush_storage(&mut self) {
        self.slots.flush();
    }

    /// The bytes the memory holds from the device.
    pub fn bytes_allocated(&self) -> u64 {
        self.slots.bytes_allocated()
    }

    /// What the memory holds, one pool per slot size.
    pub fn report(&self) -> AuxiliaryMemoryReport {
        AuxiliaryMemoryReport {
            name: NAME.to_string(),
            pools: MemoryPoolsReport {
                dynamic: self.slots.report(),
                persistent: unused_pool(MemoryPoolKind::Persistent),
                dedicated: unused_pool(MemoryPoolKind::Direct),
                imported: unused_pool(MemoryPoolKind::Direct),
            },
        }
    }
}

impl<S: StorageAllocator> InfoMemory<S> {
    fn release_let_go(&mut self) {
        while let Some(slot) = self.let_go.pop() {
            self.release(slot);
        }
    }

    fn count_miss(&mut self, class: u8) {
        let class = class as usize;
        if self.run_misses.len() <= class {
            self.run_misses.resize(class + 1, 0);
        }
        self.run_misses[class] += 1;
    }
}

/// Raise each count of `counts` to the one of `floor` at its index, growing
/// `counts` to `floor`'s length.
fn grow_to_max(counts: &mut Vec<usize>, floor: &[usize]) {
    if counts.len() < floor.len() {
        counts.resize(floor.len(), 0);
    }
    for (count, &least) in counts.iter_mut().zip(floor) {
        *count = (*count).max(least);
    }
}

/// The report of a pool of `kind` the memory does not have.
fn unused_pool(kind: MemoryPoolKind) -> MemoryPoolReport {
    MemoryPoolReport {
        kind,
        usage: MemoryUsage::default(),
        page_count: 0,
        peak_page_count: 0,
        unmapped_page_count: 0,
        largest_alloc_bytes: 0,
    }
}

impl<S> core::fmt::Debug for InfoMemory<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        // The storage is a driver's, and need not say anything of itself.
        f.debug_struct("InfoMemory").finish_non_exhaustive()
    }
}

#[cfg(all(test, feature = "storage-bytes"))]
mod tests {
    use super::*;
    use crate::storage::BytesStorage;

    fn stager() -> InfoMemory<BytesStorage> {
        InfoMemory::with_policy(
            BytesStorage::default(),
            32,
            MetadataCachePolicy {
                start_entry_count: 8,
                max_entry_count: 8,
                max_cached_bytes: 2048,
            },
            SlotReuse::StreamOrdered,
        )
    }

    /// The misses of the last planning run, a small and a large class, are
    /// served again without a page, as a recording's misses must be.
    #[test]
    fn headroom_covers_the_last_runs_misses() {
        let mut stager = stager();
        stager.start_run();
        let small: Vec<u64> = alloc::vec![1; 4];
        let large: Vec<u64> = alloc::vec![2; 40_000];
        for words in [&small, &large] {
            let StagedInfo::Miss { slot, keep } = stager
                .stage(words, CacheMode::Capture, PageUpdate::Allow)
                .unwrap()
            else {
                panic!("a first sight should miss");
            };
            assert!(keep, "a capture keeps every miss");
            stager.keep(words.clone(), slot);
        }

        stager.ensure_headroom(PageUpdate::Allow).unwrap();

        for words in [alloc::vec![3u64; 4], alloc::vec![4u64; 40_000]] {
            let staged = stager.stage(&words, CacheMode::Capture, PageUpdate::Forbidden);
            assert!(
                matches!(staged, Ok(StagedInfo::Miss { .. })),
                "a recording miss of a planned size should find a slot"
            );
        }
    }

    /// A recording that found no slot for a miss is refused once, and the
    /// room it needed, more than its planning run's, is made before the next
    /// recording.
    #[test]
    fn a_refused_recording_sets_the_next_headroom() {
        let mut stager = stager();
        let miss = |stager: &mut InfoMemory<BytesStorage>, n: u64, update| {
            stager.stage(&[n, n], CacheMode::Capture, update)
        };
        stager.start_run();
        miss(&mut stager, 0, PageUpdate::Allow).unwrap();
        stager.ensure_headroom(PageUpdate::Allow).unwrap();
        // The page left holds as many slots as fit, past the one planned: miss
        // until one is refused.
        let refused_at = (1..)
            .find(|&n| miss(&mut stager, n, PageUpdate::Forbidden).is_err())
            .unwrap();

        assert!(stager.take_refusal(), "the recording was refused for room");
        assert!(!stager.take_refusal(), "a refusal is taken once");
        stager.start_run();
        stager.ensure_headroom(PageUpdate::Allow).unwrap();

        for n in 0..refused_at {
            assert!(
                miss(&mut stager, 1_000_000 + n, PageUpdate::Forbidden).is_ok(),
                "the retry's recording should find room for every miss the refused one made"
            );
        }
    }

    /// An info too large to cache outside a capture is uploaded and
    /// released, not kept: its next launch misses again, on the same slot.
    #[test]
    fn an_info_too_large_to_cache_is_released_not_kept() {
        let mut stager = stager();
        let words: Vec<u64> = alloc::vec![7; 300];

        let first = stager
            .stage(&words, CacheMode::Normal, PageUpdate::Allow)
            .unwrap();
        let StagedInfo::Miss { slot, keep: false } = first else {
            panic!("a large info should miss and not be kept, got {first:?}");
        };
        stager.release(slot);
        let second = stager
            .stage(&words, CacheMode::Normal, PageUpdate::Forbidden)
            .unwrap();

        assert_eq!(second, StagedInfo::Miss { slot, keep: false });
    }
}
