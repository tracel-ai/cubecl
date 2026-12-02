use super::capacity_grower::CapacityGrower;
use super::miss_recorder::{MissKind, MissRecorder};
use super::{CacheMode, InfoCacheKey, Lookup, MetadataCachePolicy};
use crate::id::GraphId;
use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use cubecl_environment::collections::{HashMap, HashSet};

/// The segment an unpinned entry sits in, indexing
/// [`InfoEntryKeeper::recency`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Segment {
    /// Kept once: evicted first, unless a hit protects it.
    Probation = 0,
    /// Hit, or missed before: falls back to probation when the segment is
    /// full.
    Protected = 1,
}

#[derive(Debug)]
struct Entry<V> {
    value: V,
    /// The tick of the entry's last use, unique to it: its key in its
    /// segment's recency while unpinned.
    last_used: u64,
    /// The live graphs, and the capture under way, that pinned the entry.
    locks: u32,
    segment: Segment,
    /// Whether the entry was ever protected: its eviction is then a sign the
    /// cache is too small.
    protected_once: bool,
}

/// Keeps a stream's info entries: the keyed entries, the recency of each
/// segment, the pins of captures and graphs, the record of what was let go,
/// and the capacity it sets.
#[derive(Debug)]
pub(crate) struct InfoEntryKeeper<V> {
    entries: HashMap<InfoCacheKey, Entry<V>>,
    /// Per segment, the unpinned entries' keys by last use (Ordered: the
    /// first is the next to leave; Keyed: a use moves its entry's tick). A
    /// pinned entry is in neither.
    recency: [BTreeMap<u64, InfoCacheKey>; 2],
    /// The keys the capture under way pinned, each once (Membership), sealed
    /// under a graph at commit (Arrival: drained whole).
    pending: HashSet<InfoCacheKey>,
    /// The keys each live graph pinned (Keyed).
    graph_locks: HashMap<GraphId, Vec<InfoCacheKey>>,
    policy: MetadataCachePolicy,
    misses: MissRecorder,
    grower: CapacityGrower,
    /// Advanced once per hit, per keep and per demotion.
    clock: u64,
    /// The mode of the last lookup, which its store follows.
    mode: CacheMode,
    /// The segment the last lookup's miss is kept in.
    admit_to: Segment,
}

impl<V: Clone> InfoEntryKeeper<V> {
    pub(crate) fn new(policy: MetadataCachePolicy) -> Self {
        Self {
            entries: HashMap::new(),
            recency: [BTreeMap::new(), BTreeMap::new()],
            pending: HashSet::new(),
            graph_locks: HashMap::new(),
            policy,
            // As many words as the cache may grow to keep: a cyclic working set
            // up to the max is seen again before its first misses are forgotten.
            misses: MissRecorder::new(policy.max_entry_count),
            grower: CapacityGrower::new(policy.start_entry_count, policy.max_entry_count),
            clock: 0,
            mode: CacheMode::Normal,
            admit_to: Segment::Probation,
        }
    }

    pub(crate) fn lookup(&mut self, mode: CacheMode, words: &[u64]) -> Lookup<V> {
        self.mode = mode;
        if !self
            .policy
            .should_cache(mode, core::mem::size_of_val(words))
        {
            return Lookup::Build { store: false };
        }
        if let Some(value) = self.hit(words) {
            self.count_lookup(false);
            return Lookup::Hit(value);
        }
        self.admit_to = self.admission(words);
        Lookup::Build { store: true }
    }

    pub(crate) fn keep(&mut self, words: InfoCacheKey, value: V, mut evicted: impl FnMut(V)) {
        self.clock += 1;
        let pin = self.pins();
        let entry = Entry {
            value,
            last_used: self.clock,
            locks: u32::from(pin),
            segment: self.admit_to,
            protected_once: self.admit_to == Segment::Protected,
        };
        self.index(&words, &entry, pin);
        if let Some(replaced) = self.entries.insert(words, entry) {
            self.unindex(&replaced);
            evicted(replaced.value);
        }
        self.demote_past_capacity();
        self.evict_past_probation(evicted);
    }

    pub(crate) fn commit_capture(&mut self, graph: GraphId) {
        if !self.pending.is_empty() {
            let keys = self.pending.drain().collect();
            self.graph_locks.insert(graph, keys);
        }
    }

    pub(crate) fn discard_capture(&mut self) {
        for key in self.pending.drain() {
            let Some(entry) = self.entries.get_mut(&key) else {
                continue;
            };
            entry.locks -= 1;
            if entry.locks == 0 {
                self.recency[entry.segment as usize].insert(entry.last_used, key);
            }
        }
    }

    pub(crate) fn release_graph(&mut self, graph: GraphId, mut released: impl FnMut(V)) {
        let Some(keys) = self.graph_locks.remove(&graph) else {
            return;
        };
        for key in keys {
            let Some(entry) = self.entries.get_mut(&key) else {
                continue;
            };
            entry.locks -= 1;
            if entry.locks == 0
                && let Some(entry) = self.entries.remove(&key)
            {
                released(entry.value);
            }
        }
    }

    pub(crate) fn release_unpinned(&mut self, mut released: impl FnMut(V)) {
        for (_, key) in self.recency.iter_mut().flat_map(|segment| segment.iter()) {
            if let Some(entry) = self.entries.remove(key) {
                released(entry.value);
            }
        }
        self.recency.iter_mut().for_each(BTreeMap::clear);
        self.grower.reset();
        self.misses.clear();
    }
}

impl<V: Clone> InfoEntryKeeper<V> {
    fn pins(&self) -> bool {
        self.mode == CacheMode::Capture
    }

    /// The value cached for `words`, which the hit protects, and pins under a
    /// capture.
    fn hit(&mut self, words: &[u64]) -> Option<V> {
        self.clock += 1;
        let pin = self.pins() && !self.pending.contains(words);
        let entry = self.entries.get_mut(words)?;
        let unpinned = (entry.locks == 0).then(|| {
            self.recency[entry.segment as usize]
                .remove(&entry.last_used)
                .expect("an unpinned entry should be indexed by its last use")
        });
        entry.last_used = self.clock;
        entry.segment = Segment::Protected;
        entry.protected_once = true;
        entry.locks += u32::from(pin);
        let value = entry.value.clone();
        match (pin, unpinned) {
            (true, _) => {
                self.pending.insert(words.to_vec());
            }
            (false, Some(key)) => self.reindex_protected(key),
            (false, None) => {}
        }
        Some(value)
    }

    /// Put the key of an entry hit unpinned at the head of the protected
    /// segment.
    fn reindex_protected(&mut self, key: InfoCacheKey) {
        self.recency[Segment::Protected as usize].insert(self.clock, key);
        self.demote_past_capacity();
    }

    /// The segment a miss of `words` is kept in, counting the lookup.
    fn admission(&mut self, words: &[u64]) -> Segment {
        if self.pins() {
            return Segment::Protected;
        }
        let kind = self.misses.record_miss(words);
        self.count_lookup(kind == MissKind::Evicted);
        match kind {
            MissKind::Unseen => Segment::Probation,
            MissKind::Missed | MissKind::Evicted => Segment::Protected,
        }
    }

    /// Count a lookup outside a capture towards growing the capacity.
    fn count_lookup(&mut self, ghost_hit: bool) {
        if self.pins() {
            return;
        }
        self.grower.grow_on_lookup(ghost_hit);
    }

    fn index(&mut self, words: &InfoCacheKey, entry: &Entry<V>, pin: bool) {
        match pin {
            true => self.pending.insert(words.clone()),
            false => self.recency[entry.segment as usize]
                .insert(entry.last_used, words.clone())
                .is_none(),
        };
    }

    fn unindex(&mut self, entry: &Entry<V>) {
        if entry.locks == 0 {
            self.recency[entry.segment as usize].remove(&entry.last_used);
        }
    }

    /// Move the protected segment's least recently used entries to the head
    /// of probation, until the segment fits the capacity.
    fn demote_past_capacity(&mut self) {
        while self.recency[Segment::Protected as usize].len() > self.grower.capacity_count() {
            let Some((_, key)) = self.recency[Segment::Protected as usize].pop_first() else {
                return;
            };
            self.clock += 1;
            let entry = self
                .entries
                .get_mut(&key)
                .expect("an indexed key should name an entry");
            entry.segment = Segment::Probation;
            entry.last_used = self.clock;
            self.recency[Segment::Probation as usize].insert(self.clock, key);
        }
    }

    /// Evict probation's least recently used entries, until it fits.
    fn evict_past_probation(&mut self, mut evicted: impl FnMut(V)) {
        while self.recency[Segment::Probation as usize].len() > self.grower.probation_count() {
            let Some((_, key)) = self.recency[Segment::Probation as usize].pop_first() else {
                return;
            };
            let entry = self
                .entries
                .remove(&key)
                .expect("an indexed key should name an entry");
            self.misses.record_eviction(&key, entry.protected_once);
            evicted(entry.value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn keeper(start_entry_count: usize, max_entry_count: usize) -> InfoEntryKeeper<u64> {
        InfoEntryKeeper::new(MetadataCachePolicy {
            start_entry_count,
            max_entry_count,
            max_cached_bytes: 64,
        })
    }

    /// Launch with the info `[n]`, storing a miss as the launch path does, and
    /// answer whether it hit.
    fn launch(keeper: &mut InfoEntryKeeper<u64>, mode: CacheMode, n: u64) -> bool {
        match keeper.lookup(mode, &[n]) {
            Lookup::Hit(value) => {
                assert_eq!(value, n, "a hit should be the value stored for its words");
                true
            }
            Lookup::Build { store } => {
                if store {
                    keeper.keep(vec![n], n, |_| {});
                }
                false
            }
        }
    }

    /// Launch with every info of `infos`, answering how many hit.
    fn pass(keeper: &mut InfoEntryKeeper<u64>, infos: impl Iterator<Item = u64>) -> usize {
        infos
            .filter(|&n| launch(keeper, CacheMode::Normal, n))
            .count()
    }

    fn capture(keeper: &mut InfoEntryKeeper<u64>, infos: &[u64]) -> GraphId {
        let graph = GraphId::new();
        for &n in infos {
            launch(keeper, CacheMode::Capture, n);
        }
        keeper.commit_capture(graph);
        graph
    }

    fn released(keeper: &mut InfoEntryKeeper<u64>) -> Vec<u64> {
        let mut released = Vec::new();
        keeper.release_unpinned(|value| released.push(value));
        released
    }

    /// A shape launched twice is uploaded once: its first miss is kept on
    /// probation, and its second launch hits.
    #[test]
    fn a_first_miss_is_kept_and_hit_on_its_second_launch() {
        let mut keeper = keeper(8, 8);

        assert!(!launch(&mut keeper, CacheMode::Normal, 0));
        assert!(launch(&mut keeper, CacheMode::Normal, 0));
    }

    /// One-off shapes go through probation and never evict the recurring ones.
    #[test]
    fn a_scan_of_one_off_shapes_keeps_the_protected_set() {
        let mut keeper = keeper(8, 8);
        pass(&mut keeper, 0..4);
        pass(&mut keeper, 0..4);

        pass(&mut keeper, 100..1000);

        assert_eq!(pass(&mut keeper, 0..4), 4);
    }

    /// Launch each info of `infos` twice in a row, so each is protected.
    fn flood(keeper: &mut InfoEntryKeeper<u64>, infos: core::ops::Range<u64>) {
        for n in infos {
            launch(keeper, CacheMode::Normal, n);
            launch(keeper, CacheMode::Normal, n);
        }
    }

    /// Probation holds a quarter of the capacity: one entry here, so keeping a
    /// second first miss evicts the first.
    #[test]
    fn keeping_hands_back_what_it_evicts() {
        let mut keeper = keeper(4, 4);
        let mut evicted = Vec::new();
        for n in 0..2 {
            assert_eq!(
                keeper.lookup(CacheMode::Normal, &[n]),
                Lookup::Build { store: true }
            );
            keeper.keep(vec![n], n, |value| evicted.push(value));
        }

        assert_eq!(evicted, vec![0]);
    }

    #[test]
    fn a_stable_working_set_stays_at_the_start_capacity() {
        let mut keeper = keeper(1024, 16384);
        for _ in 0..10 {
            pass(&mut keeper, 0..1000);
        }

        assert_eq!(keeper.grower.capacity_count(), 1024);
        assert_eq!(pass(&mut keeper, 0..1000), 1000);
    }

    #[test]
    fn a_cyclic_working_set_grows_then_hits() {
        let mut keeper = keeper(1024, 16384);
        for _ in 0..8 {
            pass(&mut keeper, 0..3000);
        }

        assert_eq!(keeper.grower.capacity_count(), 4096);
        assert_eq!(pass(&mut keeper, 0..3000), 3000);
    }

    #[test]
    fn a_never_repeating_stream_stays_at_the_start_capacity() {
        let mut keeper = keeper(1024, 16384);
        pass(&mut keeper, 0..20_000);

        assert_eq!(keeper.grower.capacity_count(), 1024);
    }

    #[test]
    fn growth_stops_at_the_max() {
        let mut keeper = keeper(1024, 1536);
        for _ in 0..8 {
            pass(&mut keeper, 0..1700);
        }

        assert_eq!(keeper.grower.capacity_count(), 1536);
        assert_eq!(pass(&mut keeper, 0..1700), 1700);
    }

    #[test]
    fn cleanup_resets_the_capacity() {
        let mut keeper = keeper(1024, 16384);
        for _ in 0..8 {
            pass(&mut keeper, 0..3000);
        }

        released(&mut keeper);

        assert_eq!(keeper.grower.capacity_count(), 1024);
        assert_eq!(pass(&mut keeper, 0..3000), 0, "everything was released");
    }

    /// The pinned entries survive a cleanup and do not count against the
    /// capacity it resets to: a full cache of unpinned entries fits beside
    /// them.
    #[test]
    fn pinned_entries_survive_a_cleanup_and_sit_beside_the_capacity() {
        let mut keeper = keeper(4, 4);
        let pinned: Vec<u64> = (100..110).collect();
        capture(&mut keeper, &pinned);
        released(&mut keeper);

        pass(&mut keeper, 0..4);
        pass(&mut keeper, 0..4);

        assert_eq!(pass(&mut keeper, pinned.iter().copied()), 10);
        assert_eq!(pass(&mut keeper, 0..4), 4);
    }

    #[test]
    fn a_cleanup_keeps_only_graph_pinned_entries() {
        let mut keeper = keeper(8, 8);
        launch(&mut keeper, CacheMode::Normal, 0);
        capture(&mut keeper, &[1]);
        launch(&mut keeper, CacheMode::Normal, 2);

        let mut dropped = released(&mut keeper);
        dropped.sort();

        assert_eq!(dropped, vec![0, 2]);
        assert!(launch(&mut keeper, CacheMode::Normal, 1));
    }

    #[test]
    fn a_capture_keeps_every_miss() {
        let mut keeper = keeper(2, 2);
        let infos: Vec<u64> = (0..10).collect();
        capture(&mut keeper, &infos);

        assert_eq!(pass(&mut keeper, 0..10), 10);
    }

    #[test]
    fn a_pinned_entry_survives_eviction_until_its_graph_is_released() {
        let mut keeper = keeper(2, 2);
        let graph = capture(&mut keeper, &[0]);
        flood(&mut keeper, 1..20);
        assert!(launch(&mut keeper, CacheMode::Normal, 0));

        let mut dropped = Vec::new();
        keeper.release_graph(graph, |value| dropped.push(value));

        assert_eq!(dropped, vec![0]);
        assert!(!launch(&mut keeper, CacheMode::Normal, 0));
    }

    /// A capture hitting an entry kept before pins it: evicting it would free
    /// a buffer the graph replays against.
    #[test]
    fn a_capture_hit_on_a_normal_entry_pins_it() {
        let mut keeper = keeper(2, 2);
        launch(&mut keeper, CacheMode::Normal, 0);
        capture(&mut keeper, &[0]);

        flood(&mut keeper, 1..20);

        assert!(launch(&mut keeper, CacheMode::Normal, 0));
    }

    #[test]
    fn a_pin_is_refcounted_across_graphs() {
        let mut keeper = keeper(8, 8);
        let first = capture(&mut keeper, &[0]);
        let second = capture(&mut keeper, &[0]);
        let mut dropped = Vec::new();

        keeper.release_graph(first, |value| dropped.push(value));
        assert!(dropped.is_empty(), "still pinned by the second graph");
        keeper.release_graph(second, |value| dropped.push(value));

        assert_eq!(dropped, vec![0]);
    }

    /// An abandoned capture unpins its entries, which stay cached and become
    /// evictable again.
    #[test]
    fn a_discarded_capture_unpins_without_removing() {
        let mut keeper = keeper(2, 2);
        launch(&mut keeper, CacheMode::Capture, 0);
        keeper.discard_capture();
        assert!(
            launch(&mut keeper, CacheMode::Normal, 0),
            "kept as a normal entry"
        );

        flood(&mut keeper, 1..20);

        assert!(
            !launch(&mut keeper, CacheMode::Normal, 0),
            "evicted once unpinned"
        );
    }
}
