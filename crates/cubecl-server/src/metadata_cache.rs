//! Cache of per-launch **metadata info buffers** (kernel shapes, strides and
//! scalars) keyed by the exact info bytes they were built from (see
//! [`InfoCacheKey`]).
//!
//! Info depends only on shapes and scalar arguments — not on the tensor data
//! pointers, which are separate kernel arguments — so two launches with identical
//! info, even of different kernels, can share one read-only device buffer. Caching those
//! buffers removes a fresh allocation and a host→device copy from every launch,
//! and it is what makes hardware graph capture clean: a stable-shape decode's
//! launches all hit warm buffers, so nothing is allocated or copied inside the
//! capture window (a device allocation mid-capture is illegal).
//!
//! An unpinned entry sits in one of two segments. A first miss is kept on
//! probation, and evicted first; a hit, or a miss of words evicted or missed
//! before, puts it in the protected segment, whose least recently used entry
//! falls back to probation when the segment is full. The protected segment
//! starts at [`start_entry_count`](MetadataCachePolicy::start_entry_count)
//! entries and doubles, up to
//! [`max_entry_count`](MetadataCachePolicy::max_entry_count), when launches
//! miss on words it evicted; an explicit cleanup brings it back.
//!
//! A captured graph records the device pointer of every info buffer its launches
//! touch, so those buffers must outlive the graph. While a capture is recording,
//! every entry the launch path touches — a fresh miss *or* a hit on a buffer
//! built earlier in normal operation — is **pinned** to the graph being built.
//! Pinned entries are never evicted, so the pointer a graph recorded stays valid
//! for its whole life even if the cache would otherwise reclaim it.
//! [`capture_commit`](MetadataInfoCache::capture_commit) seals those pins under
//! the graph's id at `end_capture`, and
//! [`graph_release`](MetadataInfoCache::graph_release) drops them when the graph
//! is destroyed, freeing any buffer no other live graph still pins. Pins are
//! refcounted, so an info buffer shared by two graphs survives until both are
//! gone.
//!
//! A launch asks [`lookup`](MetadataInfoCache::lookup) and follows the
//! [`Lookup`] it gets back: a hit is the buffer, and a miss says whether the
//! one it is about to build is worth [`store`](MetadataInfoCache::store)ing.
//! Info the policy will not cache is built and forgotten, so a value is only
//! ever cloned into the cache when it will actually be kept, and the cache
//! never learns a key it would not have used.

mod capacity_grower;
mod info_entry_keeper;
mod miss_recorder;

use alloc::vec::Vec;

use crate::id::GraphId;
use info_entry_keeper::InfoEntryKeeper;

/// Identifies a cached info buffer: the exact metadata words (shapes, strides,
/// scalars) the buffer was built from — nothing else.
///
/// The kernel is deliberately **not** part of the key. An info buffer is
/// read-only metadata whose bytes are fully determined by these words, so two
/// launches (even of different kernels) with identical info want a byte-identical
/// buffer and can safely share one. Keying on the words alone means a hit needs
/// only the caller's borrowed slice — no owned key to clone on the hot path — and
/// buffers are reused across kernels, not just within one.
pub type InfoCacheKey = Vec<u64>;

/// How the cache should behave for the current launch. Fed into the
/// [`MetadataCachePolicy`], so it shapes every decision, not just a setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheMode {
    /// Normal operation: cache only info small enough to be worth it, and evict
    /// the least-recently-used entry once the cache is full.
    Normal,
    /// Graph-capture warmup/recording: cache every info buffer regardless of
    /// size and never evict, so the capture window finds every buffer warm and
    /// no entry a recorded launch depends on is dropped mid-capture.
    Capture,
}

/// How much a [`MetadataInfoCache`] keeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetadataCachePolicy {
    /// The protected entries the cache keeps at first, and again after an
    /// explicit cleanup. Zero disables the cache outside a capture.
    pub start_entry_count: usize,
    /// The protected entries the cache grows to at most, when the launches'
    /// working set does not fit.
    pub max_entry_count: usize,
    /// The largest info cached outside a capture: a larger one is uploaded for
    /// its launch only, being cheaper to upload than to hash and keep.
    pub max_cached_bytes: usize,
}

impl Default for MetadataCachePolicy {
    fn default() -> Self {
        Self {
            start_entry_count: 1024,
            // A slot is 64 to 256 B for the infos seen, so this is 1 to 4 MiB
            // of device memory, and about 2 MiB of host memory, per stream.
            max_entry_count: 16384,
            // About 256 words: a handful of tensors' shapes and strides.
            max_cached_bytes: 2048,
        }
    }
}

impl MetadataCachePolicy {
    /// Whether an info of `size_bytes` goes through the cache under `mode`. A
    /// capture caches every info, so its window finds each one warm.
    pub fn should_cache(&self, mode: CacheMode, size_bytes: usize) -> bool {
        match mode {
            CacheMode::Capture => true,
            CacheMode::Normal => self.start_entry_count > 0 && size_bytes <= self.max_cached_bytes,
        }
    }
}

/// What the cache says about an info buffer a launch is about to need.
///
/// Two answers, because a miss still has to say whether the result is worth
/// keeping: an info too large for the policy is built and forgotten, and the
/// cache never learns a key it would not have used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lookup<V> {
    /// The buffer is already cached, and this is it.
    Hit(V),
    /// Nothing is cached for it; build the buffer.
    Build {
        /// Whether to hand the result back through [`MetadataInfoCache::store`].
        store: bool,
    },
}

/// A cache of a stream's metadata info buffers keyed by [`InfoCacheKey`], over
/// any value `V` that names a buffer. See the [module docs](crate::metadata_cache) for what it
/// keeps and when it grows.
///
/// A launch asks [`lookup`](Self::lookup), and on a miss it asked to keep,
/// [`store`](Self::store)s the buffer it built. Every value the cache lets go
/// of is handed to the caller, who owns the memory it names.
///
/// # Assumptions
///
/// - [`store`](Self::store) is called only right after a
///   [`lookup`](Self::lookup) that answered [`Lookup::Build`] with `store`,
///   for the same words.
/// - Every capture ends with [`capture_commit`](Self::capture_commit) or
///   [`capture_discard`](Self::capture_discard) before the next starts.
///
/// # Guarantees
///
/// - A value pinned by a live graph is never handed back but by
///   [`graph_release`](Self::graph_release) of the last graph pinning it.
/// - A value is handed back at most once, and never while it is cached.
/// - After a [`store`](Self::store) outside a capture, the unpinned entries
///   are at most the capacity plus a quarter of it, and the capacity is at
///   most [`max_entry_count`](MetadataCachePolicy::max_entry_count).
/// - Words looked up once and never again never grow the capacity.
#[derive(Debug)]
pub struct MetadataInfoCache<V> {
    keeper: InfoEntryKeeper<V>,
}

impl<V: Clone> MetadataInfoCache<V> {
    /// An empty cache, keeping what `policy` says.
    pub fn new(policy: MetadataCachePolicy) -> Self {
        Self {
            keeper: InfoEntryKeeper::new(policy),
        }
    }

    /// What to do about the info `words` under `mode`: the cached buffer, or
    /// build one, and whether to store it.
    ///
    /// Under [`CacheMode::Capture`] a hit pins its entry to the graph being
    /// built.
    pub fn lookup(&mut self, mode: CacheMode, words: &[u64]) -> Lookup<V> {
        self.keeper.lookup(mode, words)
    }

    /// Keep `value` as the buffer for `words`, handing every value evicted to
    /// make room to `evicted`.
    pub fn store(&mut self, words: InfoCacheKey, value: V, evicted: impl FnMut(V)) {
        self.keeper.keep(words, value, evicted);
    }

    /// Seal the entries the finished capture pinned under `graph`.
    pub fn capture_commit(&mut self, graph: GraphId) {
        self.keeper.commit_capture(graph);
    }

    /// Unpin the entries of a capture that sealed no graph: they stay cached.
    pub fn capture_discard(&mut self) {
        self.keeper.discard_capture();
    }

    /// Unpin what the destroyed `graph` pinned, handing every entry no live
    /// graph pins anymore to `released`.
    pub fn graph_release(&mut self, graph: GraphId, released: impl FnMut(V)) {
        self.keeper.release_graph(graph, released);
    }

    /// Hand every entry no live graph pins to `released`, and go back to the
    /// start capacity, which the pinned entries do not count against.
    pub fn clear_unpinned(&mut self, released: impl FnMut(V)) {
        self.keeper.release_unpinned(released);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy(start_entry_count: usize) -> MetadataCachePolicy {
        MetadataCachePolicy {
            start_entry_count,
            max_entry_count: 16,
            max_cached_bytes: 64,
        }
    }

    #[test]
    fn normal_mode_gates_on_size() {
        assert!(policy(8).should_cache(CacheMode::Normal, 64));
        assert!(!policy(8).should_cache(CacheMode::Normal, 65));
    }

    #[test]
    fn capture_mode_caches_any_size() {
        assert!(policy(8).should_cache(CacheMode::Capture, 10_000));
    }

    #[test]
    fn zero_start_entries_disables_caching_outside_a_capture() {
        assert!(!policy(0).should_cache(CacheMode::Normal, 8));
        assert!(policy(0).should_cache(CacheMode::Capture, 8));
    }
}
