use alloc::string::String;

use super::{InsertSummary, Insertion, Origin};
use crate::bytes::Bytes;

/// Where the entries of one namespace are kept, and written to: a namespace of the active
/// environment's database, or of this process's memory.
///
/// A keeper is bound to one namespace when it is made (a `/`-separated name such as
/// `autotune/0.11.0/layout-v1/cuda_ptx-sm89_NVIDIA-L4_par58/matmul`) and addresses
/// entries by their serialized key bytes. This is the only thing read at runtime: bundles
/// fill a keeper once through [`crate::bundle::import`] and are never consulted again.
///
/// Methods take `&self` because reads happen behind shared references on the hot path;
/// implementations use interior mutability.
///
/// # Guarantees
///
/// - Nothing the backend refuses is a panic: it is logged, and answered as each function
///   says.
pub trait EntryKeeper: Send + core::fmt::Debug {
    /// The value kept under `key`, if any.
    ///
    /// # Guarantees
    ///
    /// - A read that fails is a miss: an entry that can't be read is one that is recomputed.
    fn get(&self, key: &[u8]) -> Option<Bytes>;

    /// Keeps `value` under `key`, unless a value is kept there already.
    ///
    /// # Guarantees
    ///
    /// - Between two [`Origin::Local`] values, the kept one stays: the answer is
    ///   [`Insertion::Conflict`] with it.
    /// - An [`Origin::Local`] value replaces an [`Origin::Imported`] one, so a stale bundle
    ///   entry never wedges the application that imported it; an [`Origin::Imported`] value
    ///   replaces nothing.
    /// - The check and the write are one step for every other process sharing the entries.
    /// - A refused write answers [`Insertion::Failed`], never [`Insertion::Stored`].
    fn keep(&self, key: &[u8], value: Bytes, origin: Origin) -> Insertion;

    /// Keeps `value` under `key`, whatever is kept there: the one write that overwrites,
    /// for repairing an entry whose bytes no longer decode, which no
    /// [`keep`](EntryKeeper::keep) could agree with.
    ///
    /// # Guarantees
    ///
    /// - It never answers [`Insertion::Conflict`].
    fn replace(&self, key: &[u8], value: Bytes, origin: Origin) -> Insertion;

    /// Keeps every entry of `entries` under the rules of [`keep`](EntryKeeper::keep).
    ///
    /// A keeper that can commit a batch as a whole does; the default keeps one entry at a
    /// time.
    ///
    /// # Assumptions
    ///
    /// - `entries` makes no call on this keeper, which may be busy until they are all kept.
    ///
    /// # Guarantees
    ///
    /// - Every entry is counted once: stored only when it is kept, and failed when the
    ///   keeper refused it, or when a refusal stopped or undid the batch it was in.
    fn keep_many(
        &self,
        entries: &mut dyn Iterator<Item = (Bytes, Bytes)>,
        origin: Origin,
    ) -> InsertSummary {
        entries
            .map(|(key, value)| InsertSummary::from_insertion(&self.keep(&key, value, origin)))
            .sum()
    }

    /// Visits every entry of the namespace.
    ///
    /// # Assumptions
    ///
    /// - `visit` makes no call on any keeper of this namespace, nor on any store over one:
    ///   every memory keeper of a namespace shares one lock, which the visit holds.
    ///
    /// # Guarantees
    ///
    /// - A read that fails ends the visit, past the entries visited.
    fn scan(&self, visit: &mut dyn FnMut(&[u8], &[u8]));

    /// Deletes every entry of the namespace, for every process sharing the entries.
    ///
    /// # Guarantees
    ///
    /// - A delete that fails leaves the entries, which are cache content either way and
    ///   are arbitrated like any other.
    fn purge(&self);

    /// Deletes the entry under `key`, for every process sharing the entries, failing as
    /// [`purge`](EntryKeeper::purge) does.
    fn purge_key(&self, key: &[u8]);

    /// Where the entries are, for log messages.
    fn describe(&self) -> String;
}
