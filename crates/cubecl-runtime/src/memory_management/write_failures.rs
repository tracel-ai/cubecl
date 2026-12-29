use alloc::vec::Vec;
use core::ops::Range;
use cubecl_environment::sync::{AtomicBool, Mutex, Ordering};

use crate::server::ServerError;

/// The taint of memory shared with peers: the byte ranges the work meant to
/// write them failed to write, each with its error.
///
/// Memory shared with peers holds its failures here rather than on its slice,
/// because a peer writes it too: the owner and every peer read and update this
/// one record on their own threads, so a failure never has to be sent to
/// another device.
///
/// # Guarantees
///
/// A range carries the failure recorded on it last until a write of it is
/// recorded, and the bytes outside a recorded range keep what they carried. A
/// record holding no failure answers and records a write without taking its
/// lock.
#[derive(Default)]
pub struct WriteFailureRecord {
    /// Whether `failed` holds any range, read before taking the lock.
    holds_failure: AtomicBool,
    failed: Mutex<FailedRangeList>,
}

impl WriteFailureRecord {
    /// The work that should have written `range` failed with `error`.
    pub fn fail(&self, range: Range<u64>, error: ServerError) {
        let mut failed = self.failed.lock();
        failed.forget(&range);
        failed.entries.push((range, error));
        self.holds_failure.store(true, Ordering::Release);
    }

    /// Work writing `range` was enqueued: the bytes no longer carry a failure.
    pub fn written(&self, range: Range<u64>) {
        if !self.holds_failure.load(Ordering::Acquire) {
            return;
        }
        let mut failed = self.failed.lock();
        failed.forget(&range);
        self.holds_failure
            .store(!failed.entries.is_empty(), Ordering::Release);
    }

    /// The failure carried by any byte of `range`, if one is.
    pub fn failure(&self, range: Range<u64>) -> Option<ServerError> {
        if !self.holds_failure.load(Ordering::Acquire) {
            return None;
        }
        self.failed.lock().failure(&range)
    }
}

impl core::fmt::Debug for WriteFailureRecord {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("WriteFailureRecord")
            .field("holds_failure", &self.holds_failure.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

/// Disjoint byte ranges, each with the error that left it unwritten.
#[derive(Debug, Default)]
struct FailedRangeList {
    /// Each range with its error, scanned whole for ranges overlapping a
    /// query (Membership).
    entries: Vec<(Range<u64>, ServerError)>,
}

impl FailedRangeList {
    /// Drops every failure on `range`, keeping the parts of a range it cuts
    /// that lie outside it.
    fn forget(&mut self, range: &Range<u64>) {
        let mut index = 0;
        while index < self.entries.len() {
            index = self.cut(index, range);
        }
    }

    /// Cuts `range` out of the entry at `index`, answering the index of the
    /// next entry to look at.
    fn cut(&mut self, index: usize, range: &Range<u64>) -> usize {
        if !overlaps(&self.entries[index].0, range) {
            return index + 1;
        }
        let (kept, error) = self.entries.swap_remove(index);
        for part in outside(&kept, range) {
            self.entries.push((part, error.clone()));
        }
        index
    }

    fn failure(&self, range: &Range<u64>) -> Option<ServerError> {
        self.entries
            .iter()
            .find(|(failed, _)| overlaps(failed, range))
            .map(|(_, error)| error.clone())
    }
}

fn overlaps(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

/// The parts of `kept` before and after `range`, the empty ones left out.
fn outside(kept: &Range<u64>, range: &Range<u64>) -> impl Iterator<Item = Range<u64>> {
    [
        kept.start..range.start.min(kept.end),
        range.end.max(kept.start)..kept.end,
    ]
    .into_iter()
    .filter(|part| part.start < part.end)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failure_fails_every_range_overlapping_it() {
        let record = WriteFailureRecord::default();
        record.fail(4..8, ServerError::TornDown);

        assert!(record.failure(4..8).is_some());
        assert!(record.failure(0..5).is_some());
        assert!(record.failure(7..16).is_some());
    }

    #[test]
    fn a_failure_leaves_other_ranges_clean() {
        let record = WriteFailureRecord::default();
        record.fail(4..8, ServerError::TornDown);

        assert!(record.failure(0..4).is_none());
        assert!(record.failure(8..12).is_none());
    }

    #[test]
    fn failures_of_disjoint_ranges_coexist() {
        let record = WriteFailureRecord::default();
        record.fail(0..4, ServerError::TornDown);
        record.fail(8..12, ServerError::TornDown);

        assert!(record.failure(0..4).is_some());
        assert!(record.failure(8..12).is_some());
        assert!(record.failure(4..8).is_none());
    }

    #[test]
    fn a_write_clears_the_failure_of_its_range_only() {
        let record = WriteFailureRecord::default();
        record.fail(0..12, ServerError::TornDown);
        record.written(4..8);

        assert!(record.failure(4..8).is_none());
        assert!(record.failure(0..4).is_some());
        assert!(record.failure(8..12).is_some());
    }

    #[test]
    fn two_writes_of_halves_clear_the_whole_failure() {
        let record = WriteFailureRecord::default();
        record.fail(0..8, ServerError::TornDown);
        record.written(0..4);
        record.written(4..8);

        assert!(record.failure(0..8).is_none());
        assert!(!record.holds_failure.load(Ordering::Acquire));
    }

    #[test]
    fn a_later_failure_replaces_the_error_of_its_range() {
        let record = WriteFailureRecord::default();
        record.fail(0..8, ServerError::TornDown);
        record.fail(0..8, ServerError::Skipped);

        assert!(matches!(record.failure(0..8), Some(ServerError::Skipped)));
    }
}
