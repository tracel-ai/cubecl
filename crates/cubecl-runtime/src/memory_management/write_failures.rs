use alloc::vec::Vec;
use core::ops::Range;
use cubecl_environment::sync::{AtomicBool, Mutex, Ordering};

use crate::server::ServerError;

/// The byte ranges of an allocation shared with peers that the work meant to
/// write them failed to write, each with its error, and the ranges its owner
/// is writing.
///
/// The owner and every peer read and update this one record on their own
/// threads, so a failure never has to be sent to another device.
///
/// # Guarantees
///
/// A range carries what was recorded on it last until a write of it is
/// recorded, and the bytes outside a recorded range keep what they carried. A
/// record holding nothing answers and records a write without taking its
/// lock.
#[derive(Default)]
pub struct WriteFailureRecord {
    /// Whether `claimed` holds any range, read before taking the lock.
    holds_claim: AtomicBool,
    claimed: Mutex<ClaimedRangeList>,
}

/// Who reads a [`WriteFailureRecord`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordReader {
    /// The device that owns the memory, which also counts the ranges it is
    /// writing as unwritten until that work is enqueued.
    Owner,
    /// Another device, which reads only failures: a write in flight on the
    /// owner says nothing about the bytes a peer kernel ordered itself after.
    Peer,
}

impl WriteFailureRecord {
    /// The work that should have written `range` failed with `error`.
    pub fn fail(&self, range: Range<u64>, error: ServerError) {
        self.claim(range, RangeClaim::Failed(error));
    }

    /// The owner starts enqueuing work writing `range`: until that work is
    /// written or failed, the owner reads the bytes as unwritten, so work that
    /// never settles them leaves them failed. A failure already on `range`
    /// stays for peers until then, as the work may never settle it.
    pub fn writing(&self, range: Range<u64>) {
        let mut claimed = self.claimed.lock();
        claimed.entries.push((range, RangeClaim::Writing));
        self.holds_claim.store(true, Ordering::Release);
    }

    /// Work writing `range` was enqueued: the bytes no longer carry a failure.
    pub fn written(&self, range: Range<u64>) {
        if !self.holds_claim.load(Ordering::Acquire) {
            return;
        }
        let mut claimed = self.claimed.lock();
        claimed.forget(&range);
        self.holds_claim
            .store(!claimed.entries.is_empty(), Ordering::Release);
    }

    /// The failure `reader` finds on any byte of `range`, if one is there.
    pub fn failure(&self, range: Range<u64>, reader: RecordReader) -> Option<ServerError> {
        if !self.holds_claim.load(Ordering::Acquire) {
            return None;
        }
        self.claimed.lock().failure(&range, reader)
    }
}

impl WriteFailureRecord {
    fn claim(&self, range: Range<u64>, claim: RangeClaim) {
        let mut claimed = self.claimed.lock();
        claimed.forget(&range);
        claimed.entries.push((range, claim));
        self.holds_claim.store(true, Ordering::Release);
    }
}

impl core::fmt::Debug for WriteFailureRecord {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("WriteFailureRecord")
            .field("holds_claim", &self.holds_claim.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

/// Why the bytes of a range cannot be trusted.
#[derive(Debug, Clone)]
enum RangeClaim {
    /// The work that should have written them failed with this error.
    Failed(ServerError),
    /// The owner is enqueuing work writing them.
    Writing,
}

impl RangeClaim {
    /// The error `reader` reads this claim as, if it reads one.
    fn error_for(&self, reader: RecordReader) -> Option<ServerError> {
        match (self, reader) {
            (Self::Failed(error), _) => Some(error.clone()),
            // Payload-free like the provisional failure of a local write scope.
            (Self::Writing, RecordReader::Owner) => Some(ServerError::TornDown),
            (Self::Writing, RecordReader::Peer) => None,
        }
    }
}

/// Byte ranges, each with its claim: failures never overlap one another, and a
/// write in flight may lie over a failure it has not settled yet.
#[derive(Debug, Default)]
struct ClaimedRangeList {
    /// Each range with its claim, scanned whole for ranges overlapping a
    /// query (Membership).
    entries: Vec<(Range<u64>, RangeClaim)>,
}

impl ClaimedRangeList {
    /// Drops every claim on `range`, keeping the parts of a range it cuts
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
        let (kept, claim) = self.entries.swap_remove(index);
        for part in outside(&kept, range) {
            self.entries.push((part, claim.clone()));
        }
        index
    }

    fn failure(&self, range: &Range<u64>, reader: RecordReader) -> Option<ServerError> {
        self.entries
            .iter()
            .filter(|(claimed, _)| overlaps(claimed, range))
            .find_map(|(_, claim)| claim.error_for(reader))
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

        assert!(record.failure(4..8, RecordReader::Owner).is_some());
        assert!(record.failure(0..5, RecordReader::Owner).is_some());
        assert!(record.failure(7..16, RecordReader::Owner).is_some());
    }

    #[test]
    fn a_failure_leaves_other_ranges_clean() {
        let record = WriteFailureRecord::default();
        record.fail(4..8, ServerError::TornDown);

        assert!(record.failure(0..4, RecordReader::Owner).is_none());
        assert!(record.failure(8..12, RecordReader::Owner).is_none());
    }

    #[test]
    fn failures_of_disjoint_ranges_coexist() {
        let record = WriteFailureRecord::default();
        record.fail(0..4, ServerError::TornDown);
        record.fail(8..12, ServerError::TornDown);

        assert!(record.failure(0..4, RecordReader::Owner).is_some());
        assert!(record.failure(8..12, RecordReader::Owner).is_some());
        assert!(record.failure(4..8, RecordReader::Owner).is_none());
    }

    #[test]
    fn a_write_clears_the_failure_of_its_range_only() {
        let record = WriteFailureRecord::default();
        record.fail(0..12, ServerError::TornDown);
        record.written(4..8);

        assert!(record.failure(4..8, RecordReader::Owner).is_none());
        assert!(record.failure(0..4, RecordReader::Owner).is_some());
        assert!(record.failure(8..12, RecordReader::Owner).is_some());
    }

    #[test]
    fn two_writes_of_halves_clear_the_whole_failure() {
        let record = WriteFailureRecord::default();
        record.fail(0..8, ServerError::TornDown);
        record.written(0..4);
        record.written(4..8);

        assert!(record.failure(0..8, RecordReader::Owner).is_none());
        assert!(!record.holds_claim.load(Ordering::Acquire));
    }

    #[test]
    fn a_later_failure_replaces_the_error_of_its_range() {
        let record = WriteFailureRecord::default();
        record.fail(0..8, ServerError::TornDown);
        record.fail(0..8, ServerError::Skipped);

        assert!(matches!(
            record.failure(0..8, RecordReader::Owner),
            Some(ServerError::Skipped)
        ));
    }

    #[test]
    fn a_write_in_flight_fails_the_owner_read_only() {
        let record = WriteFailureRecord::default();
        record.writing(0..8);

        assert!(record.failure(0..8, RecordReader::Owner).is_some());
        assert!(record.failure(0..8, RecordReader::Peer).is_none());
    }

    #[test]
    fn a_peer_reads_a_failure_beside_a_write_in_flight() {
        let record = WriteFailureRecord::default();
        record.writing(0..4);
        record.fail(4..8, ServerError::TornDown);

        assert!(record.failure(0..8, RecordReader::Peer).is_some());
    }

    #[test]
    fn a_write_that_never_settles_keeps_the_failure_it_covers() {
        let record = WriteFailureRecord::default();
        record.fail(0..8, ServerError::Skipped);
        record.writing(0..8);

        assert!(matches!(
            record.failure(0..8, RecordReader::Peer),
            Some(ServerError::Skipped)
        ));
        assert!(record.failure(0..8, RecordReader::Owner).is_some());
    }

    #[test]
    fn a_write_in_flight_settles_into_its_outcome() {
        let record = WriteFailureRecord::default();
        record.writing(0..8);
        record.written(0..4);
        record.fail(4..8, ServerError::Skipped);

        assert!(record.failure(0..4, RecordReader::Owner).is_none());
        assert!(matches!(
            record.failure(4..8, RecordReader::Owner),
            Some(ServerError::Skipped)
        ));
    }
}
