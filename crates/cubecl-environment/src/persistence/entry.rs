//! An entry's origin, and what writing entries did.

use alloc::string::String;

use crate::bytes::Bytes;

/// Where an entry came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origin {
    /// Computed on this machine.
    Local,
    /// Copied in from a bundle by [`crate::bundle::import`].
    Imported,
}

/// What keeping an entry did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Insertion {
    /// The keeper now holds the value that was passed in.
    Stored,
    /// The keeper declined the write and kept a different value, which is
    /// returned. Someone else — another process, or an earlier run — got
    /// there first.
    Conflict(Bytes),
    /// The backend refused the write: a full disk, a lock held past the busy
    /// timeout, a revoked permission. Nothing was stored, and the message
    /// says why.
    Failed(String),
}

/// What keeping a batch of entries did, counted per outcome.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct InsertSummary {
    /// Entries written.
    pub stored_count: usize,
    /// Entries the keeper already held under a different value.
    pub conflict_count: usize,
    /// Entries the backend refused.
    pub failed_count: usize,
}

impl InsertSummary {
    /// One insertion, counted.
    pub fn from_insertion(insertion: &Insertion) -> Self {
        match insertion {
            Insertion::Stored => Self {
                stored_count: 1,
                ..Self::default()
            },
            Insertion::Conflict(_) => Self {
                conflict_count: 1,
                ..Self::default()
            },
            Insertion::Failed(_) => Self {
                failed_count: 1,
                ..Self::default()
            },
        }
    }
}

impl core::ops::Add for InsertSummary {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self {
            stored_count: self.stored_count + other.stored_count,
            conflict_count: self.conflict_count + other.conflict_count,
            failed_count: self.failed_count + other.failed_count,
        }
    }
}

impl core::iter::Sum for InsertSummary {
    fn sum<I: Iterator<Item = Self>>(summaries: I) -> Self {
        summaries.fold(Self::default(), core::ops::Add::add)
    }
}

/// One namespace's contribution to a keeper or a bundle, for reporting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NamespaceSummary {
    /// The namespace.
    pub namespace: String,
    /// Number of entries.
    pub entry_count: u64,
    /// Total size of the keys and values, in bytes.
    pub bytes: u64,
}

#[cfg(test)]
mod tests {
    use alloc::string::ToString;
    use alloc::vec;

    use super::*;

    #[test]
    fn a_stored_insertion_counts_stored() {
        assert_eq!(
            InsertSummary::from_insertion(&Insertion::Stored),
            InsertSummary {
                stored_count: 1,
                ..InsertSummary::default()
            }
        );
    }

    #[test]
    fn a_conflicting_insertion_counts_a_conflict() {
        let conflict = Insertion::Conflict(Bytes::from_elems(vec![1u8]));
        assert_eq!(
            InsertSummary::from_insertion(&conflict),
            InsertSummary {
                conflict_count: 1,
                ..InsertSummary::default()
            }
        );
    }

    #[test]
    fn a_failed_insertion_counts_failed() {
        let failed = Insertion::Failed("refused".to_string());
        assert_eq!(
            InsertSummary::from_insertion(&failed),
            InsertSummary {
                failed_count: 1,
                ..InsertSummary::default()
            }
        );
    }

    #[test]
    fn summaries_add_up_per_outcome() {
        let outcomes = [
            Insertion::Stored,
            Insertion::Conflict(Bytes::from_elems(vec![1u8])),
            Insertion::Failed("refused".to_string()),
            Insertion::Stored,
        ];
        let summary: InsertSummary = outcomes.iter().map(InsertSummary::from_insertion).sum();
        assert_eq!(
            summary,
            InsertSummary {
                stored_count: 2,
                conflict_count: 1,
                failed_count: 1,
            }
        );
    }
}
