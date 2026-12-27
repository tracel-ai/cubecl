use alloc::vec::Vec;
use core::time::Duration;

use cubecl_environment::collections::{HashMap, HashSet};

use crate::tune::plan::batch::Batch;
use crate::tune::plan::group::GroupId;

mod group_tracker;

use group_tracker::GroupTracker;

/// Tracks how every group with a [`Patience`](crate::tune::Patience) in a [`Batch`] fares,
/// through the groups that brought each slot of the batch in, and which groups whose bound ends
/// them alone ([`BoundReach::Group`](crate::tune::BoundReach::Group)) a member under the time limit
/// ended.
#[derive(Debug, Clone)]
pub struct PatienceTracker {
    /// The groups that brought in each slot, by slot (Position Usage).
    groups: Vec<Vec<GroupId>>,
    /// The tracker of each group with a patience, by group (Keyed Usage).
    trackers: HashMap<GroupId, GroupTracker>,
    /// The groups whose bound ends them alone (Membership Usage).
    ending_alone: HashSet<GroupId>,
    /// The groups a member under the time limit ended (Membership Usage).
    ended: HashSet<GroupId>,
}

impl PatienceTracker {
    pub fn new(batch: &Batch) -> Self {
        Self {
            groups: batch
                .entries
                .iter()
                .map(|entry| entry.groups.clone())
                .collect(),
            trackers: batch
                .patience
                .iter()
                .map(|(group, patience)| (*group, GroupTracker::new(*patience)))
                .collect(),
            ending_alone: batch.ending_alone.clone(),
            ended: HashSet::new(),
        }
    }

    /// Whether a member under the time limit at `slot` ends only its groups: every group that
    /// brought it in ends alone. One no group brought in ends the batch.
    pub fn ends_alone(&self, slot: usize) -> bool {
        let groups = self.slot_groups(slot);
        !groups.is_empty() && groups.iter().all(|group| self.ending_alone.contains(group))
    }

    /// End every group that brought in `slot`, its member confirmed under the time limit.
    pub fn end_groups_of(&mut self, slot: usize) {
        let groups = self
            .groups
            .get(slot)
            .expect("a slot should be one of the batch's candidates");
        self.ended.extend(groups.iter().copied());
    }

    /// Count the best time of the candidate at `slot`, at `priority`, against each of the groups
    /// that brought it in.
    pub fn track(&mut self, slot: usize, time: Duration, priority: Option<i32>) {
        for group in self
            .groups
            .get(slot)
            .expect("a slot should be one of the batch's candidates")
        {
            if let Some(tracker) = self.trackers.get_mut(group) {
                tracker.track(time, priority);
            }
        }
    }

    /// Count the candidate at `slot`, at `priority`, as one that does not improve on the leader of
    /// any of the groups that brought it in.
    pub fn track_miss(&mut self, slot: usize, priority: Option<i32>) {
        for group in self
            .groups
            .get(slot)
            .expect("a slot should be one of the batch's candidates")
        {
            if let Some(tracker) = self.trackers.get_mut(group) {
                tracker.track_miss(priority);
            }
        }
    }

    /// Whether the candidate at `slot` and `priority` is skipped: every group that brought it in
    /// ran out of patience for `priority` or was ended by a member under the time limit. One that
    /// a group still measuring brought in, or that no group did, never is.
    pub fn skips_slot(&self, slot: usize, priority: Option<i32>) -> bool {
        let groups = self.slot_groups(slot);
        !groups.is_empty()
            && groups.iter().all(|group| {
                self.ended.contains(group)
                    || self
                        .trackers
                        .get(group)
                        .is_some_and(|tracker| tracker.skips(priority))
            })
    }
}

impl PatienceTracker {
    fn slot_groups(&self, slot: usize) -> &[GroupId] {
        self.groups
            .get(slot)
            .expect("a slot should be one of the batch's candidates")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tune::Patience;
    use crate::tune::plan::batch::BatchEntry;

    fn patience(min_measured_count: usize, max_miss_count: usize) -> Patience {
        Patience {
            min_measured_count,
            max_miss_count,
            wait_for_priority_drop: false,
        }
    }

    fn batch(groups: &[&[GroupId]], patience: &[(GroupId, Patience)]) -> Batch {
        Batch {
            entries: groups
                .iter()
                .enumerate()
                .map(|(index, groups)| BatchEntry {
                    index,
                    groups: groups.to_vec(),
                    priority: None,
                })
                .collect(),
            patience: patience.iter().copied().collect(),
            ending_alone: HashSet::new(),
        }
    }

    const SPENT: GroupId = GroupId(0);
    const PATIENT: GroupId = GroupId(1);
    const NO_PATIENCE: GroupId = GroupId(2);

    /// A batch where `SPENT` ran out of patience on its second member while `PATIENT` kept
    /// improving, its slots from 4 on not tracked yet.
    fn interleaved() -> PatienceTracker {
        let mut tracker = PatienceTracker::new(&batch(
            &[
                &[SPENT],
                &[PATIENT],
                &[SPENT],
                &[PATIENT],
                &[SPENT],
                &[PATIENT],
                &[SPENT, PATIENT],
                &[SPENT, NO_PATIENCE],
                &[],
            ],
            &[(SPENT, patience(1, 1)), (PATIENT, patience(1, 1))],
        ));
        tracker.track(0, Duration::from_micros(100), Some(0));
        tracker.track(1, Duration::from_micros(100), Some(0));
        tracker.track(2, Duration::from_micros(120), Some(0));
        tracker.track(3, Duration::from_micros(80), Some(0));
        tracker
    }

    #[test]
    fn a_group_out_of_patience_skips_what_it_alone_brought_in() {
        assert!(interleaved().skips_slot(4, Some(0)));
    }

    #[test]
    fn a_patient_group_skips_nothing() {
        assert!(!interleaved().skips_slot(5, Some(0)));
    }

    #[test]
    fn a_member_a_patient_group_brought_in_too_is_not_skipped() {
        assert!(!interleaved().skips_slot(6, Some(0)));
    }

    #[test]
    fn a_member_a_group_without_patience_brought_in_too_is_not_skipped() {
        assert!(!interleaved().skips_slot(7, Some(0)));
    }

    #[test]
    fn a_member_no_group_brought_in_is_never_skipped() {
        assert!(!interleaved().skips_slot(8, Some(0)));
    }

    /// A batch of two groups whose bound ends them alone, `SPENT` and `PATIENT`, neither with a
    /// patience, and a member no group brought in.
    fn ending_alone() -> PatienceTracker {
        let mut batch = batch(
            &[&[SPENT], &[PATIENT], &[SPENT, PATIENT], &[SPENT], &[]],
            &[],
        );
        batch.ending_alone = HashSet::from_iter([SPENT, PATIENT]);
        PatienceTracker::new(&batch)
    }

    #[test]
    fn a_group_ended_alone_skips_what_it_alone_brought_in() {
        let mut tracker = ending_alone();

        tracker.end_groups_of(0);

        assert!(tracker.skips_slot(3, Some(0)));
    }

    #[test]
    fn a_member_a_group_still_measuring_brought_in_is_not_skipped_when_one_ends() {
        let mut tracker = ending_alone();

        tracker.end_groups_of(0);

        assert!(!tracker.skips_slot(2, Some(0)));
    }

    #[test]
    fn a_member_of_groups_ending_alone_ends_alone() {
        assert!(ending_alone().ends_alone(2));
    }

    #[test]
    fn a_member_no_group_brought_in_ends_the_batch() {
        assert!(!ending_alone().ends_alone(4));
    }

    #[test]
    fn a_member_of_a_group_ending_the_batch_ends_the_batch() {
        let tracker = PatienceTracker::new(&batch(&[&[SPENT, NO_PATIENCE]], &[]));

        assert!(!tracker.ends_alone(0));
    }

    #[test]
    fn a_slot_only_a_group_without_patience_brought_in_is_never_skipped() {
        let mut tracker = PatienceTracker::new(&batch(&[&[GroupId(0)]], &[]));
        tracker.track(0, Duration::from_micros(100), Some(0));

        assert!(!tracker.skips_slot(0, Some(0)));
    }
}
