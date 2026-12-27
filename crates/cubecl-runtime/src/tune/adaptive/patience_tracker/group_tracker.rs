use core::time::Duration;

use crate::tune::Patience;
use crate::tune::adaptive::sample_keeper::TimeChange;

/// Tracks how one group fares against its [`Patience`]: how many of its members were measured,
/// how many in a row failed to improve on its leader, and the priority of the last measured
/// member.
#[derive(Debug, Clone)]
pub struct GroupTracker {
    patience: Patience,
    measured_count: usize,
    miss_count: usize,
    /// The last time that was an improvement.
    leader: Option<Duration>,
    /// Priority of the most recently measured member.
    last_priority: Option<i32>,
}

impl GroupTracker {
    pub fn new(patience: Patience) -> Self {
        Self {
            patience,
            measured_count: 0,
            miss_count: 0,
            leader: None,
            last_priority: None,
        }
    }

    /// Count one measured member by its best time and its priority.
    pub fn track(&mut self, time: Duration, priority: Option<i32>) {
        self.measured_count += 1;
        self.last_priority = priority;

        match self.leader.map(|leader| TimeChange::of(time, leader)) {
            None | Some(TimeChange::Improvement) => self.lead(time),
            Some(TimeChange::Neutral | TimeChange::Regression) => self.miss_count += 1,
        }
    }

    /// Count one measured member as slow as the leader. The first member of a group leads it
    /// whatever its time.
    pub fn track_miss(&mut self, priority: Option<i32>) {
        self.track(self.leader.unwrap_or_default(), priority);
    }

    /// Whether the group stops before a candidate at `priority`, as its [`Patience`] says.
    pub fn skips(&self, priority: Option<i32>) -> bool {
        if !self.exhausted() {
            return false;
        }
        if !self.patience.wait_for_priority_drop {
            return true;
        }
        priority_dropped(self.last_priority, priority)
    }
}

impl GroupTracker {
    /// Whether the measured and consecutive-miss counts reached the group's [`Patience`].
    fn exhausted(&self) -> bool {
        self.measured_count >= self.patience.min_measured_count.max(1)
            && self.miss_count >= self.patience.max_miss_count
    }

    /// `time` leads the group from now on, and its misses count afresh.
    fn lead(&mut self, time: Duration) {
        self.leader = Some(time);
        self.miss_count = 0;
    }
}

/// Whether `next` sits strictly below `last`: an unprioritized candidate sits below any
/// prioritized one, while equal priorities stay in the same band.
fn priority_dropped(last: Option<i32>, next: Option<i32>) -> bool {
    match (last, next) {
        (Some(last), Some(next)) => next < last,
        (Some(_), None) => true,
        (None, _) => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feeds each member's best time in microseconds to a fresh [`GroupTracker`], returning how
    /// many were measured before patience ran out, if it did.
    fn stops_after(patience: Patience, times: &[u64]) -> Option<usize> {
        let mut tracker = GroupTracker::new(patience);
        times
            .iter()
            .position(|time| {
                tracker.track(Duration::from_micros(*time), Some(0));
                tracker.skips(Some(0))
            })
            .map(|slot| slot + 1)
    }

    fn patience(min_measured_count: usize, max_miss_count: usize) -> Patience {
        Patience {
            min_measured_count,
            max_miss_count,
            wait_for_priority_drop: false,
        }
    }

    #[test]
    fn patience_runs_out_after_the_misses_in_a_row() {
        assert_eq!(
            stops_after(patience(2, 2), &[100, 120, 90, 95, 100, 80]),
            Some(5)
        );
    }

    #[test]
    fn patience_waits_for_the_minimum_measured() {
        assert_eq!(
            stops_after(patience(5, 2), &[100, 120, 130, 140, 150, 160]),
            Some(5)
        );
    }

    #[test]
    fn a_neutral_time_is_a_miss() {
        // 99 is within the threshold of 100, so it misses, and 98 misses too.
        assert_eq!(stops_after(patience(1, 2), &[100, 99, 98]), Some(3));
    }

    #[test]
    fn an_improvement_counts_the_misses_afresh() {
        // 97 improves on 100 and resets the miss 99 counted.
        assert_eq!(stops_after(patience(1, 2), &[100, 99, 97, 96]), None);
    }

    #[test]
    fn the_first_member_leads_and_the_next_misses_count() {
        let mut tracker = GroupTracker::new(patience(1, 2));
        let mut counted = 0;
        while !tracker.skips(Some(0)) {
            tracker.track_miss(Some(0));
            counted += 1;
        }
        assert_eq!(counted, 3);
    }

    #[test]
    fn a_neutral_time_keeps_the_leader() {
        // 990 and 985 both miss against 1000, which a leader moved to 990 would not have counted.
        assert_eq!(stops_after(patience(1, 2), &[1000, 990, 985]), Some(3));
    }

    #[test]
    fn patience_holds_while_members_keep_improving() {
        assert_eq!(stops_after(patience(1, 1), &[100, 90, 80, 70]), None);
    }

    #[test]
    fn a_zero_patience_holds_before_any_member_is_measured() {
        assert!(!GroupTracker::new(patience(0, 0)).skips(Some(0)));
    }

    #[test]
    fn a_zero_patience_stops_after_one_member() {
        assert_eq!(stops_after(patience(0, 0), &[100]), Some(1));
    }

    #[test]
    fn priority_band_holds_while_priority_is_tied() {
        let mut tracker = GroupTracker::new(Patience {
            min_measured_count: 1,
            max_miss_count: 2,
            wait_for_priority_drop: true,
        });
        tracker.track(Duration::from_micros(100), Some(64));
        tracker.track(Duration::from_micros(120), Some(64));
        tracker.track(Duration::from_micros(130), Some(64));

        assert!(!tracker.skips(Some(64)));
        assert!(tracker.skips(Some(63)));
    }

    #[test]
    fn priority_band_skips_unprioritized_after_prioritized() {
        let mut tracker = GroupTracker::new(Patience {
            min_measured_count: 1,
            max_miss_count: 1,
            wait_for_priority_drop: true,
        });
        tracker.track(Duration::from_micros(100), Some(64));
        tracker.track(Duration::from_micros(120), Some(64));

        assert!(tracker.skips(None));
    }

    #[test]
    fn priority_band_holds_after_unprioritized_member() {
        let mut tracker = GroupTracker::new(Patience {
            min_measured_count: 1,
            max_miss_count: 1,
            wait_for_priority_drop: true,
        });
        tracker.track(Duration::from_micros(100), None);
        tracker.track(Duration::from_micros(120), None);

        assert!(!tracker.skips(None));
        assert!(!tracker.skips(Some(1)));
    }
}
