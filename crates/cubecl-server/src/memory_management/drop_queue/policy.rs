/// The thresholds past which a [`PendingDropQueue`](super::PendingDropQueue)
/// asks to be flushed, and past which a flush waits on the device.
///
/// A flush is wanted when **either** staged limit is reached — whichever comes
/// first. The counts saturate at `u32::MAX`, so a limit of `u32::MAX` is
/// reached only once that many are staged.
#[derive(Debug)]
pub struct FlushingPolicy {
    /// Flush when this many allocations have been staged.
    pub max_staged_count: u32,
    /// Flush when the staged allocations total this many bytes.
    pub max_staged_bytes: u32,
    /// The bytes a flush may keep behind a fence the device has not passed
    /// yet: once what it would keep reaches this many, the flush waits on the
    /// device instead. `0` makes every flush wait.
    pub max_held_bytes: u64,
}

impl Default for FlushingPolicy {
    fn default() -> Self {
        let max_staged_bytes = 64 * 1024 * 1024; // 64 MiB
        Self {
            max_staged_count: 64,
            max_staged_bytes,
            // Four flushes' worth of staged bytes: a device a few flushes
            // behind its host is not waited on, while what a flush keeps held
            // stays bounded to a small multiple of one flush.
            max_held_bytes: 4 * max_staged_bytes as u64,
        }
    }
}

/// Tracks what is staged and evaluates it against the [`FlushingPolicy`] it
/// holds.
#[derive(Debug)]
pub struct FlushTracker {
    policy: FlushingPolicy,
    staged_count: u32,
    staged_bytes: u32,
}

impl FlushTracker {
    /// A tracker of nothing staged, flushing as `policy` says.
    pub fn new(policy: FlushingPolicy) -> Self {
        Self {
            policy,
            staged_count: 0,
            staged_bytes: 0,
        }
    }

    /// Count a newly staged allocation of `staged_bytes`, saturating at the
    /// largest count.
    pub fn track_staged_bytes(&mut self, staged_bytes: usize) {
        self.staged_count = self.staged_count.saturating_add(1);
        self.staged_bytes = self
            .staged_bytes
            .saturating_add(u32::try_from(staged_bytes).unwrap_or(u32::MAX));
    }

    /// Forget everything staged, once a flush took it.
    pub fn reset(&mut self) {
        self.staged_count = 0;
        self.staged_bytes = 0;
    }

    /// Whether either threshold of the policy has been reached.
    pub fn should_flush(&self) -> bool {
        self.staged_count >= self.policy.max_staged_count
            || self.staged_bytes >= self.policy.max_staged_bytes
    }

    /// Whether keeping `held_bytes` behind a fence the device has not passed
    /// reaches the policy's held limit, so the flush should wait instead.
    pub fn should_wait_on_held_bytes(&self, held_bytes: u64) -> bool {
        held_bytes >= self.policy.max_held_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tracker() -> FlushTracker {
        FlushTracker::new(FlushingPolicy {
            max_staged_count: 4,
            max_staged_bytes: 100,
            max_held_bytes: 200,
        })
    }

    #[test]
    fn no_flush_when_below_both_thresholds() {
        assert!(!tracker().should_flush());
    }

    #[test]
    fn flush_when_count_threshold_reached() {
        let mut tracker = tracker();
        for _ in 0..4 {
            tracker.track_staged_bytes(1);
        }
        assert!(tracker.should_flush());
    }

    #[test]
    fn flush_when_size_threshold_reached_first() {
        let mut tracker = tracker();
        // Only 2 allocations but already over the size limit.
        tracker.track_staged_bytes(60);
        tracker.track_staged_bytes(60);
        assert!(tracker.should_flush());
    }

    #[test]
    fn the_count_saturates_instead_of_overflowing() {
        // Regression test for #1359: staging allocations without an intervening
        // reset must not panic with "attempt to add with overflow".
        let mut tracker = FlushTracker {
            staged_count: u32::MAX,
            ..tracker()
        };
        tracker.track_staged_bytes(8);
        assert_eq!(tracker.staged_count, u32::MAX);
    }

    #[test]
    fn the_bytes_saturate_instead_of_overflowing() {
        let mut tracker = FlushTracker {
            staged_bytes: u32::MAX - 1,
            ..tracker()
        };
        tracker.track_staged_bytes(8);
        assert_eq!(tracker.staged_bytes, u32::MAX);
    }

    #[test]
    fn a_size_past_a_u32_counts_as_the_largest() {
        let mut tracker = tracker();
        tracker.track_staged_bytes(usize::MAX);
        assert_eq!(tracker.staged_bytes, u32::MAX);
    }

    #[test]
    fn held_bytes_below_the_limit_need_no_wait() {
        assert!(!tracker().should_wait_on_held_bytes(199));
    }

    #[test]
    fn held_bytes_at_the_limit_need_a_wait() {
        assert!(tracker().should_wait_on_held_bytes(200));
    }

    #[test]
    fn reset_clears_state() {
        let mut tracker = tracker();
        for _ in 0..4 {
            tracker.track_staged_bytes(1);
        }
        tracker.reset();
        assert!(!tracker.should_flush());
    }
}
