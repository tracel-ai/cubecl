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
    /// The bytes earlier flushes may keep behind fences the device has not
    /// passed: once they reach this many, a flush waits on the oldest fences
    /// until they are below it again. `0` makes every flush wait on every
    /// earlier fence.
    pub max_held_bytes: u64,
    /// The allocations earlier flushes may keep behind fences the device has
    /// not passed, waited on as [`max_held_bytes`](Self::max_held_bytes) is.
    /// Memory of another device counts here and not by its bytes, so this is
    /// what bounds how much of it stays pinned on its owner.
    pub max_held_count: u64,
}

impl Default for FlushingPolicy {
    fn default() -> Self {
        let max_staged_count = 64;
        let max_staged_bytes = 64 * 1024 * 1024; // 64 MiB
        // Four flushes' worth of what is staged: a device a few flushes
        // behind its host is not waited on, while what the queue keeps held
        // stays bounded to a small multiple of one flush.
        Self {
            max_staged_count,
            max_staged_bytes,
            max_held_bytes: 4 * max_staged_bytes as u64,
            max_held_count: 4 * max_staged_count as u64,
        }
    }
}

/// What one batch behind a fence weighs against the held limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeldWeight {
    /// The allocations the batch holds.
    pub count: u64,
    /// The bytes the batch holds, memory of another device counting none.
    pub bytes: u64,
}

/// Tracks what is staged and what is held behind fences, and evaluates both
/// against the [`FlushingPolicy`] it holds.
#[derive(Debug)]
pub struct FlushTracker {
    policy: FlushingPolicy,
    staged_count: u32,
    staged_bytes: u32,
    held_count: u64,
    held_bytes: u64,
}

impl FlushTracker {
    /// A tracker of nothing staged or held, flushing as `policy` says.
    pub fn new(policy: FlushingPolicy) -> Self {
        Self {
            policy,
            staged_count: 0,
            staged_bytes: 0,
            held_count: 0,
            held_bytes: 0,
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

    /// Count everything staged as held, once a flush put it behind a fence,
    /// and answer what that batch weighs.
    pub fn hold_staged(&mut self) -> HeldWeight {
        let weight = HeldWeight {
            count: self.staged_count.into(),
            bytes: self.staged_bytes.into(),
        };
        self.held_count += weight.count;
        self.held_bytes += weight.bytes;
        self.staged_count = 0;
        self.staged_bytes = 0;
        weight
    }

    /// Stop counting a held batch of `weight`, once it was retired.
    pub fn release_held(&mut self, weight: HeldWeight) {
        self.held_count -= weight.count;
        self.held_bytes -= weight.bytes;
    }

    /// Whether either staged threshold of the policy has been reached.
    pub fn should_flush(&self) -> bool {
        self.staged_count >= self.policy.max_staged_count
            || self.staged_bytes >= self.policy.max_staged_bytes
    }

    /// Whether what is held behind fences reaches either held limit of the
    /// policy, so a flush should wait on the oldest of them.
    pub fn should_wait(&self) -> bool {
        self.held_count >= self.policy.max_held_count
            || self.held_bytes >= self.policy.max_held_bytes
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
            max_held_count: 8,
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
        // flush must not panic with "attempt to add with overflow".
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
    fn nothing_held_needs_no_wait() {
        assert!(!tracker().should_wait());
    }

    #[test]
    fn held_bytes_at_the_limit_need_a_wait() {
        let mut tracker = tracker();
        tracker.track_staged_bytes(200);
        tracker.hold_staged();
        assert!(tracker.should_wait());
    }

    #[test]
    fn held_entries_at_the_limit_need_a_wait() {
        let mut tracker = tracker();
        for _ in 0..8 {
            tracker.track_staged_bytes(0);
        }
        tracker.hold_staged();
        assert!(tracker.should_wait());
    }

    #[test]
    fn a_released_batch_no_longer_counts() {
        let mut tracker = tracker();
        tracker.track_staged_bytes(200);
        let weight = tracker.hold_staged();
        tracker.release_held(weight);
        assert!(!tracker.should_wait());
    }

    #[test]
    fn holding_clears_what_is_staged() {
        let mut tracker = tracker();
        for _ in 0..4 {
            tracker.track_staged_bytes(1);
        }
        let weight = tracker.hold_staged();
        assert!(!tracker.should_flush());
        assert_eq!(weight, HeldWeight { count: 4, bytes: 4 });
    }
}
