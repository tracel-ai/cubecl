use std::sync::atomic::{AtomicU64, Ordering};

/// Counts the bytes every storage of one card holds, against what the card may hold.
#[derive(Debug)]
pub struct CardCounter {
    capacity_bytes: u64,
    held: AtomicU64,
    /// The most held at once since it was last taken.
    peak: AtomicU64,
}

impl CardCounter {
    pub fn with_capacity_bytes(capacity_bytes: u64) -> Self {
        Self {
            capacity_bytes,
            held: AtomicU64::new(0),
            peak: AtomicU64::new(0),
        }
    }

    /// Counts `size_bytes` more as held, or answers `false` where the card has no room for them.
    ///
    /// # Assumptions
    ///
    /// One thread at a time counts on a card.
    pub fn hold_bytes(&self, size_bytes: u64) -> bool {
        let held_bytes = self.held_bytes();
        if size_bytes > self.capacity_bytes.saturating_sub(held_bytes) {
            return false;
        }
        self.held.fetch_add(size_bytes, Ordering::Relaxed);
        self.peak
            .fetch_max(held_bytes + size_bytes, Ordering::Relaxed);
        true
    }

    pub fn release_bytes(&self, size_bytes: u64) {
        self.held.fetch_sub(size_bytes, Ordering::Relaxed);
    }

    pub fn held_bytes(&self) -> u64 {
        self.held.load(Ordering::Relaxed)
    }

    /// The most held at once since the last take. The next take counts from what is held now.
    pub fn take_peak_bytes(&self) -> u64 {
        self.peak.swap(self.held_bytes(), Ordering::Relaxed)
    }
}
