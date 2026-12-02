/// Lookups per ghost hit, at most, in a window that grows the capacity: one
/// launch in 8 would have hit in a cache twice the size.
const LOOKUPS_PER_GHOST_HIT_COUNT: usize = 8;
/// Protected entries per probation entry.
const PROTECTED_PER_PROBATION_COUNT: usize = 4;

/// Grows the cache's capacity when its working set does not fit, and sizes
/// what follows the capacity.
///
/// It watches windows of as many lookups outside a capture as the capacity
/// holds, and doubles the capacity, up to its max, after a window in which at
/// least one lookup in [`LOOKUPS_PER_GHOST_HIT_COUNT`] missed on words the
/// cache had evicted.
#[derive(Debug)]
pub(crate) struct CapacityGrower {
    start_count: usize,
    max_count: usize,
    capacity_count: usize,
    window_lookup_count: usize,
    window_ghost_count: usize,
}

impl CapacityGrower {
    pub(crate) fn new(start_count: usize, max_count: usize) -> Self {
        Self {
            start_count,
            max_count: max_count.max(start_count),
            capacity_count: start_count,
            window_lookup_count: 0,
            window_ghost_count: 0,
        }
    }

    /// The protected entries the cache keeps.
    pub(crate) fn capacity_count(&self) -> usize {
        self.capacity_count
    }

    /// The entries kept on probation.
    pub(crate) fn probation_count(&self) -> usize {
        self.capacity_count.div_ceil(PROTECTED_PER_PROBATION_COUNT)
    }

    /// Count a lookup outside a capture, `ghost_hit` when it missed on words
    /// the cache evicted, and answer whether the window it closes doubled the
    /// capacity.
    pub(crate) fn grow_on_lookup(&mut self, ghost_hit: bool) -> bool {
        self.window_lookup_count += 1;
        self.window_ghost_count += usize::from(ghost_hit);
        if self.window_lookup_count < self.capacity_count {
            return false;
        }
        let grows = self.window_ghost_count * LOOKUPS_PER_GHOST_HIT_COUNT
            >= self.window_lookup_count
            && self.capacity_count < self.max_count;
        self.window_lookup_count = 0;
        self.window_ghost_count = 0;
        self.capacity_count = match grows {
            true => (2 * self.capacity_count).min(self.max_count),
            false => self.capacity_count,
        };
        grows
    }

    /// Go back to the start capacity, with a fresh window.
    pub(crate) fn reset(&mut self) {
        self.capacity_count = self.start_count;
        self.window_lookup_count = 0;
        self.window_ghost_count = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn window(grower: &mut CapacityGrower, ghost_count: usize) -> bool {
        let lookups = grower.capacity_count();
        // Every lookup is counted, so none is skipped once one grows.
        let grown = (0..lookups)
            .filter(|&lookup| grower.grow_on_lookup(lookup < ghost_count))
            .count();
        grown > 0
    }

    #[test]
    fn a_window_with_one_ghost_hit_in_eight_lookups_doubles() {
        let mut grower = CapacityGrower::new(64, 1024);

        assert!(window(&mut grower, 8));
        assert_eq!(grower.capacity_count(), 128);
    }

    #[test]
    fn a_window_with_fewer_ghost_hits_keeps_the_capacity() {
        let mut grower = CapacityGrower::new(64, 1024);

        assert!(!window(&mut grower, 7));
        assert_eq!(grower.capacity_count(), 64);
    }

    #[test]
    fn growth_stops_at_the_max() {
        let mut grower = CapacityGrower::new(64, 100);
        for _ in 0..4 {
            window(&mut grower, 64);
        }

        assert_eq!(grower.capacity_count(), 100);
    }

    #[test]
    fn reset_returns_to_the_start() {
        let mut grower = CapacityGrower::new(64, 1024);
        window(&mut grower, 64);

        grower.reset();

        assert_eq!(grower.capacity_count(), 64);
    }
}
