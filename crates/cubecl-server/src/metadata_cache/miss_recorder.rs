use alloc::collections::VecDeque;
use core::hash::BuildHasher;
use cubecl_environment::collections::{DefaultHashBuilder, HashMap};

/// What the cache knew of words it misses on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MissKind {
    /// Not among the words recorded: seen for the first time, or too long ago.
    Unseen,
    /// Kept on probation once, and evicted without a hit.
    Missed,
    /// Protected once, then evicted: the cache was too small to keep it.
    Evicted,
}

/// Records the words the cache let go of, by hash, the ghosts of its evicted
/// entries: a miss of words recorded is a recurring info, kept protected, and
/// a miss of words it evicted from the protected segment tells the cache it is
/// too small.
///
/// Remembers at most a bound of hashes, the last recorded. A hash collision
/// only protects an entry one miss early, or counts one ghost hit too many.
#[derive(Debug)]
pub(crate) struct MissRecorder {
    /// The hashes recorded and their record's sequence, oldest first
    /// (Arrival). A record taken by a miss stays until it ages out.
    order: VecDeque<(u64, u64)>,
    /// The live records by hash: their sequence and what was let go (Keyed).
    seen: HashMap<u64, (u64, MissKind)>,
    bound_count: usize,
    next_sequence: u64,
    hasher: DefaultHashBuilder,
}

impl MissRecorder {
    pub(crate) fn new(bound_count: usize) -> Self {
        Self {
            order: VecDeque::new(),
            seen: HashMap::new(),
            bound_count,
            next_sequence: 0,
            hasher: Default::default(),
        }
    }

    /// Record a miss of `words`, answering what was known of them, and
    /// forgetting it: they are kept again.
    pub(crate) fn record_miss(&mut self, words: &[u64]) -> MissKind {
        let hash = self.hasher.hash_one(words);
        self.seen
            .remove(&hash)
            .map_or(MissKind::Unseen, |(_, kind)| kind)
    }

    /// Record that the entry of `words` was evicted, from the protected
    /// segment once when `protected_once`.
    pub(crate) fn record_eviction(&mut self, words: &[u64], protected_once: bool) {
        let hash = self.hasher.hash_one(words);
        let kind = match protected_once {
            true => MissKind::Evicted,
            false => MissKind::Missed,
        };
        let sequence = self.next_sequence;
        self.next_sequence += 1;
        self.seen.insert(hash, (sequence, kind));
        self.order.push_back((hash, sequence));
        self.forget_past_bound();
    }

    pub(crate) fn clear(&mut self) {
        self.order.clear();
        self.seen.clear();
    }

    /// Forget the oldest records past the bound; a hash recorded again since
    /// keeps its newer record.
    fn forget_past_bound(&mut self) {
        while self.order.len() > self.bound_count {
            let Some((hash, sequence)) = self.order.pop_front() else {
                return;
            };
            if self
                .seen
                .get(&hash)
                .is_some_and(|(live, _)| *live == sequence)
            {
                self.seen.remove(&hash);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_never_let_go_are_unseen() {
        let mut recorder = MissRecorder::new(8);

        assert_eq!(recorder.record_miss(&[1]), MissKind::Unseen);
    }

    #[test]
    fn evicted_words_are_seen_once() {
        let mut recorder = MissRecorder::new(8);
        recorder.record_eviction(&[1], true);
        recorder.record_eviction(&[2], false);

        assert_eq!(recorder.record_miss(&[1]), MissKind::Evicted);
        assert_eq!(recorder.record_miss(&[2]), MissKind::Missed);
        assert_eq!(recorder.record_miss(&[1]), MissKind::Unseen);
    }

    #[test]
    fn words_past_the_bound_are_forgotten() {
        let mut recorder = MissRecorder::new(2);
        for words in 0..3 {
            recorder.record_eviction(&[words], true);
        }

        assert_eq!(recorder.record_miss(&[0]), MissKind::Unseen);
        assert_eq!(recorder.record_miss(&[2]), MissKind::Evicted);
    }

    /// A hash recorded again outlives the record it had before.
    #[test]
    fn words_recorded_again_outlive_their_older_record() {
        let mut recorder = MissRecorder::new(2);
        recorder.record_eviction(&[0], false);
        recorder.record_eviction(&[0], true);
        recorder.record_eviction(&[1], true);

        assert_eq!(recorder.record_miss(&[0]), MissKind::Evicted);
    }
}
