//! The leaders available at each program point of a PRE pass, each one stored once.

use alloc::vec::Vec;
use core::hash::Hash;
use cubecl_environment::collections::HashMap;
use smallvec::SmallVec;

/// The leader of each expression, by value number, at every program point a PRE pass reaches.
///
/// A point that starts from another's leaders ([`snapshot`](Self::snapshot)) keeps only the
/// leaders added at it, and a link to the other point as it stood then. A copy of every leader
/// available, one per point, made an unrolled kernel's leaders grow to gigabytes: a few thousand
/// points each holding the same thousands of leaders.
///
/// # Guarantees
///
/// - [`get`](Self::get) answers what a map copied at each [`snapshot`](Self::snapshot), and
///   written by each [`insert`](Self::insert), would hold: a leader inserted at a point after it
///   was snapshotted is never seen through the snapshot.
/// - Memory grows with the leaders inserted, not with the points times the leaders they see.
pub struct LeaderScopes<P, L> {
    /// Each point's scope, by point: Keyed Usage.
    by_point: HashMap<P, usize>,
    /// Every scope, by index: Position Usage.
    scopes: Vec<Scope<L>>,
}

/// The leaders inserted at one point, and the point it was snapshotted from.
struct Scope<L> {
    /// The scope this one started from, and how many of its leaders it saw then.
    pub parent: Option<(usize, usize)>,
    /// The leaders inserted here, in insertion order: Arrival and Position Usage.
    pub inserted: Vec<(u64, L)>,
    /// Where each value's leaders sit in `inserted`, oldest first: Keyed Usage.
    pub positions: HashMap<u64, SmallVec<[usize; 1]>>,
}

impl<P: Copy + Eq + Hash, L: Copy> LeaderScopes<P, L> {
    /// No point has a leader yet.
    pub fn new() -> Self {
        Self {
            by_point: HashMap::new(),
            scopes: Vec::new(),
        }
    }

    /// Whether any leader was inserted or snapshotted at `point`.
    pub fn contains_point(&self, point: &P) -> bool {
        self.by_point.contains_key(point)
    }

    /// The leader of `value` at `point`: the latest inserted at it, else the one `point` saw at
    /// its snapshot.
    pub fn get(&self, point: &P, value: u64) -> Option<L> {
        let mut scope = *self.by_point.get(point)?;
        let mut seen = usize::MAX;
        loop {
            let held = &self.scopes[scope];
            let latest = held
                .positions
                .get(&value)
                .and_then(|positions| positions.iter().rev().find(|&&at| at < seen));
            if let Some(&at) = latest {
                return Some(held.inserted[at].1);
            }
            (scope, seen) = held.parent?;
        }
    }

    /// Makes `leader` the leader of `value` at `point`.
    pub fn insert(&mut self, point: P, value: u64, leader: L) {
        let index = self.scope_of(point);
        let scope = &mut self.scopes[index];
        scope
            .positions
            .entry(value)
            .or_default()
            .push(scope.inserted.len());
        scope.inserted.push((value, leader));
    }

    /// Makes `leader` the leader of `value` at `point` when it has none yet.
    pub fn insert_absent(&mut self, point: P, value: u64, leader: L) {
        if self.get(&point, value).is_none() {
            self.insert(point, value, leader);
        }
    }

    /// Starts `to` over from the leaders of `from` as they stand now. Leaders inserted at `from`
    /// later are not seen at `to`.
    pub fn snapshot(&mut self, from: P, to: P) {
        let parent = self.scope_of(from);
        let seen = self.scopes[parent].inserted.len();
        self.start(to, Some((parent, seen)));
    }

    /// Starts `point` over with no leader.
    pub fn clear(&mut self, point: P) {
        self.start(point, None);
    }

    /// The leaders inserted at each point, in insertion order, for a debug print.
    pub fn inserted(&self) -> impl Iterator<Item = (&P, &[(u64, L)])> {
        self.by_point
            .iter()
            .map(|(point, &scope)| (point, self.scopes[scope].inserted.as_slice()))
    }
}

impl<P: Copy + Eq + Hash, L: Copy> LeaderScopes<P, L> {
    /// The scope of `point`, started empty if it has none.
    fn scope_of(&mut self, point: P) -> usize {
        match self.by_point.get(&point) {
            Some(&scope) => scope,
            None => self.start(point, None),
        }
    }

    /// Gives `point` a new scope starting from `parent`.
    fn start(&mut self, point: P, parent: Option<(usize, usize)>) -> usize {
        let scope = self.scopes.len();
        self.scopes.push(Scope {
            parent,
            inserted: Vec::new(),
            positions: HashMap::new(),
        });
        self.by_point.insert(point, scope);
        scope
    }
}

impl<P: Copy + Eq + Hash, L: Copy> Default for LeaderScopes<P, L> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_snapshot_sees_the_leaders_before_it() {
        let mut scopes = LeaderScopes::new();
        scopes.insert('a', 1, 10);
        scopes.snapshot('a', 'b');

        assert_eq!(scopes.get(&'b', 1), Some(10));
    }

    #[test]
    fn a_snapshot_misses_the_leaders_after_it() {
        let mut scopes = LeaderScopes::new();
        scopes.insert('a', 1, 10);
        scopes.snapshot('a', 'b');
        scopes.insert('a', 1, 11);
        scopes.insert('a', 2, 20);

        assert_eq!((scopes.get(&'b', 1), scopes.get(&'b', 2)), (Some(10), None));
    }

    #[test]
    fn a_leader_inserted_at_a_snapshot_hides_its_source() {
        let mut scopes = LeaderScopes::new();
        scopes.insert('a', 1, 10);
        scopes.snapshot('a', 'b');
        scopes.insert('b', 1, 12);

        assert_eq!(
            (scopes.get(&'a', 1), scopes.get(&'b', 1)),
            (Some(10), Some(12))
        );
    }

    #[test]
    fn a_snapshot_of_a_snapshot_sees_both() {
        let mut scopes = LeaderScopes::new();
        scopes.insert('a', 1, 10);
        scopes.snapshot('a', 'b');
        scopes.insert('b', 2, 20);
        scopes.snapshot('b', 'c');

        assert_eq!(
            (scopes.get(&'c', 1), scopes.get(&'c', 2)),
            (Some(10), Some(20))
        );
    }

    #[test]
    fn insert_absent_keeps_a_seen_leader() {
        let mut scopes = LeaderScopes::new();
        scopes.insert('a', 1, 10);
        scopes.snapshot('a', 'b');
        scopes.insert_absent('b', 1, 12);
        scopes.insert_absent('b', 2, 20);

        assert_eq!(
            (scopes.get(&'b', 1), scopes.get(&'b', 2)),
            (Some(10), Some(20))
        );
    }

    #[test]
    fn a_cleared_point_sees_nothing() {
        let mut scopes = LeaderScopes::new();
        scopes.insert('a', 1, 10);
        scopes.snapshot('a', 'b');
        scopes.clear('b');

        assert_eq!(scopes.get(&'b', 1), None);
    }

    #[test]
    fn an_unknown_point_has_no_leader() {
        let scopes = LeaderScopes::<char, u32>::new();

        assert!(!scopes.contains_point(&'a'));
        assert_eq!(scopes.get(&'a', 1), None);
    }
}
