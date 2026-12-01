use alloc::boxed::Box;

use crate::{BitsetLatticeExt, SparseBitSet, analyses::dataflow_solver::ChangeResult};

/// A set of value numbers that allocates nothing while empty.
///
/// A dataflow lattice keeps one set at every program point, and most points of some lattices
/// hold none. An empty [`SparseBitSet`] still takes 224 bytes inline and 288 on the heap, this
/// takes 8.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct LazyBitSet(Option<Box<SparseBitSet>>);

impl LazyBitSet {
    pub fn new(set: SparseBitSet) -> Self {
        match set.is_empty() {
            true => Self(None),
            false => Self(Some(Box::new(set))),
        }
    }

    /// The set, or `None` when it is empty.
    pub fn as_set(&self) -> Option<&SparseBitSet> {
        self.0.as_deref()
    }

    /// A copy of the set.
    pub fn to_set(&self) -> SparseBitSet {
        self.added_to(SparseBitSet::new())
    }

    /// `set` with this set's values added.
    pub fn added_to(&self, mut set: SparseBitSet) -> SparseBitSet {
        if let Some(own) = self.as_set() {
            set.unite(own);
        }
        set
    }

    /// Adds `other`'s values, telling whether any was new.
    pub fn unite_changed(&mut self, other: &Self) -> ChangeResult {
        let Some(other) = other.as_set() else {
            return ChangeResult::Unchanged;
        };
        self.0.get_or_insert_default().unite_changed(other)
    }

    pub fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.as_set().into_iter().flat_map(|set| set.iter())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set_of(values: &[usize]) -> SparseBitSet {
        values.iter().copied().collect()
    }

    #[test]
    fn an_empty_set_holds_nothing() {
        assert_eq!(LazyBitSet::new(SparseBitSet::new()), LazyBitSet::default());
    }

    #[test]
    fn uniting_new_values_changes_the_set() {
        let mut set = LazyBitSet::default();

        let changed = set.unite_changed(&LazyBitSet::new(set_of(&[1, 4])));

        assert_eq!(
            (
                changed == ChangeResult::Changed,
                set.iter().collect::<alloc::vec::Vec<_>>()
            ),
            (true, alloc::vec![1, 4])
        );
    }

    #[test]
    fn uniting_known_values_leaves_the_set() {
        let mut set = LazyBitSet::new(set_of(&[1, 4]));

        let changed = set.unite_changed(&LazyBitSet::new(set_of(&[4])));

        assert!(changed == ChangeResult::Unchanged);
    }

    #[test]
    fn uniting_an_empty_set_leaves_the_set() {
        let mut set = LazyBitSet::default();

        let changed = set.unite_changed(&LazyBitSet::default());

        assert_eq!(
            (changed == ChangeResult::Unchanged, set),
            (true, LazyBitSet::default())
        );
    }

    #[test]
    fn added_to_keeps_both_sets() {
        let set = LazyBitSet::new(set_of(&[2]));

        assert_eq!(set.added_to(set_of(&[5])), set_of(&[2, 5]));
    }
}
