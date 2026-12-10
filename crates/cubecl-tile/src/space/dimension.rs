//! The opaque dimension label every layout and space concept is keyed on.

use crate::space::base::MAX_RANK;
use cubecl::zspace::SmallVec;
use serde::{Deserialize, Serialize};

/// A labeled dimension. The `u8` is a client-assigned index, not a position.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub struct Dimension(pub u8);

/// A comptime map from [`Dimension`] to a value, in declared (canonical) order.
///
/// # Assumptions
///
/// Its entries name each dimension once.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct DimensionMap<T: Copy> {
    /// Each dimension with its value: a Keyed Usage by dimension, a Position Usage by index, and
    /// an Arrival Usage for the declared order.
    pub entries: SmallVec<[(Dimension, T); MAX_RANK]>,
}

impl<T: Copy> DimensionMap<T> {
    /// A map of `entries`, iterated in the order given.
    pub fn new(entries: &[(Dimension, T)]) -> Self {
        DimensionMap {
            entries: SmallVec::from_slice(entries),
        }
    }

    /// The value of `dimension`.
    ///
    /// # Assumptions
    ///
    /// The map holds `dimension`.
    ///
    /// # Panics
    ///
    /// Where it does not.
    pub fn get(&self, dimension: Dimension) -> T {
        let at = self
            .index_of(dimension)
            .expect("DimensionMap::get: the map should hold the dimension");
        self.entries[at].1
    }

    /// The `i`-th dimension in order.
    ///
    /// # Assumptions
    ///
    /// `i` is below [`len`](Self::len).
    ///
    /// # Panics
    ///
    /// Where it is not.
    pub fn dimension_at(&self, i: usize) -> Dimension {
        self.entries[i].0
    }

    /// The dimensions in declared order.
    pub fn dimensions(
        &self,
    ) -> impl DoubleEndedIterator<Item = Dimension> + ExactSizeIterator + '_ {
        self.entries.iter().map(|&(a, _)| a)
    }

    /// Where `dimension` sits in the order.
    ///
    /// # Assumptions
    ///
    /// The map holds `dimension`.
    ///
    /// # Panics
    ///
    /// Where it does not.
    pub fn position(&self, dimension: Dimension) -> usize {
        self.index_of(dimension)
            .expect("DimensionMap::position: the map should hold the dimension")
    }

    pub fn contains(&self, dimension: Dimension) -> bool {
        self.index_of(dimension).is_some()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl<T: Copy> DimensionMap<T> {
    /// Where `dimension`'s entry sits, `None` where the map holds none.
    fn index_of(&self, dimension: Dimension) -> Option<usize> {
        self.entries.iter().position(|(a, _)| *a == dimension)
    }
}
