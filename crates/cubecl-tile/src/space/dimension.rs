//! The opaque dimension label every layout and space concept is keyed on.

use crate::MAX_RANK;
use cubecl::zspace::SmallVec;
use serde::{Deserialize, Serialize};

/// A labeled dimension. The `u8` is a client-assigned index, not a position.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub struct Dimension(pub u8);

/// A comptime map from [`Dimension`] to a value, in declared (canonical) order.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct DimensionMap<T: Copy> {
    entries: SmallVec<[(Dimension, T); MAX_RANK]>,
}

impl<T: Copy> DimensionMap<T> {
    /// Order is significant.
    pub fn new(entries: &[(Dimension, T)]) -> Self {
        DimensionMap {
            entries: SmallVec::from_slice(entries),
        }
    }

    pub fn get(&self, dimension: Dimension) -> T {
        self.entries
            .iter()
            .find(|(a, _)| *a == dimension)
            .expect("DimensionMap::get: dimension not present")
            .1
    }

    pub fn dimension_at(&self, i: usize) -> Dimension {
        self.entries[i].0
    }

    /// The dimensions in declared order.
    pub fn dimensions(
        &self,
    ) -> impl DoubleEndedIterator<Item = Dimension> + ExactSizeIterator + '_ {
        self.entries.iter().map(|&(a, _)| a)
    }

    pub fn position(&self, dimension: Dimension) -> usize {
        self.entries
            .iter()
            .position(|(a, _)| *a == dimension)
            .expect("DimensionMap::position: dimension not present")
    }

    pub fn contains(&self, dimension: Dimension) -> bool {
        self.entries.iter().any(|(a, _)| *a == dimension)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
