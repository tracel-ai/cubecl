//! [`StorageLevels`]: a [`StoragePartitioning`] stated a tile at a time.

use cubecl::zspace::SmallVec;

use super::partitioning::PieceList;
use crate::Dimension;
use crate::layout::storage::partitioning::StoragePartitioning;

/// A [`StoragePartitioning`] being stated leaf-up, until [`grid`](Self::grid).
#[derive(Clone, Debug)]
pub struct StorageLevels {
    /// The tiles stated so far, finest first, each grown onto the last, read in the order pushed.
    tiles: PieceList<(Dimension, usize)>,
}

impl StorageLevels {
    /// The finest tile, `(dimension, count)` finest first, in values.
    pub fn new(tile: &[(Dimension, usize)]) -> Self {
        Self {
            tiles: SmallVec::from_slice(tile),
        }
    }

    /// A coarser tile, each count how many of the tile below it holds.
    pub fn tile(mut self, level: &[(Dimension, usize)]) -> Self {
        self.tiles.extend_from_slice(level);
        self
    }

    /// The partitioning, the rest of each dimension following `order`, finest first.
    pub fn grid(self, order: &[Dimension]) -> StoragePartitioning {
        StoragePartitioning::stated(self.tiles, order)
    }
}
