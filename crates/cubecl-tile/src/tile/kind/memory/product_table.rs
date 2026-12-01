//! The products of the eight `e2m1` magnitudes with every power of two a `ue8m0` block scale
//! takes under a coarser one, built once a cube in shared memory: what a decode of `e2m1` codes
//! into `e4m3` reads in place of building them for each block.

use cubecl::prelude::*;
use cubecl::{self as cubecl, cube};

/// The exponent of the block scale whose products the table's first entry holds: a coarser scale
/// lands the largest block under it at `2^6` (`ScaleDtype::largest_under_coarser` of `ue8m0` over
/// `e2m1`).
pub(crate) const PRODUCT_TABLE_TOP: i32 = 6;

/// The table's entries, for the block scales `2^6` down to `2^-15`. Below, every product of an
/// `e2m1` magnitude rounds to zero in `e4m3`, as the last entry's do.
pub(crate) const PRODUCT_TABLE_ENTRIES: usize = 22;

/// The words an entry takes: the products of codes 0 to 3, then of 4 to 7, a byte each.
const WORDS_AN_ENTRY: usize = 2;

/// Bytes of shared memory a cube holds the table in.
pub const PRODUCT_TABLE_BYTES: usize = PRODUCT_TABLE_ENTRIES * WORDS_AN_ENTRY * 4;

/// The products of the eight `e2m1` magnitudes with each block scale from `2^6` down to `2^-15`,
/// as `e4m3`, in shared memory, entry `i` holding those of `2^(6 - i)`.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct ProductTable {
    words: Shared<[u32]>,
}

#[cube]
impl ProductTable {
    /// The table over `words`, filled by every unit of the cube before any reads it.
    pub(crate) fn over(words: Shared<[u32]>) -> ProductTable {
        ProductTable { words }
    }

    /// The products of codes 0 to 3, then of 4 to 7, of entry `entry`.
    pub(crate) fn entry(&self, entry: u32) -> (u32, u32) {
        let first = (entry * WORDS_AN_ENTRY as u32) as usize;
        (self.words[first], self.words[first + 1])
    }
}
