//! [`PageEntry`]: a page table entry a kernel hands to the cuts that resolve its page.

use cubecl::prelude::*;

use crate::*;

/// A page table entry and the cell it was read from: the page column `column` of sequence
/// `sequence` lists. A cut naming that cell takes `page` from it instead of loading the table.
#[derive(CubeType, CubeTypeMut, Clone)]
#[expand(derive(Clone))]
pub struct PageEntry {
    sequence: u32,
    column: u32,
    page: u32,
}

#[cube]
impl PageEntry {
    /// The entry no table lists, what a buffer that is not a pool of pages has. A cut that names
    /// it reads page 0.
    pub fn unlisted() -> PageEntry {
        PageEntry {
            sequence: 0xFFFF_FFFFu32,
            column: 0xFFFF_FFFFu32,
            page: 0u32,
        }
    }
}

#[cube]
impl PageEntry {
    /// The entry of page `page`, which holds `column` of sequence `sequence`.
    pub(crate) fn new(sequence: u32, column: u32, page: u32) -> PageEntry {
        PageEntry {
            sequence,
            column,
            page,
        }
    }

    pub(crate) fn sequence(&self) -> u32 {
        self.sequence
    }

    pub(crate) fn column(&self) -> u32 {
        self.column
    }

    pub(crate) fn page(&self) -> u32 {
        self.page
    }
}
