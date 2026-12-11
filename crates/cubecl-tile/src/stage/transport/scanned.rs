//! The scanned transport: source and destination each read as a flat run of its own window.

use cubecl::prelude::*;

use super::base::Scan;
use super::straight::fill_extent;
use crate::space::base::Space;
use crate::space::partition::level::COPIED_LINE_DIMENSION;
use crate::space::walk::base::Walk;
use crate::tile::kind::memory::base::Memory;

#[cube]
pub fn fill_scanned<T: Numeric, W: Size>(this: &mut Memory, src: &Memory, #[comptime] scan: Scan) {
    match scan {
        Scan::Element => scan_unpacked::<T, W, W>(this, src),
        Scan::Words => scan_words::<T, W>(this, src),
    }
}

/// [`fill_scanned`](Memory::fill_scanned) of a packed source, read as words and unpacked.
#[cube]
fn scan_words<T: Numeric, W: Size>(this: &mut Memory, src: &Memory) {
    let size!(WP) = comptime!(src.store().packing().physical(src.store().vector_size()));
    scan_unpacked::<T, WP, W>(this, src)
}

/// Cooperative cyclic flat scan across the units this fill's level names
/// ([`Level::copied_by`]); a
/// packed source unpacks.
#[cube]
fn scan_unpacked<T: Numeric, WP: Size, W: Size>(this: &mut Memory, src: &Memory) {
    let fill = comptime!(this.access().copy.clone());
    let s = src.flat_unpacked::<T, WP, W>();
    let mut d = this.flat_mut::<T, W>();
    let total = d.shape();
    // The lines dealt to the units that fill: the deal is disjoint, so a destination that adds
    // (`Accumulate`, `Relay`) takes each value once.
    for line in Walk::copy(&fill, total) {
        let i = line.coord(COPIED_LINE_DIMENSION);
        // `src` zeroes reads past its bound; the staged buffer writes the full padded cell.
        d.write(i, s.read(i));
    }
}

#[cube]
pub fn fill_cast_from<T: Numeric, S: Numeric>(
    this: &mut Memory,
    src: &Memory,
    #[comptime] space: &Space,
) {
    comptime!(assert!(
        src.store().packing().as_stored()
            && this.store().packing().as_stored()
            && src.store().vector_size() == this.store().vector_size()
            && src.projection().is_direct()
            && this.projection().is_direct(),
        "Memory::fill_cast_from: a cast copy moves plain lines between two boxes served at \
         one width"
    ));
    // The innermost extent is whole lines, as the uncast scan asks (`Scan::new`): nothing on
    // this path would notice the last line the source cannot fill.
    comptime!(fill_extent(
        space,
        src.store().vector_size(),
        this.store().vector_size(),
        src.access().overhang.masks()
    ));
    let fill = comptime!(this.access().copy.clone());
    let size!(W) = comptime!(this.store().vector_size());
    let s = src.flat_unpacked::<S, W, W>();
    let mut d = this.flat_mut::<T, W>();
    let total = d.shape();
    // Dealt to the units that share this window, as the uncast scan is: a window of one
    // plane's is moved by that plane alone, and a destination that adds takes each line once.
    for line in Walk::copy(&fill, total) {
        let i = line.coord(COPIED_LINE_DIMENSION);
        d.write(i, Vector::<T, W>::cast_from(s.read(i)));
    }
}
