//! [`PageTable`]: a page table as a kernel reads it, pinned at each window cut.

use crate::algebra::constant::{Integer, IntegerExpand};
use cubecl::ir::{
    AddressSpace as IrAddressSpace,
    prelude::Typed,
    types::{PointerType, aggregate::SliceType},
};
use cubecl::prelude::*;

use super::window::{PagedAxis, PagedWindow, Pin, Spans};
use crate::algebra::division::gcd;
use crate::layout::paging::base::Paging;
use crate::layout::paging::page_entry::PageEntry;
use crate::layout::paging::window::WindowCut;
use crate::layout::projection::base::Projection;
use crate::layout::storage::runtime_geometry::RuntimeGeometry;
use crate::space::coords::Coords;

/// A page table as a kernel reads it, pinned for the window it was last cut for: the [`PageList`]
/// every window shares and the pin of this one.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct PageTable {
    /// The table's entries and shape, fixed for every window cut over it.
    list: PageList,
    /// The entry this window was cut with, resolved once at the cut
    /// ([`pinned_at`](Self::pinned_at)): a line in the same sequence and column reads its page from
    /// here without loading the table. Replaced at each cut that resolves a new page.
    pin: PageEntry,
    /// Where the pin's column starts, in positions.
    pin_start: u32,
    /// What a line of each pinned page, the pin's and the ones after it, adds to its offset as one
    /// sequence's: one per page [`Spans::Pages`] counts.
    bases: Coords<u32>,
    /// An entry handed in by [`Tile::with_page_entry`](crate::Tile::with_page_entry), consulted by
    /// every cut that resolves its page and kept across cuts, unlike [`pin`](Self::pin). It holds
    /// one page, so the pages after it, which a wider [`Spans::Pages`] window also needs, are
    /// still loaded. Absent at compile time when none is handed, so the cut emits no compare.
    handed: ComptimeOption<PageEntry>,
    /// What the window's extent proves of the pages its lines lie in.
    #[cube(comptime)]
    spans: Spans,
    /// What the window's origin along the positions is aligned to, in positions: 0 for the origin
    /// of the whole operand (aligned to everything), 1 where nothing is known.
    #[cube(comptime)]
    origin_alignment: usize,
}

/// A page table's entries as a kernel reads them: `u32`, `[sequences, pages_per_sequence]`, read
/// by stride. Its shape is the operand's: the sequences it lists and their positions, `page_size`
/// a column. It holds at least one entry, which [`lookup`](Self::lookup) reads for every window.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct PageList {
    entries: Box<[u32]>,
    sequence_stride: u32,
    page_stride: u32,
    /// The table's rows: a sequence past them is outside the operand.
    sequences: u32,
    /// The table's columns: a position past them is likewise outside.
    pages_per_sequence: u32,
    /// Where the table's last entry lies: a coordinate past the table, which only a masked read
    /// asks for, reads some cell at or before it, never past it.
    last_entry: u32,
    /// The pool's last page: a table entry past it reads it, since a table is device data a
    /// launch may never have written.
    last_page: u32,
    #[cube(comptime)]
    page_size: usize,
    /// The buffer axis the pages lie along.
    #[cube(comptime)]
    sequence_axis: usize,
    /// The buffer axis a page's positions lie along.
    #[cube(comptime)]
    position_axis: usize,
    /// Positions one step of the position axis's coordinate covers: a line's width where the
    /// positions run along the innermost axis, which is addressed in lines; one elsewhere.
    #[cube(comptime)]
    unit: usize,
    /// The logical paging dimensions and page size this table resolves.
    #[cube(comptime)]
    #[allow(dead_code)] // Read on `PageListExpand` by `PageTableExpand::shared_table_key`.
    paging: Paging,
    /// The global binding position of `entries` when it addresses a global buffer: two tables
    /// sharing the same binding and `paging` read the same entries at every coordinate.
    #[cube(comptime)]
    #[allow(dead_code)] // Read on `PageListExpand` by `PageTableExpand::shared_table_key`.
    table_binding: Option<usize>,
}

/// The global binding position `table` reads from, if its backing slice addresses a global buffer.
#[cube]
fn table_binding_id(table: &Tensor<u32>) -> comptime_type!(Option<usize>) {
    intrinsic!(|scope| {
        let ctx = scope.ctx();
        let slice_ty = table.value(scope).get_type(ctx);
        let base_ty = slice_ty.deref(ctx).downcast_ref::<SliceType>()?.base_ty;
        match base_ty
            .deref(ctx)
            .downcast_ref::<PointerType>()?
            .address_space
        {
            IrAddressSpace::Global(id) => Some(id),
            IrAddressSpace::Shared | IrAddressSpace::Local => None,
        }
    })
}

impl PageTableExpand {
    /// The global table binding and logical paging geometry identifying this table when two
    /// operands may share a resolved [`PageEntry`].
    pub(crate) fn shared_table_key(&self) -> Option<(usize, Paging)> {
        self.list
            .table_binding
            .map(|binding| (binding, self.list.paging))
    }
}

/// Positions one step of a page's position axis covers: a line's `width` where the axis is the
/// `innermost`, which is addressed in lines; one elsewhere.
fn position_unit(innermost: bool, width: usize) -> usize {
    if innermost { width } else { 1 }
}

#[cube]
impl PageTable {
    /// `table` resolving `paging`'s dimensions, which `projection` carries, over a pool of
    /// `pool_pages` pages, an operand read `width` values a line along its innermost axis.
    ///
    /// # Assumptions
    ///
    /// - `table` has rank 2 (`[sequences, pages_per_sequence]`) and holds at least one entry
    ///   (`sequences >= 1`, `pages_per_sequence >= 1`).
    /// - `pool_pages` is at least 1.
    /// - `paging`'s sequence and position dimensions are carried by `projection`
    ///   ([`Paging::axes`]).
    ///
    /// # Panics
    ///
    /// As the kernel expands, when `paging` does not match `projection`.
    pub fn new(
        table: &Tensor<u32>,
        pool_pages: u32,
        #[comptime] paging: Paging,
        #[comptime] projection: &Projection,
        #[comptime] width: usize,
    ) -> PageTable {
        let (sequence_axis, position_axis) = comptime!(
            paging
                .axes(projection)
                .unwrap_or_else(|decline| panic!("PageTable: {decline}"))
        );
        let unit = comptime!(position_unit(
            position_axis == projection.physical_rank() - 1,
            width
        ));
        let sequence_stride = table.stride(0) as u32;
        let page_stride = table.stride(1) as u32;
        let sequences = table.shape(0) as u32;
        let pages_per_sequence = table.shape(1) as u32;
        let last_entry = entry_at(
            last_index(sequences),
            last_index(pages_per_sequence),
            sequence_stride,
            page_stride,
        );
        let table_binding = table_binding_id(table);
        let list = PageList {
            entries: unsafe { table.as_slice().as_boxed_unchecked() },
            sequence_stride,
            page_stride,
            sequences,
            pages_per_sequence,
            last_entry,
            // A bound pool holds a page at least; one stated by hand is kept off underflow.
            last_page: last_index(pool_pages),
            page_size: paging.page_position_count,
            sequence_axis,
            position_axis,
            unit,
            paging,
            table_binding,
        };
        let unpinned = PageTable {
            list,
            pin: PageEntry::unlisted(),
            pin_start: 0u32,
            bases: Coords::<u32>::new(),
            handed: ComptimeOption::new_None(),
            spans: comptime!(Spans::Any),
            origin_alignment: comptime!(0usize),
        };
        let (first, no_stride) = (0u32, 0u32);
        unpinned.pinned(
            first,
            first,
            comptime!(Spans::Any),
            comptime!(0usize),
            no_stride,
            no_stride,
        )
    }

    /// This table for the window whose origin is `origin`, cut from the one this table was pinned
    /// for as `cut` says. A window inside the one page of the window it was cut from keeps that
    /// page; any other resolves its own, its bases taken over the buffer's `strides`.
    pub fn pinned_at(
        &self,
        origin: &Coords<i32>,
        #[comptime] cut: WindowCut,
        strides: &Coords<u32>,
    ) -> PageTable {
        let sequence_stride = strides.at(comptime!(self.list.sequence_axis));
        let position_stride = strides.at(comptime!(self.list.position_axis));
        let origin_alignment = comptime!(match &cut {
            WindowCut::Unmoved => self.origin_alignment,
            WindowCut::Shifted => 1,
            WindowCut::Level { edges, .. } => match edges[self.list.position_axis] {
                Some(loads) => gcd(self.origin_alignment, loads * self.list.unit),
                None => self.origin_alignment,
            },
        });
        let pin = comptime!(match cut {
            WindowCut::Unmoved => Pin::Kept,
            WindowCut::Shifted => Pin::Resolved(self.spans.shifted()),
            WindowCut::Level { nested: true, .. } if self.spans.pages() == 1 => Pin::Kept,
            WindowCut::Level { edges, .. } => Pin::Resolved(
                PagedWindow {
                    sequences: edges[self.list.sequence_axis],
                    positions: edges[self.list.position_axis].map(|loads| loads * self.list.unit),
                    origin_alignment,
                }
                .spans(self.list.page_size),
            ),
        });
        match pin {
            Pin::Kept => self.with_alignment_and_entry(origin_alignment, self.handed.clone()),
            Pin::Resolved(spans) => self.repinned(
                origin,
                spans,
                origin_alignment,
                sequence_stride,
                position_stride,
            ),
        }
    }

    /// The entry this table's window was cut with.
    pub fn pinned_entry(&self) -> PageEntry {
        self.pin.clone()
    }

    /// This table taking its pages from `entry` where a cut names its cell.
    pub fn with_page_entry(&self, entry: &PageEntry) -> PageTable {
        self.with_alignment_and_entry(
            comptime!(self.origin_alignment),
            ComptimeOption::new_Some(entry.clone()),
        )
    }

    /// Where line `physical` lies, as physical coordinates and a base its offset adds past them: a
    /// window over pinned pages keeps one sequence's coordinates, so its lines' offsets stay
    /// affine, and adds its page's base; any other is resolved line by line.
    pub fn located(&self, physical: &Coords<u32>) -> (Coords<u32>, u32) {
        match comptime!(self.spans) {
            Spans::Pages { .. } => self.located_in_pinned_pages(physical),
            Spans::Any => (self.resolve(physical), 0u32),
        }
    }

    /// `pool`, the geometry of the pool as it lies, as the sequences this table lists: the table's
    /// rows along the sequence axis and their positions along the position axis, over the pool's
    /// strides.
    pub fn sequences_over(&self, pool: &RuntimeGeometry) -> RuntimeGeometry {
        let page_size = comptime!(self.list.page_size as u32);
        let mut sequences = RuntimeGeometry::new();
        #[unroll]
        for pa in 0..pool.shape().len() {
            let extent = match comptime!(PagedAxis::of(
                pa,
                self.list.sequence_axis,
                self.list.position_axis
            )) {
                PagedAxis::Sequence => self.list.sequences,
                PagedAxis::Position => self.list.pages_per_sequence.times(page_size),
                PagedAxis::Unpaged => pool.shape().at(pa),
            };
            sequences.push(extent, pool.strides().at(pa));
        }
        sequences
    }
}

#[cube]
impl PageTable {
    /// This table pinned at the page `origin` lies in, for a window spanning pages as `spans` says.
    fn repinned(
        &self,
        origin: &Coords<i32>,
        #[comptime] spans: Spans,
        #[comptime] origin_alignment: usize,
        sequence_stride: u32,
        position_stride: u32,
    ) -> PageTable {
        let sequence = origin.at(comptime!(self.list.sequence_axis)).cast::<u32>();
        let position = origin
            .at(comptime!(self.list.position_axis))
            .cast::<u32>()
            .times(comptime!(self.list.unit as u32));
        self.pinned(
            sequence,
            position.divided_by(comptime!(self.list.page_size as u32)),
            spans,
            origin_alignment,
            sequence_stride,
            position_stride,
        )
    }

    /// This table pinned at the page column `column` of sequence `sequence` lists, with the bases
    /// its lines add to their offsets.
    fn pinned(
        &self,
        sequence: u32,
        column: u32,
        #[comptime] spans: Spans,
        #[comptime] origin_alignment: usize,
        sequence_stride: u32,
        position_stride: u32,
    ) -> PageTable {
        let unit = comptime!(self.list.unit as u32);
        let raw_page = self.cut_page_raw(sequence, column);
        let pin_start = column.times(comptime!(self.list.page_size as u32));
        // Wrapping: a base is only ever added to the offset of a line past its column's start.
        let start = pin_start.divided_by(unit);
        let page_lines = comptime!((self.list.page_size / self.list.unit) as u32);
        let mut bases = Coords::<u32>::new();
        #[unroll]
        for k in 0..spans.pages() {
            let listed = if k == 0 {
                raw_page.min_with(self.list.last_page)
            } else {
                self.list.lookup(sequence, column.plus(comptime!(k as u32)))
            };
            bases.push(page_base(
                listed,
                start.plus(comptime!(k as u32 * page_lines)),
                sequence_stride,
                position_stride,
            ));
        }
        PageTable {
            list: self.list.clone(),
            pin: PageEntry::new(sequence, column, raw_page),
            pin_start,
            bases,
            handed: self.handed.clone(),
            spans,
            origin_alignment,
        }
    }

    /// The raw (unclamped) page index `column` of sequence `sequence` lists: the handed entry where
    /// it names that cell, else the table's [`raw_lookup`](PageList::raw_lookup).
    fn cut_page_raw(&self, sequence: u32, column: u32) -> u32 {
        #[comptime]
        match &self.handed {
            ComptimeOption::Some(handed) => self.raw_page_from(handed, sequence, column),
            ComptimeOption::None => self.list.raw_lookup(sequence, column),
        }
    }

    /// The raw (unclamped) page index `column` of sequence `sequence` lists: `entry`'s where it
    /// names that cell, else the table's.
    fn raw_page_from(&self, entry: &PageEntry, sequence: u32, column: u32) -> u32 {
        let mut page = entry.page();
        if sequence != entry.sequence() || column != entry.column() {
            page = self.list.raw_lookup(sequence, column);
        }
        page
    }

    /// The page `column` of sequence `sequence` lists: `entry`'s where it names that cell, else the
    /// table's, clamped to this pool.
    fn page_from(&self, entry: &PageEntry, sequence: u32, column: u32) -> u32 {
        self.raw_page_from(entry, sequence, column)
            .min_with(self.list.last_page)
    }

    /// This table, its window unchanged, with the origin alignment and the handed entry given.
    fn with_alignment_and_entry(
        &self,
        #[comptime] origin_alignment: usize,
        handed: ComptimeOption<PageEntry>,
    ) -> PageTable {
        PageTable {
            list: self.list.clone(),
            pin: self.pin.clone(),
            pin_start: self.pin_start,
            bases: self.bases.clone(),
            handed,
            spans: comptime!(self.spans),
            origin_alignment,
        }
    }

    /// [`located`](Self::located) in a window over pinned pages: one sequence's coordinates and the
    /// base of the page `physical` lies in.
    fn located_in_pinned_pages(&self, physical: &Coords<u32>) -> (Coords<u32>, u32) {
        let pinned = self.pinned_coords(physical);
        let base = self.pinned_base(&pinned);
        (pinned, base)
    }

    /// The base of the pinned page `physical` lies in, picked without a branch or an indexed read,
    /// so it stays in registers.
    fn pinned_base(&self, physical: &Coords<u32>) -> u32 {
        let mut base = self.bases.at(0);
        let pages = comptime!(self.spans.pages());
        if pages > 1 {
            base = self.pinned_base_past_first(physical, base, pages);
        }
        base
    }

    /// `first`, the first pinned page's base, or the base of the later one of the `pages` pinned
    /// pages `physical` lies in.
    fn pinned_base_past_first(
        &self,
        physical: &Coords<u32>,
        first: u32,
        #[comptime] pages: usize,
    ) -> u32 {
        let mut base = first;
        let offset = positions_past(
            physical.at(comptime!(self.list.position_axis)),
            comptime!(self.list.unit as u32),
            self.pin_start,
        );
        #[unroll]
        for k in 1..pages {
            let page_start = comptime!((k * self.list.page_size) as u32);
            base = select(offset >= page_start, self.bases.at(k), base);
        }
        base
    }

    /// `physical` with the sequence's coordinate zeroed, since one sequence's lines are offset from
    /// their pages' bases, and the position held at or past the pin's start: a checked read
    /// addresses a line past the window's bound at the bound's edge, which may lie before the
    /// pinned page, and drops what it reads there.
    fn pinned_coords(&self, physical: &Coords<u32>) -> Coords<u32> {
        let first = self.pin_start.divided_by(comptime!(self.list.unit as u32));
        let mut pinned = Coords::<u32>::new();
        #[unroll]
        for pa in 0..physical.len() {
            match comptime!(PagedAxis::of(
                pa,
                self.list.sequence_axis,
                self.list.position_axis
            )) {
                PagedAxis::Sequence => pinned.push(0u32),
                PagedAxis::Position => pinned.push(physical.at(pa).max_with(first)),
                PagedAxis::Unpaged => pinned.push(physical.at(pa)),
            }
        }
        pinned
    }

    /// `physical`, a logical coordinate along each buffer axis, with the sequence's coordinate
    /// replaced by the page its position lies in and the position's by its row there: the pinned
    /// page where the line lies in it, else the table's [`lookup`](PageList::lookup).
    fn resolve(&self, physical: &Coords<u32>) -> Coords<u32> {
        let page_size = comptime!(self.list.page_size as u32);
        let unit = comptime!(self.list.unit as u32);
        let sequence = physical.at(comptime!(self.list.sequence_axis));
        let position = physical.at(comptime!(self.list.position_axis)).times(unit);
        let column = position.divided_by(page_size);
        let page = self.page_from(&self.pin, sequence, column);
        let mut resolved = Coords::<u32>::new();
        #[unroll]
        for pa in 0..physical.len() {
            match comptime!(PagedAxis::of(
                pa,
                self.list.sequence_axis,
                self.list.position_axis
            )) {
                PagedAxis::Sequence => resolved.push(page),
                PagedAxis::Position => {
                    resolved.push(position.remainder(page_size).divided_by(unit))
                }
                PagedAxis::Unpaged => resolved.push(physical.at(pa)),
            }
        }
        resolved
    }
}

#[cube]
impl PageList {
    /// The raw (unclamped) page index column `column` of sequence `sequence` lists.
    ///
    /// A coordinate past the table, which only a masked read asks for, reads some cell at or before
    /// its last entry, never past it.
    fn raw_lookup(&self, sequence: u32, column: u32) -> u32 {
        // No branch, so a window's reads schedule around the load, and only two bounds live
        // across the walk.
        let at = entry_at(sequence, column, self.sequence_stride, self.page_stride)
            .min_with(self.last_entry);
        self.entries[at.cast::<usize>()]
    }

    /// The page column `column` of sequence `sequence` lists, clamped to the pool.
    fn lookup(&self, sequence: u32, column: u32) -> u32 {
        self.raw_lookup(sequence, column).min_with(self.last_page)
    }
}

/// Where the entry of page column `column` of sequence `sequence` lies in a table read by the
/// strides `sequence_stride` and `page_stride`.
#[cube(harness)]
fn entry_at(sequence: u32, column: u32, sequence_stride: u32, page_stride: u32) -> u32 {
    sequence
        .times(sequence_stride)
        .plus(column.times(page_stride))
}

/// The last of `count` indices: `0` for `count <= 1`, keeping subtraction off underflow if a
/// caller breaks the non-empty Assumption on the device.
#[cube(harness)]
fn last_index(count: u32) -> u32 {
    count.max_with(1u32).minus(1u32)
}

/// What a line adds to its offset to read page `page` as one sequence's line `line` does: the
/// page's offset along the sequence axis, by `sequence_stride`, less the line's along the position
/// axis, by `position_stride`. Wrapping where the line's offset passes the page's: a base is only
/// ever added to the offset of a line at or past `line`.
#[cube(harness)]
fn page_base(page: u32, line: u32, sequence_stride: u32, position_stride: u32) -> u32 {
    page.times(sequence_stride)
        .minus(line.times(position_stride))
}

/// The positions the coordinate `coordinate` along a page's position axis lies past `start`, one
/// step of the coordinate covering `unit` positions.
///
/// # Assumptions
///
/// - `coordinate` covers positions at or past `start`.
#[cube(harness)]
fn positions_past(coordinate: u32, #[comptime] unit: u32, start: u32) -> u32 {
    coordinate.times(unit).minus(start)
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    #[test]
    fn an_entry_lies_at_its_sequence_and_column_strides() {
        assert_eq!(entry_at::harness::<TestRuntime>(0, 0, 16, 1), 0);
        assert_eq!(entry_at::harness::<TestRuntime>(3, 5, 16, 1), 53);
        assert_eq!(entry_at::harness::<TestRuntime>(3, 5, 1, 8), 43);
    }

    #[test]
    fn the_last_index_of_a_count_is_one_below_it() {
        assert_eq!(last_index::harness::<TestRuntime>(1), 0);
        assert_eq!(last_index::harness::<TestRuntime>(7), 6);
    }

    #[test]
    fn a_count_of_none_has_its_last_index_at_zero() {
        assert_eq!(last_index::harness::<TestRuntime>(0), 0);
    }

    #[test]
    fn a_page_base_moves_a_line_onto_its_page() {
        // Page 3 of a pool of rows 1024 apart, its first line the sequence's line 32 of 64 apart.
        let base = page_base::harness::<TestRuntime>(3, 32, 1024, 64);
        assert_eq!(base.wrapping_add(32 * 64), 3 * 1024);
    }

    #[test]
    fn a_page_base_below_its_line_wraps_back_onto_the_page() {
        let base = page_base::harness::<TestRuntime>(0, 4, 1024, 8);
        assert_eq!(base.wrapping_add(4 * 8), 0);
    }

    #[test]
    fn a_coordinate_lies_its_positions_past_the_start() {
        assert_eq!(positions_past::harness::<TestRuntime>(5, 4, 16), 4);
        assert_eq!(positions_past::harness::<TestRuntime>(4, 4, 16), 0);
        assert_eq!(positions_past::harness::<TestRuntime>(20, 1, 16), 4);
    }
}
