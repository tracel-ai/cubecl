//! The runtime half of a [`Projection`] over one buffer: its shape and strides, dotted in-kernel.

use crate::algebra::constant::{Integer, IntegerExpand, IntegerSeq, IntegerSeqExpand};
use crate::layout::projection::carriers::logical_extent;
use cubecl::prelude::*;

use cubecl_std::tensor::layout::{Coords1d, CoordsDyn, Layout, LayoutExpand};

use crate::layout::paging::page_entry::PageEntry;
use crate::layout::paging::page_table::PageTable;
use crate::layout::paging::window::WindowCut;
use crate::layout::projection::axis_map::Radix;
use crate::layout::projection::base::Projection;
use crate::layout::projection::piece_split::PieceSplit;
use crate::layout::row_arrangement::base::RowArrangement;
use crate::layout::row_arrangement::stage_order::StageOrder;
use crate::layout::row_arrangement::swizzle::{ChunkSwizzle, swizzled_line};
use crate::space::coords::Coords;
use crate::space::dimension::Dimension;

/// In-kernel twin of cubecl's `TiledViewLayout` over a buffer's physical coordinates, one per
/// buffer axis: their offset once paged, placed and dotted with the strides, with no division.
/// `projection` is [`Projection::positional`]'s synthetic map, which the inverse reads and which
/// says how a coordinate splits into the pieces a storage-tiled buffer keeps it as
/// ([`split`](BufferLayout::split)).
///
/// # Assumptions
///
/// - Every position given to its forward map ([`Layout::to_source_pos`], `shape`,
///   `is_in_bounds`) is a piece coordinate, one per buffer axis: a reader holding a coordinate
///   composes this layout under [`split`](BufferLayout::split), as the window views,
///   [`cell_offset`](BufferLayout::cell_offset) and the copy engines do.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct BufferLayout {
    pub physical_shape: Coords<u32>,
    pub physical_strides: Coords<u32>,
    #[cube(comptime)]
    pub projection: Projection,
    /// Where a stage keeps each line of a block row.
    #[cube(comptime)]
    pub rows: RowArrangement,
    /// The order a stage lays its axes down in; the source's for every other buffer.
    #[cube(comptime)]
    pub order: StageOrder,
    /// The table a pool of pages is read as sequences through ([`Paging`]); `None` for a buffer
    /// read where it lies.
    pub paging: ComptimeOption<PageTable>,
}

#[cube]
impl Layout for BufferLayout {
    type Coordinates = CoordsDyn;
    type SourceCoordinates = Coords1d;

    fn to_source_pos(&self, pos: Self::Coordinates) -> Self::SourceCoordinates {
        let rank = comptime!(self.projection.physical_rank());
        let mut physical = Coords::<u32>::new();
        #[unroll]
        for pa in 0..rank {
            physical.push(pos[pa]);
        }
        let (physical, base) = self.paged(physical);
        let physical = self.placed(&physical);
        dotted_grouped(
            self.projection.clone(),
            physical,
            self.physical_strides.clone(),
        )
        .plus(base)
        .cast::<usize>()
    }

    fn to_source_pos_checked(&self, pos: Self::Coordinates) -> (Self::SourceCoordinates, bool) {
        let in_bounds = self.is_in_bounds(pos.clone());
        (self.to_source_pos(pos), in_bounds)
    }

    fn shape(&self) -> Self::Coordinates {
        self.physical_shape.to_dyn()
    }

    fn is_in_bounds(&self, pos: Self::Coordinates) -> bool {
        self.physical_shape.within(pos)
    }
}

#[cube]
impl BufferLayout {
    /// The split of a coordinate of this buffer into the pieces it stores it as ([`PieceSplit`]):
    /// each piece the digit of its coordinate its axis holds, a coordinate stored whole the
    /// coordinate itself. What every reader holding a coordinate composes this layout under; for
    /// an untiled buffer, the identity.
    pub fn split(&self) -> PieceSplit {
        let positional = comptime!(self.projection.clone());
        PieceSplit::new(
            logical_extent(&positional, &self.physical_shape),
            self.physical_shape.clone(),
            positional,
        )
    }

    /// Each buffer axis's place value and extent in loads: [`Radix::Static`] where the extent is a
    /// constant where the kernel expands, [`Radix::Dynamic`] where it is read off the buffer. A
    /// stated tile's extent is pushed into `physical_shape` as a constant (`Memory::global`, and
    /// every extent of a stage), and that constness is what makes its radices static here.
    pub fn radices(&self) -> comptime_type!(Vec<(Radix, Radix)>) {
        let rank = comptime!(self.projection.physical_rank());
        let mut radices = comptime!(Vec::new());
        #[unroll]
        for pa in 0..rank {
            let place = self.place_value_of_axis(pa).constant();
            let extent = self.physical_shape.at(pa).constant();
            comptime!(radices.push((Radix::from_constant(place), Radix::from_constant(extent))));
        }
        radices
    }

    /// The radices `digits` reads off the buffer ([`Projection::dynamic_radices`]), `digits`
    /// being this buffer's pieces read as digits over [`radices`](BufferLayout::radices).
    #[allow(clippy::needless_range_loop)] // `#[unroll]` requires a range loop.
    pub fn digit_radices(&self, #[comptime] digits: &Projection) -> Coords<u32> {
        let read = digits.dynamic_radices().collect::<Vec<_>>();
        let mut dynamic = Coords::<u32>::new();
        #[unroll]
        for r in 0..read.len() {
            dynamic.push(self.radix_of_axis(comptime!(read[r])));
        }
        dynamic
    }

    /// The logical coordinate line `i` of this buffer holds: a coordinate, which a read of the
    /// buffer splits into its pieces first ([`split`](BufferLayout::split)).
    pub fn line_coords(&self, i: usize) -> CoordsDyn {
        let physical = self.placed(&self.line_physical(i));
        self.logical_of_physical(&physical)
    }

    /// The logical coordinates of `width`-wide line `j` of this buffer, counted row-major over its
    /// logical extents, the innermost in lines of `width` values: the source's order, whatever
    /// order the buffer lays its axes down in. What a fill reads its source by, a wider line at a
    /// time, where the buffer lays each source line's values apart.
    pub fn source_line_coords(&self, j: usize, #[comptime] width: usize) -> CoordsDyn {
        let extent = logical_extent(&self.projection, &self.physical_shape);
        let rank = comptime!(self.projection.logical_rank());
        let mut lines = Coords::<u32>::new();
        #[unroll]
        for p in 0..rank {
            if p + 1 == rank {
                lines.push(extent.at(p).divided_by(comptime!(width as u32).runtime()));
            } else {
                lines.push(extent.at(p));
            }
        }
        lines.unravel(j.cast::<u32>()).to_dyn()
    }

    /// Where value `v` of the `width`-wide line at the logical coordinates `line` sits, split into
    /// this layout's pieces first ([`split`](BufferLayout::split)).
    pub fn cell_offset(
        &self,
        line: &CoordsDyn,
        #[comptime] width: usize,
        #[comptime] v: usize,
    ) -> usize {
        let rank = comptime!(self.projection.logical_rank());
        let mut cell = CoordsDyn::new();
        #[unroll]
        for p in 0..rank {
            if p + 1 == rank {
                cell.push(
                    line[p]
                        .times(comptime!(width as u32).runtime())
                        .plus(comptime!(v as u32).runtime()),
                );
            } else {
                cell.push(line[p]);
            }
        }
        self.coordinate_offset(cell)
    }

    /// Where the buffer's own coordinate `coords` lies: split into its pieces
    /// ([`split`](BufferLayout::split)), then placed. What a reader holding a coordinate of the
    /// buffer's box, rather than a window over it, reads it at.
    pub fn coordinate_offset(&self, coords: CoordsDyn) -> usize {
        self.to_source_pos(self.split().to_source_pos(coords))
    }

    /// The finest physical carrier of `dimension` whose extent in loads is not statically `1`,
    /// falling back to the innermost carrier when every carrier is unit-extent: the axis that
    /// steps when a load coordinate along `dimension` increments inside a contiguous tile (finer
    /// carriers consumed whole by one load have extent `1` and may truncate their load stride to
    /// `0`).
    pub(crate) fn stepping_carrier(
        &self,
        #[comptime] dimension: Dimension,
    ) -> comptime_type!(usize) {
        intrinsic!(|scope| {
            let carriers = self.projection.carriers(dimension);
            carriers
                .iter()
                .rev()
                .copied()
                .find(|&pa| self.physical_shape.constant_at(scope, pa) != Some(1))
                .unwrap_or_else(|| {
                    *carriers.last().expect(
                        "BufferLayout: a logical dimension should be carried by a physical axis",
                    )
                })
        })
    }

    /// The cells from one value of a `width`-wide line along this buffer's last logical dimension
    /// to the next ([`cell_offset`](BufferLayout::cell_offset)), where every such line lies
    /// within one block along it and that block's extent and stride are constants: then a line's
    /// values sit that far apart from its first. `None` elsewhere, a swizzled or paged buffer
    /// among them.
    pub fn line_cell_step(&self, #[comptime] width: usize) -> comptime_type!(Option<usize>) {
        let rank = comptime!(self.projection.logical_rank());
        let finest =
            comptime!({
                let last = self.projection.dimensions()[rank - 1];
                *self.projection.carriers(last).last().expect(
                    "BufferLayout: a logical dimension should be carried by a physical axis",
                )
            });
        let extent = self.physical_shape.at(finest).constant();
        let stride = self.physical_strides.at(finest).constant();
        let plain = comptime!(self.rows.swizzle().is_none() && self.paging.is_none());
        comptime!(match (extent, stride) {
            (Some(extent), Some(stride)) if plain && (extent as usize).is_multiple_of(width) => {
                Some(stride as usize)
            }
            _ => None,
        })
    }

    /// Where line `i` of this buffer sits: `i` itself unless rows are padded or the axes are laid
    /// down in another order than the source's.
    pub fn line_offset(&self, i: usize) -> usize {
        if comptime!(self.rows.is_pitched() || self.order != StageOrder::AsSource) {
            self.strided_line_offset(i)
        } else {
            i
        }
    }

    /// The logical coordinate of line `i` counted row-major over the logical extents: the
    /// source's order, whatever blocking or swizzle places the line here.
    pub fn row_major_coords(&self, i: usize) -> CoordsDyn {
        let rank = comptime!(self.projection.logical_rank());
        let extent = logical_extent(&self.projection, &self.physical_shape);
        let x = i.cast::<u32>();
        let mut coords = CoordsDyn::new();
        #[unroll]
        for p in 0..rank {
            let inner = comptime!((p + 1..rank).collect::<Vec<_>>());
            let quot = x.divided_by(extent.product(inner));
            let coord = if p == 0 {
                quot
            } else {
                quot.remainder(extent.at(p))
            };
            coords.push(coord);
        }
        coords
    }

    /// This layout for a window whose origin is `origin`, cut as `cut` says
    /// ([`PageTable::pinned_at`]): the pages the window reads resolved once where the buffer is a
    /// pool of pages, unchanged elsewhere.
    pub fn pinned_at(&self, origin: &Coords<i32>, #[comptime] cut: WindowCut) -> BufferLayout {
        #[comptime]
        match &self.paging {
            ComptimeOption::Some(table) => self.with_paging(ComptimeOption::new_Some(
                table.pinned_at(origin, cut, &self.physical_strides),
            )),
            ComptimeOption::None => self.clone(),
        }
    }

    /// The entry this layout's window was cut with, [`PageEntry::unlisted`] where the buffer is not
    /// a pool of pages.
    pub fn pinned_entry(&self) -> PageEntry {
        #[comptime]
        match &self.paging {
            ComptimeOption::Some(table) => table.pinned_entry(),
            ComptimeOption::None => PageEntry::unlisted(),
        }
    }

    /// This layout taking its pages from `entry` where a cut names its cell; unchanged where the
    /// buffer is not a pool of pages.
    pub fn with_page_entry(&self, entry: &PageEntry) -> BufferLayout {
        #[comptime]
        match &self.paging {
            ComptimeOption::Some(table) => {
                self.with_paging(ComptimeOption::new_Some(table.with_page_entry(entry)))
            }
            ComptimeOption::None => self.clone(),
        }
    }
}

#[cube]
impl BufferLayout {
    /// One radix `read` names: an axis's extent, or its place value.
    fn radix_of_axis(&self, #[comptime] read: (usize, bool)) -> u32 {
        let (pa, is_extent) = comptime!(read);
        if is_extent {
            self.physical_shape.at(pa)
        } else {
            self.place_value_of_axis(pa)
        }
    }

    /// Physical axis `pa`'s place value: the product of the extents of the finer pieces of its
    /// coordinate.
    fn place_value_of_axis(&self, #[comptime] pa: usize) -> u32 {
        self.physical_shape.product(comptime!(
            self.projection.finer_pieces_of_axis(pa).collect::<Vec<_>>()
        ))
    }

    /// Where line `i` of this buffer sits, its physical coordinates dotted with the strides.
    fn strided_line_offset(&self, i: usize) -> usize {
        dotted(self.line_physical(i), self.physical_strides.clone()).cast::<usize>()
    }

    /// The physical coordinates line `i` sits at, one per physical axis, row-major over its
    /// extents.
    fn line_physical(&self, i: usize) -> Coords<u32> {
        let x = i.cast::<u32>();
        let rank = self.physical_shape.len();
        let mut physical = Coords::<u32>::new();
        #[unroll]
        for pa in 0..rank {
            physical.push(
                x.divided_by(
                    self.physical_shape
                        .product(comptime!(((pa + 1)..rank).collect::<Vec<_>>())),
                )
                .remainder(self.physical_shape.at(pa)),
            );
        }
        physical
    }

    /// The logical coordinate producing `physical` under this layout's projection, inverting
    /// [`to_source_pos`](Layout::to_source_pos). Requires [`Projection::is_invertible`].
    fn logical_of_physical(&self, physical: &Coords<u32>) -> CoordsDyn {
        comptime!(assert!(
            self.projection.is_invertible(),
            "Projection::logical_of_physical: not invertible (an affine term mixes several logical \
             coordinates into one physical cell)"
        ));
        let mut out = CoordsDyn::new();
        #[unroll]
        for i in 0..comptime!(self.projection.logical_rank()) {
            let dimension = comptime!(self.projection.dimensions()[i]);
            let carriers = comptime!(self.projection.carriers(dimension));
            let picks = comptime!((0..carriers.len()).collect::<Vec<_>>());
            let mut parts = Sequence::<u32>::new();
            #[unroll]
            for k in 0..carriers.len() {
                let pa = comptime!(carriers[k]);
                // Each coordinate weighs the block it sits above, the same finer extents that
                // stripped it.
                let (finer, _) = comptime!(self.projection.carried_by(pa, dimension));
                parts.push(
                    physical
                        .at(pa)
                        .times(self.physical_shape.product(finer.to_vec())),
                );
            }
            out.push(parts.sum(picks));
        }
        out
    }

    /// This layout over `paging`, the rest unchanged.
    fn with_paging(&self, paging: ComptimeOption<PageTable>) -> BufferLayout {
        BufferLayout {
            physical_shape: self.physical_shape.clone(),
            physical_strides: self.physical_strides.clone(),
            projection: comptime!(self.projection.clone()),
            rows: comptime!(self.rows),
            order: comptime!(self.order),
            paging,
        }
    }

    /// `physical` located through the page table where the buffer is a pool of pages
    /// ([`PageTable::located`]), with the base the line's offset adds past them.
    fn paged(&self, physical: Coords<u32>) -> (Coords<u32>, u32) {
        #[comptime]
        match &self.paging {
            ComptimeOption::Some(table) => table.located(&physical),
            ComptimeOption::None => (physical, 0u32),
        }
    }

    /// `physical` with a swizzled stage's line `XORed` by its row's key: the line a block row's
    /// coordinates along the axes it spans name, read as one index and split back.
    fn placed(&self, physical: &Coords<u32>) -> Coords<u32> {
        match comptime!(self.rows.swizzle()) {
            Some(swizzle) => swizzled(physical, swizzle),
            None => physical.clone(),
        }
    }
}

/// The offset of the cell at the physical coordinates `physical` in a buffer of strides `strides`,
/// one of each per physical axis: their dot product, a constant where every term is constant.
#[cube(harness)]
fn dotted(physical: Coords<u32>, strides: Coords<u32>) -> u32 {
    let rank = physical.len();
    let mut terms = Sequence::<u32>::new();
    #[unroll]
    for pa in 0..rank {
        terms.push(physical.at(pa).times(strides.at(pa)));
    }
    terms.sum(comptime!((0..rank).collect::<Vec<_>>()))
}

/// [`dotted`] grouped by logical dimension of `projection`: every physical carrier of one logical
/// coordinate is summed together before combining dimensions, so loop-invariant dimensions fold
/// into a single register across walks along another dimension.
#[cube(harness)]
fn dotted_grouped(
    #[comptime] projection: Projection,
    physical: Coords<u32>,
    strides: Coords<u32>,
) -> u32 {
    let dim_count = projection.logical_rank();
    let mut by_dim = Coords::<u32>::new();
    #[unroll]
    for d in 0..dim_count {
        let dimension = comptime!(projection.dimensions()[d]);
        let carriers = projection.carriers(dimension);
        let mut parts = Coords::<u32>::new();
        #[unroll]
        for c in 0..carriers.len() {
            let pa = comptime!(carriers[c]);
            parts.push(physical.at(pa).times(strides.at(pa)));
        }
        let n = parts.len();
        by_dim.push(parts.sum(comptime!((0..n).collect::<Vec<_>>())));
    }
    let n = by_dim.len();
    by_dim.sum(comptime!((0..n).collect::<Vec<_>>()))
}

/// `physical` in a stage swizzled as `swizzle` says, its line `XORed` by its row's key.
#[cube]
fn swizzled(physical: &Coords<u32>, #[comptime] swizzle: ChunkSwizzle) -> Coords<u32> {
    let (first, span) = comptime!((swizzle.line_axis(), swizzle.span()));
    let mut line = 0u32;
    #[unroll]
    for s in 0..span {
        line = line * comptime!(swizzle.span_lines(s) as u32) + physical.at(first + s);
    }
    let moved = swizzled_line(swizzle, line, physical.at(swizzle.row_axis()));
    let mut placed = Coords::<u32>::new();
    #[unroll]
    for pa in 0..physical.len() {
        if pa >= first && pa < first + span {
            placed.push(spanned_coord(moved, swizzle, pa - first));
        } else {
            placed.push(physical.at(pa));
        }
    }
    placed
}

/// The coordinate along the `s`-th axis a swizzled block row spans of the line `moved` names.
#[cube(harness)]
fn spanned_coord(moved: u32, #[comptime] swizzle: ChunkSwizzle, #[comptime] s: usize) -> u32 {
    let inner = comptime!(
        (s + 1..swizzle.span())
            .map(|s| swizzle.span_lines(s))
            .product::<usize>() as u32
    );
    let lines = comptime!(swizzle.span_lines(s) as u32);
    moved / inner % lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::row_arrangement::base::LineBytes;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    /// A block row spanning a 4-line axis then a 2-line one: line 5 is the third of the first
    /// and the second of the second.
    #[test]
    fn a_spanned_line_splits_into_its_coordinates_outermost_first() {
        let swizzle = ChunkSwizzle::new(&[64, 4, 2], LineBytes(16), 3).unwrap();
        assert_eq!((swizzle.span_lines(0), swizzle.span_lines(1)), (4, 2));
        assert_eq!(spanned_coord::harness::<TestRuntime>(5, swizzle, 0), 2);
        assert_eq!(spanned_coord::harness::<TestRuntime>(5, swizzle, 1), 1);
    }

    #[test]
    fn a_cell_lies_at_its_coordinates_dotted_with_the_strides() {
        assert_eq!(dotted::harness::<TestRuntime>(vec![2, 3], vec![10, 1]), 23);
    }

    #[test]
    fn an_axis_of_stride_zero_adds_nothing() {
        assert_eq!(dotted::harness::<TestRuntime>(vec![7, 3], vec![0, 1]), 3);
    }

    #[test]
    fn a_single_axis_scales_by_its_stride() {
        assert_eq!(dotted::harness::<TestRuntime>(vec![5], vec![4]), 20);
    }

    #[test]
    fn dotted_grouped_matches_dotted_across_multi_carrier_dimensions() {
        use crate::layout::projection::axis_map::PhysicalAxisMap;
        use crate::space::dimension::Dimension;

        let projection = Projection::axes()
            .axis(PhysicalAxisMap::piece_of(Dimension(0), 0))
            .axis(PhysicalAxisMap::piece_of(Dimension(1), 0))
            .axis(PhysicalAxisMap::piece_of(Dimension(0), 1))
            .axis(PhysicalAxisMap::piece_of(Dimension(1), 1))
            .build()
            .positional();
        let physical = vec![2, 3, 5, 7];
        let strides = vec![100, 20, 4, 1];
        assert_eq!(
            dotted_grouped::harness::<TestRuntime>(projection, physical.clone(), strides.clone()),
            dotted::harness::<TestRuntime>(physical, strides),
        );
    }

    fn layout_with_carriers(
        scope: &Scope,
        extents: &[Option<u32>],
        strides: &[u32],
    ) -> BufferLayoutExpand {
        use crate::layout::projection::axis_map::PhysicalAxisMap;
        use cubecl::prelude::NativeExpand;

        let mut builder = Projection::axes();
        for piece in 0..extents.len() {
            builder = builder.axis(PhysicalAxisMap::piece_of(Dimension(0), piece));
        }
        let projection = builder.build().positional();
        let mut physical_shape = Coords::__expand_new(scope);
        for &extent in extents {
            let value: NativeExpand<u32> = match extent {
                Some(v) => v.into_expand(scope),
                None => 0u32.into_expand(scope).create_mut_place(scope),
            };
            physical_shape.__expand_push_method(scope, value);
        }
        let mut physical_strides = Coords::__expand_new(scope);
        for &stride in strides {
            physical_strides.__expand_push_method(scope, stride.into_expand(scope));
        }
        BufferLayoutExpand {
            physical_shape,
            physical_strides,
            projection,
            rows: RowArrangement::InOrder,
            order: StageOrder::AsSource,
            paging: ComptimeOptionExpand::None,
        }
    }

    #[test]
    fn stepping_carrier_skips_trailing_unit_extent_carriers() {
        let scope = crate::test_scope::test_scope();
        let layout = layout_with_carriers(
            &scope,
            &[Some(8), Some(2), Some(1), Some(1)],
            &[32, 1, 1, 0],
        );
        assert_eq!(
            layout.__expand_stepping_carrier_method(&scope, Dimension(0)),
            1
        );
    }

    #[test]
    fn stepping_carrier_keeps_runtime_extent_carrier() {
        let scope = crate::test_scope::test_scope();
        let layout = layout_with_carriers(&scope, &[Some(8), None, Some(1)], &[32, 1, 0]);
        assert_eq!(
            layout.__expand_stepping_carrier_method(&scope, Dimension(0)),
            1
        );
    }

    #[test]
    fn stepping_carrier_falls_back_to_innermost_when_every_carrier_is_unit() {
        let scope = crate::test_scope::test_scope();
        let layout = layout_with_carriers(&scope, &[Some(1), Some(1)], &[1, 0]);
        assert_eq!(
            layout.__expand_stepping_carrier_method(&scope, Dimension(0)),
            1
        );
    }
}
