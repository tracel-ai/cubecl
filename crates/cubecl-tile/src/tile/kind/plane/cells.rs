//! How a plane's units reach the cells of a sum: in turns over a plane's cells ([`plane_turns`]),
//! written through a memory window's own write ([`cell_sink`]), and written out of the registers
//! that hold them as lines of their destination ([`CellLines`], [`store_cells`]).

use cubecl::cmma::{MatrixIdent, MatrixLayout, MmaDefinition};
use cubecl::ir::ElementPositions;
use cubecl::prelude::*;

use super::mma::widths::NA;
use crate::space::base::Space;
use crate::space::matrix::MatrixDimensions;
use crate::tile::kind::memory::base::Memory;
use crate::tile::kind::memory::view::matrix::MatrixViewMut;

/// This unit's first cell, and the cells between two of its turns, when a plane's units take a
/// sum's cells in turns, a cell each per turn: walked as `range_stepped(first, cells, stride)`.
///
/// # Guarantees
///
/// - Across a plane's units, that walk hands every cell below `cells` to exactly one unit, once,
///   for any plane width.
#[cube]
pub fn plane_turns() -> (usize, usize) {
    (UNIT_POS_PLANE as usize, PLANE_DIM as usize)
}

/// The sink a sum's cells are written into `mem` through, by its own write, which replaces them
/// or adds into them: each run of `W` cells at its row and line of the matrix `space`'s edges
/// make, its innermost dimension the columns and the last one above it longer than one cell the
/// rows, as the fragment's store intrinsic addresses them.
///
/// # Guarantees
///
/// - The sink addresses `mem`'s window as the accumulator's rows and columns, whatever order
///   `space` lists the window's dimensions in past its trailing ones, and whatever one-wide
///   dimensions it lists between them.
#[cube]
pub fn cell_sink<'a, Out: Numeric, W: Size>(
    mem: &'a mut Memory,
    #[comptime] space: &'a Space,
) -> MatrixViewMut<'a, Vector<Out, W>> {
    mem.matrix_mut::<Out, W>(0usize, comptime!(MatrixDimensions::edges(space)), space)
}

/// How a plane's units write the cells of a sum they hold as lines of `width` cells along the
/// rows of their destination: each unit `width` of its cells a line, as it holds them, or after a
/// regroup across units in registers that hands each unit whole lines ([`LineHolders`]).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct CellLines {
    /// Cells a line holds, a power of two.
    pub width: usize,
    /// The units that hold a line between them as the sum lies.
    pub holders: LineHolders,
}

/// The units that hold a line of a sum between them as it lies, and so how they regroup it before
/// each writes whole lines ([`CellLines`]), `width` being the line's cells and `elems` a unit's.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum LineHolders {
    /// Every unit holds its cells `width * b..width * (b + 1)` in order along one row, the first
    /// at a column `width` divides: it writes them as they lie.
    One,
    /// The unit `p` of each group of `width` neighbouring units starting at a unit `width`
    /// divides holds, at cell `e` of each block `width * b..width * (b + 1)`, the cell `p` columns
    /// past the one the group's first unit holds there, on the same row; that first column is one
    /// `width` divides. A transpose of each block across the group hands each unit whole lines.
    Neighbours,
    /// Each unit `u` of the plane's first half and the unit half a plane past it hold one row's
    /// `2 * elems` columns from one `2 * elems` divides, every other column each: the first
    /// unit's cell `i` is the row's column `2i` past it, its partner's column `2i + 1`. An
    /// exchange of half their cells hands the first unit the row's first `elems` columns and its
    /// partner the rest, each in order.
    Halves,
}

impl CellLines {
    /// How `lanes` units each holding `elems` cells where `positions` places them write them as
    /// lines `width` cells wide along the rows of a destination that lays the sum out as
    /// `layout`. `None` where no [`LineHolders`] holds such a line, and for an
    /// [`Undefined`](MatrixLayout::Undefined) layout, which names no row.
    pub fn of(
        positions: &ElementPositions,
        lanes: usize,
        elems: usize,
        layout: MatrixLayout,
        width: usize,
    ) -> Option<Self> {
        let fits =
            width.is_power_of_two() && elems.is_multiple_of(width) && lanes.is_multiple_of(width);
        if !fits || layout == MatrixLayout::Undefined {
            return None;
        }
        line_holders(positions, lanes, elems, layout, width).map(|holders| Self { width, holders })
    }

    /// The widest line [`of`](Self::of) accepts for `lanes` units each holding `elems` cells
    /// where `positions` places them, along the rows of a destination laid out as `layout`: one
    /// cell where it accepts none wider.
    ///
    /// # Guarantees
    ///
    /// - `of` accepts every power of two up to the width returned, so a destination bound at any
    ///   width that divides it is written out of registers.
    pub fn widest(
        positions: &ElementPositions,
        lanes: usize,
        elems: usize,
        layout: MatrixLayout,
    ) -> usize {
        let accepted = |width: &usize| Self::of(positions, lanes, elems, layout, *width).is_some();
        core::iter::successors(Some(1usize), |width| width.checked_mul(2))
            .take_while(|width| *width <= elems.max(1))
            .take_while(accepted)
            .last()
            .unwrap_or(1)
    }
}

/// The units that hold a line `width` cells wide between them, as [`CellLines::of`] reads
/// `positions`, from the first [`LineHolders`] that holds: `None` where none does.
fn line_holders(
    positions: &ElementPositions,
    lanes: usize,
    elems: usize,
    layout: MatrixLayout,
    width: usize,
) -> Option<LineHolders> {
    let holds = |holders: &LineHolders| match holders {
        LineHolders::One => holds_whole_lines(positions, lanes, elems, layout, width),
        LineHolders::Neighbours => holds_shared_lines(positions, lanes, elems, layout, width),
        LineHolders::Halves => holds_rows_across_halves(positions, lanes, elems, layout),
    };
    [
        LineHolders::One,
        LineHolders::Neighbours,
        LineHolders::Halves,
    ]
    .into_iter()
    .find(holds)
}

/// Whether each unit holds every line `width` cells wide of its cells whole, as it lies.
fn holds_whole_lines(
    positions: &ElementPositions,
    lanes: usize,
    elems: usize,
    layout: MatrixLayout,
    width: usize,
) -> bool {
    let laid = |lane: usize, nth: usize| laid_position(positions.of_nth(lane, nth), layout);
    (0..lanes).all(|lane| {
        (0..elems).step_by(width).all(|first| {
            let (row, col) = laid(lane, first);
            col.is_multiple_of(width) && (0..width).all(|e| laid(lane, first + e) == (row, col + e))
        })
    })
}

/// Whether `width` neighbouring units each hold one cell of every line `width` cells wide.
fn holds_shared_lines(
    positions: &ElementPositions,
    lanes: usize,
    elems: usize,
    layout: MatrixLayout,
    width: usize,
) -> bool {
    let laid = |lane: usize, nth: usize| laid_position(positions.of_nth(lane, nth), layout);
    (0..lanes).step_by(width).all(|lane| {
        (0..elems).step_by(width).all(|first| {
            let col = laid(lane, first).1;
            col.is_multiple_of(width)
                && (0..width).all(|e| {
                    let row = laid(lane, first + e).0;
                    (0..width).all(|p| laid(lane + p, first + e) == (row, col + p))
                })
        })
    })
}

/// Whether each unit of the plane's first half and the unit half a plane past it hold one row's
/// columns every other column each, as [`LineHolders::Halves`] says.
fn holds_rows_across_halves(
    positions: &ElementPositions,
    lanes: usize,
    elems: usize,
    layout: MatrixLayout,
) -> bool {
    let laid = |lane: usize, nth: usize| laid_position(positions.of_nth(lane, nth), layout);
    let half = lanes / 2;
    lanes.is_multiple_of(2)
        && (0..half).all(|lane| {
            let (row, first) = laid(lane, 0);
            first.is_multiple_of(2 * elems)
                && (0..elems).all(|i| {
                    laid(lane, i) == (row, first + 2 * i)
                        && laid(lane + half, i) == (row, first + 2 * i + 1)
                })
        })
}

/// `(row, col)` of a sum as a destination laid out as `layout` holds it.
///
/// # Assumptions
///
/// - `layout` is row- or col-major.
fn laid_position((row, col): (usize, usize), layout: MatrixLayout) -> (usize, usize) {
    match layout {
        MatrixLayout::RowMajor => (row, col),
        MatrixLayout::ColMajor => (col, row),
        MatrixLayout::Undefined => unreachable!("CellLines: a sum should be row- or col-major"),
    }
}

/// The cell an instruction names at `(row, col)` where a sum laid out as `layout` holds it.
#[cube]
pub fn laid_out(row: u32, col: u32, #[comptime] layout: MatrixLayout) -> (u32, u32) {
    match layout {
        MatrixLayout::RowMajor => (row, col),
        MatrixLayout::ColMajor => (col, row),
        MatrixLayout::Undefined => panic!("mma: a sum is laid out row- or col-major"),
    }
}

/// Each unit's accumulator cells of `def`, held in `fragment` in the order
/// [`MmaDefinition::position_of_nth`] numbers them, written through `mem`'s own write
/// ([`cell_sink`]) a line of `mem`'s width at a time, so a destination that replaces, adds or
/// masks its cells takes each once. Where no unit holds a line, the units that hold it first
/// regroup it among them in registers ([`CellLines`]).
///
/// # Assumptions
///
/// - Every unit of the plane runs it, on the same path: the regroup reads every unit's cells.
///
/// # Guarantees
///
/// - Each cell is cast to `Out` and written once.
/// - It touches no shared memory and meets no barrier.
///
/// # Panics
///
/// - At expansion, where [`CellLines::of`] refuses `mem`'s width for the sum.
#[cube]
pub fn store_cells<T: Numeric, Out: Numeric, A: Numeric, B: Numeric, CD: Numeric>(
    mem: &mut Memory,
    fragment: &Array<Vector<T, NA>>,
    def: &MmaDefinition<A, B, CD>,
    #[comptime] layout: MatrixLayout,
    #[comptime] space: &Space,
) {
    let width = comptime!(mem.store().vector_size());
    let lanes = comptime::target_properties()
        .comptime()
        .mma
        .const_plane_lane_count;
    let elems = def.elems_per_lane(MatrixIdent::Accumulator);
    let run = def.vector_size(MatrixIdent::Accumulator);
    let positions = def.element_positions(MatrixIdent::Accumulator);
    let lines = comptime!(
        positions
            .and_then(|positions| CellLines::of(&positions, lanes as usize, elems, layout, width))
            .unwrap_or_else(|| panic!(
                "store_cells: a sum should drain out of its units' registers only where its \
                 units, alone or {width} together, hold lines {width} cells wide along its rows"
            ))
    );
    let mut cells = Array::<T>::new(elems);
    #[unroll]
    for i in 0..comptime!(elems / run) {
        #[unroll]
        for e in 0..run {
            cells[i * run + e] = fragment[i].extract(e);
        }
    }
    let (first_holder, place) = line_group(lines, lanes);
    let size!(W) = width;
    let may_start_below = comptime!(mem.projection().may_underflow());
    let mut sink = cell_sink::<Out, W>(mem, space);
    // A window whose first cell lies past the problem's edge has no cell inside it, as an edge
    // bounds every cell after it: the plane skips it whole, together, since the window is the
    // plane's own. One that may start below its destination has cells inside it past the first.
    let first = (0u32.runtime(), 0u32.runtime());
    let one = (1u32.runtime(), 1u32.runtime());
    if may_start_below || sink.block_in_bounds(first, one) {
        write_lines::<T, Out, A, B, CD, W>(
            &mut sink,
            &mut cells,
            def,
            first_holder,
            place,
            elems,
            lines,
            layout,
        );
    }
}

/// This unit's group of units that hold a line between them ([`LineHolders`]), in a plane of
/// `lanes` units: the group's first unit, and this unit's place in the group.
#[cube]
fn line_group(#[comptime] lines: CellLines, #[comptime] lanes: u32) -> (u32, u32) {
    match lines.holders {
        LineHolders::One => (UNIT_POS_PLANE, 0u32.runtime()),
        LineHolders::Neighbours => {
            let width = comptime!(lines.width as u32);
            (UNIT_POS_PLANE / width * width, UNIT_POS_PLANE % width)
        }
        LineHolders::Halves => {
            let half = lanes / 2;
            (UNIT_POS_PLANE % half, UNIT_POS_PLANE / half)
        }
    }
}

/// The lines of [`store_cells`]'s window: `cells`, regrouped among the units that hold each line,
/// written a line of `lines.width` at a time, this unit `place` in its group led by unit
/// `first_holder`.
#[cube]
fn write_lines<T: Numeric, Out: Numeric, A: Numeric, B: Numeric, CD: Numeric, W: Size>(
    sink: &mut MatrixViewMut<'_, Vector<Out, W>>,
    cells: &mut Array<T>,
    def: &MmaDefinition<A, B, CD>,
    first_holder: u32,
    place: u32,
    #[comptime] elems: usize,
    #[comptime] lines: CellLines,
    #[comptime] layout: MatrixLayout,
) {
    let width = lines.width;
    regroup_lines::<T>(cells, elems, lines, place);
    #[unroll]
    for line in 0..elems / width {
        let (row, col) = line_start(def, first_holder, place, elems, lines, line, layout);
        let mut value = Vector::<Out, W>::empty();
        #[unroll]
        for e in 0..width {
            value.insert(e, Out::cast_from(cells[line * width + e]));
        }
        sink.write((row, col / comptime!(width as u32)), value);
    }
}

/// The row and column of the destination where this unit's `line` starts once regrouped
/// ([`regroup_lines`]), this unit `place` in its group led by unit `first_holder`.
#[cube]
fn line_start<A: Numeric, B: Numeric, CD: Numeric>(
    def: &MmaDefinition<A, B, CD>,
    first_holder: u32,
    place: u32,
    #[comptime] elems: usize,
    #[comptime] lines: CellLines,
    #[comptime] line: usize,
    #[comptime] layout: MatrixLayout,
) -> (u32, u32) {
    let width = lines.width;
    match lines.holders {
        // The line starts where the group's first unit holds the block's cell this unit took.
        LineHolders::One | LineHolders::Neighbours => {
            let (row, col) = def.position_of_nth(
                first_holder,
                comptime!((line * width) as u32) + place,
                MatrixIdent::Accumulator,
            );
            laid_out(row, col, layout)
        }
        // The group's row starts at the first unit's first cell; this unit holds its `place`th
        // run of `elems` columns.
        LineHolders::Halves => {
            let (row, col) = def.position_of_nth(first_holder, 0u32, MatrixIdent::Accumulator);
            let (row, first) = laid_out(row, col, layout);
            (
                row,
                first + place * comptime!(elems as u32) + comptime!((line * width) as u32),
            )
        }
    }
}

/// `cells` regrouped among the units that hold each line of `lines` ([`LineHolders`]), so this
/// unit, `place` in its group, holds whole lines.
#[cube]
fn regroup_lines<T: Numeric>(
    cells: &mut Array<T>,
    #[comptime] elems: usize,
    #[comptime] lines: CellLines,
    place: u32,
) {
    match lines.holders {
        LineHolders::One => {}
        LineHolders::Neighbours => regroup_cells::<T>(cells, elems, lines.width),
        LineHolders::Halves => regroup_across_halves::<T>(cells, elems, place),
    }
}

/// Exchanges half of `cells` with the unit half a plane away, in registers, as
/// [`LineHolders::Halves`] says: afterwards the first half's unit holds its row's first `elems`
/// columns and its partner the rest, each in order. Each unit sends the cells of the other's
/// columns through a plane shuffle and keeps the ones it gets between its own.
#[cube]
fn regroup_across_halves<T: Numeric>(cells: &mut Array<T>, #[comptime] elems: usize, place: u32) {
    let lanes = comptime::target_properties()
        .comptime()
        .mma
        .const_plane_lane_count;
    let half = lanes / 2;
    let second = place == 1;
    let pairs = elems / 2;
    let mut regrouped = Array::<T>::new(elems);
    #[unroll]
    for m in 0..pairs {
        // The first unit's cell `pairs + m` is column `2 · pairs + 2m`, its partner's cell `m`
        // column `2m + 1`: each is the other's.
        let sent = select(second, cells[m], cells[pairs + m]);
        let got = plane_shuffle_xor(sent, half);
        regrouped[2 * m] = select(second, got, cells[m]);
        regrouped[2 * m + 1] = select(second, cells[pairs + m], got);
    }
    #[unroll]
    for e in 0..elems {
        cells[e] = regrouped[e];
    }
}

/// Transposes each block of `holders` cells among each `holders` neighbouring units of the
/// plane, in registers: afterwards unit `p` of a group holds, at cell `e` of a block, what unit
/// `e` held at its cell `p`. A butterfly: each step swaps half a block's cells with the unit
/// whose place differs in one bit, through a plane shuffle, with no shared memory and no barrier.
#[cube]
fn regroup_cells<T: Numeric>(
    cells: &mut Array<T>,
    #[comptime] elems: usize,
    #[comptime] holders: usize,
) {
    #[unroll]
    for bit in 0..comptime!(holders.trailing_zeros() as usize) {
        let mask = 1usize << bit;
        let upper = (UNIT_POS_PLANE / comptime!(mask as u32)) % 2 == 1;
        #[unroll]
        for pair in 0..elems / 2 {
            let low = (pair / mask) * 2 * mask + pair % mask;
            let high = low + mask;
            let sent = select(upper, cells[low], cells[high]);
            let got = plane_shuffle_xor(sent, comptime!(mask as u32));
            cells[low] = select(upper, got, cells[low]);
            cells[high] = select(upper, cells[high], got);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{CoordinatePart, ElemType, ElementIndex, FloatKind};
    use cubecl_ir::amd::{AmdMatrixCore, AmdMfma, AmdWmma};

    const F32: ElemType = ElemType::Float(FloatKind::F32);

    /// Where a matrix core's lanes hold a sum, how many lanes there are, and the cells each holds.
    type Held = (ElementPositions, usize, usize);

    /// Where `core`'s lanes hold a `16 × 16` `f32` sum.
    fn held_by(core: AmdMatrixCore) -> Held {
        let mma = core.mma_properties();
        let positions = mma
            .element_positions_of(MatrixIdent::Accumulator, (16, 16, 16).into(), F32)
            .expect("an AMD matrix core should state its positions");
        let lanes = mma.const_plane_lane_count as usize;
        (positions, lanes, 16 * 16 / lanes)
    }

    fn rdna3() -> Held {
        held_by(AmdMatrixCore::Wmma(AmdWmma::Rdna3))
    }

    fn rdna4() -> Held {
        held_by(AmdMatrixCore::Wmma(AmdWmma::Rdna4))
    }

    fn cdna3() -> Held {
        held_by(AmdMatrixCore::Mfma(AmdMfma::Cdna3))
    }

    /// Lanes each holding a row's even columns, no lane holding its odd ones, which no lane or
    /// group of lanes holds as a line wider than one cell.
    fn scattered() -> Held {
        let lane = CoordinatePart::of(ElementIndex::Lane);
        let nth = CoordinatePart::of(ElementIndex::Nth);
        let positions = ElementPositions {
            row: vec![lane],
            col: vec![nth.spaced_by(2)],
        };
        (positions, 32, 8)
    }

    fn of(
        (positions, lanes, elems): &Held,
        layout: MatrixLayout,
        width: usize,
    ) -> Option<CellLines> {
        CellLines::of(positions, *lanes, *elems, layout, width)
    }

    fn widest((positions, lanes, elems): &Held, layout: MatrixLayout) -> usize {
        CellLines::widest(positions, *lanes, *elems, layout)
    }

    /// An RDNA4 lane holds eight cells of a row, and writes lines that split it as it holds it.
    #[test]
    fn a_lane_holding_a_run_writes_it_as_it_lies() {
        for width in [1, 2, 4, 8] {
            assert_eq!(
                of(&rdna4(), MatrixLayout::RowMajor, width),
                Some(CellLines {
                    width,
                    holders: LineHolders::One
                })
            );
        }
        assert_eq!(widest(&rdna4(), MatrixLayout::RowMajor), 8);
    }

    /// A CDNA lane holds one column of its rows, and an RDNA3 lane, which runs its instruction
    /// transposed, one row of its columns' parity: a line across them is regrouped among the
    /// `width` lanes that hold its cells.
    #[test]
    fn lanes_sharing_a_line_regroup_it_among_them() {
        let four = Some(CellLines {
            width: 4,
            holders: LineHolders::Neighbours,
        });
        assert_eq!(of(&rdna3(), MatrixLayout::ColMajor, 4), four);
        assert_eq!(widest(&rdna3(), MatrixLayout::ColMajor), 8);
        assert_eq!(of(&cdna3(), MatrixLayout::RowMajor, 4), four);
        assert_eq!(widest(&cdna3(), MatrixLayout::RowMajor), 4);
    }

    /// An RDNA3 row is split between two lanes half a plane apart, every other column each: they
    /// exchange half their cells and each writes lines of its half of the row.
    #[test]
    fn a_row_split_by_parity_is_regrouped_across_the_halves() {
        for width in [2, 4, 8] {
            assert_eq!(
                of(&rdna3(), MatrixLayout::RowMajor, width),
                Some(CellLines {
                    width,
                    holders: LineHolders::Halves
                })
            );
        }
        assert_eq!(widest(&rdna3(), MatrixLayout::RowMajor), 8);
    }

    /// A line wider than a lane's cells, or than the lanes that share its rows, is refused.
    #[test]
    fn a_line_no_lanes_hold_is_refused() {
        assert_eq!(of(&rdna3(), MatrixLayout::RowMajor, 16), None);
        assert_eq!(of(&rdna4(), MatrixLayout::RowMajor, 16), None);
        assert_eq!(of(&cdna3(), MatrixLayout::RowMajor, 8), None);
        assert_eq!(of(&scattered(), MatrixLayout::RowMajor, 2), None);
        assert_eq!(widest(&scattered(), MatrixLayout::RowMajor), 1);
    }

    /// Every power of two up to the widest line is accepted too, for both layouts of every
    /// lanes' positions, so a destination bound at any width dividing it drains from registers.
    #[test]
    fn widest_line_halves_stay_accepted() {
        for held in [rdna3(), rdna4(), cdna3(), scattered()] {
            for layout in [MatrixLayout::RowMajor, MatrixLayout::ColMajor] {
                let widest = widest(&held, layout);
                for width in (0..=widest.ilog2()).map(|bits| 1usize << bits) {
                    assert!(of(&held, layout, width).is_some(), "{layout:?} {width}");
                }
            }
        }
    }

    /// A layout that names no row has no line along one.
    #[test]
    fn cell_lines_refuse_an_undefined_layout() {
        for width in [1, 4] {
            assert_eq!(of(&rdna4(), MatrixLayout::Undefined, width), None);
        }
        assert_eq!(widest(&rdna4(), MatrixLayout::Undefined), 1);
    }

    /// A width that is not a power of two is no line the regroup builds.
    #[test]
    fn a_width_off_a_power_of_two_is_refused() {
        assert_eq!(of(&rdna4(), MatrixLayout::RowMajor, 3), None);
    }
}
