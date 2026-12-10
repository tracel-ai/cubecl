//! The tensor-core leaf: `acc += lhs · rhs` via `cmma::execute`, with non-fragment operands
//! loaded into transient `A`/`B` fragments.

use crate::algebra::constant::{Integer, IntegerExpand};
use crate::tile::accumulator::base::plane_windows;
use crate::tile::kind::base::TileKindExpand;
use crate::tile::kind::memory::base::Guard;
use crate::tile::kind::plane::base::PlaneTileExpand;
use cubecl::{
    cmma::{self, Matrix, MatrixIdent, MatrixLayout},
    prelude::*,
};

use crate::layout::row_arrangement::stage_order::StageOrder;
use crate::ops::matmul::instruction::Instruction;
use crate::ops::matmul::leaf::Side;
use crate::space::base::Space;
use crate::space::coords::Coords;
use crate::space::dimension::Dimension;
use crate::space::matrix::MatrixDimensions;
use crate::tile::base::Tile;
use crate::tile::kind::base::TileKind;
use crate::tile::kind::memory::base::{AddressSpace, Memory};
use crate::tile::kind::plane::base::PlaneTile;
use crate::tile::kind::plane::cmma::CmmaData;

/// [`CmmaData::mma`]: `this += lhs · rhs` through the tensor cores.
#[cube]
pub fn mma<A: Numeric, EL: Numeric, ER: Numeric>(
    this: &CmmaData,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] out: &Space,
) {
    let (a_order, b_order) = (lhs.stage_order(), rhs.stage_order());
    let a_read = comptime!(FragmentRead::new(
        Side::Lhs,
        &lhs.placement().space,
        out,
        a_order
    ));
    let b_read = comptime!(FragmentRead::new(
        Side::Rhs,
        &rhs.placement().space,
        out,
        b_order
    ));
    cmma::execute(
        &lhs.cmma_fragment::<EL>(MatrixIdent::A, a_read),
        &rhs.cmma_fragment::<ER>(MatrixIdent::B, b_read),
        &this.fragment::<A>(),
        &this.fragment::<A>(),
    );
}

#[cube]
pub fn cmma_fragment<E: Numeric>(
    this: &Tile,
    #[comptime] ident: MatrixIdent,
    #[comptime] read: FragmentRead,
) -> Matrix<E> {
    match &this.kind() {
        TileKind::PlaneTile(tile) => match tile {
            PlaneTile::Cmma(fragment) => held_fragment::<E>(this, fragment),
            PlaneTile::Mma(_) | PlaneTile::Registers(_) | PlaneTile::Wgmma(_) => {
                panic!("Tile::cmma_fragment: a held operand should be a cmma fragment")
            }
        },
        TileKind::Memory(_)
        | TileKind::PlanePartition(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => loaded_fragment::<E>(this, ident, read),
    }
}

/// The fragment this factor holds, which carries no scale.
#[cube]
fn held_fragment<E: Numeric>(this: &Tile, fragment: &CmmaData) -> Matrix<E> {
    this.refuse_factor("PlaneTile::Mma");
    fragment.fragment::<E>()
}

/// A new `ident` fragment holding this factor's window, loaded as `read` says.
#[cube]
fn loaded_fragment<E: Numeric>(
    this: &Tile,
    #[comptime] ident: MatrixIdent,
    #[comptime] read: FragmentRead,
) -> Matrix<E> {
    let mut fragment =
        unsafe { Matrix::<E>::uninitialized(ident, read.m, read.n, read.k, read.layout) };
    this.load(&mut fragment, read);
    fragment
}

/// How one factor of a tensor-core contraction is read into its fragment.
#[derive(Clone)]
pub struct FragmentRead {
    /// The fragment's edges.
    pub m: usize,
    pub n: usize,
    pub k: usize,
    /// The window's layout, read off its innermost physical dimension.
    pub layout: MatrixLayout,
    /// What this factor's scales are checked against.
    pub side: Side,
    pub out: Space,
    /// The order the window lays its dimensions down in.
    pub order: StageOrder,
}

impl FragmentRead {
    /// How the `side` factor spanning `own`, laid down in `order`, is read for a contraction into
    /// `out`, from it alone.
    pub fn new(side: Side, own: &Space, out: &Space, order: StageOrder) -> Self {
        let acc_dimensions = accumulator_dimensions(side, out, own);
        let m = acc_dimensions.rows(out);
        let n = acc_dimensions.cols(out);
        // A split contraction is one `k` edge.
        let k = own.shape().contracted_extent(out.shape());
        // Whether the window's innermost dimension is one of the output's, its rows for the lhs and
        // its columns for the rhs, or the contracted one: a window is read as it is laid out.
        let (trailing_kept, _) = innermost_run(own, out, order);
        // Row-major for an lhs whose trailing dimension is contracted and an rhs whose trailing
        // dimension is one of the output's.
        let layout = if (side == Side::Lhs) != trailing_kept {
            MatrixLayout::RowMajor
        } else {
            MatrixLayout::ColMajor
        };
        FragmentRead {
            m,
            n,
            k,
            layout,
            side,
            out: out.clone(),
            order,
        }
    }
}

/// Where `window`'s innermost run lies against `out`, the window laid down in `order`: whether
/// its innermost dimension is one of `out`'s, and the last dimension laid on the other side,
/// `None` where every dimension lies on the innermost's side.
fn innermost_run(window: &Space, out: &Space, order: StageOrder) -> (bool, Option<Dimension>) {
    match order {
        StageOrder::AsSource => innermost_run_in_space_order(window, out),
        StageOrder::AlongRun {
            dimension: moved, ..
        } => innermost_run_in_space_order(&laid_along(window, moved), out),
    }
}

/// [`innermost_run`] of a window laid down in its Space's order, its last dimension innermost.
fn innermost_run_in_space_order(window: &Space, out: &Space) -> (bool, Option<Dimension>) {
    let rank = window.rank();
    let kept = |p: usize| out.contains(window.dimension_at(p));
    let innermost = kept(rank - 1);
    let other_side = (0..rank).rev().find(|&p| kept(p) != innermost);
    (innermost, other_side.map(|p| window.dimension_at(p)))
}

/// How an `ident` fragment reads a window over `space` laid down in `order`, where that order is
/// not its Space's: the layout its lanes' runs of the contraction lie contiguous in, and the
/// position of the dimension its rows step along. `None` for a window in its Space's order, which
/// a fragment reads in the layout it was opened with.
pub fn laid_fragment_read(
    ident: MatrixIdent,
    space: &Space,
    order: StageOrder,
) -> Option<(MatrixLayout, usize)> {
    let StageOrder::AlongRun {
        dimension: moved, ..
    } = order
    else {
        return None;
    };
    let layout = match ident {
        MatrixIdent::A => MatrixLayout::RowMajor,
        MatrixIdent::B => MatrixLayout::ColMajor,
        MatrixIdent::Accumulator => return None,
    };
    let laid = laid_along(space, moved);
    let rows = laid.dimension_at(MatrixDimensions::edges(&laid).row_split);
    Some((layout, space.position(rows)))
}

/// `window`'s dimensions in the order a stage laid along `moved` lays them down: `moved` last.
fn laid_along(window: &Space, moved: Dimension) -> Space {
    let laid: Vec<Dimension> = window
        .dimensions()
        .filter(|&dimension| dimension != moved)
        .chain([moved])
        .collect();
    window.subspace(&laid)
}

/// Whether a factor reaches its fragment through its plane's landing rather than as it lies: a
/// scaled factor, one packed other than as stored, or one outside shared memory.
fn loads_through_landing(scaled: bool, as_stored: bool, shared: bool) -> bool {
    scaled || !as_stored || !shared
}

#[cube]
pub fn load<E: Numeric>(this: &Tile, frag: &mut Matrix<E>, #[comptime] read: FragmentRead) {
    let scaled = this.quantized();
    let packing = this.packing();
    let shared = this.is_shared();
    if comptime!(loads_through_landing(scaled, packing.as_stored(), shared)) {
        load_landed::<E>(this, frag, read.clone());
    } else {
        load_in_place::<E>(this, frag, read.clone());
    }
}

/// This factor read into `frag` through its plane's landing.
#[cube]
fn load_landed<E: Numeric>(this: &Tile, frag: &mut Matrix<E>, #[comptime] read: FragmentRead) {
    let landing = this.landed::<E>(read.side, &read.out);
    landing.load_into(frag, &read.out);
    // The landing is this region's until every unit's load has read it.
    sync_plane();
}

/// This factor's shared, plain window read into `frag` as it lies.
#[cube]
fn load_in_place<E: Numeric>(this: &Tile, frag: &mut Matrix<E>, #[comptime] read: FragmentRead) {
    // A row is every dimension past the last one on the other side of the output, which a
    // window of several dimensions a side holds as one run: its stride is that dimension's.
    let row = comptime!({
        let space = &this.placement().space;
        let (_, other_side) = innermost_run(space, &read.out, read.order);
        other_side.map_or(space.rank() - 2, |dimension| space.position(dimension))
    });
    match &this.kind() {
        TileKind::Memory(m) => cmma::load(frag, m.window_slice::<E>(), m.row_stride_at(row)),
        TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => {
            panic!("mma: an operand should reach a fragment from a memory window")
        }
    }
}

/// Whether `this` lands through the plane's shared-memory landing buffer for `instruction`.
#[cube]
pub(crate) fn needs_landing(
    this: &Tile,
    #[comptime] instruction: Instruction,
) -> comptime_type!(bool) {
    let scaled = this.quantized();
    let packing = this.packing();
    comptime!(instruction == Instruction::Cmma && (scaled || !packing.as_stored()))
}

#[cube]
pub fn landed_for<S: Numeric>(
    this: &Tile,
    #[comptime] side: Side,
    #[comptime] out: &Space,
    #[comptime] instruction: Instruction,
) -> Tile {
    let lands = needs_landing(this, instruction);
    if comptime!(lands) {
        this.landed::<S>(side, out)
    } else {
        this.clone()
    }
}

#[cube]
pub fn landed<S: Numeric>(this: &Tile, #[comptime] side: Side, #[comptime] out: &Space) -> Tile {
    let space = comptime!(this.placement().space.clone());
    let units = this.units();
    let planes = comptime!(plane_windows(&space, &this.placement().levels));
    let (stage, mut window) = Memory::landing::<S>(&space, units, planes);
    let landing = Tile::new::<S>(stage.kind().clone(), comptime!(this.placement().clone()));

    // A load is read whole, a tile of several dimensions included, and landed a run of its
    // finest dimension at a time, each run under the scale at its own coordinates.
    let load = this.vector_tile();
    let (sw, (finest, run)) = comptime!((load.values(), load.extents()[0]));
    let size!(SW) = sw;
    let size!(RUN) = run;
    let view = this.nd_packed::<S, SW>(comptime!(Guard::Checked));
    let acc_dimensions = comptime!(accumulator_dimensions(side, out, &space));
    let scales = this.reader(
        comptime!(MatrixDimensions::trailing(&space)),
        0usize,
        side,
        out.clone(),
        acc_dimensions,
    );
    let lines = comptime!(load.as_stated().load_count(&space) as u32).runtime();
    let rank = space.rank();
    let strides = comptime!(dense_strides(&space));
    let run_stride = comptime!(strides[space.position(finest)]);
    // Every unit joins every turn, so a scale read by shuffle has the whole plane; units past
    // the lines reread the last one and write nothing.
    #[allow(clippy::manual_div_ceil)]
    let turns = (lines + PLANE_DIM - 1) / PLANE_DIM;
    for turn in 0..turns {
        let mine = turn * PLANE_DIM + UNIT_POS_PLANE;
        let start = load.start(min(mine, lines - 1), &space);
        let held = view.read(load.index(&start, &space));
        #[unroll]
        for r in 0..(sw / run) {
            let offset = r * run;
            let mut at = Coords::<u32>::new();
            #[unroll]
            for p in 0..rank {
                at.push(
                    start.at(p)
                        + comptime!(
                            load.as_stated().offset_along(offset, space.dimension_at(p)) as u32
                        ),
                );
            }
            let mut values = Vector::<S, RUN>::empty();
            #[unroll]
            for v in 0..run {
                values.insert(v, held.extract(offset + v));
            }
            let landed = scales.apply_at::<S, RUN>(values, &at);
            if mine < lines {
                write_run::<S, RUN>(&mut window, landed, &at, strides.clone(), run, run_stride);
            }
        }
    }
    sync_plane();
    landing
}

/// The `run` values of `landed` written to `window` from the cell at `at`, `run_stride` apart.
#[cube]
fn write_run<S: Numeric, R: Size>(
    window: &mut Shared<[S]>,
    landed: Vector<S, R>,
    at: &Coords<u32>,
    #[comptime] strides: Vec<usize>,
    #[comptime] run: usize,
    #[comptime] run_stride: usize,
) {
    let base = offset_of(at, strides);
    #[unroll]
    for v in 0..run {
        window[base + v * run_stride] = landed.extract(v);
    }
}

#[cube]
pub fn load_into<E: Numeric>(this: &Tile, frag: &mut Matrix<E>, #[comptime] out: &Space) {
    let cols = comptime!(landed_cols(&this.placement().space, out) as u32);
    match &this.kind() {
        TileKind::Memory(m) => load_from_shared::<E>(m, frag, cols),
        TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => panic!("mma: a fragment loads from a shared window"),
    }
}

/// `frag` loaded from the shared window `m`, `cols` wide.
#[cube]
fn load_from_shared<E: Numeric>(m: &Memory, frag: &mut Matrix<E>, #[comptime] cols: u32) {
    comptime!(assert!(
        m.address() == AddressSpace::Shared,
        "mma: a fragment loads from a shared window"
    ));
    cmma::load(frag, m.window_slice::<E>(), cols)
}

/// The column count of a landed window's matrix: the trailing dimensions on the innermost
/// dimension's side of the contraction. A landing is laid down in its Space's order.
fn landed_cols(window: &Space, out: &Space) -> usize {
    let (_, other_side) = innermost_run(window, out, StageOrder::AsSource);
    let first = other_side.map_or(0, |dimension| window.position(dimension) + 1);
    (first..window.rank())
        .map(|p| window.extent_at(p))
        .product()
}

/// The accumulator's [`MatrixDimensions`] read off one factor alone.
///
/// A one-wide dimension goes with the columns from either side, so both factors agree on the
/// fragment's edges where only one of them holds it, or neither does.
fn accumulator_dimensions(side: Side, out: &Space, own: &Space) -> MatrixDimensions {
    let mut col_split = out.rank() - 1;
    let in_columns = |dimension: Dimension| {
        out.extent(dimension) == 1
            || match side {
                Side::Lhs => !own.contains(dimension),
                Side::Rhs => own.contains(dimension),
            }
    };
    while col_split > 1 && in_columns(out.dimension_at(col_split - 1)) {
        col_split -= 1;
    }
    MatrixDimensions {
        row_split: col_split - 1,
        col_split,
    }
}

/// Row-major scalar strides over a dense copy of `space`.
fn dense_strides(space: &Space) -> Vec<usize> {
    let rank = space.rank();
    let mut strides = vec![1; rank];
    for p in (0..rank - 1).rev() {
        let below = strides[p + 1] * space.extent_at(p + 1);
        strides[p] = below;
    }
    strides
}

#[cfg(test)]
mod tests {
    use super::*;

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);
    const K: Dimension = Dimension(2);

    fn out() -> Space {
        Space::new(&[(M, 16), (N, 16)])
    }

    /// A window whose innermost dimension is the contracted one reads its lhs row-major and its
    /// rhs column-major.
    #[test]
    fn a_window_contracted_innermost_reads_lhs_by_rows_and_rhs_by_columns() {
        let lhs = Space::new(&[(M, 16), (K, 16)]);
        let rhs = Space::new(&[(N, 16), (K, 16)]);
        let order = StageOrder::AsSource;
        let lhs_read = FragmentRead::new(Side::Lhs, &lhs, &out(), order);
        let rhs_read = FragmentRead::new(Side::Rhs, &rhs, &out(), order);
        assert_eq!(lhs_read.layout, MatrixLayout::RowMajor);
        assert_eq!(rhs_read.layout, MatrixLayout::ColMajor);
    }

    /// A window whose innermost dimension is one of the output's reads its lhs column-major and
    /// its rhs row-major.
    #[test]
    fn a_window_kept_innermost_reads_lhs_by_columns_and_rhs_by_rows() {
        let lhs = Space::new(&[(K, 16), (M, 16)]);
        let rhs = Space::new(&[(K, 16), (N, 16)]);
        let order = StageOrder::AsSource;
        let lhs_read = FragmentRead::new(Side::Lhs, &lhs, &out(), order);
        let rhs_read = FragmentRead::new(Side::Rhs, &rhs, &out(), order);
        assert_eq!(lhs_read.layout, MatrixLayout::ColMajor);
        assert_eq!(rhs_read.layout, MatrixLayout::RowMajor);
    }

    /// The run sharing the innermost dimension's side stops at the last dimension on the other
    /// side: a split column group is one run.
    #[test]
    fn the_innermost_run_stops_at_the_other_side() {
        let (n0, n1) = (Dimension(3), Dimension(4));
        let out = Space::new(&[(M, 16), (n0, 2), (n1, 8)]);
        let rhs = Space::new(&[(K, 16), (n0, 2), (n1, 8)]);
        assert_eq!(
            innermost_run(&rhs, &out, StageOrder::AsSource),
            (true, Some(K))
        );
        assert_eq!(landed_cols(&rhs, &out), 16);
    }

    /// A window lying wholly on one side has no dimension on the other, and its whole extent is
    /// one run.
    #[test]
    fn a_window_on_one_side_is_one_run() {
        let rhs = Space::new(&[(N, 4), (Dimension(3), 4)]);
        let out = Space::new(&[(M, 16), (N, 4), (Dimension(3), 4)]);
        assert_eq!(
            innermost_run(&rhs, &out, StageOrder::AsSource),
            (true, None)
        );
        assert_eq!(landed_cols(&rhs, &out), 16);
    }

    /// A stage laid along its run of `k` is read as its physical order lays it, whatever order its
    /// Space lists: a row-major rhs laid `k` innermost reads column-major, its rows stepping
    /// along `n`.
    #[test]
    fn fragment_read_takes_the_physical_order() {
        let rhs = Space::new(&[(K, 16), (N, 16)]);
        let order = StageOrder::AlongRun {
            dimension: K,
            run: 8,
        };
        let read = FragmentRead::new(Side::Rhs, &rhs, &out(), order);
        assert_eq!(read.layout, MatrixLayout::ColMajor);
        assert_eq!(innermost_run(&rhs, &out(), order), (false, Some(N)));
    }

    /// A fragment opened in its Space's order reads a window laid along `k` as the stage lays it:
    /// an rhs `[k, n]` column-major and an lhs `[k, m]` row-major, their rows stepping along the
    /// other dimension; a window in its Space's order as the fragment was opened.
    #[test]
    fn a_fragment_reads_a_window_laid_along_k_as_it_lies() {
        let order = StageOrder::AlongRun {
            dimension: K,
            run: 8,
        };
        let rhs = Space::new(&[(K, 16), (N, 16)]);
        assert_eq!(
            laid_fragment_read(MatrixIdent::B, &rhs, order),
            Some((MatrixLayout::ColMajor, 1))
        );
        let lhs = Space::new(&[(K, 16), (M, 16)]);
        assert_eq!(
            laid_fragment_read(MatrixIdent::A, &lhs, order),
            Some((MatrixLayout::RowMajor, 1))
        );
        assert_eq!(
            laid_fragment_read(MatrixIdent::B, &rhs, StageOrder::AsSource),
            None
        );
    }

    /// A scaled, repacked or global factor lands first; a plain shared one loads as it lies.
    #[test]
    fn only_a_plain_shared_factor_loads_as_it_lies() {
        assert!(!loads_through_landing(false, true, true));
        assert!(loads_through_landing(true, true, true));
        assert!(loads_through_landing(false, false, true));
        assert!(loads_through_landing(false, true, false));
    }
}

/// The scalar offset of `coords` under `strides`.
#[cube]
#[allow(clippy::needless_range_loop)]
fn offset_of(coords: &Coords<u32>, #[comptime] strides: Vec<usize>) -> usize {
    let n = coords.len();
    let mut offset = 0u32.runtime();
    #[unroll]
    for p in 0..n {
        offset = offset.plus(coords.at(p).times(comptime!(strides[p] as u32)));
    }
    offset as usize
}
