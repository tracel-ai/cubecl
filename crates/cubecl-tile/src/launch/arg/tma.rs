//! A TMA tensor map as an operand's values ([`TileTensorLaunch::tensor_map`]) and its in-kernel
//! layouts.

use cubecl::prelude::*;
use cubecl_std::tensor::{
    layout::{CoordsDyn, Layout, LayoutExpand, as_dyn::IntoDynLayout},
    view::launch::VirtualViewLayoutLaunch,
};

use crate::launch::arg::tensor::TileTensorLaunch;
use crate::layout::projection::base::Projection;
use crate::space::dimension::Dimension;
use crate::spec::base::TileSpec;

/// The box a TMA descriptor moves: its logical row and column counts, optional batch, and whether the
/// descriptor is transposed (column-major).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TmaBox {
    pub row_count: u32,
    pub col_count: u32,
    pub batch: Option<u32>,
    pub transposed: bool,
}

pub fn tensor_map(
    tensor_map: TensorMapArg<Tiled>,
    dimensions: &[Dimension],
    shape: TmaBox,
) -> TileTensorLaunch {
    let layout = dyn_layout(dimensions, shape);
    TileTensorLaunch::of_tensor_map(
        tensor_map,
        VirtualViewLayoutLaunch::new::<IntoDynLayout<TmaDynLayout>>(layout),
        TileSpec::direct(dimensions),
    )
}

/// The layout of a descriptor over `dimensions`.
fn dyn_layout(dimensions: &[Dimension], shape: TmaBox) -> TmaDynLayoutLaunch {
    let batched = match (dimensions.len(), shape.batch) {
        (2, None) => false,
        (3, Some(_)) => true,
        (r, batch) => panic!(
            "TileTensorLaunch::tensor_map: the descriptor is (batch, row, col); {r} dimensions with \
             batch {batch:?} is not a matrix nor a batched one"
        ),
    };
    let axes = (shape.batch.unwrap_or(1), shape.row_count, shape.col_count);
    TmaDynLayoutLaunch::new(axes, batched, shape.transposed)
}

pub fn tensor_map_folded(
    tensor_map: TensorMapArg<Tiled>,
    dimensions: &[Dimension],
    extents: &[u32],
    coordinates: TmaCoordinates,
) -> TileTensorLaunch {
    with_coordinates(
        tensor_map,
        TileSpec::direct(dimensions),
        extents,
        coordinates,
    )
}

pub fn tensor_map_with_coordinates_through(
    tensor_map: TensorMapArg<Tiled>,
    projection: Projection,
    extents: &[u32],
    coordinates: TmaCoordinates,
) -> TileTensorLaunch {
    assert!(
        projection.digit_dimensions().is_empty(),
        "TileTensorLaunch::tensor_map_with_coordinates_through: a flattened operand's window \
         covers every value of each digit, not the cells a tile reads, so it lands as no \
         descriptor box"
    );
    with_coordinates(tensor_map, TileSpec::new(projection), extents, coordinates)
}

/// The body both descriptors with coordinates share, over `spec`'s dimensions.
fn with_coordinates(
    tensor_map: TensorMapArg<Tiled>,
    spec: TileSpec,
    extents: &[u32],
    coordinates: TmaCoordinates,
) -> TileTensorLaunch {
    let dimensions = spec.projection().dimensions().to_vec();
    assert_eq!(
        extents.len(),
        dimensions.len(),
        "TileTensorLaunch::tensor_map_folded: one extent a dimension, {dimensions:?} against {extents:?}"
    );
    assert!(
        coordinates
            .axes
            .iter()
            .flatten()
            .all(|term| term.position < dimensions.len()),
        "TileTensorLaunch::tensor_map_folded: a term reads a position past {dimensions:?}"
    );
    let mut shape = SequenceArg::new();
    for &extent in extents {
        shape.push(extent);
    }
    let layout = TmaFoldedLayoutLaunch::new(shape, coordinates);
    TileTensorLaunch::of_tensor_map(
        tensor_map,
        VirtualViewLayoutLaunch::new::<IntoDynLayout<TmaFoldedLayout>>(layout),
        spec,
    )
}

/// One term of a descriptor coordinate: the position along the tile's `position`-th dimension,
/// times `scale`, modulo `modulus` where it is not zero, over `divisor`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TmaTerm {
    pub position: usize,
    pub scale: u32,
    pub modulus: u32,
    pub divisor: u32,
}

impl TmaTerm {
    /// The position along the `position`-th dimension as it is.
    pub fn dimension(position: usize) -> Self {
        Self {
            position,
            scale: 1,
            modulus: 0,
            divisor: 1,
        }
    }

    /// This term times `scale`.
    pub fn times(self, scale: u32) -> Self {
        Self { scale, ..self }
    }

    /// This term over `divisor`: a position the box's origin only ever takes at multiples of it.
    ///
    /// # Assumptions
    ///
    /// `divisor` is at least one.
    ///
    /// # Panics
    ///
    /// Where `divisor` is zero.
    pub fn over(self, divisor: u32) -> Self {
        assert!(divisor > 0, "TmaTerm::over: the divisor should not be zero");
        Self { divisor, ..self }
    }

    /// This term modulo `modulus`, before its divisor: the place of a box inside a stored tile a
    /// box covers part of.
    pub fn modulo(self, modulus: u32) -> Self {
        Self { modulus, ..self }
    }
}

/// How a tile's position lands in a descriptor: one sum of [`TmaTerm`]s a descriptor axis,
/// outermost first, the order the descriptor states its axes in.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct TmaCoordinates {
    /// The terms of each descriptor axis, outermost first: an Arrival Usage, each axis's terms
    /// summed in order.
    pub axes: Vec<Vec<TmaTerm>>,
}

/// In-kernel tensor-map layout landing a tile's position, over its own dimensions, in a descriptor
/// whose axes sum them ([`TmaCoordinates`]).
#[derive(CubeType, CubeLaunch, Clone)]
pub struct TmaFoldedLayout {
    /// The extent of each of the tile's dimensions.
    shape: CoordsDyn,
    #[cube(comptime)]
    coordinates: TmaCoordinates,
}

#[cube]
impl Layout for TmaFoldedLayout {
    type Coordinates = CoordsDyn;
    type SourceCoordinates = CoordsDyn;

    fn to_source_pos(&self, pos: Self::Coordinates) -> Self::SourceCoordinates {
        let coordinates = comptime!(self.coordinates.clone());
        let mut src = CoordsDyn::new();
        // Indexed: an unrolled loop walks a comptime list by its positions.
        #[allow(clippy::needless_range_loop)]
        #[unroll]
        for d in 0..coordinates.axes.len() {
            let terms = comptime!(coordinates.axes[d].clone());
            let mut coordinate = 0u32;
            #[allow(clippy::needless_range_loop)]
            #[unroll]
            for t in 0..terms.len() {
                let term = comptime!(terms[t]);
                coordinate +=
                    folded_term(pos[term.position], term.scale, term.modulus, term.divisor);
            }
            src.push(coordinate);
        }
        src
    }

    fn to_source_pos_checked(&self, pos: Self::Coordinates) -> (Self::SourceCoordinates, bool) {
        // TMA loads are clamped by the descriptor; no in-kernel bounds check.
        (self.to_source_pos(pos), true)
    }

    fn shape(&self) -> Self::Coordinates {
        self.shape.clone()
    }

    fn is_in_bounds(&self, _pos: Self::Coordinates) -> bool {
        true
    }
}

/// Where a box of a storage-tiled operand lands its values: the order the descriptor states the
/// operand in.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum TmaLanding {
    /// One storage tile a box, landing as the contiguous run it is stored as: the descriptor is
    /// the operand as stored, `[.., R/tr, C/tc, tr, tc]`.
    Tiles,
    /// Whole tiles along the rows, landing the box's rows one after another, each a run of its
    /// tiles' rows, as a row-major operand's box would land them: the descriptor is the operand as
    /// `[R/tr, tr, C/tc, tc]`, the tiles' rows nested inside the tiles' columns. Along the columns
    /// a box is whole tiles, or a part of one tile's run that divides it, starting where the box's
    /// own columns do.
    Rows,
}

/// In-kernel tensor-map layout aligning logical [`CoordsDyn`] to the descriptor's
/// `(batch, row, col)`.
#[derive(CubeType, CubeLaunch, Clone)]
pub struct TmaDynLayout {
    /// Logical `(batch, rows, cols)` of the operand.
    axes: (u32, u32, u32),
    #[cube(comptime)]
    batched: bool,
    #[cube(comptime)]
    transposed: bool,
}

#[cube]
impl Layout for TmaDynLayout {
    type Coordinates = CoordsDyn;
    type SourceCoordinates = CoordsDyn;

    fn to_source_pos(&self, pos: Self::Coordinates) -> Self::SourceCoordinates {
        let (batch, _rows, _cols) = self.axes;
        let mut src = CoordsDyn::new();
        if comptime!(self.batched) {
            // A unit-batch descriptor is a broadcast: always read batch 0.
            src.push(select(batch == 1, 0u32, pos[0]));
        } else {
            src.push(0u32);
        }
        let (first, second) = comptime!(descriptor_order(
            row_col_positions_after_batch(self.batched),
            self.transposed
        ));
        src.push(pos[first]);
        src.push(pos[second]);
        src
    }

    fn to_source_pos_checked(&self, pos: Self::Coordinates) -> (Self::SourceCoordinates, bool) {
        // TMA loads are clamped by the descriptor; no in-kernel bounds check.
        (self.to_source_pos(pos), true)
    }

    fn shape(&self) -> Self::Coordinates {
        let (batch, rows, cols) = self.axes;
        let mut s = CoordsDyn::new();
        if comptime!(self.batched) {
            s.push(batch);
        }
        s.push(rows);
        s.push(cols);
        s
    }

    fn is_in_bounds(&self, _pos: Self::Coordinates) -> bool {
        true
    }
}

/// The positions of a [`TmaDynLayout`]'s row and column coordinates, after a batch one where
/// `batched`.
fn row_col_positions_after_batch(batched: bool) -> (usize, usize) {
    if batched { (1, 2) } else { (0, 1) }
}

/// The row and column positions in the order a [`TmaDynLayout`]'s descriptor takes them: TMA
/// discards the last stride, so a col-major descriptor is `transposed`, and its coordinates are
/// swapped back.
fn descriptor_order((row, col): (usize, usize), transposed: bool) -> (usize, usize) {
    if transposed { (col, row) } else { (row, col) }
}

/// One [`TmaTerm`] of a descriptor coordinate at `position`: times `scale`, modulo `modulus`
/// where it is not zero, over `divisor`.
///
/// # Assumptions
///
/// `divisor` is at least one.
#[cube(harness)]
fn folded_term(
    position: u32,
    #[comptime] scale: u32,
    #[comptime] modulus: u32,
    #[comptime] divisor: u32,
) -> u32 {
    let value = position * scale;
    let wrapped = if modulus != 0 { value % modulus } else { value };
    wrapped / divisor
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);

    /// A term scales its position, wraps it into its modulus, then divides it.
    #[test]
    fn a_term_scales_wraps_then_divides() {
        assert_eq!(folded_term::harness::<TestRuntime>(7, 3, 8, 2), 2);
    }

    /// A term of no modulus does not wrap.
    #[test]
    fn a_term_of_no_modulus_does_not_wrap() {
        assert_eq!(folded_term::harness::<TestRuntime>(7, 3, 0, 2), 10);
    }

    /// A term over nothing would divide by zero.
    #[test]
    #[should_panic(expected = "TmaTerm::over: the divisor should not be zero")]
    fn a_term_over_zero_panics() {
        let _ = TmaTerm::dimension(0).over(0);
    }

    /// A descriptor reads a matrix of two dimensions or a batched one of three, nothing else.
    #[test]
    #[should_panic(expected = "is not a matrix nor a batched one")]
    fn a_descriptor_of_two_dimensions_and_a_batch_panics() {
        let _ = dyn_layout(
            &[M, N],
            TmaBox {
                row_count: 8,
                col_count: 8,
                batch: Some(2),
                transposed: false,
            },
        );
    }

    /// The row and column follow a batch coordinate where there is one.
    #[test]
    fn a_batched_descriptor_reads_its_row_and_column_after_the_batch() {
        assert_eq!(row_col_positions_after_batch(true), (1, 2));
    }

    /// An unbatched descriptor reads its row and column first.
    #[test]
    fn an_unbatched_descriptor_reads_its_row_and_column_first() {
        assert_eq!(row_col_positions_after_batch(false), (0, 1));
    }

    /// A transposed descriptor takes its column first.
    #[test]
    fn a_transposed_descriptor_takes_its_column_first() {
        assert_eq!(descriptor_order((0, 1), true), (1, 0));
    }

    /// A descriptor as it lies takes its row first.
    #[test]
    fn a_descriptor_as_it_lies_takes_its_row_first() {
        assert_eq!(descriptor_order((0, 1), false), (0, 1));
    }
}
