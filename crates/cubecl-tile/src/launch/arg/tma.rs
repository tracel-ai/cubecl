//! A TMA tensor map as an operand's values ([`TileTensorLaunch::tensor_map`]) and its in-kernel
//! layouts.

use cubecl::prelude::*;
use cubecl_std::tensor::{
    layout::{CoordsDyn, Layout, LayoutExpand, as_dyn::IntoDynLayout},
    view::launch::VirtualViewLayoutLaunch,
};

use crate::*;

/// The box a TMA descriptor moves: logical `(rows, cols)`, optional batch, and whether the
/// descriptor is transposed (column-major).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TmaBox {
    pub rows: u32,
    pub cols: u32,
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
    let axes = (shape.batch.unwrap_or(1), shape.rows, shape.cols);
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
                let mut value = pos[term.position] * term.scale;
                if term.modulus != 0 {
                    value %= term.modulus;
                }
                coordinate += value / term.divisor;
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
