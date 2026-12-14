//! What [`DimensionSlices::map`](crate::DimensionSlices::map) does to a finished sum's cells
//! ([`CellMapper`]).

use cubecl::prelude::*;

use crate::space::coords::Coords;

/// What [`DimensionSlices::map`](crate::DimensionSlices::map) does to each line of a finished sum,
/// as an epilogue fused before the drain.
///
/// # Assumptions
///
/// - [`map`](CellMapper::map)'s value is a function of `at` and `sum` alone.
/// - `map` is one unit's own computation, needing no other unit of its plane or cube.
/// - `map` reads in bounds at every cell of the tile, those the drain's window masks among them.
#[cube]
pub trait CellMapper: CubeType {
    /// The values to hold for `sum`, the line whose first cell lies at `at`: one coordinate per
    /// dimension of the tile's space, in its order, counted from the tile's origin.
    fn map<W: Size>(&self, at: &Coords<u32>, sum: Vector<f32, W>) -> Vector<f32, W>;
}
