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
/// - `map` bounds-checks what it reads of another tensor at a cell: it is handed cells the
///   drain's window masks, which may lie past that tensor.
///
/// # Guarantees
///
/// - Every unit holding the sum hands `map` each of its lines once, masked cells included.
#[cube]
pub trait CellMapper: CubeType {
    /// The values to hold for `sum`, the line whose first cell lies at `at`: one coordinate per
    /// dimension of the sum's space, in its order, counted from the tile's origin, not the
    /// launch's: a mapper that needs the latter adds the region's origin itself.
    fn map<W: Size>(&self, at: &Coords<u32>, sum: Vector<f32, W>) -> Vector<f32, W>;
}
