//! What a drain does to a finished sum's values on their way out ([`CellMapper`]).

use cubecl::prelude::*;

use crate::space::coords::Coords;

/// What [`Tile::drained_mapped_into`](crate::Tile::drained_mapped_into) does to each line of a
/// finished sum before storing it.
///
/// # Assumptions
///
/// - [`map`](CellMapper::map)'s value is a function of `at` and `sum` alone.
/// - `map` is one unit's own computation, needing no other unit of its plane or cube.
///
/// # Guarantees
///
/// - `map` is called only for a line the destination writes.
#[cube]
pub trait CellMapper: CubeType {
    /// The values to store for `sum`, the line whose first cell lies at `at`: one coordinate per
    /// dimension of the sum's space, in its order, counted from the drained window's origin.
    fn map<W: Size>(&self, at: &Coords<u32>, sum: Vector<f32, W>) -> Vector<f32, W>;
}

/// The mapper type of a drain that has none: it types that drain's `ComptimeOption::None` and is
/// never called.
pub type Unmapped = ();

/// The name `#[cube]` gives [`Unmapped`]'s expand type.
type UnmappedExpand = ();

#[cube]
impl CellMapper for Unmapped {
    fn map<W: Size>(&self, _at: &Coords<u32>, sum: Vector<f32, W>) -> Vector<f32, W> {
        sum
    }
}
