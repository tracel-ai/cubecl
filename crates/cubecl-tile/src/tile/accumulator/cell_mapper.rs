//! What a drain does to a finished sum's values on their way out ([`CellMapper`]).

use cubecl::prelude::*;

use crate::space::coords::Coords;

/// What [`Tile::drained_mapped_into`](crate::Tile::drained_mapped_into) does to each line of a
/// finished sum before storing it.
///
/// # Assumptions
///
/// [`map`](CellMapper::map) runs on whichever units drain, so it issues no plane operation and no
/// synchronization.
#[cube]
pub trait CellMapper: CubeType {
    /// The values to store for `sum`, the line whose first cell lies at `at`: one coordinate per
    /// dimension of the sum's space, in its order, counted from the drained window's origin.
    fn map<W: Size>(&self, at: &Coords<u32>, sum: Vector<f32, W>) -> Vector<f32, W>;
}

/// The mapper of a plain drain, which stores each value as it was summed.
#[derive(CubeType, Clone)]
pub struct IdentityCellMapper;

#[cube]
impl CellMapper for IdentityCellMapper {
    fn map<W: Size>(&self, _at: &Coords<u32>, sum: Vector<f32, W>) -> Vector<f32, W> {
        sum
    }
}
