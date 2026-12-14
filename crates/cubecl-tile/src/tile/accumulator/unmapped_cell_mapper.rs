//! The [`CellMapper`] of a drain that has none.

use cubecl::prelude::*;

use crate::space::coords::Coords;
use crate::tile::accumulator::cell_mapper::{CellMapper, CellMapperExpand};

/// Types a plain drain's `ComptimeOption::None`, so it is never called.
#[derive(CubeType, Clone)]
pub struct UnmappedCellMapper;

#[cube]
impl CellMapper for UnmappedCellMapper {
    fn map<W: Size>(&self, _at: &Coords<u32>, sum: Vector<f32, W>) -> Vector<f32, W> {
        sum
    }
}
