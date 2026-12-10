//! One level's cut of one space ([`Step`]).

use super::{Level, Space};
use crate::Dimension;
use crate::algebra::constant::{Integer, IntegerExpand};
use crate::space::coords::Coords;
use cubecl::prelude::*;

/// One level's cut of one space: the tile coordinates a loop handed out, and the space.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct Step {
    /// The tile coordinates along each dimension of `space`.
    pub coords: Coords<u32>,
    #[cube(comptime)]
    pub space: Space,
    #[cube(comptime)]
    pub level: Level,
    /// Where `level` sits in the nest, outermost `0`.
    #[cube(comptime)]
    pub depth: usize,
}

#[cube]
impl Step {
    pub fn new(
        coords: Coords<u32>,
        #[comptime] space: Space,
        #[comptime] level: Level,
        #[comptime] depth: usize,
    ) -> Step {
        Step {
            coords,
            space,
            level,
            depth,
        }
    }

    /// The coordinate along `dimension`; `0` when the dimension is absent.
    pub fn coord(&self, #[comptime] dimension: Dimension) -> usize {
        if comptime!(self.space.contains(dimension)) {
            self.coords
                .at(comptime!(self.space.position(dimension)))
                .cast::<usize>()
        } else {
            0usize.runtime()
        }
    }
}
