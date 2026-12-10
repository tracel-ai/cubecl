//! The tiles one instance takes at a level ([`LevelTiles`]).

use cubecl::prelude::*;

use crate::space::coords::Coords;

/// The tiles one instance takes at a level, along each dimension of its space: the first tile's
/// index, how many it walks and how far apart they lie.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct LevelTiles {
    /// How many tiles the instance walks along each dimension.
    pub counts: Coords<usize>,
    /// The index of the instance's first tile along each dimension.
    pub positions: Coords<usize>,
    /// How far apart the instance's tiles lie along each dimension.
    pub scales: Coords<usize>,
}
