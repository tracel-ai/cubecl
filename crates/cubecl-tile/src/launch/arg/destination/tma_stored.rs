//! The destination the TMA engine stores: [`TmaStored`].

use cubecl::prelude::*;

use crate::launch::arg::destination::{Destination, DestinationLaunch};
use crate::{Partitioning, Tile, TileTensor, TileTensorLaunch};

/// A [`Destination`] the TMA engine stores: the output is a tensor map, served as a tile a
/// shared-memory box is bulk-stored into ([`Tile::smem_box`], [`Tile::copy_from`]), a box at a
/// time, which the descriptor clips at the tensor's edge. Its width is the descriptor's cell, so
/// a launch binds it one element wide.
pub struct TmaStored;

#[cube]
impl Destination for TmaStored {
    type Arg<E: Numeric> = TileTensor<'static>;
    type Served<E: Numeric> = Tile;

    fn serve<E: Numeric, V: Size>(arg: &mut Self::Arg<E>, partitioning: &Partitioning) -> Tile {
        arg.tile_mut(partitioning)
    }
}

impl DestinationLaunch for TmaStored {
    type Operand = TileTensorLaunch;

    fn arg<E: Numeric>(operand: TileTensorLaunch) -> TileTensorLaunch {
        operand
    }
}
