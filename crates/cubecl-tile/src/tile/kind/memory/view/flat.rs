//! The flat 1-D view over a [`Tile`]: [`FlatLayout`] and its masked [`FlatView`].

use crate::algebra::constant::{Integer, IntegerExpand};
use cubecl::prelude::*;

use cubecl_std::tensor::layout::{Coords1d, CoordsDyn, Layout, LayoutExpand};

use crate::space::coords::Coords;
use crate::tile::base::Tile;
use crate::tile::kind::memory::view::masked::Masked;
use crate::tile::kind::memory::view::masked_mut::MaskedMut;

/// A masked flat row-major scan over a [`Tile`].
pub type FlatView<'a, T> = Masked<'a, T, Coords1d>;
/// The mutable twin of [`FlatView`].
pub type FlatViewMut<'a, T> = MaskedMut<'a, T, Coords1d>;

/// Maps a flat row-major index to an N-D coordinate over `shape` ([`unravel`]).
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct FlatLayout {
    /// The extent the index unravels over, one per dimension, read by position.
    shape: Coords<u32>,
}

#[cube]
impl FlatLayout {
    pub fn new(shape: Coords<u32>) -> Self {
        FlatLayout { shape }
    }
}

#[cube]
impl Layout for FlatLayout {
    type Coordinates = Coords1d;
    type SourceCoordinates = CoordsDyn;

    fn to_source_pos(&self, pos: Self::Coordinates) -> Self::SourceCoordinates {
        self.shape.unravel(pos as u32).to_dyn()
    }

    fn to_source_pos_checked(&self, pos: Self::Coordinates) -> (Self::SourceCoordinates, bool) {
        (self.to_source_pos(pos), self.is_in_bounds(pos))
    }

    fn shape(&self) -> Self::Coordinates {
        let rank = self.shape.len();
        self.shape
            .product(comptime!((0..rank).collect::<Vec<_>>()))
            .cast::<usize>()
    }

    fn is_in_bounds(&self, pos: Self::Coordinates) -> bool {
        pos < self.shape()
    }
}

#[cube]
pub fn flat<T: Numeric, W: Size>(this: &Tile) -> FlatView<'_, Vector<T, W>> {
    let scaled = this.carried_scales().scaled();
    if comptime!(scaled) {
        panic!(
            "Tile::flat: these values carry scales a flat view would read without; take them \
             out (`Tile::factor`) and apply them where the values are summed, or decode them \
             (`Tile::decoded`)"
        )
    }
    let g = this.mem("flat");
    if comptime!(!g.store().packing().as_stored()) {
        panic!("Tile::flat: a packed tile unpacks under Tile::copy_from or Tile::decoded")
    }
    g.flat::<T, W>()
}
