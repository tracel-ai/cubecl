//! A [`Destination`](super::Destination) as a kernel holds it: the [`ServedDestination`].

use cubecl::prelude::*;

use super::opened::OpenedDestination;
use crate::space::region::Region;
use crate::tile::base::{Tile, TileExpand};

/// A [`Destination`](crate::launch::Destination) as served to a kernel, from the start of the kernel to
/// its end.
///
/// # Assumptions
///
/// The routine opens the destination once per owner region it chooses ([`open`](Self::open)),
/// before that region's first output tile, and every unit of every launched cube calls
/// [`finish`](Self::finish) once, after every [`close`](OpenedDestination::close) and its last use
/// of the tile, in uniform control flow, with no unit exited.
///
/// # Guarantees
///
/// Stores made through [`tile`](Self::tile) or an opened destination are issued by the time
/// [`finish`](Self::finish) returns; an implementation that needs them visible to other units
/// makes them so itself. A TMA store has then only been read out of shared memory: its global
/// writes are not known to be complete.
#[cube]
pub trait ServedDestination: CubeType {
    /// What an opened destination carries across the output tiles an owner region computes.
    type Opened: OpenedDestination;

    /// A tile over the routine's output space, holding no data: where the routine opens its
    /// accumulators. A storing destination's is where the output lies.
    fn tile(&self) -> Tile;

    /// Open the destination for the owner region `owner` (a unit, a plane or a cube). `sum` is
    /// laid out as every sum [`consume`](OpenedDestination::consume) will receive, which a state
    /// kept per slice follows.
    fn open(&self, owner: &Region, sum: &Tile) -> Self::Opened;

    /// Whether writing directly into [`tile`](Self::tile) is equivalent to streaming through
    /// [`open`](Self::open), [`consume`](OpenedDestination::consume), and
    /// [`close`](OpenedDestination::close): true for a plain storing [`Tile`], false for any
    /// transforming or stateful destination.
    fn writes_directly(&self) -> comptime_type!(bool) {
        comptime!(false)
    }

    /// End the kernel's use of the destination. An implementation may synchronize the cube and
    /// use plane operations here.
    fn finish(&self);
}

/// A tile is the destination of a store: it opens to itself, and each sum drains where it lies.
#[cube]
impl ServedDestination for Tile {
    type Opened = Tile;

    fn tile(&self) -> Tile {
        self.clone()
    }

    fn open(&self, _owner: &Region, _sum: &Tile) -> Tile {
        self.clone()
    }

    fn writes_directly(&self) -> comptime_type!(bool) {
        comptime!(true)
    }

    fn finish(&self) {}
}
