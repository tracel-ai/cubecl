//! A served destination opened for one owner region: the [`OpenedDestination`].

use cubecl::prelude::*;

use crate::space::region::Region;
use crate::tile::base::{Tile, TileExpand};

/// A [`ServedDestination`](super::ServedDestination) opened for one owner region, from its first
/// output tile to its last.
///
/// # Assumptions
///
/// The owner calls [`consume`](Self::consume) once per finished output tile, in the order it
/// computes them, possibly in divergent control flow, then [`close`](Self::close) once, before
/// [`finish`](super::ServedDestination::finish), in the control flow of the level it was opened
/// at. A total (see [`consume`](Self::consume)) is consumed by every unit of the owner in uniform
/// control flow, and is valid only during the call, its memory being reused.
///
/// # Guarantees
///
/// Every implementation's `consume` uses no plane operation and no
/// synchronization unless the routine says otherwise.
#[cube]
pub trait OpenedDestination: CubeType {
    /// Consume the output tile at `at`.
    ///
    /// `sum` is a register sum, which may carry scales ([`Tile::scaled`]) that a draining reader
    /// applies and any other reader must, or a memory tile holding a finished total that
    /// partials were merged into. A total's units copy its lines together, so the call may
    /// synchronize the owner (a bulk store does), and it reads the total back only after
    /// synchronizing its owner: another unit may have written those lines. A destination that
    /// sends waits for
    /// [`close`](Self::close) or [`finish`](super::ServedDestination::finish).
    fn consume(&mut self, at: &Region, sum: &Tile);

    /// Close the destination after its owner's last [`consume`](Self::consume): a cube-level
    /// close may synchronize the cube.
    fn close(&mut self);
}

#[cube]
impl OpenedDestination for Tile {
    fn consume(&mut self, at: &Region, sum: &Tile) {
        sum.drained_into(&self.at(at));
    }

    fn close(&mut self) {}
}
