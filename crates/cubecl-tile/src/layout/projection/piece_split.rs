//! A buffer's coordinate split into the pieces it is stored as ([`PieceSplit`]).

use crate::algebra::constant::{Integer, IntegerExpand};
use crate::layout::projection::base::Projection;
use crate::space::coords::Coords;
use crate::space::dimension::Dimension;
use cubecl::prelude::*;

use cubecl_std::tensor::layout::{CoordsDyn, Layout, LayoutExpand};

/// The split of a buffer's coordinate into the pieces the buffer stores it as: a layout that only
/// addresses, and answers every position in its bounds, so a checked read through it checks only
/// what its caller and the buffer check.
///
/// Each logical coordinate carried by several physical axes is decomposed once from its finest
/// carrier to its coarsest, reusing each quotient for the next coarser piece so a dynamic piece
/// extent needs at most one division (and zero when the sole coarser piece has constant extent 1
/// or 2) with no dynamic remainder.
///
/// # Assumptions
///
/// - Every coordinate it is given lies in the buffer's coordinate box: the window views mask and
///   clamp it first, and the copy engines and the transposed store give it the lines of the
///   buffer's own box.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct PieceSplit {
    /// Logical extents of the buffer's coordinates, one per logical coordinate.
    shape: Coords<u32>,
    /// Physical extents of the buffer's axes, one per physical axis.
    physical_shape: Coords<u32>,
    /// Positional projection mapping each logical coordinate to its physical carriers (coarsest
    /// first, finest last).
    #[cube(comptime)]
    projection: Projection,
}

#[cube]
impl PieceSplit {
    pub fn new(
        shape: Coords<u32>,
        physical_shape: Coords<u32>,
        #[comptime] projection: Projection,
    ) -> Self {
        PieceSplit {
            shape,
            physical_shape,
            projection,
        }
    }
}

/// Comptime slot map assigning each carried physical axis its flat index in the finest-to-coarsest
/// decomposition order across all logical coordinates, `None` for broadcast axes.
fn carrier_slots(projection: &Projection) -> Vec<Option<usize>> {
    let mut slots = vec![None; projection.physical_rank()];
    let mut next = 0usize;
    for c in 0..projection.coordinate_rank() {
        let carriers = projection.carriers(Dimension(c as u8));
        for &pa in carriers.iter().rev() {
            slots[pa] = Some(next);
            next += 1;
        }
    }
    slots
}

#[cube]
impl Layout for PieceSplit {
    type Coordinates = CoordsDyn;
    type SourceCoordinates = CoordsDyn;

    fn to_source_pos(&self, pos: Self::Coordinates) -> Self::SourceCoordinates {
        let coord_rank = comptime!(self.projection.coordinate_rank());
        let phys_rank = comptime!(self.projection.physical_rank());
        let slots = comptime!(carrier_slots(&self.projection));
        let mut flat = Coords::<u32>::new();

        #[unroll]
        for c in 0..coord_rank {
            let carriers = comptime!(self.projection.carriers(Dimension(c as u8)));
            let count = comptime!(carriers.len());
            if comptime!(count == 1) {
                flat.push(pos[c]);
            } else if comptime!(count > 1) {
                let coarsest_pa = comptime!(carriers[0]);
                let coarsest_const = self.physical_shape.at(coarsest_pa).constant();
                let mut rems = Coords::<u32>::new();
                rems.push(pos[c]);
                #[unroll]
                for step in 0..comptime!(count - 1) {
                    let idx = comptime!(count - 1 - step);
                    let pa = comptime!(carriers[idx]);
                    let extent = self.physical_shape.at(pa);
                    let extent_const = extent.constant();
                    let rem = rems.at(step);
                    if comptime!(extent_const == Some(1)) {
                        flat.push(0u32.runtime());
                        rems.push(rem);
                    } else if comptime!(extent_const.is_some()) {
                        flat.push(rem.remainder(extent));
                        rems.push(rem.divided_by(extent));
                    } else if comptime!(idx == 1 && coarsest_const == Some(1)) {
                        // Only one coarsest slice exists, so every in-bounds coordinate fits in
                        // this dynamic axis with no division.
                        flat.push(rem);
                        rems.push(0u32.runtime());
                    } else if comptime!(idx == 1 && coarsest_const == Some(2)) {
                        // Two coarsest slices (e.g. paired column roles): `rem < 2 * extent`, so a
                        // single compare and subtract replaces both dynamic 32-bit `/` and `%`.
                        let over = rem >= extent;
                        flat.push(select(over, rem.minus(extent), rem));
                        rems.push(select(over, 1u32, 0u32));
                    } else {
                        let q = rem.divided_by(extent);
                        flat.push(rem.minus(q.times(extent)));
                        rems.push(q);
                    }
                }
                flat.push(rems.at(comptime!(count - 1)));
            }
        }

        let mut out = Coords::<u32>::new();
        #[allow(clippy::needless_range_loop)]
        #[unroll]
        for pa in 0..phys_rank {
            match comptime!(slots[pa]) {
                Some(slot) => out.push(flat.at(slot)),
                None => out.push(0u32.runtime()),
            }
        }
        out.to_dyn()
    }

    fn to_source_pos_checked(&self, pos: Self::Coordinates) -> (Self::SourceCoordinates, bool) {
        (self.to_source_pos(pos), true.runtime())
    }

    fn shape(&self) -> Self::Coordinates {
        self.shape.to_dyn()
    }

    fn is_in_bounds(&self, _pos: Self::Coordinates) -> bool {
        true.runtime()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::projection::axis_map::PhysicalAxisMap;
    use crate::layout::projection::carriers::logical_extent;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    /// Harness exercising `PieceSplit` on a 3-carrier paired layout `[roles (const), strips (dyn), tile (const)]`.
    #[cube(harness)]
    fn split_paired_3_carriers(
        coord: u32,
        strips: u32,
        #[comptime] roles: u32,
        #[comptime] tile: u32,
    ) -> (u32, u32, u32) {
        let projection = comptime!(
            Projection::axes()
                .axis(PhysicalAxisMap::piece_of(Dimension(0), 0))
                .axis(PhysicalAxisMap::piece_of(Dimension(0), 1))
                .axis(PhysicalAxisMap::piece_of(Dimension(0), 2))
                .build()
                .positional()
        );
        let mut physical_shape = Coords::<u32>::new();
        physical_shape.push(roles.runtime());
        physical_shape.push(strips);
        physical_shape.push(tile.runtime());
        let split = PieceSplit::new(
            logical_extent(&projection, &physical_shape),
            physical_shape,
            projection,
        );
        let mut pos = Coords::<u32>::new();
        pos.push(coord);
        let pieces = split.to_source_pos(pos.to_dyn());
        (pieces[0], pieces[1], pieces[2])
    }

    #[test]
    fn cascaded_piece_split_matches_divmod_across_roles_and_odd_dynamic_extents() {
        for (roles, strips, tile) in [(1u32, 13u32, 8u32), (2, 13, 8), (2, 1152, 8), (3, 7, 4)] {
            let total = roles * strips * tile;
            for coord in [0u32, 1, 7, 8, strips * tile - 1, strips * tile, total - 1]
                .into_iter()
                .filter(|&c| c < total)
            {
                let got =
                    split_paired_3_carriers::harness::<TestRuntime>(coord, strips, roles, tile);
                let want = (
                    coord / (strips * tile),
                    (coord / tile) % strips,
                    coord % tile,
                );
                assert_eq!(
                    got, want,
                    "roles={roles} strips={strips} tile={tile} coord={coord}"
                );
            }
        }
    }
}
