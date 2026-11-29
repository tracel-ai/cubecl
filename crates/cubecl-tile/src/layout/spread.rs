//! A permutation of one dimension's coordinates that lays every box of it out in short runs, one
//! pitch apart: [`DimensionSpread`].

use crate::Dimension;

/// A permutation of one free dimension's coordinates that keeps each box of `box_coordinates`
/// one logical region and lays it out in the buffer as `run_count` runs of `run_coordinates`,
/// `pitch_coordinates` apart.
///
/// Writing a logical coordinate as `x = b·block + c·box + j·run + i`, with `c < pitch / run`,
/// `j < run_count` and `i < run`, the spread lays it at `b·block + j·pitch + c·run + i`: the digits
/// `c` and `j` swap. With a pitch of one memory channel granule, one box's runs land in
/// `run_count` consecutive granules, so its loads reach that many channels where a row stride
/// that is a multiple of the channel period would pin them all to one.
///
/// Every operand spanning the dimension that holds the caller's data takes the same spread, so a
/// Tile Program that combines no values along the dimension writes the same values to the same
/// cells.
///
/// # Assumptions
///
/// - `run_coordinates`, `run_count` and `pitch_coordinates` are powers of two, and
///   `run_coordinates ≤ pitch_coordinates`.
/// - `extent_coordinates` is a multiple of [`block_coordinates`](Self::block_coordinates).
///
/// # Guarantees
///
/// - The spread is a bijection of `[0, extent_coordinates)` onto itself.
/// - A window inside one box and one run reads consecutive cells.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DimensionSpread {
    /// The dimension whose coordinates are permuted.
    pub dimension: Dimension,
    /// The dimension's extent the spread was decided for.
    pub extent_coordinates: usize,
    /// How many consecutive coordinates one run holds.
    pub run_coordinates: usize,
    /// How many runs one box is laid out as.
    pub run_count: usize,
    /// How far apart two runs of one box lie.
    pub pitch_coordinates: usize,
}

impl DimensionSpread {
    /// How many coordinates one box spans: one cube's region along the dimension.
    pub fn box_coordinates(&self) -> usize {
        self.run_count * self.run_coordinates
    }

    /// How many coordinates the boxes that share one set of pitches span.
    pub fn block_coordinates(&self) -> usize {
        self.run_count * self.pitch_coordinates
    }

    /// The physical coordinate of logical coordinate `at`, on the host.
    pub fn physical_of_coordinate(&self, at: usize) -> usize {
        let run = self.run_coordinates;
        let pitch = self.pitch_coordinates;
        let block = self.block_coordinates();
        let within = at % block;
        let box_index = within / self.box_coordinates();
        let run_index = (within / run) % self.run_count;
        at - within + run_index * pitch + box_index * run + at % run
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const N: Dimension = Dimension(1);

    /// The map of `n = 4096` f16 on a 256 B granule: runs of 8, 8 runs a box, a pitch of 128.
    fn gfx1151_f16() -> DimensionSpread {
        DimensionSpread {
            dimension: N,
            extent_coordinates: 4096,
            run_coordinates: 8,
            run_count: 8,
            pitch_coordinates: 128,
        }
    }

    #[test]
    fn a_box_lays_its_runs_one_pitch_apart() {
        let spread = gfx1151_f16();
        let starts: Vec<usize> = (0..8).map(|j| spread.physical_of_coordinate(j * 8)).collect();
        assert_eq!(starts, vec![0, 128, 256, 384, 512, 640, 768, 896]);
        // The second box starts one run into the first pitch; the 17th starts the next block.
        assert_eq!(spread.physical_of_coordinate(64), 8);
        assert_eq!(spread.physical_of_coordinate(16 * 64), 1024);
    }

    #[test]
    fn the_spread_is_a_bijection() {
        let spread = gfx1151_f16();
        let mut seen = vec![false; 4096];
        for at in 0..4096 {
            let physical = spread.physical_of_coordinate(at);
            assert!(!seen[physical], "{at} lands on {physical}, already taken");
            seen[physical] = true;
        }
    }
}
