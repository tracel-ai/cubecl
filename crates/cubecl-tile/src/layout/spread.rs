//! A permutation of one dimension's coordinates that lays every box of it out in short runs, one
//! pitch apart: [`DimensionSpread`].

use cubecl::ir::{HardwareProperties, MemoryInterleave};

use crate::SpreadRequest;
use crate::{
    Decline, Delivery, Dimension, Packing, Partitioning, Projection, Space, SpreadOperand,
};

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

    /// The spread the Lowering decides for a launch partitioned as `partitioning` over
    /// `concrete`, on a device of `hardware`, along `dimension`, whose `operands` the caller
    /// offers to take it: `None` where the device states no memory interleave, and wherever
    /// [`SpreadRequest::of`] or [`chosen`](Self::chosen) gives none.
    pub(crate) fn of_launch(
        hardware: &HardwareProperties,
        partitioning: &Partitioning,
        concrete: &Space,
        dimension: Dimension,
        operands: &[SpreadOperand<'_>],
    ) -> Option<DimensionSpread> {
        let interleave = hardware.memory_interleave?;
        let request = SpreadRequest::of(partitioning, concrete, dimension, operands)?;
        DimensionSpread::chosen(&interleave, &request)
    }

    /// The spread that lays each of `request`'s boxes over consecutive granules of `interleave`,
    /// one run a granule, or `None` where none buys anything or one cannot apply:
    ///
    /// 1. no operand camps: the rows of each reach every channel, or its box does;
    /// 2. some operand cannot take a spread: a copy engine moves it by tensor map, or its buffer
    ///    is stored in tiles;
    /// 3. one box of the widest element already reaches a period;
    /// 4. the longest stretch is no power of two, or outruns a granule of the narrowest element;
    /// 5. a box holds fewer than two runs;
    /// 6. the extent is not a whole number of blocks.
    pub(crate) fn chosen(
        interleave: &MemoryInterleave,
        request: &SpreadRequest<'_>,
    ) -> Option<DimensionSpread> {
        let dimension = request.dimension;
        let operands = request.operands;
        let box_coordinates = request.box_coordinates;
        let element_min = operands.iter().map(|o| o.element_bytes).min()?;
        let element_max = operands.iter().map(|o| o.element_bytes).max()?;
        let camps = |operand: &SpreadOperand<'_>| {
            let box_granules =
                (box_coordinates * operand.element_bytes).div_ceil(interleave.granule_bytes);
            operand.row_stride_bytes(dimension).is_some_and(|stride| {
                interleave.channels_reached_by_row_stride_bytes(stride) * box_granules
                    < interleave.channel_count
            })
        };
        if !operands.iter().any(camps) {
            return None;
        }
        let admits = |operand: &SpreadOperand<'_>| {
            operand.delivery != Delivery::Tma
                && !operand.geometry.tiling().is_tiled()
                && operand.dimensions.contains(&dimension)
        };
        if !operands.iter().all(admits)
            || box_coordinates * element_max >= interleave.period_bytes()
        {
            return None;
        }
        let run = operands.iter().map(|o| o.stretch_elements).max()?;
        let pitch_coordinates = interleave.granule_bytes / element_min;
        if !run.is_power_of_two() || run > pitch_coordinates || !box_coordinates.is_power_of_two() {
            return None;
        }
        let run_count =
            (box_coordinates / run).min(interleave.channel_count / (element_max / element_min));
        let block_coordinates = run_count * pitch_coordinates;
        if run_count < 2 || !request.extent_coordinates.is_multiple_of(block_coordinates) {
            return None;
        }
        Some(DimensionSpread {
            dimension,
            extent_coordinates: request.extent_coordinates,
            run_coordinates: box_coordinates / run_count,
            run_count,
            pitch_coordinates,
        })
    }

    /// `projection`, which an operand of `packing` stored as `stored` derived from its labels,
    /// with this spread applied, or the [`Decline`] saying why the operand cannot take it: a
    /// packed or storage-tiled operand, or one stated with its own projection.
    pub(crate) fn applied_to(
        &self,
        projection: Projection,
        packing: Packing,
        stored: cubecl::zspace::Tiling,
    ) -> Result<Projection, Decline> {
        match (packing, stored.is_tiled(), projection.is_direct()) {
            (Packing::Plain, false, true) => Ok(projection.spread_along(self)),
            (Packing::Plain, false, false) => Err(Decline::SpreadOfAStatedLayout),
            (Packing::Plain, true, _) => Err(Decline::SpreadStoredTiles),
            _ => Err(Decline::SpreadPackedValues),
        }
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

    use crate::Geometry;
    use cubecl::zspace::Tiling;

    const K: Dimension = Dimension(0);

    /// The interleave the gfx1151 measurements point at: 256 B granules over 16 channels.
    const GFX1151: MemoryInterleave = MemoryInterleave {
        granule_bytes: 256,
        channel_count: 16,
    };

    /// A row-major `k × n` operand of `element_bytes`-byte values read in 16-byte lines.
    fn operand(geometry: &Geometry, element_bytes: usize) -> SpreadOperand<'_> {
        SpreadOperand {
            geometry,
            dimensions: &[K, N],
            element_bytes,
            stretch_elements: 16 / element_bytes,
            delivery: Delivery::SyncPerUnit,
        }
    }

    fn request<'a>(operands: &'a [SpreadOperand<'a>], n: usize) -> SpreadRequest<'a> {
        SpreadRequest {
            dimension: N,
            extent_coordinates: n,
            box_coordinates: 64,
            operands,
        }
    }

    #[test]
    fn a_camping_f16_rhs_spreads_eight_runs_a_granule_apart() {
        let rhs = Geometry::row_major(&[4096, 4096]);
        let operands = [operand(&rhs, 2)];
        assert_eq!(
            DimensionSpread::chosen(&GFX1151, &request(&operands, 4096)),
            Some(gfx1151_f16())
        );
    }

    #[test]
    fn rows_that_reach_every_channel_spread_nothing() {
        let rhs = Geometry::new(&[(4096, 4096 + 32), (4096, 1)]);
        let operands = [operand(&rhs, 2)];
        assert_eq!(
            DimensionSpread::chosen(&GFX1151, &request(&operands, 4096)),
            None
        );
    }

    #[test]
    fn an_operand_a_tensor_map_moves_spreads_nothing() {
        let rhs = Geometry::row_major(&[4096, 4096]);
        let operands = [SpreadOperand {
            delivery: Delivery::Tma,
            ..operand(&rhs, 2)
        }];
        assert_eq!(
            DimensionSpread::chosen(&GFX1151, &request(&operands, 4096)),
            None
        );
    }

    #[test]
    fn a_box_that_reaches_a_period_spreads_nothing() {
        let rhs = Geometry::row_major(&[4096, 4096]);
        let operands = [operand(&rhs, 2)];
        let wide = SpreadRequest {
            box_coordinates: 2048,
            ..request(&operands, 4096)
        };
        assert_eq!(DimensionSpread::chosen(&GFX1151, &wide), None);
    }

    #[test]
    fn a_stretch_past_a_granule_spreads_nothing() {
        let rhs = Geometry::row_major(&[4096, 4096]);
        let operands = [SpreadOperand {
            stretch_elements: 256,
            ..operand(&rhs, 2)
        }];
        assert_eq!(
            DimensionSpread::chosen(&GFX1151, &request(&operands, 4096)),
            None
        );
    }

    #[test]
    fn a_wider_output_spaces_the_runs_by_the_narrower_element() {
        let rhs = Geometry::row_major(&[4096, 4096]);
        let out = Geometry::row_major(&[64, 4096]);
        let operands = [operand(&rhs, 2), operand(&out, 4)];
        let spread =
            DimensionSpread::chosen(&GFX1151, &request(&operands, 4096)).expect("the rhs camps");
        assert_eq!(spread.pitch_coordinates, 128);
        assert_eq!(spread.run_count, 8);
    }

    #[test]
    fn an_extent_off_the_block_spreads_nothing() {
        let rhs = Geometry::row_major(&[4096, 4096 + 512]);
        let operands = [operand(&rhs, 2)];
        assert_eq!(
            DimensionSpread::chosen(&GFX1151, &request(&operands, 4096 + 512)),
            None
        );
    }

    #[test]
    fn a_packed_operand_declines_the_spread() {
        let applied = gfx1151_f16().applied_to(
            Projection::direct(&[K, N]),
            Packing::Packed {
                field: crate::Field::Quant(cubecl::quant::scheme::QuantValue::Q4F),
            },
            Tiling::UNTILED,
        );
        assert_eq!(applied, Err(Decline::SpreadPackedValues));
    }

    #[test]
    fn a_stated_layout_declines_the_spread() {
        let stated = Projection::direct(&[K, N]).spread_along(&gfx1151_f16());
        let applied = gfx1151_f16().applied_to(stated, Packing::Plain, Tiling::UNTILED);
        assert_eq!(applied, Err(Decline::SpreadOfAStatedLayout));
    }

    #[test]
    fn a_box_lays_its_runs_one_pitch_apart() {
        let spread = gfx1151_f16();
        let starts: Vec<usize> = (0..8)
            .map(|j| spread.physical_of_coordinate(j * 8))
            .collect();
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
