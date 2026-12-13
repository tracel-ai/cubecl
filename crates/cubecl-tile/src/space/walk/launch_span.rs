//! The tile of a level spanning the launch that a walk's plane or unit takes.

use cubecl::prelude::*;

use super::distribution::quotient_rounded_up;
use crate::algebra::constant::{Integer, IntegerExpand};
use crate::space::coords::Coords;
use crate::space::partition::compute_scope::ComputeScope;
use crate::space::partition::cube_axis::CubeAxis;
use crate::space::partition::cube_order::{CubeOrder, cube_positions};
use crate::space::partition::plane_order::PlaneOrder;
use crate::space::walk::distribution::DimensionDistribution;
use crate::space::walk::level_tiles::LevelTiles;
use crate::{Level, Space};

/// This plane's or unit's tiles of `level`, a level spanning the launch, along each dimension of
/// `space`: along each of the level's dimensions the first tile's
/// index, how many it walks and how far apart they lie: one tile, an index past the last for an
/// instance past the last tile; under a [capped](crate::space::PlaneOrder::capped) order, every
/// tile a whole launch of planes apart until the last. Along each other dimension `0`, every tile,
/// `1`. `grid` is the tiles along each dimension.
#[cube]
pub fn launch_tiles(
    #[comptime] space: &Space,
    #[comptime] level: &Level,
    grid: &Coords<usize>,
) -> LevelTiles {
    let order = level
        .launch_order()
        .expect("a level spanning the launch should state the order its instances take");
    // An instance's place in its cube: a plane's row, or a unit's place among all of its units.
    let in_cube = match level.coverage().scope() {
        Some(ComputeScope::Unit) => UNIT_POS as usize,
        _ => UNIT_POS_Y as usize,
    };
    let rank = space.rank();
    // The level's dimensions in the order it names them: the first rides fastest across the blocks,
    // as a cube level's `X` does.
    let named = comptime!(
        level
            .dimensions()
            .map(|dimension| space.position(dimension))
            .collect::<Vec<_>>()
    );
    // The grid's `x` and `y`, as `Partitioning::cube_count` lays the cubes out:
    // its `z` is always one.
    let cube = CubeAxis::position(CubeAxis::X)
        .plus(CubeAxis::position(CubeAxis::Y).times(CUBE_COUNT_X as usize));
    let (block, local) = if order.one_block_a_cube() {
        (cube, in_cube)
    } else {
        block_of_plane(cube, in_cube, &order)
    };

    // Blocks along each named dimension, the last one ragged.
    let mut blocks = Coords::<usize>::new();
    #[unroll]
    for p in named.clone() {
        blocks.push(quotient_rounded_up(
            grid.at(p),
            order.block_along(space.dimension_at(p)),
        ));
    }
    let at = block_coords(block, &blocks, named.len(), order.block_order());

    let capped = order.cap().is_some();
    let alongs = comptime!(
        named
            .iter()
            .map(|&p| order.block_along(space.dimension_at(p)))
            .collect::<Vec<_>>()
    );
    let mut positions = Coords::<usize>::new();
    let mut counts = Coords::<usize>::new();
    let mut scales = Coords::<usize>::new();
    #[unroll]
    for p in 0..rank {
        match comptime!(named.iter().position(|&q| q == p)) {
            None => DimensionDistribution::push_walked(
                grid.at(p),
                &mut positions,
                &mut counts,
                &mut scales,
            ),
            Some(i) => push_dealt(
                tile_of_block(local, &at, i, alongs.clone()),
                grid.at(p),
                comptime!(alongs[i]),
                capped,
                &mut positions,
                &mut counts,
                &mut scales,
            ),
        }
    }
    LevelTiles {
        counts,
        positions,
        scales,
    }
}

/// Block `block`'s coordinates over `blocks`, `named` dimensions of them: the first two in `order`,
/// the others outermost, first fastest, the last never wrapped, so a block past the grid lands off
/// it.
#[cube]
fn block_coords(
    block: usize,
    blocks: &Coords<usize>,
    #[comptime] named: usize,
    #[comptime] order: CubeOrder,
) -> Coords<usize> {
    let mut out = Coords::<usize>::new();
    if named == 1 {
        out.push(block);
    } else {
        push_wrapped_block(block, blocks, named, order, &mut out);
    }
    out
}

/// Pushes onto `out` block `block`'s coordinates over `blocks`, `named` dimensions of them, two
/// or more ([`block_coords`]).
#[cube]
fn push_wrapped_block(
    block: usize,
    blocks: &Coords<usize>,
    #[comptime] named: usize,
    #[comptime] order: CubeOrder,
    out: &mut Coords<usize>,
) {
    let plane = blocks.at(0).times(blocks.at(1));
    let (x, y) = cube_positions(
        first_two_blocks(block, plane, named),
        (blocks.at(0), blocks.at(1)),
        order,
    );
    out.push(x);
    out.push(y);
    let mut rest = block.divided_by(plane);
    #[unroll]
    for i in 2..named {
        if i + 1 == named {
            out.push(rest);
        } else {
            rest = push_place_in(rest, blocks.at(i), out);
        }
    }
}

/// The flat index over the first two of `named` dimensions of block `block`, whose first two
/// hold `plane` blocks: the block itself where they are all.
#[cube]
fn first_two_blocks(block: usize, plane: usize, #[comptime] named: usize) -> usize {
    if named == 2 {
        block
    } else {
        block.remainder(plane)
    }
}

/// Pushes onto `out` the place of `rest` along a dimension of `blocks` blocks, and returns what
/// is left of it outside.
#[cube]
fn push_place_in(rest: usize, blocks: usize, out: &mut Coords<usize>) -> usize {
    out.push(rest.remainder(blocks));
    rest.divided_by(blocks)
}

/// The block and this instance's place in it, where a cube holds several blocks or part of one:
/// from this instance's flat place in the launch, `in_cube` within cube `cube`.
#[cube]
fn block_of_plane(cube: usize, in_cube: usize, #[comptime] order: &PlaneOrder) -> (usize, usize) {
    let flat = cube.times(order.planes_per_cube().runtime()).plus(in_cube);
    let planes = order.block_planes().runtime();
    (flat.divided_by(planes), flat.remainder(planes))
}

/// The tile along the `i`-th named dimension that this instance takes: its block's `at`
/// coordinate in blocks of `alongs[i]` tiles, plus its place `local` in the block, where each
/// named dimension's block holds `alongs` tiles and the last rides fastest, as a plane level's
/// does.
#[cube]
fn tile_of_block(
    local: usize,
    at: &Coords<usize>,
    #[comptime] i: usize,
    #[comptime] alongs: Vec<usize>,
) -> usize {
    let along = comptime!(alongs[i]);
    let inner = comptime!(alongs[i + 1..].iter().product::<usize>());
    let within = local.divided_by(inner.runtime()).remainder(along.runtime());
    at.at(i).times(along.runtime()).plus(within)
}

/// Pushes the dealt tile `tile` of a dimension of `extent` tiles, in blocks of `along`, onto a
/// walk's coordinates: under a capped order every tile a whole launch of planes apart until the
/// last, else that one tile.
#[cube]
fn push_dealt(
    tile: usize,
    extent: usize,
    #[comptime] along: usize,
    #[comptime] capped: bool,
    positions: &mut Coords<usize>,
    counts: &mut Coords<usize>,
    scales: &mut Coords<usize>,
) {
    positions.push(tile);
    if capped {
        push_launch_apart(tile, extent, along, counts, scales);
    } else {
        push_one_tile(counts, scales);
    }
}

/// Pushes the tiles from `tile` on of a dimension of `extent` tiles, a launch's planes apart:
/// every cube's block, a tile a plane.
#[cube]
fn push_launch_apart(
    tile: usize,
    extent: usize,
    #[comptime] along: usize,
    counts: &mut Coords<usize>,
    scales: &mut Coords<usize>,
) {
    let stride = CUBE_COUNT.times(along.runtime());
    counts.push(tiles_from(tile, extent, stride));
    scales.push(stride);
}

/// The tiles from `tile` on of a dimension of `extent` tiles, `stride` apart: none from a tile
/// past the last.
#[cube(harness)]
fn tiles_from(tile: usize, extent: usize, stride: usize) -> usize {
    let first = tile.min_with(extent);
    extent
        .minus(first)
        .plus(stride)
        .minus(1usize.runtime())
        .divided_by(stride)
}

/// Pushes one tile.
#[cube]
fn push_one_tile(counts: &mut Coords<usize>, scales: &mut Coords<usize>) {
    counts.push(1usize);
    scales.push(1usize);
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    #[test]
    fn the_tiles_from_the_first_are_every_stride() {
        assert_eq!(tiles_from::harness::<TestRuntime>(0, 10, 3), 4);
    }

    #[test]
    fn the_last_tile_is_one_tile() {
        assert_eq!(tiles_from::harness::<TestRuntime>(9, 10, 3), 1);
    }

    #[test]
    fn a_tile_past_the_last_has_none() {
        assert_eq!(tiles_from::harness::<TestRuntime>(12, 10, 3), 0);
    }

    #[test]
    fn a_ragged_run_counts_its_last_tile() {
        assert_eq!(tiles_from::harness::<TestRuntime>(2, 10, 4), 2);
    }
}
