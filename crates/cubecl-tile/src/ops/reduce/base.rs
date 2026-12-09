//! `c.reduce_dimension(input, monoid)` and its accumulating twin at a final tile.

use crate::tile::kind::base::TileKindExpand;
use crate::tile::kind::plane::base::PlaneTileExpand;
use cubecl::prelude::*;

use super::leaf as reduce;
use crate::algebra::monoid::Monoid;
use crate::dialect::ReduceOp;
use crate::space::base::Space;
use crate::tile::base::Tile;
use crate::tile::kind::base::TileKind;
use crate::tile::kind::plane::base::{PlanePartition, PlaneTile};

#[cube]
pub fn reduce_dimension(this: &mut Tile, input: &Tile, #[comptime] monoid: Monoid) {
    intrinsic!(|scope| ReduceOp::trace(scope, |scope| {
        reduce_from_identity::expand(scope, this, input, monoid)
    }))
}

/// [`reduce_dimension`](Tile::reduce_dimension)'s reduction, as tracing writes it inside the
/// op.
#[cube]
fn reduce_from_identity(this: &mut Tile, input: &Tile, #[comptime] monoid: Monoid) {
    let define!(Served) = this.element();
    this.init_identity::<Served>(monoid);
    reduce_onto_held(this, input, monoid);
}

#[cube]
pub fn dot<E: Float>(this: &mut Tile, lhs: &Tile, rhs: &Tile) {
    lhs.refuse_factor("Tile::dot");
    rhs.refuse_factor("Tile::dot");
    let (width, rhs_width) = (lhs.vector_size(), rhs.vector_size());
    comptime!(assert!(
        lhs.placement().space == rhs.placement().space && width == rhs_width,
        "Tile::dot: both factors span one space at one width, not {:?} at {width} and {:?} \
         at {rhs_width}",
        lhs.placement().space,
        rhs.placement().space,
    ));
    let define!(Lhs) = lhs.read_element();
    let define!(Rhs) = rhs.read_element();
    let space = comptime!(this.placement().space.clone());
    let cells = space.cells();
    let size!(V) = width;
    let values = reduce::dot_cells::<E, Lhs, Rhs, V>(lhs, rhs, &space);
    this.set_cells(&values, cells);
}

#[cube]
pub fn reduce_dimension_accumulate(this: &mut Tile, input: &Tile, #[comptime] monoid: Monoid) {
    intrinsic!(|scope| ReduceOp::trace(scope, |scope| {
        reduce_onto_held::expand(scope, this, input, monoid)
    }))
}

/// [`reduce_dimension_accumulate`](Tile::reduce_dimension_accumulate)'s reduction, as tracing
/// writes it inside the op.
#[cube]
fn reduce_onto_held(this: &mut Tile, input: &Tile, #[comptime] monoid: Monoid) {
    let define!(Served) = this.element();
    let define!(Source) = input.read_element();
    reduce_leaf::<Served, Source>(this, input, monoid)
}

/// Dispatches to the register nest by the accumulator's form.
#[cube]
fn reduce_leaf<Acc: Numeric, In: Numeric>(
    acc: &mut Tile,
    input: &Tile,
    #[comptime] monoid: Monoid,
) {
    let input_space = comptime!(input.placement().space.clone());
    let vector_size = input.vector_size();
    comptime!(assert!(
        input_space
            .extent_at(input_space.rank() - 1)
            .is_multiple_of(vector_size),
        "reduce: the input's innermost extent must be divisible by its vector size"
    ));

    let space = comptime!(acc.placement().space.clone());
    match acc.kind_mut() {
        TileKind::Memory(g) => reduce::memory::<Acc, In>(g, input, &space, monoid),
        TileKind::PlaneTile(t) => reduce_plane_tile::<Acc, In>(t, input, &space, monoid),
        TileKind::PlanePartition(p) => {
            reduce_one_tile_partition::<Acc, In>(&*p, input, &space, monoid)
        }
        TileKind::TmaGmem(_) => panic!("reduce: a tma source is not an accumulator sink"),
        TileKind::Procedural(_) | TileKind::Lines(_) => {
            panic!("reduce: a procedural tile and the plane's units are not an accumulator sink")
        }
    }
}

#[cube]
fn reduce_plane_tile<Acc: Numeric, In: Numeric>(
    tile: &mut PlaneTile,
    input: &Tile,
    #[comptime] acc_space: &Space,
    #[comptime] monoid: Monoid,
) {
    match tile {
        PlaneTile::Registers(d) => reduce::register_data::<Acc, In>(d, input, acc_space, monoid),
        PlaneTile::Cmma(_) | PlaneTile::Mma(_) | PlaneTile::Wgmma(_) => panic!(
            "reduce: a hardware mma fragment scatters its rows across units in a \
             layout the elementwise walk cannot address; reduce into a register, \
             Gmem or Smem accumulator instead"
        ),
    }
}

/// [`reduce_plane_tile`] into the one tile the partition `p` holds.
#[cube]
fn reduce_one_tile_partition<Acc: Numeric, In: Numeric>(
    p: &PlanePartition,
    input: &Tile,
    #[comptime] acc_space: &Space,
    #[comptime] monoid: Monoid,
) {
    comptime!(assert!(
        p.tiles() == (1, 1),
        "reduce_leaf: a multi-tile partition must be contracted at its partition level"
    ));
    let mut t = p.at(0usize, 0usize);
    reduce_plane_tile::<Acc, In>(&mut t, input, acc_space, monoid);
}
