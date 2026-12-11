//! A [`Tile`]'s values set to zero, or to an identity, before a sum.

use crate::tile::kind::base::TileKindExpand;
use cubecl::prelude::*;

use crate::algebra::monoid::Monoid;
use crate::space::matrix::MatrixDimensions;
use crate::tile::base::Tile;
use crate::tile::kind::base::TileKind;

#[cube]
pub fn zero(this: &mut Tile) {
    let define!(Served) = this.element();
    match this.kind_mut() {
        TileKind::Memory(d) => d.zero::<Served>(),
        TileKind::PlaneTile(t) => t.zero::<Served>(),
        TileKind::PlanePartition(p) => p.zero::<Served>(),
        TileKind::TmaGmem(_) => panic!("Tile::zero: a tma source is not writable"),
        TileKind::Procedural(_) | TileKind::Lines(_) => {
            panic!("Tile::zero: a procedural tile and the plane's units are not writable")
        }
    }
}

#[cube]
pub fn init_identity<S: Numeric>(this: &mut Tile, #[comptime] monoid: Monoid) {
    match monoid {
        Monoid::Sum => this.zero(),
        Monoid::Prod | Monoid::Max | Monoid::Min => this.init::<S>(Monoid::identity::<S>(monoid)),
    }
}

#[cube]
pub fn scale_held(this: &mut Tile) {
    let define!(Served) = this.element();
    let space = comptime!(this.placement().space.clone());
    let dimensions = sum_dimensions(&*this);
    let mut scales = this.carried_scales().of_cells(space, dimensions);
    match this.kind_mut() {
        TileKind::PlaneTile(tile) => tile.scale::<Served>(&mut scales, (0usize, 0usize)),
        TileKind::PlanePartition(grid) => grid.scale::<Served>(&mut scales),
        TileKind::Memory(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => {
            panic!("Tile::scale_held: only an accumulator's cells are scaled where held")
        }
    }
}

/// The dimensions this accumulator's rows and columns lie along.
#[cube]
pub fn sum_dimensions(this: &Tile) -> comptime_type!(MatrixDimensions) {
    let trailing = comptime!(MatrixDimensions::trailing(&this.placement().space));
    match &this.kind() {
        TileKind::PlaneTile(tile) => tile.sum_dimensions(trailing),
        TileKind::PlanePartition(grid) => grid.at(0usize, 0usize).sum_dimensions(trailing),
        TileKind::Memory(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => comptime!(trailing),
    }
}

#[cube]
pub fn fragment_grid(this: &Tile) -> comptime_type!(((usize, usize), usize, usize)) {
    let edges = comptime!(MatrixDimensions::edges(&this.placement().space));
    let rows = comptime!(this.placement().space.extent_at(edges.row_split));
    let cols = comptime!(this.placement().space.extent_at(edges.col_split));
    match &this.kind() {
        // A grid's own fragments, which a window shorter than them overhangs.
        TileKind::PlanePartition(p) => comptime!((p.tiles(), p.edges().0, p.edges().1)),
        TileKind::PlaneTile(_) => comptime!(((1, 1), rows, cols)),
        TileKind::Memory(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => {
            panic!("Tile::fragment_grid: only a plane-resident accumulator holds fragments")
        }
    }
}

#[cube]
pub fn init<E: Numeric>(this: &mut Tile, val: E) {
    let define!(Served) = this.element();
    let val = Served::cast_from(val);
    match this.kind_mut() {
        TileKind::Memory(d) => d.init::<Served>(val),
        TileKind::PlaneTile(t) => t.init::<Served>(val),
        TileKind::PlanePartition(p) => p.init::<Served>(val),
        TileKind::TmaGmem(_) => panic!("Tile::init: a tma source is not writable"),
        TileKind::Procedural(_) | TileKind::Lines(_) => {
            panic!("Tile::init: a procedural tile and the plane's units are not writable")
        }
    }
}
