//! A [`Tile`]'s values read and written as one sequence of cells.

use crate::tile::kind::base::TileKindExpand;
use cubecl::prelude::*;

use crate::space::partition::compute_scope::ComputeScope;
use crate::tile::base::Tile;
use crate::tile::kind::base::TileKind;

#[cube]
pub fn cells<E: Float>(this: &Tile, #[comptime] count: usize) -> Array<E> {
    assert_cells(this, "Tile::cells", count);
    match &this.kind() {
        TileKind::Memory(window) => window.cells(count),
        TileKind::PlanePartition(_)
        | TileKind::PlaneTile(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => refuse_cells(),
    }
}

#[cube]
pub fn set_cells<E: Float>(this: &mut Tile, values: &Array<E>, #[comptime] count: usize) {
    assert_cells(&*this, "Tile::set_cells", count);
    let writers = comptime!(this.placement().holder());
    match this.kind_mut() {
        TileKind::Memory(window) => window.set_cells(values, count, writers),
        TileKind::PlanePartition(_)
        | TileKind::PlaneTile(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => refuse_cells(),
    }
}

/// Refuse a tile that is not a window of `count` cells a unit or a plane holds.
#[cube]
pub fn assert_cells(this: &Tile, #[comptime] who: &str, #[comptime] count: usize) {
    comptime!(assert!(
        matches!(
            this.placement().holder(),
            ComputeScope::Unit | ComputeScope::Plane
        ) && this.placement().space.cells() == count,
        "{who}: a window of {count} cells a unit or a plane holds, not {:?} held by {:?}",
        this.placement().space,
        this.placement().holder()
    ));
}

#[cube]
fn refuse_cells() -> ! {
    panic!("Tile::cells: a window of memory holds the cells every unit of its holder reads")
}
