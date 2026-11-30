//! The tiles a [`Tile`] holds: the window at a coordinate, a walk over its regions, a page entry.

use cubecl::prelude::*;

use crate::*;

#[cube]
pub fn within(this: &Tile, #[comptime] dimension: Dimension, from: usize, until: usize) -> Tile {
    let first = from.constant();
    let factor = match comptime!(first == Some(0)) {
        true => this.factor.clone(),
        false => this
            .factor
            .run_within(dimension, from.cast::<u32>(), until.cast::<u32>()),
    };
    let tile_kind = match &this.kind {
        TileKind::Memory(g) => TileKind::new_Memory(g.within(dimension, from, until)),
        TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_)
        | TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_) => panic!(
            "Tile::within: only a memory operand carries a window to place; a fragment, a \
             tensor-map source and a recipe have none"
        ),
    };
    Tile {
        kind: tile_kind,
        factor,
        place: comptime!(this.place.clone()),
        element: comptime!(this.element),
    }
}

#[cube]
pub fn read_page_entry(this: &Tile, region: &Region) -> PageEntry {
    let cut = this.at(region);
    match &cut.kind {
        TileKind::Memory(g) => g.layout.pinned_entry(),
        TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_)
        | TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_) => PageEntry::unlisted(),
    }
}

#[cube]
pub fn with_page_entry(this: &Tile, entry: &PageEntry) -> Tile {
    let kind = match &this.kind {
        TileKind::Memory(g) => TileKind::new_Memory(g.with_page_entry(entry)),
        TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_)
        | TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_) => this.kind.clone(),
    };
    Tile {
        kind,
        factor: this.factor.clone(),
        place: comptime!(this.place.clone()),
        element: comptime!(this.element),
    }
}

#[cube]
pub fn at(this: &Tile, region: &Region) -> Tile {
    let skip = comptime!({
        let path = &region.path;
        assert!(
            path.base() <= this.place.depth && this.place.depth < path.depth(),
            "Tile::at: this tile sits {} levels down its nest, and the region's path runs \
             from depth {} through {} levels; state the loops the tile is missing above it",
            this.place.depth,
            path.base(),
            path.len()
        );
        this.place.depth - path.base()
    });
    at_from(this, region, skip)
}

#[cube]
pub fn at_from(this: &Tile, region: &Region, #[comptime] i: usize) -> Tile {
    let sub = this.at_step(&region.step(i));
    if comptime!(i + 1 == region.path.len()) {
        sub
    } else {
        at_from(&sub, region, i + 1)
    }
}

#[cube]
pub fn at_step(this: &Tile, step: &Step) -> Tile {
    let tile_kind = match &this.kind {
        TileKind::Memory(g) => TileKind::new_Memory(g.at(step, &this.place.space)),
        TileKind::TmaGmem(t) => TileKind::new_TmaGmem(t.at(step, &this.place.space)),
        TileKind::Procedural(p) => TileKind::new_Procedural(p.at(step, &this.place.space)),
        TileKind::Lines(c) => TileKind::new_Lines(c.at(step, &this.place.space)),
        // A plane tile passes through; legal only where the level cuts nothing on m/n.
        TileKind::PlaneTile(t) => {
            comptime!(assert!(
                !MatrixGrid::new(&step.level, &this.place.space).cuts(),
                "Tile::at: a level that cuts tiles cannot select into a single plane \
                 tile (it needs a partition, or a memory output)"
            ));
            TileKind::new_PlaneTile(t.clone())
        }
        TileKind::PlanePartition(p) => p.at_step(step, &this.place.space),
    };
    let windowed = Tile {
        kind: tile_kind,
        factor: this.factor.at(step),
        place: comptime!(this.place.at_step(&step.level)),
        element: comptime!(this.element),
    };
    windowed.indexed_at(step)
}

/// Whether this tile has a buffer bound to read an extent off.
#[cube]
pub fn bounded(this: &Tile) -> comptime_type!(bool) {
    match &this.kind {
        TileKind::Memory(_) | TileKind::TmaGmem(_) => comptime!(true),
        TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => {
            comptime!(false)
        }
    }
}

#[cube]
pub fn runtime_extent(this: &Tile, #[comptime] dimension: Dimension) -> usize {
    let projection = this.projection();
    let p = comptime!(
        Witness::new(&projection, dimension)
            .unwrap_or_else(|| panic!(
                "Tile::runtime_extent: no bound of this operand is {dimension:?}'s own extent (it \
                 gathers over it, or splits it across storage fragments); ask an operand that \
                 witnesses it"
            ))
            .axis()
    );
    let raw = match &this.kind {
        TileKind::Memory(g) => g.walked_bound(p).cast::<usize>(),
        TileKind::TmaGmem(t) => t.bound[p].cast::<usize>(),
        TileKind::PlaneTile(_) | TileKind::PlanePartition(_) => {
            panic!("Tile::runtime_extent: a plane tile has no extent")
        }
        TileKind::Procedural(_) | TileKind::Lines(_) => {
            panic!("Tile::runtime_extent: a procedural tile and the plane's units have no extent")
        }
    };
    // `bound` counts lines on the vectorized innermost dimension.
    let last = comptime!(projection.physical_rank() - 1);
    let w = this.vector_size();
    comptime!(if p == last { w } else { 1usize }) * raw
}

#[cube]
pub fn walk(this: &Tile) -> Walk {
    let space = this.runtime_space();
    Region::rooted(
        &space,
        comptime!(this.place.levels.clone()),
        comptime!(this.place.depth),
    )
    .walk()
}

#[cube]
pub fn over(this: &Tile, #[comptime] level: &Level) -> Walk {
    let space = this.runtime_space();
    Walk::of(
        &space,
        level.clone(),
        Region::rooted(
            &space,
            comptime!(this.place.levels.clone()),
            comptime!(this.place.depth),
        ),
    )
}
