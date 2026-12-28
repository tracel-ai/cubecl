//! The tiles a [`Tile`] holds: the window at a coordinate, a walk over its regions, a page entry.

use crate::algebra::constant::{Integer, IntegerExpand};
use crate::tile::kind::base::TileKindExpand;
use cubecl::prelude::*;

use crate::layout::paging::page_entry::PageEntry;
use crate::layout::projection::witness::Witness;
use crate::space::base::Space;
use crate::space::dimension::Dimension;
use crate::space::extent::Extent;
use crate::space::partition::level::Level;
use crate::space::region::Region;
use crate::space::step::Step;
use crate::space::walk::base::Walk;
use crate::tile::base::Tile;
use crate::tile::factor::Factor;
use crate::tile::kind::base::TileKind;
use crate::tile::kind::memory::access::{Widening, WideningRefusal};
use crate::tile::kind::plane::base::PlaneTile;
use crate::tile::kind::plane::matrix_grid::MatrixGrid;

#[cube]
pub fn within(this: &Tile, #[comptime] dimension: Dimension, from: usize, until: usize) -> Tile {
    let factor = window_factor(this, dimension, from, until);
    let tile_kind = match &this.kind() {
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
    Tile::from_parts(
        tile_kind,
        factor,
        comptime!(this.placement().clone()),
        comptime!(this.element()),
    )
}

/// [`Tile::rebased_along`].
#[cube]
pub fn rebased_along_parts(
    this: &Tile,
    #[comptime] dimension: Dimension,
    from: usize,
    shift: i32,
    extent: usize,
) -> Tile {
    let define!(H) = this.element();
    let scaled = this.carried_scales().scaled();
    if comptime!(scaled) {
        panic!(
            "Tile::rebased_along: these values carry scales, which moving the values alone would \
             leave where they were; take them out first (`Tile::factor`)"
        )
    }
    let kind = match &this.kind() {
        TileKind::Memory(g) => {
            TileKind::new_Memory(g.rebased_along::<H>(dimension, from, shift, extent))
        }
        TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_)
        | TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_) => {
            panic!("Tile::rebased_along: only a memory operand has a buffer start to move")
        }
    };
    Tile::from_parts(
        kind,
        this.carried_scales().clone(),
        comptime!(this.placement().clone()),
        comptime!(this.element()),
    )
}

/// [`Tile::restricted`]: the memory window at `index` along `dimension`, placed on the Subspace of
/// the other dimensions.
#[cube]
pub fn restricted_parts(
    this: &Tile,
    #[comptime] dimension: Dimension,
    #[comptime] index: usize,
) -> Tile {
    let define!(H) = this.element();
    let scaled = this.carried_scales().scaled();
    if comptime!(scaled) {
        panic!(
            "Tile::restricted: these values carry scales, which a restriction of the values \
             alone would leave over the dimension it holds; take them out first (`Tile::factor`)"
        )
    }
    comptime!(assert!(
        this.placement().space.is_dynamic(dimension)
            || index < this.placement().space.extent(dimension),
        "Tile::restricted: index {index} should be below {dimension:?}'s extent"
    ));
    let kind = match &this.kind() {
        TileKind::Memory(g) => TileKind::new_Memory(g.restricted::<H>(dimension, index)),
        TileKind::TmaGmem(_) => panic!(
            "Tile::restricted: a tensor map's box is no memory the kernel addresses; restrict \
             the shared memory it lands in"
        ),
        TileKind::Procedural(_) => panic!(
            "Tile::restricted: a recipe computes its values from their coordinates and holds \
             none; restrict the memory it is written into"
        ),
        TileKind::Lines(_) => panic!(
            "Tile::restricted: a plane's lines hold the values its units read, not every index; \
             restrict the memory they are read from"
        ),
        TileKind::PlaneTile(_) | TileKind::PlanePartition(_) => panic!(
            "Tile::restricted: a register sum, a plane's fragments or registers, need not hold \
             every index of a dimension; drain it into memory and restrict that"
        ),
    };
    Tile::from_parts(
        kind,
        this.carried_scales().clone(),
        comptime!(this.placement().restricted(dimension)),
        comptime!(this.element()),
    )
}

/// [`Tile::widened`]: re-view a shared-memory tile at the widest vector width the scope's device
/// properties, buffer alignment, and layout allow.
#[cube]
pub fn widened_parts(this: &Tile) -> Tile {
    if comptime!(this.carried_scales().scaled()) {
        this.clone()
    } else {
        widened_unscaled(this)
    }
}

/// Re-views an unscaled memory tile, leaving non-memory tiles unchanged.
#[cube]
fn widened_unscaled(this: &Tile) -> Tile {
    let define!(H) = this.element();
    match &this.kind() {
        TileKind::Memory(g) => Tile::from_parts(
            TileKind::new_Memory(g.widened::<H>(&this.placement().space)),
            this.carried_scales().clone(),
            comptime!(this.placement().clone()),
            comptime!(this.element()),
        ),
        TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_)
        | TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_) => this.clone(),
    }
}

/// [`Tile::widening`]: what [`widened_parts`] makes of `this`.
#[cube]
pub fn widening_parts(this: &Tile) -> comptime_type!(Widening) {
    if comptime!(this.carried_scales().scaled()) {
        comptime!(Widening::Refused(WideningRefusal::Scaled))
    } else {
        widening_unscaled(this)
    }
}

/// What [`widened_unscaled`] makes of an unscaled tile.
#[cube]
fn widening_unscaled(this: &Tile) -> comptime_type!(Widening) {
    let define!(H) = this.element();
    match &this.kind() {
        TileKind::Memory(g) => g.widening::<H>(&this.placement().space),
        TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_)
        | TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_) => comptime!(Widening::Refused(WideningRefusal::NotMemory)),
    }
}

/// The scales `this` carries over the run from `from` until `until` along `dimension`: all of
/// them where the run starts at the first cell.
#[cube]
fn window_factor(
    this: &Tile,
    #[comptime] dimension: Dimension,
    from: usize,
    until: usize,
) -> Factor {
    let first = from.constant();
    if comptime!(first == Some(0)) {
        this.carried_scales().clone()
    } else {
        this.carried_scales()
            .run_within(dimension, from.cast::<u32>(), until.cast::<u32>())
    }
}

#[cube]
pub fn pinned_page_entry(this: &Tile) -> PageEntry {
    match &this.kind() {
        TileKind::Memory(g) => g.layout().pinned_entry(),
        TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_)
        | TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_) => PageEntry::unlisted(),
    }
}

#[cube]
pub fn read_page_entry(this: &Tile, region: &Region) -> PageEntry {
    let cut = this.at(region);
    pinned_page_entry(&cut)
}

#[cube]
pub fn with_page_entry(this: &Tile, entry: &PageEntry) -> Tile {
    let kind = match &this.kind() {
        TileKind::Memory(g) => TileKind::new_Memory(g.with_page_entry(entry)),
        TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_)
        | TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_) => this.kind().clone(),
    };
    Tile::from_parts(
        kind,
        this.carried_scales().clone(),
        comptime!(this.placement().clone()),
        comptime!(this.element()),
    )
}

#[cube]
pub fn at(this: &Tile, region: &Region) -> Tile {
    let skip = comptime!({
        let path = &region.path();
        assert!(
            path.base() <= this.placement().depth && this.placement().depth < path.depth(),
            "Tile::at: this tile sits {} levels down its nest, and the region's path runs \
             from depth {} through {} levels; state the loops the tile is missing above it",
            this.placement().depth,
            path.base(),
            path.len()
        );
        this.placement().depth - path.base()
    });
    at_from(this, region, skip)
}

#[cube]
pub fn at_from(this: &Tile, region: &Region, #[comptime] i: usize) -> Tile {
    let sub = this.at_step(&region.step_at(i));
    if comptime!(i + 1 == region.path().len()) {
        sub
    } else {
        at_from(&sub, region, i + 1)
    }
}

/// [`at_step`] of a plane tile, which passes through: legal only where the level cuts nothing on
/// m/n.
#[cube]
fn plane_tile_at(tile: &PlaneTile, step: &Step, #[comptime] space: &Space) -> TileKind {
    comptime!(assert!(
        !MatrixGrid::new(&step.level, space).cuts(),
        "Tile::at: a level that cuts tiles cannot select into a single plane \
         tile (it needs a partition, or a memory output)"
    ));
    TileKind::new_PlaneTile(tile.clone())
}

#[cube]
pub fn at_step(this: &Tile, step: &Step) -> Tile {
    let tile_kind = match &this.kind() {
        TileKind::Memory(g) => TileKind::new_Memory(g.at(step, &this.placement().space)),
        TileKind::TmaGmem(t) => TileKind::new_TmaGmem(t.at(step, &this.placement().space)),
        TileKind::Procedural(p) => TileKind::new_Procedural(p.at(step, &this.placement().space)),
        TileKind::Lines(c) => TileKind::new_Lines(c.at(step, &this.placement().space)),
        // A plane tile passes through; legal only where the level cuts nothing on m/n.
        TileKind::PlaneTile(t) => plane_tile_at(t, step, &this.placement().space),
        TileKind::PlanePartition(p) => p.at_step(step, &this.placement().space),
    };
    let windowed = Tile::from_parts(
        tile_kind,
        this.carried_scales().at(step),
        comptime!(this.placement().at_step(&step.level)),
        comptime!(this.element()),
    );
    windowed.indexed_at(step)
}

/// Whether this tile has a buffer bound to read an extent off.
#[cube]
pub fn bounded(this: &Tile) -> comptime_type!(bool) {
    match &this.kind() {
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
    let raw = match &this.kind() {
        TileKind::Memory(g) => g.walked_bound(p).cast::<usize>(),
        TileKind::TmaGmem(t) => t.bound()[p].cast::<usize>(),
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
        comptime!(this.placement().levels.clone()),
        comptime!(this.placement().depth),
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
            comptime!(this.placement().levels.clone()),
            comptime!(this.placement().depth),
        ),
    )
}

/// `space` with each [`Dynamic`](crate::Extent) dimension sized by the first of `a`, `b`, `c` that
/// [`witnesses`](Tile::witnesses) it.
#[cube]
pub fn witnessed_space(#[comptime] space: &Space, a: &Tile, b: &Tile, c: &Tile) -> Space {
    let mut sizes = Sequence::<usize>::new();
    if !space.shape().is_static() {
        push_witnessed_sizes(&mut sizes, space, a, b, c);
    }
    Space::with_sizes(space, sizes)
}

/// Pushes each dimension's size of `space` onto `sizes`, a [`Dynamic`](crate::Extent) one sized
/// by the first of `a`, `b`, `c` that witnesses it.
#[cube]
fn push_witnessed_sizes(
    sizes: &mut Sequence<usize>,
    #[comptime] space: &Space,
    a: &Tile,
    b: &Tile,
    c: &Tile,
) {
    #[unroll]
    for p in 0..space.rank() {
        let dimension = space.dimension_at(p);
        // Evaluate `Static` dimensions here so one `Dynamic` dimension doesn't require a bound
        // for the rest.
        let size = match space.shape().extent_raw(dimension) {
            Extent::Static(n) => comptime!(n).runtime(),
            Extent::Dynamic => witnessed_extent(dimension, a, b, c),
        };
        sizes.push(size);
    }
}

/// The extent of the [`Dynamic`](crate::Extent) `dimension` the first of `a`, `b`, `c` that
/// [`witnesses`](Tile::witnesses) it states.
#[cube]
fn witnessed_extent(#[comptime] dimension: Dimension, a: &Tile, b: &Tile, c: &Tile) -> usize {
    let by_a = a.witnesses(dimension);
    if comptime!(by_a) {
        a.runtime_extent(dimension)
    } else {
        extent_witnessed_past_first(dimension, b, c)
    }
}

/// [`witnessed_extent`] where the first operand does not witness `dimension`: the extent `b`
/// states where it witnesses it, else `c`'s.
#[cube]
fn extent_witnessed_past_first(#[comptime] dimension: Dimension, b: &Tile, c: &Tile) -> usize {
    let by_b = b.witnesses(dimension);
    if comptime!(by_b) {
        b.runtime_extent(dimension)
    } else {
        last_witnessed_extent(dimension, c)
    }
}

/// [`witnessed_extent`] where only the last operand `c` is left to witness `dimension`.
#[cube]
fn last_witnessed_extent(#[comptime] dimension: Dimension, c: &Tile) -> usize {
    let by_c = c.witnesses(dimension);
    comptime!(assert!(
        by_c,
        "witnessed_space: {dimension:?} is Dynamic and no operand states its size; \
         every operand spanning it gathers over it, holds it Static, or is a \
         fragment. Keep it Static in the kernel space, or give the operation \
         an operand that maps it identically"
    ));
    c.runtime_extent(dimension)
}
