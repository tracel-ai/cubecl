//! The gathered N-D read view over a [`Tile`](crate::Tile): [`ProjectionInKernel`] maps a logical
//! coordinate to the physical one its window is boxed in, [`CompactionStep`] physical to physical.

use crate::tile::kind::base::TileKindExpand;
use crate::tile::kind::memory::base::Guard;
use cubecl::prelude::*;

use cubecl_std::tensor::{
    View,
    layout::{Coordinates, CoordsDyn, Layout, LayoutExpand},
};

use crate::layout::compaction::step::CompactionStep;
use crate::layout::projection::axis_map::Composition;
use crate::layout::projection::base::Projection;
use crate::layout::projection::in_kernel::{LineRead, ProjectionInKernel};
use crate::layout::projection::runtime_map::RuntimeMap;
use crate::layout::projection::walk_units::WalkUnits;
use crate::operand::boundary::Boundary;
use crate::operand::packing::Packing;
use crate::space::base::Space;
use crate::space::coords::Coords;
use crate::tile::base::Tile;
use crate::tile::kind::base::TileKind;
use crate::tile::kind::memory::base::Memory;
use crate::tile::kind::memory::view::masked::Masked;
use crate::tile::kind::memory::view::masked_mut::MaskedMut;
use crate::tile::kind::procedural::kind::Procedural;

/// Any [`Layout`] from a coordinate onto the window's `CoordsDyn`, cloneable in both worlds.
pub trait LogicalLayout:
    Layout<SourceCoordinates = CoordsDyn> + Clone + 'static + CubeType<ExpandType: Clone>
{
}

impl<L> LogicalLayout for L where
    L: Layout<SourceCoordinates = CoordsDyn> + Clone + 'static + CubeType<ExpandType: Clone>
{
}

/// [`LogicalLayout`] answering a particular coordinate `C`, for the readers that name one.
pub trait TileLayout<C: Coordinates>: LogicalLayout + Layout<Coordinates = C> {}

impl<C: Coordinates, L> TileLayout<C> for L where L: LogicalLayout + Layout<Coordinates = C> {}

/// Any [`LogicalLayout`] with an operand's [`Projection`] applied under it.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct Projected<L: LogicalLayout> {
    inner: L,
    projection: ProjectionInKernel,
}

#[cube]
impl<L: LogicalLayout> Projected<L> {
    pub fn new(inner: L, projection: ProjectionInKernel) -> Self {
        Projected::<L> { inner, projection }
    }
}

#[cube]
impl<L: LogicalLayout> Layout for Projected<L> {
    type Coordinates = L::Coordinates;
    type SourceCoordinates = CoordsDyn;

    fn to_source_pos(&self, pos: Self::Coordinates) -> Self::SourceCoordinates {
        self.projection.to_source_pos(self.inner.to_source_pos(pos))
    }

    fn to_source_pos_checked(&self, pos: Self::Coordinates) -> (Self::SourceCoordinates, bool) {
        let (inner_pos, inner_in_bounds) = self.inner.to_source_pos_checked(pos);
        let (proj_pos, proj_in_bounds) = self.projection.to_source_pos_checked(inner_pos);
        (proj_pos, inner_in_bounds && proj_in_bounds)
    }

    fn shape(&self) -> Self::Coordinates {
        self.inner.shape()
    }

    fn is_in_bounds(&self, pos: Self::Coordinates) -> bool {
        let (inner_pos, inner_in_bounds) = self.inner.to_source_pos_checked(pos);
        inner_in_bounds && self.projection.is_in_bounds(inner_pos)
    }
}

#[cube]
pub fn nd_mut<T: Numeric, W: Size>(this: &mut Tile) -> MaskedMut<'_, Vector<T, W>, CoordsDyn> {
    let space = comptime!(this.placement().space.clone());
    let g = this.mem_mut("nd_mut");
    comptime!(assert!(
        g.projection().composition() != Composition::Overlapping,
        "Tile::nd_mut: an overlapping operand aliases under a write"
    ));
    let layout = g.dimension_projection(&space);
    g.masked_mut::<T, W, CoordsDyn, ProjectionInKernel>(layout)
}

#[cube]
pub fn nd_packed<T: Numeric, W: Size>(
    this: &Tile,
    #[comptime] guard: Guard,
) -> Masked<'_, Vector<T, W>, CoordsDyn> {
    match &this.kind() {
        TileKind::Memory(g) => g.packed::<T, W, CoordsDyn, ProjectionInKernel>(
            g.dimension_projection(&this.placement().space),
            guard,
        ),
        TileKind::Procedural(data) => procedural_nd::<T, W>(data, &this.placement().space, guard),
        TileKind::PlaneTile(_) | TileKind::PlanePartition(_) => {
            panic!("Tile::nd: a plane tile has no memory view")
        }
        TileKind::TmaGmem(_) => panic!("Tile::nd: a tma source has no element view"),
        TileKind::Lines(_) => {
            panic!("Tile::nd: the plane's units are read at a coordinate (`scale_at`)")
        }
    }
}

#[cube]
pub fn nd_words<WP: Size>(
    this: &Tile,
    #[comptime] guard: Guard,
) -> Masked<'_, Vector<u32, WP>, CoordsDyn> {
    let g = this.mem("nd_words");
    let layout = g.dimension_projection(&this.placement().space);
    g.nd_words::<WP>(layout, guard)
}

#[cube]
pub fn nd_words_as<I: Numeric, WP: Size>(
    this: &Tile,
    #[comptime] guard: Guard,
) -> Masked<'_, Vector<I, WP>, CoordsDyn> {
    let g = this.mem("nd_words_as");
    let layout = g.dimension_projection(&this.placement().space);
    g.nd_words_as::<I, WP>(layout, guard)
}

#[cube]
pub fn nd_words_mut<WP: Size>(this: &mut Tile) -> MaskedMut<'_, Vector<u32, WP>, CoordsDyn> {
    let space = comptime!(this.placement().space.clone());
    let g = this.mem_mut("nd_words_mut");
    comptime!(assert!(
        g.projection().composition() != Composition::Overlapping,
        "Tile::nd_words_mut: an overlapping operand aliases under a write"
    ));
    let layout = g.dimension_projection(&space);
    g.nd_words_mut::<WP>(layout)
}

#[cube]
pub fn guard_provable(this: &Tile) -> comptime_type!(bool) {
    match &this.kind() {
        TileKind::Memory(data) => {
            comptime!(
                !data.window().boundaries.contains(&Some(Boundary::Clamp))
                    && !data.projection().has_negative_scale()
                    && data.projection().digit_dimensions().is_empty()
            )
        }
        TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => comptime!(true),
    }
}

#[cube]
pub fn run_anchorable(this: &Tile, #[comptime] walk: &WalkUnits) -> comptime_type!(bool) {
    let space = comptime!(this.placement().space.clone());
    match &this.kind() {
        TileKind::Memory(data) => memory_run_anchorable(data, &space, walk),
        TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => comptime!(false),
    }
}

/// [`run_anchorable`] of a memory operand over `space`.
#[cube]
fn memory_run_anchorable(
    data: &Memory,
    #[comptime] space: &Space,
    #[comptime] walk: &WalkUnits,
) -> comptime_type!(bool) {
    let load = data.vector_tile(space);
    comptime!(
        matches!(data.store().packing(), Packing::Plain)
            && !data.window().boundaries.contains(&Some(Boundary::Clamp))
            && data
                .projection()
                .run_bounded_by_ends(walk, LineRead::of(space, load.values()))
    )
}

/// A procedural tile's whole box as an N-D view, evaluated at the coordinate.
#[cube]
fn procedural_nd<'a, T: Numeric, W: Size>(
    data: &'a Procedural,
    #[comptime] space: &Space,
    #[comptime] guard: Guard,
) -> Masked<'a, Vector<T, W>, CoordsDyn> {
    let layout = dimension_projection(
        space,
        &comptime!(Projection::direct_over(space)),
        RuntimeMap::integral(space.rank()),
        comptime!(1usize),
    );
    Masked::new(
        View::<Vector<T, W>, CoordsDyn>::new::<&Procedural, CoordsDyn>(data, layout),
        comptime!(guard.checks() && data.bounds_check()),
    )
}

/// A gathered operand split into the map evaluated once per run and the physical view it addresses.
#[derive(CubeType)]
pub struct Gathered<'a, T: Numeric, W: Size> {
    pub map: ProjectionInKernel,
    pub view: Masked<'a, Vector<T, W>, CoordsDyn>,
    #[cube(comptime)]
    pub rank: usize,
}

#[cube]
impl<'a, T: Numeric, W: Size> Gathered<'a, T, W> {
    fn new(
        map: ProjectionInKernel,
        view: Masked<'a, Vector<T, W>, CoordsDyn>,
        #[comptime] rank: usize,
    ) -> Self {
        Gathered::<'a, T, W> { map, view, rank }
    }
}

#[cube]
pub fn nd_split<T: Numeric, W: Size>(this: &Tile) -> Gathered<'_, T, W> {
    let space = comptime!(this.placement().space.clone());
    match &this.kind() {
        TileKind::Memory(g) => Gathered::new(
            g.dimension_projection(&space),
            // A caller that evaluated the map derived its coordinates itself, so both guards
            // stay on.
            g.packed::<T, W, CoordsDyn, CompactionStep>(
                g.physical_box(),
                comptime!(Guard::Checked),
            ),
            comptime!(g.projection().physical_rank()),
        ),
        TileKind::Procedural(_) | TileKind::Lines(_) => Gathered::new(
            dimension_projection(
                &space,
                &comptime!(Projection::direct_over(&space)),
                RuntimeMap::integral(space.rank()),
                comptime!(1usize),
            ),
            this.nd_packed::<T, W>(comptime!(Guard::Checked)),
            space.rank(),
        ),
        TileKind::PlaneTile(_) | TileKind::PlanePartition(_) | TileKind::TmaGmem(_) => {
            panic!("Tile::nd_split: this tile has no addressable N-D read surface")
        }
    }
}

/// The tile's per-dimension extents paired with its operand's mapping; the innermost is in lines.
#[cube]
pub fn dimension_projection(
    #[comptime] space: &Space,
    #[comptime] projection: &Projection,
    map: RuntimeMap,
    #[comptime] vector_size: usize,
) -> ProjectionInKernel {
    let rank = space.rank();
    let shape = Coords::constant(comptime!(line_extents(space, vector_size, 0, rank)));

    ProjectionInKernel::new(shape, map, space.clone(), projection.clone(), vector_size)
}

/// The extents of `space` in `from..to`, the innermost rounded up to a line count.
pub fn line_extents(space: &Space, vector_size: usize, from: usize, to: usize) -> Vec<usize> {
    let last = space.rank() - 1;
    (from..to)
        .map(|p| {
            let e = space.extent_at(p);
            if p == last {
                e.div_ceil(vector_size)
            } else {
                e
            }
        })
        .collect()
}
