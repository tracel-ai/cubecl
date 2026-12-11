//! Reading, writing and windowing a [`Memory`]: cooperative fills, the views a leaf reads and
//! writes through, and [`at`](Memory::at).
//! Cooperative fills assume every unit their destination's level names ([`Level::copied_by`])
//! runs them: the
//! cube's, or, for a stage one plane owns, that plane's.

use crate::algebra::constant::{Integer, IntegerExpand};
use crate::layout::projection::carriers::dimension_offset;
use crate::tile::kind::base::TileKindExpand;
use crate::tile::kind::memory::base::{Access, Guard, Overhang, WindowStorage};
use crate::tile::kind::memory::view::projected::dimension_projection;
use cubecl::prelude::*;
use cubecl::zspace::SmallVec;

use cubecl_std::tensor::{
    AsView, AsViewExpand, AsViewMut, AsViewMutExpand, View, ViewMut,
    layout::{Coordinates, Coords1d, Coords2d, CoordsDyn},
};

use crate::algebra::monoid::Monoid;
use crate::algebra::unit_share::UnitShare;
use crate::layout::compaction::step::CompactionStep;
use crate::layout::paging::page_entry::PageEntry;
use crate::layout::paging::window::WindowCut;
use crate::layout::projection::axis_map::{Composition, DimensionTerm, Divisor, Scale};
use crate::layout::projection::base::Projection;
use crate::layout::projection::buffer_layout::BufferLayout;
use crate::layout::projection::in_kernel::ProjectionInKernel;
use crate::layout::projection::runtime_map::RuntimeMap;
use crate::layout::row_arrangement::base::RowArrangement;
use crate::layout::row_arrangement::stage_order::StageOrder;
use crate::layout::storage::vector_tile::VectorTile;
use crate::operand::boundary::{Boundary, BoundaryModes};
use crate::operand::decline::Decline;
use crate::operand::packing::{Field, Packing};
use crate::operand::storage::Storage;
use crate::space::base::{MAX_RANK, Space};
use crate::space::coords::Coords;
use crate::space::dimension::Dimension;
use crate::space::extent::Extent;
use crate::space::matrix::MatrixDimensions;
use crate::space::partition::compute_scope::ComputeScope;
use crate::space::partition::level::Level;
use crate::space::share::SplitShare;
use crate::space::step::Step;
use crate::spec::indexing::placed_axis;
use crate::stage::staged::StageElement;
use crate::tile::accumulator::accumulate_view::AccumulateView;
use crate::tile::base::Tile;
use crate::tile::kind::base::TileKind;
use crate::tile::kind::memory::base::{AddressSpace, Memory};
use crate::tile::kind::memory::view::flat::{FlatLayout, FlatView, FlatViewMut};
use crate::tile::kind::memory::view::masked::Masked;
use crate::tile::kind::memory::view::masked_mut::MaskedMut;
use crate::tile::kind::memory::view::matrix::{MatrixViewMut, ProjectedMatrix, TileMatrix};
use crate::tile::kind::memory::view::projected::TileLayout;
use crate::tile::kind::memory::view::windowed::{PastEdge, WindowedView, WindowedViewMut};
use crate::tile::kind::memory::window::Window;
use crate::tile::packing::view::PackedView;

#[cube]
pub fn view<T: Numeric, W: Size>(this: &Tile) -> View<'_, Vector<T, W>, CoordsDyn> {
    let g = this.mem("view");
    if comptime!(!g.store().packing().as_stored()) {
        panic!(
            "Tile::view: a packed tile only serves values its read unpacks (Tile::copy_from, \
             Tile::matrix_packed)"
        )
    }
    window_view::<T, W>(g, comptime!(Guard::Checked))
}

#[cube]
pub fn fetched_scalars(this: &Tile) -> comptime_type!(Option<usize>) {
    match &this.kind() {
        TileKind::Memory(m) => m.fetched_scalars(),
        TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => comptime!(None),
    }
}

#[cube]
pub fn free_stage(this: &Tile) {
    this.mem("free_stage").store().free();
    this.free_scales();
}

#[cube]
pub fn fetch_from<T: Numeric, W: Size>(this: &Tile, src: &Tile, fetched: &mut Array<Vector<T, W>>) {
    let space = comptime!(this.placement().space.clone());
    this.mem("fetch_from")
        .fetch_straight(src.mem("fetch_from"), &space, fetched);
}

#[cube]
pub fn store_fetched<T: Numeric, W: Size>(this: &mut Tile, fetched: &Array<Vector<T, W>>) {
    this.mem_mut("store_fetched").store_fetched(fetched);
}

#[cube]
pub fn view_mut<T: Numeric, W: Size>(this: &mut Tile) -> ViewMut<'_, Vector<T, W>, CoordsDyn> {
    let g = this.mem_mut("view_mut");
    comptime!({
        if !g.store().packing().as_stored() {
            panic!("Tile::view_mut: a packed tile's words are not the values a write means")
        }
    });
    write_check(&*g);
    window_view_mut::<T, W>(g, comptime!(Guard::Checked))
}

#[cube]
pub fn zero<T: Numeric>(this: &mut Memory) {
    this.init::<T>(T::from_int(0));
}

#[cube]
pub fn init<T: Numeric>(this: &mut Memory, val: T) {
    let size!(W) = comptime!(this.store().vector_size());
    let mut d = this.flat_mut::<T, W>();
    let total = d.shape();
    for i in 0..total {
        d.write(i, Vector::<T, W>::cast_from(val));
    }
}

#[cube]
pub fn stage_element(this: &Memory) -> comptime_type!(StageElement) {
    comptime!(match this.store().packing() {
        Packing::Plain | Packing::Words { .. } => StageElement::Served,
        Packing::Packed { field } => stage_element_per_word(field.per_word()),
    })
}

/// What a stage of a packed store holds, `per_word` fields a word.
fn stage_element_per_word(per_word: usize) -> StageElement {
    if per_word == 1 {
        StageElement::Decoded
    } else {
        StageElement::Stored
    }
}

#[cube]
pub fn packing(this: &Memory) -> comptime_type!(Packing) {
    comptime!(this.store().packing())
}

#[cube]
pub fn size_bytes<T: Numeric>(this: &Memory) -> u32 {
    let wp = comptime!(this.store().packing().physical(this.store().vector_size()) as u32);
    match comptime!(this.store().packing()) {
        Packing::Plain | Packing::Words { .. } => {
            this.store().buffer::<T>().len() as u32 * T::size().comptime() as u32 * wp
        }
        Packing::Packed { field: _ } => {
            this.store().buffer::<u32>().len() as u32 * u32::size().comptime() as u32 * wp
        }
    }
}

#[cube]
pub fn base(this: &Memory) -> BufferLayout {
    this.layout().clone()
}

/// The window extent, for shape-only readers that must not regroup the buffer.
#[cube]
fn extent(this: &Memory) -> Coords<u32> {
    this.window().extent.clone()
}

/// The buffer re-grouped into `Vector<T, W>` lines, mutably; buffers only.
#[cube]
fn lines_mut<T: Numeric, W: Size>(this: &mut Memory) -> &mut [Vector<T, W>] {
    this.store_mut()
        .buffer_mut::<T>()
        .as_vectorized_mut()
        .with_vector_size_mut::<W>()
}

/// The backing as a [`ViewMut`] addressed by `layout`: the write path.
#[cube]
fn write_view<T: Numeric, W: Size>(
    this: &mut Memory,
    layout: BufferLayout,
) -> ViewMut<'_, Vector<T, W>, CoordsDyn> {
    // Two sequences may share a page, and an entry past the pool is read as its last.
    comptime!(assert!(
        layout.paging.is_none(),
        "Memory::write_view: a pool of pages is read through its table, never written \
         through it; write the pool where it lies"
    ));
    this.store_mut().write_view::<T, W>(layout)
}

/// The backing as a [`View`] addressed by `layout`: the read path.
#[cube]
fn read_view<T: Numeric, W: Size>(
    this: &Memory,
    layout: BufferLayout,
) -> View<'_, Vector<T, W>, CoordsDyn> {
    this.store().read_view::<T, W>(layout)
}

#[cube]
pub fn coordinate_view<T: Numeric, W: Size>(this: &Memory) -> View<'_, Vector<T, W>, CoordsDyn> {
    read_view::<T, W>(this, this.base()).view(this.layout().split())
}

/// What a checked read past this window's edge does: a launched source's read runs its
/// caller's code ([`GlobalOperand::source`]), so it runs only where it has a value to give.
/// A source over shared memory is this crate's, and only loads.
#[cube]
fn past_edge(this: &Memory) -> comptime_type!(PastEdge) {
    let backing = this.store().past_edge();
    comptime!(match this.address() {
        AddressSpace::Global => backing,
        AddressSpace::Shared => PastEdge::Clamp,
    })
}

/// The window as a view over its own coordinates, served at `T` grouped `W` wide: the window
/// masks and clamps each coordinate, and a storage-tiled buffer's coordinates are then split
/// into the pieces they lie in ([`coordinate_view`](Memory::coordinate_view)).
#[cube]
fn window_view<T: Numeric, W: Size>(
    this: &Memory,
    #[comptime] guard: Guard,
) -> View<'_, Vector<T, W>, CoordsDyn> {
    match comptime!(this.access().storage) {
        WindowStorage::Contiguous => contiguous_view::<T, W>(this),
        WindowStorage::Stored(_) => WindowedView::new(
            coordinate_view::<T, W>(this),
            this.window().clone().with_guard(guard),
            past_edge(this),
        )
        .view(),
    }
}

#[cube]
pub fn window_view_storage<I: Numeric, WP: Size>(
    this: &Memory,
    #[comptime] guard: Guard,
) -> View<'_, Vector<I, WP>, CoordsDyn> {
    match comptime!(this.access().storage) {
        WindowStorage::Contiguous => contiguous_view::<I, WP>(this),
        WindowStorage::Stored(_) => WindowedView::new(
            lines_storage::<I, WP>(this)
                .view(this.base())
                .view(this.layout().split()),
            this.window().clone().with_guard(guard),
            comptime!(PastEdge::Clamp),
        )
        .view(),
    }
}

/// The mutable twin of [`window_view`](Memory::window_view).
#[cube]
fn window_view_mut<T: Numeric, W: Size>(
    this: &mut Memory,
    #[comptime] guard: Guard,
) -> ViewMut<'_, Vector<T, W>, CoordsDyn> {
    match comptime!(this.access().storage) {
        WindowStorage::Contiguous => contiguous_view_mut::<T, W>(this),
        WindowStorage::Stored(_) => stored_view_mut::<T, W>(this, guard),
    }
}

/// A window inside one storage tile as a view over its own coordinates, at `E` grouped `W`
/// wide: the run from its origin on.
#[cube]
fn contiguous_view<E: Numeric, W: Size>(this: &Memory) -> View<'_, Vector<E, W>, CoordsDyn> {
    let start = this.window_start().cast::<usize>();
    let all = lines_storage::<E, W>(this);
    all.slice(start, all.len()).view(contiguous_layout(this))
}

/// The mutable twin of [`contiguous_view`](Memory::contiguous_view).
#[cube]
fn contiguous_view_mut<T: Numeric, W: Size>(
    this: &mut Memory,
) -> ViewMut<'_, Vector<T, W>, CoordsDyn> {
    let start = this.window_start().cast::<usize>();
    let layout = contiguous_layout(&*this);
    let all = lines_mut::<T, W>(this);
    let len = all.len();
    all.slice_mut(start, len).view_mut(layout)
}

/// The window as a writable view over the buffer as it is stored, its edge under `guard`.
#[cube]
fn stored_view_mut<T: Numeric, W: Size>(
    this: &mut Memory,
    #[comptime] guard: Guard,
) -> ViewMut<'_, Vector<T, W>, CoordsDyn> {
    let base = this.base();
    let window = this.window().clone().with_guard(guard);
    let split = this.layout().split();
    WindowedViewMut::new(write_view::<T, W>(this, base).view_mut(split), window).view_mut()
}

/// The layout of a window inside one storage tile, relative to its origin.
#[cube]
fn contiguous_layout(this: &Memory) -> BufferLayout {
    comptime!(assert!(
        !this.access().overhang.masks(),
        "Memory: a window inside one storage tile reads unmasked; a storage-tiled tensor is \
         padded to whole storage tiles"
    ));
    comptime!(this.layout().rows.assert_in_order(
        "Memory::contiguous_layout",
        "a window inside one storage tile is addressed as one run"
    ));
    let positional = comptime!(this.layout().projection.clone());
    let rank = positional.coordinate_rank();
    let mut strides = Coords::<u32>::new();
    #[unroll]
    for c in 0..rank {
        let dimension = comptime!(positional.dimensions()[c]);
        let inner = comptime!(*positional.carriers(dimension).last().unwrap());
        strides.push(this.layout().physical_strides.at(inner));
    }
    BufferLayout {
        physical_shape: this.window().extent.clone(),
        physical_strides: strides,
        projection: comptime!(Projection::direct(positional.dimensions())),
        rows: RowArrangement::InOrder,
        order: StageOrder::AsSource,
        paging: ComptimeOption::new_None(),
    }
}

/// The buffer re-grouped into `Vector<I, W>` lines at the storage element `I` (`u32` words when
/// packed); buffers only.
#[cube]
fn lines_storage<I: Numeric, W: Size>(this: &Memory) -> &[Vector<I, W>] {
    this.store()
        .buffer::<I>()
        .as_vectorized()
        .with_vector_size::<W>()
}

#[cube]
pub fn lines_storage_mut<I: Numeric, W: Size>(this: &mut Memory) -> &mut [Vector<I, W>] {
    this.store_mut()
        .buffer_mut::<I>()
        .as_vectorized_mut()
        .with_vector_size_mut::<W>()
}

#[cube]
pub fn window_slice<T: Numeric>(this: &Memory) -> &[T] {
    let offset = window_offset(this);
    this.store()
        .buffer::<T>()
        .slice(offset, this.store().buffer::<T>().len())
}

#[cube]
pub fn window_slice_mut<T: Numeric>(this: &mut Memory) -> &mut [T] {
    let offset = window_offset(&*this);
    let end = this.store().buffer::<T>().len();
    this.store_mut().buffer_mut::<T>().slice_mut(offset, end)
}

/// Line offset of the window origin; the window must be one contiguous region.
#[cube]
fn window_offset(this: &Memory) -> usize {
    // A base and a row stride step past a page into whichever page lies next in the pool.
    // Ahead of the overhang's: a pool's table-set extents always mask.
    comptime!(assert!(
        this.layout().paging.is_none(),
        "Memory::window_offset: a pool of pages is read through its table one line at a \
         time, never as one raw run; stage it"
    ));
    comptime!(assert!(
        !this.access().overhang.masks(),
        "Memory::window_offset: cmma cannot mask an overhang"
    ));
    // A base and row stride above a storage tile would silently read another tile's cells.
    match comptime!(this.access().storage) {
        WindowStorage::Stored(Storage::Strided) => {}
        WindowStorage::Contiguous => {}
        WindowStorage::Stored(Storage::Tiled(Some(level))) => panic!(
            "Memory::window_offset: this window sits above its storage tile (the tile of \
             level {level}), spanning several, so it is not one contiguous region; descend \
             through that level first, or read the operand through its layout"
        ),
        WindowStorage::Stored(Storage::Tiled(None)) => panic!(
            "Memory::window_offset: this operand's storage tile is the tile of no level of \
             the kernel's nest, so no window is known to lie inside one; read it through its \
             layout, or stage it"
        ),
    }
    // A raw window addresses a row as a base and a stride, which a swizzled row is not.
    comptime!(
        this.layout()
            .rows
            .assert_rows_are_runs("Memory::window_slice")
    );
    // A raw window would hand a packed store's words over as served values.
    if comptime!(!this.store().packing().as_stored()) {
        panic!(
            "Memory::window_slice: a packed store has no raw element window; a fragment \
             load reads it through Tile::matrix_packed"
        )
    }
    this.window_start().cast::<usize>()
}

#[cube]
pub fn row_stride_at(this: &Memory, #[comptime] row: usize) -> u32 {
    let rank = comptime!(this.layout().projection.physical_rank());
    let row = comptime!(row_axis(
        &this.layout().projection,
        this.projection().is_direct(),
        row,
        rank
    ));
    this.layout()
        .physical_strides
        .at(row)
        .times(comptime!(this.store().vector_size() as u32).runtime())
}

/// The physical axis `row` steps along over a `rank`-axis buffer laid by `positional`: its own
/// where the mapping is `direct`, else the next to innermost.
fn row_axis(positional: &Projection, direct: bool, row: usize, rank: usize) -> usize {
    if direct {
        direct_row_axis(positional, row)
    } else {
        rank - 2
    }
}

/// [`row_axis`] under the direct mapping: the outermost carrier of `row` where `positional` tiles
/// it.
fn direct_row_axis(positional: &Projection, row: usize) -> usize {
    if positional.is_tiled() {
        *positional
            .carriers(positional.dimensions()[row])
            .last()
            .unwrap()
    } else {
        row
    }
}

#[cube]
pub fn rows_step_by_stride(this: &Memory, #[comptime] space: &Space) -> comptime_type!(bool) {
    comptime!({
        let rank = space.rank();
        this.access().storage == WindowStorage::Stored(Storage::Strided)
            && this.projection().is_direct()
            && !this.layout().projection.is_tiled()
            && this.layout().paging.is_none()
            && this.layout().rows.rows_are_runs()
            && this.layout().order == StageOrder::AsSource
            && !this.access().overhang.masks()
            && this.store().packing() == Packing::Plain
            && rank >= 2
            && (0..rank - 2)
                .all(|p| !space.is_dynamic(space.dimension_at(p)) && space.extent_at(p) == 1)
    })
}

#[cube]
pub fn masked<T: Numeric, W: Size, C: Coordinates, L: TileLayout<C>>(
    this: &Memory,
    layout: L,
    #[comptime] guard: Guard,
) -> Masked<'_, Vector<T, W>, C> {
    if comptime!(!this.store().packing().as_stored()) {
        panic!(
            "Tile::matrix: a packed tile only serves values its read unpacks \
             (Tile::matrix_packed)"
        )
    }
    this.edged::<T, W, C>(
        window_view::<T, W>(this, guard).view(layout),
        comptime!(guard.checks() && this.access().overhang.masks()),
    )
}

#[cube]
pub fn edged<'b, T: Numeric, W: Size, C: Coordinates + 'b>(
    this: &Memory,
    view: View<'b, Vector<T, W>, C>,
    #[comptime] check: bool,
) -> Masked<'b, Vector<T, W>, C> {
    let identity = comptime!(
        BoundaryModes {
            modes: &this.window().boundaries
        }
        .identity()
    );
    match identity {
        Some(monoid) => Masked::filled(
            view,
            check,
            Vector::<T, W>::new(Monoid::identity::<T>(monoid)),
        ),
        None => Masked::new(view, check),
    }
}

/// The mask flag for a write view; refuses a [`Boundary::Clamp`] operand, whose writes alias.
#[cube]
fn write_check(this: &Memory) -> comptime_type!(bool) {
    // Whole-operand on purpose: one clamped dimension already lands two cells on one.
    comptime!(assert!(
        !this.window().boundaries.contains(&Some(Boundary::Clamp))
            || !this.access().overhang.masks(),
        "Memory: a Boundary::Clamp operand is read-only, a clamped write aliases the edge cell"
    ));
    comptime!(this.access().overhang.masks())
}

#[cube]
pub fn masked_mut<T: Numeric, W: Size, C: Coordinates, L: TileLayout<C>>(
    this: &mut Memory,
    layout: L,
) -> MaskedMut<'_, Vector<T, W>, C> {
    if comptime!(!this.store().packing().as_stored()) {
        panic!("Tile::matrix_mut: writing a packed tile requires repacking")
    }
    let check = write_check(&*this);
    MaskedMut::new(
        window_view_mut::<T, W>(this, comptime!(Guard::Checked)).view_mut(layout),
        check,
    )
}

#[cube]
pub fn flat<T: Numeric, W: Size>(this: &Memory) -> FlatView<'_, Vector<T, W>> {
    comptime!(this.projection().refuse_backward("Memory::flat"));
    this.edged::<T, W, Coords1d>(
        window_view::<T, W>(this, comptime!(Guard::Checked))
            .view(FlatLayout::new(this.window().extent.clone())),
        comptime!(this.access().overhang.masks()),
    )
}

#[cube]
pub fn flat_unpacked<T: Numeric, WP: Size, W: Size>(this: &Memory) -> FlatView<'_, Vector<T, W>> {
    this.unpacked::<T, WP, W, Coords1d, FlatLayout>(
        FlatLayout::new(this.window().extent.clone()),
        comptime!(Guard::Checked),
    )
}

#[cube]
pub fn unpacked<T: Numeric, WP: Size, W: Size, C: Coordinates + 'static, L: TileLayout<C>>(
    this: &Memory,
    layout: L,
    #[comptime] guard: Guard,
) -> Masked<'_, Vector<T, W>, C> {
    let packing = this.packing();
    match comptime!(packing) {
        Packing::Plain | Packing::Words { .. } => this.masked::<T, W, C, L>(layout, guard),
        Packing::Packed { field } => unpacked_fields::<T, WP, W, C, L>(this, layout, field, guard),
    }
}

#[cube]
pub fn packed<T: Numeric, W: Size, C: Coordinates + 'static, L: TileLayout<C>>(
    this: &Memory,
    layout: L,
    #[comptime] guard: Guard,
) -> Masked<'_, Vector<T, W>, C> {
    let packing = this.packing();
    let physical = comptime!(packing.physical(this.store().vector_size()));
    // `size!` binds inside each arm: hoisted, a packed read lands on the wrong field.
    match comptime!(packing) {
        Packing::Plain | Packing::Words { .. } => {
            unpacked_at::<T, W, C, L>(this, layout, physical, guard)
        }
        Packing::Packed { field: _ } => unpacked_at::<T, W, C, L>(this, layout, physical, guard),
    }
}

/// [`unpacked`](Memory::unpacked) for a packed store: its words read through `layout`,
/// each `field` of them a value.
#[cube]
fn unpacked_fields<T: Numeric, WP: Size, W: Size, C: Coordinates + 'static, L: TileLayout<C>>(
    this: &Memory,
    layout: L,
    #[comptime] field: Field,
    #[comptime] guard: Guard,
) -> Masked<'_, Vector<T, W>, C> {
    let words = this
        .window_view_storage::<u32, WP>(comptime!(Guard::Checked))
        .view(layout);
    let values = PackedView::<WP, T, W, C>::new(
        words,
        comptime!(field),
        comptime!(this.store().is_placed()),
    );
    this.edged::<T, W, C>(
        values.view(),
        comptime!(guard.checks() && this.access().overhang.masks()),
    )
}

/// [`unpacked`](Memory::unpacked) with a physical line of `physical` values.
#[cube]
fn unpacked_at<T: Numeric, W: Size, C: Coordinates + 'static, L: TileLayout<C>>(
    this: &Memory,
    layout: L,
    #[comptime] physical: usize,
    #[comptime] guard: Guard,
) -> Masked<'_, Vector<T, W>, C> {
    let size!(WP) = physical;
    this.unpacked::<T, WP, W, C, L>(layout, guard)
}

#[cube]
pub fn nd_words<WP: Size>(
    this: &Memory,
    layout: ProjectionInKernel,
    #[comptime] guard: Guard,
) -> Masked<'_, Vector<u32, WP>, CoordsDyn> {
    this.nd_words_as::<u32, WP>(layout, guard)
}

#[cube]
pub fn nd_words_as<I: Numeric, WP: Size>(
    this: &Memory,
    layout: ProjectionInKernel,
    #[comptime] guard: Guard,
) -> Masked<'_, Vector<I, WP>, CoordsDyn> {
    comptime!(assert!(
        matches!(this.store().packing(), Packing::Packed { .. }),
        "Memory::nd_words: only a packed store holds words"
    ));
    let words = this.window_view_storage::<I, WP>(guard).view(layout);
    Masked::new(
        words,
        comptime!(guard.checks() && this.access().overhang.masks()),
    )
}

#[cube]
pub fn nd_words_mut<WP: Size>(
    this: &mut Memory,
    layout: ProjectionInKernel,
) -> MaskedMut<'_, Vector<u32, WP>, CoordsDyn> {
    comptime!(assert!(
        matches!(this.store().packing(), Packing::Packed { .. }),
        "Memory::nd_words_mut: only a packed store holds words"
    ));
    let check = write_check(&*this);
    MaskedMut::new(
        window_view_mut::<u32, WP>(this, comptime!(Guard::Checked)).view_mut(layout),
        check,
    )
}

#[cube]
pub fn physical_box(this: &Memory) -> CompactionStep {
    comptime!(this.projection().refuse_backward("Memory::physical_box"));
    let rank = comptime!(this.projection().physical_rank());
    CompactionStep::new(this.window().extent.clone(), comptime!(vec![1; rank]))
}

#[cube]
pub fn batch_matrix(
    this: &Memory,
    #[comptime] space: &Space,
    #[comptime] dimensions: MatrixDimensions,
    i: usize,
) -> ProjectedMatrix {
    let bound = extent(this);
    let load = this.vector_tile(space);
    ProjectedMatrix::new(
        TileMatrix::batch(
            &bound,
            space,
            comptime!(this.projection().composition()),
            comptime!(&load),
            dimensions,
            i,
        ),
        this.dimension_projection(space),
    )
}

#[cube]
pub fn whole_matrix(
    this: &Memory,
    #[comptime] space: &Space,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
) -> ProjectedMatrix {
    let vector_size = comptime!(this.store().vector_size());
    let projection = comptime!(this.projection().clone());
    ProjectedMatrix::new(
        TileMatrix::whole(space, vector_size, rows, cols),
        dimension_projection(
            comptime!(space),
            &projection,
            this.map().clone(),
            vector_size,
        ),
    )
}

#[cube]
pub fn projection_in_kernel(this: &Memory, #[comptime] space: &Space) -> ProjectionInKernel {
    let load = this.vector_tile(space);
    ProjectionInKernel::new(
        Coords::constant(comptime!(load.as_stated().counts(space))),
        this.map().clone(),
        space.clone(),
        comptime!(this.projection().clone()),
        comptime!(load.values()),
    )
}

#[cube]
pub fn flat_mut<T: Numeric, W: Size>(this: &mut Memory) -> FlatViewMut<'_, Vector<T, W>> {
    comptime!(this.projection().refuse_backward("Memory::flat_mut"));
    if comptime!(!this.store().packing().as_stored()) {
        panic!("Tile::flat_mut: writing a packed tile requires repacking")
    }
    let extent = this.window().extent.clone();
    let check = write_check(&*this);
    FlatViewMut::new(
        window_view_mut::<T, W>(this, comptime!(Guard::Checked)).view_mut(FlatLayout::new(extent)),
        check,
    )
}

#[cube]
pub fn matrix_mut<'a, T: Numeric, W: Size>(
    this: &'a mut Memory,
    i: usize,
    #[comptime] dimensions: MatrixDimensions,
    #[comptime] space: &'a Space,
) -> MatrixViewMut<'a, Vector<T, W>> {
    // Only an overlapping map aliases a cell under a write.
    comptime!(assert!(
        this.projection().composition() != Composition::Overlapping,
        "Memory::matrix_mut: an overlapping operand aliases under a write"
    ));
    let layout = this.batch_matrix(space, dimensions, i);
    this.masked_mut::<T, W, Coords2d, ProjectedMatrix>(layout)
}

#[cube]
pub fn matrix_accumulate<'a, T: Numeric, W: Size>(
    this: &'a mut Memory,
    i: usize,
    #[comptime] dimensions: MatrixDimensions,
    #[comptime] space: &'a Space,
    #[comptime] monoid: Monoid,
) -> AccumulateView<'a, T, W> {
    let unit_share = comptime!(this.unit_share());
    let split_share = comptime!(this.split_share());
    let write = comptime!(this.access().write);
    let init_from = comptime!(this.init_from());
    AccumulateView::new(
        this.matrix_mut::<T, W>(i, dimensions, space),
        unit_share,
        split_share,
        write,
        monoid,
        init_from,
    )
}

#[cube]
pub fn flat_accumulate<T: Numeric, W: Size>(
    this: &mut Memory,
    #[comptime] monoid: Monoid,
) -> AccumulateView<'_, T, W, Coords1d> {
    // Only under a direct, untiled mapping is the flat logical index the physical cell.
    comptime!(assert!(
        !this.layout().projection.is_tiled(),
        "Memory::flat_accumulate: a storage-tiled window has no flat logical accumulator view"
    ));
    comptime!(assert!(
        this.projection().is_direct(),
        "Memory::flat_accumulate: a gathered window has no flat logical accumulator view"
    ));
    let unit_share = comptime!(this.unit_share());
    let split_share = comptime!(this.split_share());
    let write = comptime!(this.access().write);
    let init_from = comptime!(this.init_from());
    AccumulateView::new(
        this.flat_mut::<T, W>(),
        unit_share,
        split_share,
        write,
        monoid,
        init_from,
    )
}

#[cube]
pub fn at(this: &Memory, step: &Step, #[comptime] space: &Space) -> Memory {
    if comptime!(this.projection().is_direct()) {
        direct_at(this, step, space)
    } else {
        gathered_at(this, step, space)
    }
}

/// [`at`](Memory::at) under the direct mapping.
#[cube]
fn direct_at(this: &Memory, step: &Step, #[comptime] space: &Space) -> Memory {
    let rank = comptime!(this.projection().physical_rank());
    let descent = direct_descent(this, step, space);
    // The window's extent along each axis in loads where the level fixes it: the edges
    // `direct_descent` cut.
    let edges = comptime!(level_edges(
        &this.store().stored_tiles(),
        this.store().vector_size(),
        &step.level,
        space,
        rank,
    ));
    let paged = comptime!(this.layout().paging.is_some());
    let max_cube_count = crate::space::partition::plane_order::device_max_cube_count();
    let cut = comptime!(level_cut(
        edges,
        paged,
        &step.level,
        &step.space,
        space,
        rank,
        max_cube_count,
    ));
    descended_to(this, step, space, descent, cut)
}

/// [`at`](Memory::at) under a gathering mapping.
#[cube]
fn gathered_at(this: &Memory, step: &Step, #[comptime] space: &Space) -> Memory {
    let descent = gathered_descent(this, step);
    let cut = comptime!(shifted_cut_unless_paged(this.layout().paging.is_some()));
    descended_to(this, step, space, descent, cut)
}

/// This store one level down, at the tile `step` names, moved by `descent`, cut from this one as
/// `cut` says.
#[cube]
fn descended_to(
    this: &Memory,
    step: &Step,
    #[comptime] space: &Space,
    descent: WindowDescent,
    #[comptime] cut: WindowCut,
) -> Memory {
    let rank = comptime!(this.projection().physical_rank());
    let start = this.window_start().plus(
        descent
            .advances
            .sum(comptime!((0..rank).collect::<Vec<_>>())),
    );
    moved_to(
        this,
        Window::new(
            descent.origin,
            descent.extent,
            this.window().bound.clone(),
            comptime!(this.window().signed),
            comptime!(this.window().boundaries.clone()),
        ),
        comptime!(cut),
        start,
        descent.map,
        // No longer covers the buffer, so no straight-through fill.
        comptime!(Access {
            whole: false,
            overhang: this.access().overhang,
            write: this.access().write,
            copy: this.access().copy.clone(),
            storage: this.access().storage.below(step.depth, &step.level, space),
            delivery: this.access().delivery,
        }),
        comptime!(crate::space::share::unit_share(&step.level, space).under(this.unit_share())),
        // Per level: the level's space still has the dimension the projection dropped.
        comptime!(SplitShare::new(&step.level, &step.space, space).under(this.split_share())),
    )
}

/// A window one level down: where it lies, how far its start moves, and the map it reads through.
#[derive(CubeType, Clone)]
pub struct WindowDescent {
    /// The window's origin along each physical axis, read by the axis's position.
    pub origin: Coords<i32>,
    /// The window's extent along each physical axis, read by the axis's position.
    pub extent: Coords<u32>,
    /// The lines the window's start moves along each physical axis, read by the axis's position
    /// and summed into its new start.
    pub advances: Coords<u32>,
    /// The runtime map the window reads through.
    pub map: RuntimeMap,
}

/// One physical axis of a window one level down under the direct mapping.
#[derive(CubeType, Clone)]
pub struct AxisCut {
    /// The window's origin along the axis.
    pub origin: i32,
    /// The window's extent along the axis, in loads where the level cuts it.
    pub extent_loads: u32,
    /// The lines the window's start moves along the axis.
    pub advance_lines: u32,
}

/// One level down under the direct mapping: per-dimension origin, extent, advance, and integral
/// map.
#[cube]
fn direct_descent(this: &Memory, step: &Step, #[comptime] space: &Space) -> WindowDescent {
    let mut origin = Coords::<i32>::new();
    let mut extent = Coords::<u32>::new();
    let mut advances = Coords::<u32>::new();
    let rank = comptime!(this.projection().physical_rank());
    let load = this.vector_tile(space);

    #[unroll]
    for p in 0..rank {
        let dimension = space.dimension_at(p);
        // A whole dimension over a dynamic extent carries through unmoved.
        let cut = if comptime!(matches!(
            step.level.extent_in(space, dimension),
            Extent::Dynamic
        )) {
            carried_axis(this, p)
        } else {
            cut_axis(this, step, space, load.clone(), p)
        };
        origin.push(cut.origin);
        extent.push(cut.extent_loads);
        advances.push(cut.advance_lines);
    }
    WindowDescent {
        origin,
        extent,
        advances,
        map: RuntimeMap::integral(rank),
    }
}

/// Axis `p` of a window carried through a descent unmoved: its origin, its extent and no
/// advance.
#[cube]
fn carried_axis(this: &Memory, #[comptime] p: usize) -> AxisCut {
    AxisCut {
        origin: this.window().origin.at(p),
        extent_loads: this.window().extent.at(p),
        advance_lines: 0u32,
    }
}

/// Axis `p` of a window cut down to the tile `step` names, `load` a load of this memory over
/// `space`: its origin, its extent and the line advance of its start.
#[cube]
fn cut_axis(
    this: &Memory,
    step: &Step,
    #[comptime] space: &Space,
    #[comptime] load: VectorTile,
    #[comptime] p: usize,
) -> AxisCut {
    let dimension = space.dimension_at(p);
    // The edge counts loads: along a dimension a load spans, over its extent there.
    let edge = comptime!(load.as_stated().loads_in(
        dimension,
        step.level.extent_in(space, dimension).get(),
        space.shape().extent_raw(dimension)
    ));
    let index = step.coord(dimension);
    let from = this.window().origin.at(p);
    let moved = index.times(edge).cast::<u32>();

    let start = from.plus(moved.cast::<i32>());
    let size = comptime!(edge as u32).runtime();
    AxisCut {
        origin: start,
        extent_loads: size,
        advance_lines: advance_along(this, index, from, moved, edge, p),
    }
}

/// The line advance of a window's start moved `moved` lines from `from` along axis `p`, by
/// `index` tiles of `edge` loads.
#[cube]
fn advance_along(
    this: &Memory,
    index: usize,
    from: i32,
    moved: u32,
    #[comptime] edge: usize,
    #[comptime] p: usize,
) -> u32 {
    let projection = comptime!(this.layout().projection.clone());
    let coordinate = comptime!(Dimension(p as u8));
    // Over a storage-tiled dimension the offset is not linear in the coordinate: a step
    // into the next stored tile lands at that tile's stride, so the advance is the
    // difference of the two offsets.
    if projection.carriers(coordinate).len() > 1 {
        tiled_advance(this, from, moved, coordinate)
    } else {
        index.cast::<u32>().times(dimension_offset(
            &projection,
            coordinate,
            comptime!(edge as u32).runtime(),
            &this.layout().physical_shape,
            &this.layout().physical_strides,
        ))
    }
}

/// [`advance_along`](Memory::advance_along) over a storage-tiled `coordinate`: the difference
/// of the offsets of the start moved and unmoved.
#[cube]
fn tiled_advance(this: &Memory, from: i32, moved: u32, #[comptime] coordinate: Dimension) -> u32 {
    let projection = comptime!(this.layout().projection.clone());
    let shape = &this.layout().physical_shape;
    let strides = &this.layout().physical_strides;
    let from = from.cast::<u32>();
    dimension_offset(&projection, coordinate, from.plus(moved), shape, strides).minus(
        dimension_offset(&projection, coordinate, from, shape, strides),
    )
}

/// [`direct_descent`](Memory::direct_descent) under a gathering mapping.
#[cube]
fn gathered_descent(this: &Memory, step: &Step) -> WindowDescent {
    let mut origin = Coords::<i32>::new();
    let mut extent = Coords::<u32>::new();
    let mut advances = Coords::<u32>::new();
    let mut residues = Coords::<u32>::new();
    let projection = comptime!(this.projection().clone());
    let rank = projection.physical_rank();
    let w = comptime!(this.store().vector_size());

    #[unroll]
    for pa in 0..rank {
        let descent = gathered_dimension_descent(&projection, step, this.map(), w, pa);
        origin.push(
            this.window()
                .origin
                .at(pa)
                .plus(descent.moved.cast::<i32>()),
        );
        residues.push(descent.residue);
        extent.push(descent.span);
        // `Projection::validate` keeps a gathered operand untiled: one dimension step is one
        // stride.
        advances.push(descent.moved.times(this.layout().physical_strides.at(pa)));
    }
    let map = RuntimeMap {
        coefficients: this.map().coefficients.clone(),
        residues,
        digit_starts: digit_starts_descent(&projection, step, this.map()),
        digit_radices: this.map().digit_radices.clone(),
    };
    WindowDescent {
        origin,
        extent,
        advances,
        map,
    }
}

/// This store looking at `window` from line `window_start` on; buffer unchanged, and the layout
/// pinned at the window where it reads a pool of pages, cut from this one as `cut` says.
#[cube]
fn moved_to(
    this: &Memory,
    window: Window,
    #[comptime] cut: WindowCut,
    window_start: u32,
    map: RuntimeMap,
    #[comptime] access: Access,
    #[comptime] unit_share: UnitShare,
    #[comptime] split_share: SplitShare,
) -> Memory {
    let layout = this.layout().pinned_at(&window.origin, cut);
    this.relaid(
        layout,
        window,
        window_start,
        map,
        access,
        unit_share,
        split_share,
    )
}

#[cube]
pub fn with_page_entry(this: &Memory, entry: &PageEntry) -> Memory {
    this.relaid(
        this.layout().with_page_entry(entry),
        this.window().clone(),
        this.window_start(),
        this.map().clone(),
        comptime!(this.access().clone()),
        comptime!(this.unit_share()),
        comptime!(this.split_share()),
    )
}

#[cube]
pub fn filled_by(this: &Memory, #[comptime] holder: ComputeScope) -> Memory {
    let fill = comptime!(this.access().copy.clone().held_by(holder));
    moved_to(
        this,
        this.window().clone(),
        comptime!(WindowCut::Unmoved),
        this.window_start(),
        this.map().clone(),
        comptime!(Access {
            copy: fill,
            ..this.access().clone()
        }),
        comptime!(this.unit_share()),
        comptime!(this.split_share()),
    )
}

#[cube]
pub fn placed_at(this: &Memory, #[comptime] dimension: Dimension, coord: u32) -> Memory {
    let proj = comptime!(this.projection().clone());
    let rank = proj.physical_rank();
    let at = comptime!(
        placed_axis(&proj, dimension)
            .filter(|&at| this.layout().projection.carriers(Dimension(at as u8)).len() == 1)
            .unwrap_or_else(|| panic!("{}", Decline::IndexOfAStatedLayout))
    );

    let mut origin = Coords::<i32>::new();
    let mut extent = Coords::<u32>::new();
    #[unroll]
    for p in 0..rank {
        let (start, size) = if p == at {
            (
                this.window().origin.at(p).plus(coord.cast::<i32>()),
                1u32.runtime(),
            )
        } else {
            (this.window().origin.at(p), this.window().extent.at(p))
        };
        origin.push(start);
        extent.push(size);
    }

    let start = this.window_start().plus(coord.times(dimension_offset(
        &this.layout().projection,
        comptime!(Dimension(at as u8)),
        1u32.runtime(),
        &this.layout().physical_shape,
        &this.layout().physical_strides,
    )));

    moved_to(
        this,
        Window::new(
            origin,
            extent,
            this.window().bound.clone(),
            comptime!(this.window().signed),
            comptime!(this.window().boundaries.clone()),
        ),
        comptime!(WindowCut::Shifted),
        start,
        this.map().clone(),
        comptime!(Access {
            whole: false,
            ..this.access().clone()
        }),
        comptime!(this.unit_share()),
        comptime!(this.split_share()),
    )
}

#[cube]
pub fn restricted<H: Numeric>(
    this: &Memory,
    #[comptime] dimension: Dimension,
    #[comptime] index: usize,
) -> Memory {
    let axes = comptime!(RestrictedAxes::of(
        &RestrictedWindow {
            coordinates: &this.projection(),
            positional: &this.layout().projection,
            rows: &this.layout().rows,
            order: this.layout().order,
            paged: this.layout().paging.is_some(),
            gathered: this.source_window().is_some() || this.index().is_some(),
            width: this.store().vector_size(),
            unpacked: this.store().packing().as_stored(),
            boundaries: &this.window().boundaries,
            masks: this.access().overhang.masks(),
        },
        dimension,
    ));
    let (position, physical) = comptime!((axes.position, axes.physical));
    let step = dimension_offset(
        &this.layout().projection,
        comptime!(Dimension(position as u8)),
        1u32.runtime(),
        &this.layout().physical_shape,
        &this.layout().physical_strides,
    );
    let starts = restricted_starts(
        this.window().origin.at(position).cast::<u32>(),
        comptime!(index as u32).runtime(),
        step,
        this.window_start(),
    );
    let layout = BufferLayout {
        physical_shape: this.layout().physical_shape.without_at(physical),
        physical_strides: this.layout().physical_strides.without_at(physical),
        projection: axes.positional.clone(),
        rows: comptime!(this.layout().rows),
        order: comptime!(this.layout().order),
        paging: ComptimeOption::new_None(),
    };
    this.rebased(
        this.store()
            .starting_at_line::<H>(starts.first_line.cast::<usize>()),
        layout,
        this.window().without_axis(position),
        axes.coordinates.clone(),
        starts.window_start,
        RuntimeMap::integral(axes.coordinates.physical_rank()),
        comptime!(Access {
            whole: false,
            ..this.access().clone()
        }),
        comptime!(this.unit_share()),
        comptime!(this.split_share()),
    )
}

/// Where a window [`restricted`] at one index along an axis reads.
#[derive(CubeType, CubeLaunch, CubeHarness, Clone, Copy, Debug, PartialEq, Eq)]
pub struct RestrictedStarts {
    /// The line its buffer is sliced from: the one the index lands on along the axis.
    pub first_line: u32,
    /// Its window's first line in that slice.
    pub window_start: u32,
}

/// The starts of a window whose `window_start` is its first line and whose `origin` along an
/// axis whose coordinate steps `step` lines is held at `index` past it: the slice starts
/// `origin + index` steps in, and the window as many lines earlier in it as the `origin` steps
/// it no longer takes.
///
/// # Assumptions
///
/// The window's first line is at least `origin` steps in, as a window placed along the axis is.
#[cube(harness)]
fn restricted_starts(origin: u32, index: u32, step: u32, window_start: u32) -> RestrictedStarts {
    RestrictedStarts {
        first_line: origin.plus(index).times(step),
        window_start: window_start.minus(origin.times(step)),
    }
}

/// What [`restricted`] reads of a window as it expands: its maps, its buffer's arrangement, its
/// loads and its edges.
struct RestrictedWindow<'a> {
    /// The window's map from its Space's coordinates to its axes.
    coordinates: &'a Projection,
    /// The buffer's map, its dimensions the window's axes by position.
    positional: &'a Projection,
    rows: &'a RowArrangement,
    order: StageOrder,
    paged: bool,
    /// Whether the window is a stage gathered by a stride or an offset, or reads an index table.
    gathered: bool,
    /// Values a load.
    width: usize,
    /// Whether the buffer holds its values as they are served.
    unpacked: bool,
    /// The window's boundary along each axis, none where the list is empty.
    boundaries: &'a [Option<Boundary>],
    /// Whether the window masks a read past its bound ([`Overhang::masks`]).
    masks: bool,
}

/// The axes [`restricted`] drops, and the maps it reads through after.
struct RestrictedAxes {
    /// The window's axis along the dimension held, which is its position in the tile's Space.
    pub position: usize,
    /// The buffer's axis that carries it.
    pub physical: usize,
    /// The window's map without the dimension held ([`Projection::without`]).
    pub coordinates: Projection,
    /// The buffer's map by position without that axis, relabeled by position.
    pub positional: Projection,
}

impl RestrictedAxes {
    /// The axes `window` drops once `dimension` is held at one index.
    ///
    /// # Panics
    ///
    /// Where the window is not one [`Memory::restricted`] serves, naming why.
    fn of(window: &RestrictedWindow<'_>, dimension: Dimension) -> RestrictedAxes {
        assert!(
            window.coordinates.is_direct() && !window.paged && !window.gathered && window.unpacked,
            "Tile::restricted: a window gathered, indexed, paged or packed is not restricted; \
             restrict a window whose buffer each dimension addresses directly"
        );
        assert!(
            window.rows.swizzle().is_none() && window.order == StageOrder::AsSource,
            "Tile::restricted: a stage whose rows are swizzled, or laid in another order than its \
             Space's, moves with its coordinates; restrict a stage laid in order"
        );
        let position = window.coordinates.position(dimension);
        let axis = Dimension(position as u8);
        let physical = window
            .positional
            .own_axis(axis)
            .filter(|_| outside_a_load(position, window.coordinates.logical_rank(), window.width));
        let Some(physical) = physical else {
            panic!(
                "Tile::restricted: {dimension:?} should lie alone on one axis of the buffer, \
                 outside a load of {} values",
                window.width
            )
        };
        assert!(
            !window.masks || window.boundaries.get(position).copied().flatten().is_none(),
            "Tile::restricted: this window masks or clamps {dimension:?} past its edge, which a \
             restriction would drop; restrict a window that lies inside its buffer along it"
        );
        RestrictedAxes {
            position,
            physical,
            coordinates: window.coordinates.without(dimension),
            positional: window.positional.without(axis).positional(),
        }
    }
}

/// Whether axis `at` of `rank` lies outside a load of `width` values, which holds values of the
/// innermost axis alone: what bounding a window by elements along it, or holding it at one, needs.
fn outside_a_load(at: usize, rank: usize, width: usize) -> bool {
    width == 1 || at + 1 < rank
}

#[cube]
pub fn revectored<H: Numeric>(this: &Memory, #[comptime] width: usize) -> Memory {
    let old_width = comptime!(this.store().vector_size());
    comptime!(assert!(
        width > 0 && width.is_multiple_of(old_width),
        "Tile::revectored: width {width} must be a positive multiple of current vector_size {old_width}"
    ));
    let ratio = comptime!(width / old_width);
    comptime!(assert!(
        this.address() == AddressSpace::Shared,
        "Tile::revectored: only shared-memory tiles can be revectored"
    ));
    comptime!(assert!(
        this.store().packing() == Packing::Plain,
        "Tile::revectored: only plain (unpacked) tiles can be revectored"
    ));
    comptime!(assert!(
        this.store().stored_tiles().is_empty(),
        "Tile::revectored: storage-tiled buffers cannot be revectored"
    ));
    comptime!(assert!(
        this.access().storage == WindowStorage::Stored(Storage::Strided),
        "Tile::revectored: only strided storage can be revectored"
    ));
    comptime!(assert!(
        this.access().overhang == Overhang::Never,
        "Tile::revectored: only Overhang::Never tiles can be revectored"
    ));
    comptime!(assert!(
        this.projection().is_direct() && !this.layout().projection.is_tiled(),
        "Tile::revectored: only direct, untiled projections can be revectored"
    ));
    comptime!(assert!(
        this.layout().rows == RowArrangement::InOrder
            && this.layout().order == StageOrder::AsSource,
        "Tile::revectored: only dense, unswizzled stages in source order can be revectored"
    ));
    comptime!(assert!(
        this.layout().paging.is_none()
            && this.source_window().is_none()
            && this.index().is_none(),
        "Tile::revectored: paged, gathered or indexed tiles cannot be revectored"
    ));
    let first_line = this.store().first_line();
    comptime!(assert!(
        first_line.is_some_and(|line| line.is_multiple_of(ratio)),
        "Tile::revectored: first_line {first_line:?} must be known and divisible by {ratio}"
    ));
    let ws = this.window_start().constant();
    comptime!(assert!(
        ws.is_some_and(|start| (start as usize).is_multiple_of(ratio)),
        "Tile::revectored: window_start {ws:?} must be known and divisible by {ratio}"
    ));
    let rank = comptime!(this.projection().physical_rank());
    comptime!(assert!(
        rank >= 1,
        "Tile::revectored: tile must have at least one axis"
    ));
    let last = comptime!(rank - 1);

    let mut physical_shape = Coords::<u32>::new();
    let mut physical_strides = Coords::<u32>::new();
    let mut origin = Coords::<i32>::new();
    let mut extent = Coords::<u32>::new();
    let mut bound = Coords::<u32>::new();

    #[unroll]
    for p in 0..rank {
        if comptime!(p == last) {
            let s_val = this.layout().physical_shape.at(p).constant();
            let st_val = this.layout().physical_strides.at(p).constant();
            let o_val = this.window().origin.at(p).constant();
            let e_val = this.window().extent.at(p).constant();
            let b_val = this.window().bound.at(p).constant();
            comptime!(assert!(
                s_val.is_some_and(|v| (v as usize).is_multiple_of(ratio)),
                "Tile::revectored: innermost physical shape {s_val:?} must be known and divisible by {ratio}"
            ));
            comptime!(assert!(
                st_val == Some(1),
                "Tile::revectored: innermost physical stride {st_val:?} must be 1"
            ));
            comptime!(assert!(
                o_val.is_some_and(|v| (v as usize).is_multiple_of(ratio)),
                "Tile::revectored: innermost window origin {o_val:?} must be known and divisible by {ratio}"
            ));
            comptime!(assert!(
                e_val.is_some_and(|v| (v as usize).is_multiple_of(ratio)),
                "Tile::revectored: innermost window extent {e_val:?} must be known and divisible by {ratio}"
            ));
            comptime!(assert!(
                b_val.is_some_and(|v| (v as usize).is_multiple_of(ratio)),
                "Tile::revectored: innermost window bound {b_val:?} must be known and divisible by {ratio}"
            ));
            physical_shape.push(comptime!((s_val.unwrap() as usize / ratio) as u32).runtime());
            physical_strides.push(1u32);
            origin.push(comptime!((o_val.unwrap() as usize / ratio) as i32).runtime());
            extent.push(comptime!((e_val.unwrap() as usize / ratio) as u32).runtime());
            bound.push(comptime!((b_val.unwrap() as usize / ratio) as u32).runtime());
        } else {
            let st_val = this.layout().physical_strides.at(p).constant();
            comptime!(assert!(
                st_val.is_some_and(|v| (v as usize).is_multiple_of(ratio)),
                "Tile::revectored: outer stride on axis {p} ({st_val:?}) must be known and divisible by {ratio}"
            ));
            physical_shape.push(this.layout().physical_shape.at(p));
            physical_strides.push(comptime!((st_val.unwrap() as usize / ratio) as u32).runtime());
            origin.push(this.window().origin.at(p));
            extent.push(this.window().extent.at(p));
            bound.push(this.window().bound.at(p));
        }
    }

    if comptime!(ratio == 1) {
        this.clone()
    } else {
        let size!(W) = width;
        let store = this.store().revectored::<H, W>(ratio);
        let layout = BufferLayout {
            physical_shape,
            physical_strides,
            projection: comptime!(this.layout().projection.clone()),
            rows: comptime!(this.layout().rows),
            order: comptime!(this.layout().order),
            paging: ComptimeOption::new_None(),
        };
        let window = Window::new(
            origin,
            extent,
            bound,
            comptime!(this.window().signed),
            comptime!(this.window().boundaries.clone()),
        );
        let window_start = comptime!((ws.unwrap() as usize / ratio) as u32).runtime();
        this.rebased(
            store,
            layout,
            window,
            comptime!(this.projection().clone()),
            window_start,
            RuntimeMap::integral(rank),
            comptime!(this.access().clone()),
            comptime!(this.unit_share()),
            comptime!(this.split_share()),
        )
    }
}

#[cube]
pub fn within(
    this: &Memory,
    #[comptime] dimension: Dimension,
    from: usize,
    until: usize,
) -> Memory {
    let first = from.constant();
    let moved = comptime!(first != Some(0));
    let proj = comptime!(this.projection().clone());
    comptime!(assert!(
        proj.untiled().is_direct() && !proj.is_tiled(),
        "Memory::within: placing a window at an element needs a direct, untiled mapping"
    ));
    let rank = proj.physical_rank();
    let at = proj.position(dimension);
    comptime!(assert!(
        outside_a_load(at, rank, this.store().vector_size()),
        "Memory::within: a window bounds {dimension:?} by elements, and this operand is read \
         {} a line along it",
        this.store().vector_size()
    ));

    // Past `until` the window reads zero, and a masked read fills every axis with one value.
    let boundaries = comptime!(zeroed_along(&this.window().boundaries, rank, at));
    comptime!(assert!(
        BoundaryModes { modes: &boundaries }.identity().is_none(),
        "Memory::within: a window reads zero past `until` along {dimension:?}, so no other \
         dimension of it should read a monoid's identity but the sum's past its edge; it reads {:?}'s",
        BoundaryModes { modes: &boundaries }.identity()
    ));

    let mut origin = Coords::<i32>::new();
    let mut bound = Coords::<u32>::new();
    #[unroll]
    for p in 0..rank {
        let (start, edge) = within_axis(this, p, at, from, until);
        origin.push(start);
        bound.push(edge);
    }

    let start = this
        .window_start()
        .plus(from.cast::<u32>().times(dimension_offset(
            &this.layout().projection,
            comptime!(Dimension(at as u8)),
            1u32.runtime(),
            &this.layout().physical_shape,
            &this.layout().physical_strides,
        )));

    moved_to(
        this,
        Window::new(
            origin,
            this.window().extent.clone(),
            bound,
            comptime!(this.window().signed),
            boundaries.clone(),
        ),
        comptime!(cut_where_moved(moved)),
        start,
        this.map().clone(),
        // `until` is a runtime bound, so the window masks from here down; where it masked
        // nothing before, only the run's end needs it.
        comptime!(Access {
            whole: false,
            overhang: overhang_within_run(this.access().overhang),
            write: this.access().write,
            copy: this.access().copy.clone(),
            storage: this.access().storage,
            delivery: this.access().delivery,
        }),
        comptime!(this.unit_share()),
        comptime!(this.split_share()),
    )
}

/// Axis `p` of a window placed [`within`](Memory::within) `from..until` along axis `at`: its
/// origin and its bound.
#[cube]
fn within_axis(
    this: &Memory,
    #[comptime] p: usize,
    #[comptime] at: usize,
    from: usize,
    until: usize,
) -> (i32, u32) {
    if p == at {
        placed_axis_within(this, p, from, until)
    } else {
        (this.window().origin.at(p), this.window().bound.at(p))
    }
}

/// Axis `p` of a window moved `from` elements on and bounded at `until`: its origin and its bound.
#[cube]
fn placed_axis_within(
    this: &Memory,
    #[comptime] p: usize,
    from: usize,
    until: usize,
) -> (i32, u32) {
    (
        this.window().origin.at(p).plus(from.cast::<i32>()),
        this.window().bound.at(p).min_with(until.cast::<u32>()),
    )
}

/// The cut of a window placed within a range, shifted where its start `moved`.
fn cut_where_moved(moved: bool) -> WindowCut {
    if moved {
        WindowCut::Shifted
    } else {
        WindowCut::Unmoved
    }
}

#[cube]
pub fn rebased_along<H: Numeric>(
    this: &Memory,
    #[comptime] axis: usize,
    from: usize,
    shift: i32,
    extent: usize,
) -> Memory {
    let rank = comptime!(this.projection().physical_rank());
    comptime!(assert!(
        axis < rank,
        "Memory::rebased_along: axis {axis} should be one of the buffer's {rank} axes"
    ));
    comptime!(assert!(
        axis + 1 < rank || this.store().vector_size() == 1,
        "Memory::rebased_along: a buffer read a line at a time along its innermost axis cannot \
         start between two lines"
    ));
    comptime!(assert!(
        !this.layout().paging.is_some(),
        "Memory::rebased_along: a pool of pages has no one start to move"
    ));
    comptime!(assert!(
        matches!(
            this.access().storage,
            WindowStorage::Stored(Storage::Strided)
        ),
        "Memory::rebased_along: only a strided buffer, addressed from its start, can be rebased"
    ));
    let first_line = from
        .cast::<u32>()
        .times(this.layout().physical_strides.at(axis));
    let mut origin = Coords::<i32>::new();
    let mut bound = Coords::<u32>::new();
    #[unroll]
    for p in 0..rank {
        let (start, edge) = rebased_axis(this, p, axis, shift, extent);
        origin.push(start);
        bound.push(edge);
    }
    this.rebased(
        this.store()
            .starting_at_line::<H>(first_line.cast::<usize>()),
        this.layout().clone(),
        Window::new(
            origin,
            this.window().extent.clone(),
            bound,
            comptime!(true),
            comptime!(this.window().boundaries.clone()),
        ),
        comptime!(this.projection().clone()),
        this.window_start(),
        this.map().clone(),
        comptime!(Access {
            whole: false,
            overhang: Overhang::Masked,
            write: this.access().write,
            copy: this.access().copy.clone(),
            storage: this.access().storage,
            delivery: this.access().delivery,
        }),
        comptime!(this.unit_share()),
        comptime!(this.split_share()),
    )
}

/// Axis `p` of a window [`rebased_along`] axis `at`: its origin and its bound.
#[cube]
fn rebased_axis(
    this: &Memory,
    #[comptime] p: usize,
    #[comptime] at: usize,
    shift: i32,
    extent: usize,
) -> (i32, u32) {
    if p == at {
        (
            this.window().origin.at(p).plus(shift),
            extent.cast::<u32>(),
        )
    } else {
        (this.window().origin.at(p), this.window().bound.at(p))
    }
}

/// `overhang` under a runtime bound: a window that masked nothing masks the run's end.
fn overhang_within_run(overhang: Overhang) -> Overhang {
    match overhang {
        Overhang::Never | Overhang::Fits => Overhang::Run,
        overhang => overhang,
    }
}

/// Where the cut starts along each flattened dimension: the window's start plus the cut's.
#[cube]
fn digit_starts_descent(
    #[comptime] projection: &Projection,
    cut: &Step,
    map: &RuntimeMap,
) -> Coords<u32> {
    let dimensions = projection.digit_dimensions();
    let mut starts = Coords::<u32>::new();
    #[unroll]
    for i in 0..dimensions.len() {
        let dimension = comptime!(dimensions[i]);
        let edge = comptime!(cut.level.extent_in(&cut.space, dimension).get() as u32);
        starts.push(
            map.digit_starts
                .at(i)
                .plus(cut.coord(dimension).cast::<u32>().times(edge.runtime())),
        );
    }
    starts
}

/// One gathered physical axis's descent: its window move, leftover phase and receptive field.
/// A digit term moves no window and spans the whole digit ([`digit_starts_descent`]).
#[cube]
fn gathered_dimension_descent(
    #[comptime] projection: &Projection,
    cut: &Step,
    map: &RuntimeMap,
    #[comptime] vector_size: usize,
    #[comptime] pa: usize,
) -> AxisDescent {
    let axis_map = projection.physical_axis(pa);
    let n = axis_map.as_stated().terms.len();
    let picks = comptime!((0..n).collect::<Vec<_>>());
    let lined = pa == projection.physical_rank() - 1;

    let mut terms = Coords::<u32>::new();
    // Receptive-field terms `(edge - 1) * |scale|`; each branch adds the leading `1`.
    let mut spans = Coords::<u32>::new();
    #[unroll]
    for t in 0..n {
        let term = comptime!(axis_map.as_stated().terms[t]);
        let edge = comptime!(cut.level.extent_in(&cut.space, term.dimension).get());
        let (moved, span) =
            term_descent(cut, map, projection, term, edge, lined, vector_size, pa, t);
        terms.push(moved);
        spans.push(span);
    }
    let advance = terms.sum(picks.clone());

    if !axis_map.as_stated().is_rational() {
        whole_descent(projection, cut, &spans, advance, lined, vector_size, pa)
    } else {
        rational_descent(projection, map, &spans, advance, pa)
    }
}

/// Term `t` of gathered axis `pa`, `edge` wide under the cut: its move and its receptive-field
/// span, in lines of `vector_size` where the axis is `lined`.
#[cube]
fn term_descent(
    cut: &Step,
    map: &RuntimeMap,
    #[comptime] projection: &Projection,
    #[comptime] term: DimensionTerm,
    #[comptime] edge: usize,
    #[comptime] lined: bool,
    #[comptime] vector_size: usize,
    #[comptime] pa: usize,
    #[comptime] t: usize,
) -> (u32, u32) {
    match (term.scale, term.digit) {
        (Scale::Static(s), Some(_)) => digit_term(term, edge, s),
        (Scale::Static(s), None) => static_term(cut, term, edge, s, lined, vector_size),
        // No line division: `Projection::validate` keeps the innermost dimension a static
        // identity.
        (Scale::Dynamic { .. }, _) => dynamic_term(cut, map, projection, term, edge, pa, t),
    }
}

/// The descent of a rational axis `pa`, whose divisor divides its `advance` past its residue,
/// and the receptive field its `spans` reach from the phase left.
#[cube]
fn rational_descent(
    #[comptime] projection: &Projection,
    map: &RuntimeMap,
    spans: &Coords<u32>,
    advance: u32,
    #[comptime] pa: usize,
) -> AxisDescent {
    let axis_map = projection.physical_axis(pa);
    let picks = comptime!((0..axis_map.as_stated().terms.len()).collect::<Vec<_>>());
    // No `/ vector_size`: `Projection::validate` forces width `1` on a rational innermost
    // dimension.
    let numerator = advance.plus(map.residues.at(pa));
    let field = spans.sum(picks);
    match axis_map.as_stated().divisor {
        Divisor::Static(d) => divided_descent(numerator, field, comptime!(d as u32)),
        Divisor::Dynamic { .. } => divided_descent(
            numerator,
            field,
            map.coefficients
                .at(projection.dynamic_divisor_index(pa).unwrap()),
        ),
    }
}

/// A digit term's move and receptive-field span over a cut `edge` wide, under static `scale`: no
/// move, and the whole digit.
#[cube]
fn digit_term(
    #[comptime] term: DimensionTerm,
    #[comptime] edge: usize,
    #[comptime] scale: isize,
) -> (u32, u32) {
    (
        comptime!(0u32).runtime(),
        comptime!((term.largest_coordinate(edge) * scale.unsigned_abs()) as u32).runtime(),
    )
}

/// A term's move under static `scale` and its receptive-field span over a cut `edge` wide, in
/// lines of `vector_size` where it is `lined`.
#[cube]
fn static_term(
    cut: &Step,
    #[comptime] term: DimensionTerm,
    #[comptime] edge: usize,
    #[comptime] scale: isize,
    #[comptime] lined: bool,
    #[comptime] vector_size: usize,
) -> (u32, u32) {
    let step_sign = scale.signum();
    let s = scale.unsigned_abs();
    let step = comptime!(term_step(&cut.space, term, edge, s, lined, vector_size));
    // A backward step wraps to its two's complement, so the sum subtracts it.
    let step = comptime!((step as isize * step_sign) as u32);
    (
        cut.coord(term.dimension).cast::<u32>().times(step),
        comptime!(((edge - 1) * s) as u32).runtime(),
    )
}

/// A term's move under its dynamic scale, coefficient `t` of axis `pa`, and its receptive-field
/// span over a cut `edge` wide.
#[cube]
fn dynamic_term(
    cut: &Step,
    map: &RuntimeMap,
    #[comptime] projection: &Projection,
    #[comptime] term: DimensionTerm,
    #[comptime] edge: usize,
    #[comptime] pa: usize,
    #[comptime] t: usize,
) -> (u32, u32) {
    let coefficient = map
        .coefficients
        .at(projection.dynamic_scale_index(pa, t).unwrap());
    (
        cut.coord(term.dimension)
            .cast::<u32>()
            .times(comptime!(edge as u32).runtime())
            .times(coefficient),
        comptime!((edge - 1) as u32).runtime().times(coefficient),
    )
}

/// The descent of axis `pa` when no divisor divides it: its `advance`, no phase, and its
/// receptive field, counted in lines of `vector_size` where it is `lined`.
#[cube]
fn whole_descent(
    #[comptime] projection: &Projection,
    cut: &Step,
    spans: &Coords<u32>,
    advance: u32,
    #[comptime] lined: bool,
    #[comptime] vector_size: usize,
    #[comptime] pa: usize,
) -> AxisDescent {
    let axis_map = projection.physical_axis(pa);
    let picks = comptime!((0..axis_map.as_stated().terms.len()).collect::<Vec<_>>());
    let span = if !axis_map.as_stated().has_dynamic_scale() {
        comptime!(static_span(
            projection,
            &cut.level,
            &cut.space,
            lined,
            vector_size,
            pa
        ))
        .runtime()
    } else {
        spans.sum(picks).plus(1)
    };
    AxisDescent {
        moved: advance,
        residue: 0u32,
        span,
    }
}

/// One gathered physical axis of a window one level down.
#[derive(CubeType, CubeLaunch, CubeHarness, Clone, Copy, Debug, PartialEq, Eq)]
pub struct AxisDescent {
    /// How far the window's origin moves along the axis, in positions of the axis.
    pub moved: u32,
    /// The phase the move leaves within the axis's divisor, in positions of the axis, `0` where
    /// none divides it.
    pub residue: u32,
    /// The receptive field the window reaches along the axis from that phase, in positions of the
    /// axis.
    pub span: u32,
}

/// The descent of an axis `divisor` divides: the window move and leftover phase of `numerator`,
/// and the receptive field `field` reaches from that phase.
#[cube(harness)]
fn divided_descent(numerator: u32, field: u32, divisor: u32) -> AxisDescent {
    let residue = numerator.remainder(divisor);
    AxisDescent {
        moved: numerator.divided_by(divisor),
        residue,
        span: field.plus(residue).divided_by(divisor).plus(1),
    }
}

/// How far a term of static scale magnitude `s` moves the window per step of a cut `edge` wide:
/// in lines of `vector_size` where the axis is `lined`, which must start each step on a line.
fn term_step(
    space: &Space,
    term: DimensionTerm,
    edge: usize,
    s: usize,
    lined: bool,
    vector_size: usize,
) -> usize {
    if lined {
        lined_step(space, term, edge, s, vector_size)
    } else {
        edge * s
    }
}

/// [`term_step`] on the innermost axis, counted in lines of `vector_size`.
fn lined_step(
    space: &Space,
    term: DimensionTerm,
    edge: usize,
    s: usize,
    vector_size: usize,
) -> usize {
    assert!(
        (edge * s).is_multiple_of(vector_size)
            || matches!(space.shape().extent_raw(term.dimension), Extent::Static(x) if x == edge),
        "Memory::at: the innermost edge {edge} of {:?} is neither a whole number \
         of {vector_size}-wide lines nor the dimension's whole extent, so a step would \
         start mid-line",
        term.dimension
    );
    edge * s / vector_size
}

/// The receptive field of static axis `pa` over the cut `level` makes of `space`, in lines of
/// `vector_size` where it is `lined`.
fn static_span(
    projection: &Projection,
    level: &Level,
    space: &Space,
    lined: bool,
    vector_size: usize,
    pa: usize,
) -> u32 {
    let s = projection.span(pa, |a| level.extent_in(space, a).get());
    let span = if lined { s / vector_size } else { s };
    span as u32
}

/// The window's extent along each of its `rank` axes in loads, where `level` fixes it, over a
/// store of `stored_tiles` read `width` values a load.
fn level_edges(
    stored_tiles: &[(Dimension, usize)],
    width: usize,
    level: &Level,
    space: &Space,
    rank: usize,
) -> Vec<Option<usize>> {
    let load = VectorTile::new(stored_tiles, space.dimension_at(space.rank() - 1), width)
        .unwrap_or_else(|why| panic!("Memory: {width} values a load: {why}"));
    (0..rank)
        .map(|p| load_edge(&load, level, space, space.dimension_at(p)))
        .collect()
}

/// The extent `level` fixes along `dimension` of `space`, in `load`s; `None` where it is dynamic.
fn load_edge(
    load: &VectorTile,
    level: &Level,
    space: &Space,
    dimension: Dimension,
) -> Option<usize> {
    match level.extent_in(space, dimension) {
        Extent::Dynamic => None,
        edge => Some(load.as_stated().loads_in(
            dimension,
            edge.get(),
            space.shape().extent_raw(dimension),
        )),
    }
}

/// The cut of a gathered window, whose origin moves by runtime amounts; never a `paged` one.
fn shifted_cut_unless_paged(paged: bool) -> WindowCut {
    assert!(
        !paged,
        "Memory::at: a pool of pages is read through a direct mapping only"
    );
    WindowCut::Shifted
}

/// The cut of a direct window of the operand's box `operand` to the tile `level` makes of `parent`,
/// `edges` along each of its `rank` axes: nested where it is `paged` and every tile lies inside the
/// window it is cut from.
fn level_cut(
    edges: Vec<Option<usize>>,
    paged: bool,
    level: &Level,
    parent: &Space,
    operand: &Space,
    rank: usize,
    max_cube_count: (u32, u32, u32),
) -> WindowCut {
    let nested = paged
        && (0..rank).all(|p| {
            let dimension = operand.dimension_at(p);
            edges[p].is_none()
                || (matches!(operand.shape().extent_raw(dimension), Extent::Static(_))
                    && !level.overhangs_within(parent, operand, dimension, max_cube_count))
        });
    WindowCut::Level { edges, nested }
}

/// `boundaries` over `rank` axes, every axis unchecked where it names none, with axis `at` zeroed
/// past its bound.
fn zeroed_along(
    boundaries: &SmallVec<[Option<Boundary>; MAX_RANK]>,
    rank: usize,
    at: usize,
) -> SmallVec<[Option<Boundary>; MAX_RANK]> {
    let mut boundaries = boundaries.clone();
    if boundaries.is_empty() {
        boundaries = (0..rank).map(|_| None).collect();
    }
    boundaries[at] = Some(Boundary::Zero);
    boundaries
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::projection::axis_map::PhysicalAxisMap;
    use crate::stage::base::StageStorage;
    use crate::tile::kind::base::TileKindExpand;
    use crate::tile::kind::memory::stage::{SmemStage, StageOwner};
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    const A: Dimension = Dimension(0);
    const S: Dimension = Dimension(1);
    const B: Dimension = Dimension(2);

    /// A window over `[A, S, B]` that reads its buffer directly, one value a load, masking past
    /// its edge as `boundaries` say where `masks`.
    fn direct_window<'a>(
        projection: &'a Projection,
        rows: &'a RowArrangement,
        boundaries: &'a [Option<Boundary>],
    ) -> RestrictedWindow<'a> {
        RestrictedWindow {
            coordinates: projection,
            positional: projection,
            rows,
            order: StageOrder::AsSource,
            paged: false,
            gathered: false,
            width: 1,
            unpacked: true,
            boundaries,
            masks: true,
        }
    }

    /// The slice starts where the index lands past the window's origin, and the window as far
    /// before its old start as the origin's steps it no longer takes.
    #[test]
    fn a_restriction_slices_at_its_index_past_the_origin() {
        let starts = restricted_starts::harness::<TestRuntime>(2, 1, 6, 20);
        let want = RestrictedStarts {
            first_line: 18,
            window_start: 8,
        };
        assert_eq!(starts, want);
    }

    /// A window masking past its edge along another dimension than the one held is restricted,
    /// its axis and map there dropped.
    #[test]
    fn a_window_masked_along_another_dimension_is_restricted() {
        let projection = Projection::direct(&[A, S, B]);
        let boundaries = [Some(Boundary::Zero), None, Some(Boundary::Zero)];
        let axes = RestrictedAxes::of(
            &direct_window(&projection, &RowArrangement::InOrder, &boundaries),
            S,
        );
        assert_eq!((axes.position, axes.physical), (1, 1));
        assert_eq!(axes.coordinates.dimensions(), &[A, B]);
    }

    #[test]
    #[should_panic(expected = "masks or clamps")]
    fn a_window_masked_along_the_held_dimension_is_not_restricted() {
        let projection = Projection::direct(&[A, S, B]);
        let boundaries = [None, Some(Boundary::Zero), None];
        RestrictedAxes::of(
            &direct_window(&projection, &RowArrangement::InOrder, &boundaries),
            S,
        );
    }

    #[test]
    #[should_panic(expected = "a window gathered, indexed, paged or packed")]
    fn a_gathered_window_is_not_restricted() {
        let projection = Projection::direct(&[A, S, B]);
        let window = RestrictedWindow {
            gathered: true,
            ..direct_window(&projection, &RowArrangement::InOrder, &[])
        };
        RestrictedAxes::of(&window, S);
    }

    #[test]
    #[should_panic(expected = "laid in another order")]
    fn a_stage_laid_along_a_run_is_not_restricted() {
        let projection = Projection::direct(&[A, S, B]);
        let window = RestrictedWindow {
            order: StageOrder::AlongRun {
                dimension: B,
                run: 4,
            },
            ..direct_window(&projection, &RowArrangement::InOrder, &[])
        };
        RestrictedAxes::of(&window, S);
    }

    #[test]
    #[should_panic(expected = "outside a load of 2 values")]
    fn a_dimension_inside_a_load_is_not_restricted() {
        let projection = Projection::direct(&[A, S, B]);
        let window = RestrictedWindow {
            width: 2,
            ..direct_window(&projection, &RowArrangement::InOrder, &[])
        };
        RestrictedAxes::of(&window, B);
    }

    #[test]
    #[should_panic(expected = "should lie alone on one axis of the buffer")]
    fn a_dimension_sharing_an_axis_is_not_restricted() {
        let coordinates = Projection::direct(&[A, S, B]);
        let shared = Projection::new(
            &[A, S, B],
            &[
                PhysicalAxisMap::affine(&[(A, 1), (S, 4)]),
                PhysicalAxisMap::of(B),
            ],
        );
        let window = RestrictedWindow {
            positional: &shared,
            ..direct_window(&coordinates, &RowArrangement::InOrder, &[])
        };
        RestrictedAxes::of(&window, S);
    }

    /// A numerator past a multiple of the divisor moves by the quotient and leaves the remainder as
    /// the phase, which the receptive field then reaches from.
    #[test]
    fn a_divided_axis_keeps_the_remainder_as_its_phase() {
        let descent = divided_descent::harness::<TestRuntime>(7, 5, 3);
        let want = AxisDescent {
            moved: 2,
            residue: 1,
            span: 3,
        };
        assert_eq!(descent, want);
    }

    /// A numerator on a multiple of the divisor leaves no phase, and a field of nothing spans one.
    #[test]
    fn a_divided_axis_on_a_multiple_leaves_no_phase() {
        let descent = divided_descent::harness::<TestRuntime>(6, 0, 3);
        let want = AxisDescent {
            moved: 2,
            residue: 0,
            span: 1,
        };
        assert_eq!(descent, want);
    }

    /// A divisor of one moves the whole numerator and reaches one past the field.
    #[test]
    fn a_divisor_of_one_moves_the_whole_numerator() {
        let descent = divided_descent::harness::<TestRuntime>(5, 4, 1);
        let want = AxisDescent {
            moved: 5,
            residue: 0,
            span: 5,
        };
        assert_eq!(descent, want);
    }

    #[test]
    #[should_panic(expected = "Memory::within: a window bounds")]
    fn within_at_zero_refuses_vectorized_innermost_axis() {
        use crate::test_scope::test_scope;
        const M: Dimension = Dimension(0);
        const N: Dimension = Dimension(1);
        let scope = test_scope();
        let space = Space::new(&[(M, 4), (N, 16)]);
        let stage = SmemStage {
            space,
            vector_size: 4,
            storage: StageStorage::STRIDED,
            units: None,
            alignment: None,
            owner: StageOwner::CUBE,
        };
        let tile = Memory::__expand_smem_owned::<f32>(&scope, &stage);
        let TileKindExpand::Memory(memory) = tile.kind() else {
            panic!("smem_owned should produce a memory tile");
        };
        let from: NativeExpand<usize> = 0usize.into_expand(&scope);
        let until: NativeExpand<usize> = 8usize.into_expand(&scope);
        within::expand(&scope, memory, N, from, until);
    }

    #[test]
    fn revectored_widens_dense_strided_smem_before_and_after_restricted() {
        use crate::test_scope::test_scope;
        let scope = test_scope();
        let space = Space::new(&[(A, 4), (S, 2), (B, 16)]);
        let stage = SmemStage {
            space,
            vector_size: 1,
            storage: StageStorage::STRIDED,
            units: None,
            alignment: Some(crate::operand::copy_engine::CopyEngine::TMA_STAGE_ALIGNMENT),
            owner: StageOwner::CUBE,
        };
        let tile = Memory::__expand_smem_owned::<half::bf16>(&scope, &stage);
        let wide = tile.__expand_revectored_method(&scope, 8);
        assert_eq!(wide.__expand_vector_size_method(&scope), 8);
        let role0 = wide.__expand_restricted_method(&scope, S, 0);
        let role1 = wide.__expand_restricted_method(&scope, S, 1);
        assert_eq!(role0.__expand_vector_size_method(&scope), 8);
        assert_eq!(role1.__expand_vector_size_method(&scope), 8);

        // Also valid when revectored after restriction (first_line = 16, divisible by 8).
        let after = tile
            .__expand_restricted_method(&scope, S, 1)
            .__expand_revectored_method(&scope, 8);
        assert_eq!(after.__expand_vector_size_method(&scope), 8);
    }

    #[test]
    #[should_panic(expected = "innermost physical shape")]
    fn revectored_refuses_unaligned_innermost_shape() {
        use crate::test_scope::test_scope;
        let scope = test_scope();
        let space = Space::new(&[(B, 12)]);
        let stage = SmemStage {
            space,
            vector_size: 1,
            storage: StageStorage::STRIDED,
            units: None,
            alignment: Some(crate::operand::copy_engine::CopyEngine::TMA_STAGE_ALIGNMENT),
            owner: StageOwner::CUBE,
        };
        let tile = Memory::__expand_smem_owned::<half::bf16>(&scope, &stage);
        let _ = tile.__expand_revectored_method(&scope, 8);
    }

    #[test]
    #[should_panic(expected = "outer stride")]
    fn revectored_refuses_unaligned_outer_stride() {
        use crate::test_scope::test_scope;
        let scope = test_scope();
        let space = Space::new(&[(A, 4), (B, 12)]);
        let stage = SmemStage {
            space,
            vector_size: 1,
            storage: StageStorage::STRIDED,
            units: None,
            alignment: Some(crate::operand::copy_engine::CopyEngine::TMA_STAGE_ALIGNMENT),
            owner: StageOwner::CUBE,
        };
        let tile = Memory::__expand_smem_owned::<half::bf16>(&scope, &stage);
        let _ = tile.__expand_revectored_method(&scope, 8);
    }

    #[test]
    #[should_panic(expected = "first_line")]
    fn revectored_refuses_unaligned_first_line() {
        use crate::test_scope::test_scope;
        let scope = test_scope();
        let space = Space::new(&[(A, 4), (S, 2), (B, 12)]);
        let stage = SmemStage {
            space,
            vector_size: 1,
            storage: StageStorage::STRIDED,
            units: None,
            alignment: Some(crate::operand::copy_engine::CopyEngine::TMA_STAGE_ALIGNMENT),
            owner: StageOwner::CUBE,
        };
        let tile = Memory::__expand_smem_owned::<half::bf16>(&scope, &stage);
        let role1 = tile.__expand_restricted_method(&scope, S, 1);
        let _ = role1.__expand_revectored_method(&scope, 8);
    }
}
