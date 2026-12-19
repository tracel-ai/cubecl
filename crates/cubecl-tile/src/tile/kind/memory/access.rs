//! Reading, writing and windowing a [`Memory`]: cooperative fills, the views a leaf reads and
//! writes through, and [`at`](Memory::at).
//! Cooperative fills assume every unit their destination's level names ([`Level::copied_by`])
//! runs them: the
//! cube's, or, for a stage one plane owns, that plane's.

use crate::algebra::constant::{Integer, IntegerExpand};
use crate::layout::projection::carriers::dimension_offset;
use crate::tile::kind::base::TileKindExpand;
use crate::tile::kind::memory::base::{Access, Guard, MemoryExpand, Overhang, WindowStorage};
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
use crate::tile::kind::raw::SliceGeometry;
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
    comptime!({
        const CALLER: &str = "Memory::contiguous_layout";
        this.layout().rows.assert_in_order(
            CALLER,
            "a window inside one storage tile is addressed as one run",
        );
    });
    let positional = comptime!(this.layout().projection.clone());
    let rank = positional.coordinate_rank();
    let mut strides = Coords::<u32>::new();
    #[unroll]
    for c in 0..rank {
        let dimension = comptime!(positional.dimensions()[c]);
        let inner = this.layout().stepping_carrier(dimension);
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
    let axis = if comptime!(this.projection().is_direct()) {
        direct_row_axis(this, row)
    } else {
        comptime!(
            this.layout()
                .projection
                .physical_rank()
                .checked_sub(2)
                .expect(
                    "Memory::row_stride_at: a gathered window should have at least two physical \
                     axes"
                )
        )
    };
    this.layout()
        .physical_strides
        .at(axis)
        .times(comptime!(this.store().vector_size() as u32).runtime())
}

/// The physical axis a direct window's rows step along, checking that one load spans a single
/// element along `row`.
#[cube]
fn direct_row_axis(this: &Memory, #[comptime] row: usize) -> comptime_type!(usize) {
    comptime!(assert_unvectorized_row(
        &this.store().stored_tiles(),
        this.projection().dimensions(),
        this.store().vector_size(),
        row,
    ));
    let dimension = comptime!(this.layout().projection.dimensions()[row]);
    this.layout().stepping_carrier(dimension)
}

/// Checks that `row` is in bounds of `dimensions` and that one `width`-wide load over
/// `stored_tiles` spans a single element along `dimensions[row]`.
fn assert_unvectorized_row(
    stored_tiles: &[(Dimension, usize)],
    dimensions: &[Dimension],
    width: usize,
    row: usize,
) {
    assert!(
        row < dimensions.len(),
        "Memory::row_stride_at: row axis {row} should be below rank {}",
        dimensions.len()
    );
    let innermost = *dimensions
        .last()
        .expect("Memory::row_stride_at: a direct window should have at least one dimension");
    let load = VectorTile::new(stored_tiles, innermost, width).unwrap_or_else(|why| {
        panic!("Memory::row_stride_at: {width} values a load should form a vector tile: {why}")
    });
    let row_dim = dimensions[row];
    let extent = load.extent_along(row_dim);
    assert!(
        extent == 1,
        "Memory::row_stride_at: one load should span 1 element along row dimension {row_dim:?}, \
         not {extent}"
    );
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
pub fn words_view<WP: Size, C: Coordinates + 'static, L: TileLayout<C>>(
    this: &Memory,
    layout: L,
    #[comptime] guard: Guard,
) -> Masked<'_, Vector<u32, WP>, C> {
    comptime!(assert!(
        matches!(this.store().packing(), Packing::Packed { .. }),
        "Memory::words_view: only a packed store holds words"
    ));
    let words = this.window_view_storage::<u32, WP>(guard).view(layout);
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
    // The window has one extent per buffer axis, which is one per dimension only under a direct
    // mapping.
    let window_sizes_dimensions = comptime!(
        this.projection().is_direct() && this.projection().composition() == Composition::Disjoint
    );
    ProjectedMatrix::new(
        TileMatrix::batch(
            &bound,
            space,
            window_sizes_dimensions,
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
    let descent = gathered_descent(this, step, space);
    // A gathered window's origin moves by runtime amounts, so a paged one resolves its pages anew.
    descended_to(this, step, space, descent, comptime!(WindowCut::Shifted))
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
        tiled_advance(this, index, from, moved, edge, coordinate)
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

#[cube]
fn outer_carrier_step(
    #[comptime] projection: &Projection,
    shape: &Coords<u32>,
    #[comptime] edge: usize,
    #[comptime] coordinate: Dimension,
) -> comptime_type!(Option<(usize, u32)>) {
    let outer = comptime!({
        let carriers = projection.carriers(coordinate);
        carriers.iter().copied().find_map(|pa| {
            let (finer, modulo) = projection.carried_by(pa, coordinate);
            let scale = projection.scale(pa, coordinate);
            (modulo.is_none() && finer.len() + 1 == carriers.len() && scale >= 0).then_some((
                pa,
                finer.to_vec(),
                scale as usize,
            ))
        })
    });
    match outer {
        Some((outer_pa, finer, scale)) => {
            let block = shape.product(comptime!(finer)).constant();
            comptime!(block.and_then(|b| {
                (b > 0 && edge.is_multiple_of(b as usize))
                    .then_some((outer_pa, ((edge / b as usize) * scale) as u32))
            }))
        }
        None => comptime!(None),
    }
}

#[cube]
fn offset_difference(
    #[comptime] projection: &Projection,
    #[comptime] coordinate: Dimension,
    from: i32,
    moved: u32,
    shape: &Coords<u32>,
    strides: &Coords<u32>,
) -> u32 {
    let from = from.cast::<u32>();
    dimension_offset(projection, coordinate, from.plus(moved), shape, strides).minus(
        dimension_offset(projection, coordinate, from, shape, strides),
    )
}

/// [`advance_along`](Memory::advance_along) over a storage-tiled `coordinate`: when `edge` is a
/// whole multiple of the product of all finer carrier extents below the unique outermost carrier,
/// stepping by `index * edge` leaves every finer coordinate unchanged and shifts only the
/// outermost carrier by `index * (edge / block)`, avoiding per-step division/modulo and
/// subtraction of `dimension_offset(from)`. Otherwise falls back to the difference of the two
/// offsets.
#[cube]
fn tiled_advance(
    this: &Memory,
    index: usize,
    from: i32,
    moved: u32,
    #[comptime] edge: usize,
    #[comptime] coordinate: Dimension,
) -> u32 {
    let projection = comptime!(this.layout().projection.clone());
    let shape = &this.layout().physical_shape;
    let strides = &this.layout().physical_strides;
    let outer_step = outer_carrier_step(&projection, shape, edge, coordinate);
    match comptime!(outer_step) {
        Some((outer_pa, step)) => index
            .cast::<u32>()
            .times(comptime!(step).runtime())
            .times(strides.at(outer_pa)),
        None => offset_difference(&projection, coordinate, from, moved, shape, strides),
    }
}

/// [`direct_descent`](Memory::direct_descent) under a gathering mapping.
#[cube]
fn gathered_descent(this: &Memory, step: &Step, #[comptime] space: &Space) -> WindowDescent {
    let mut origin = Coords::<i32>::new();
    let mut extent = Coords::<u32>::new();
    let mut advances = Coords::<u32>::new();
    let mut residues = Coords::<u32>::new();
    let projection = comptime!(this.projection().clone());
    let rank = projection.physical_rank();
    let w = comptime!(this.store().vector_size());

    #[unroll]
    for pa in 0..rank {
        let descent = gathered_dimension_descent(
            &projection,
            step,
            space,
            this.map(),
            w,
            pa,
            this.window().extent.at(pa),
        );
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
            reads_through_source: this.reads_through_source(),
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
    /// Whether the window reads through a gathered stage's source window or an index table
    /// ([`MemoryExpand::reads_through_source`]).
    reads_through_source: bool,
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
            window.coordinates.is_direct()
                && !window.paged
                && !window.reads_through_source
                && window.unpacked,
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

/// What [`Tile::widened`](crate::Tile::widened) makes of a tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Widening {
    /// It re-views the tile at a vector width wider than the tile's.
    Wider {
        /// The values one load of the widened tile moves.
        vector_size: usize,
    },
    /// It leaves the tile at its vector width, for this cause.
    Refused(WideningRefusal),
}

/// Why [`Tile::widened`](crate::Tile::widened) leaves a tile at its vector width: the first
/// condition it tests that the tile fails, the variants in the order it tests them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum WideningRefusal {
    /// The tile carries scales.
    Scaled,
    /// The tile is not a window of memory: a fragment, a tensor map's box, a recipe or a plane's
    /// lines.
    NotMemory,
    /// The window addresses no axis of its buffer.
    NoAxes,
    /// The tile's Space, its buffer's shape and strides, or its window's origin, extent and
    /// bound do not hold one entry per axis the window addresses.
    RankMismatch,
    /// The scope the kernel expands in states no device properties.
    NoDeviceProperties,
    /// The device cannot reinterpret a buffer at another type as the kernel runs.
    NoMemoryReinterpret,
    /// The device neither applies explicit alignment nor moves vectors at unaligned addresses.
    NoAlignedAccess,
    /// The window is not in shared memory.
    NotShared,
    /// The buffer holds its values packed.
    Packed,
    /// The buffer states storage tiles it is stored in.
    StoredTiles,
    /// The window reads a storage-tiled buffer.
    NotStrided,
    /// The window's allocation does not rule out its passing the buffer's valid data: a run or a
    /// bound cuts the window, even where the walk proves it inside its run, or the buffer is not
    /// allocated to exactly the tile.
    Overhangs,
    /// The window's map from its dimensions to its buffer's axes is not the direct one.
    IndirectProjection,
    /// The buffer's layout splits a dimension across several of its axes.
    TiledLayout,
    /// The stage lays its axes down in another order than its Space's.
    Reordered,
    /// The window is read through a page table.
    Paged,
    /// The window reads through a gathered stage's source window or an index table.
    ReadsThroughSource,
    /// The window's origin can be negative.
    Signed,
    /// The window names a boundary along some axis, which masks or clamps what lies past its
    /// edge.
    Bounded,
    /// The tile's vector width is not a power of two.
    WidthNotPowerOfTwo,
    /// The buffer's innermost stride is not one line, or is not known at expansion.
    InnerStrideNotOne,
    /// The buffer's innermost axis does not hold exactly the Space's innermost extent, or exactly
    /// one of them is known at expansion.
    InnerExtentMismatch,
    /// The device offers no load of the tile's element wider than the tile's vector width: a limit
    /// of the device.
    AtWidestLoad,
    /// A call serves the window rather than a buffer, so it has no slice to reinterpret.
    ServedByCall,
    /// Some value the width walk reads is not known as the kernel expands: the logical inner
    /// extent, the slice's vector width, alignment, offset, length or array length, the window's
    /// start, the innermost shape, origin, extent or bound, or an outer stride.
    UnknownAtExpansion,
    /// The slice holds another vector width than the tile's.
    SliceWidthMismatch,
    /// The stage swizzles its rows.
    Swizzled,
    /// No wider load the device offers fits the window: a width must be a power of two and a
    /// multiple of the tile's vector width, divide the logical inner extent, find the slice aligned
    /// to it and its lines divisible, divide the padded rows, the strides and the window, and leave
    /// each rescaled value fitting in 32 bits.
    NoDividingWidth,
}

/// Snapshot of a [`Memory`] window's comptime layout and backing geometry used to pick a wider
/// load width for [`Memory::widened`].
struct WidenedWindow<'a> {
    pub address: AddressSpace,
    pub old_width_values: usize,
    pub elem_bytes: usize,
    pub packing: Packing,
    pub has_stored_tiles: bool,
    pub storage: WindowStorage,
    pub overhang: Overhang,
    pub projection: &'a Projection,
    pub layout_projection: &'a Projection,
    pub rows: RowArrangement,
    pub order: StageOrder,
    pub paged: bool,
    pub reads_through_source: bool,
    pub signed: bool,
    pub has_boundaries: bool,
    pub slice: Option<SliceGeometry>,
    pub window_start_lines: Option<u64>,
    pub logical_inner_extent_values: Option<usize>,
    pub inner_shape_lines: Option<u64>,
    pub inner_stride_lines: Option<u64>,
    pub inner_origin_lines: Option<u64>,
    pub inner_extent_lines: Option<u64>,
    pub inner_bound_lines: Option<u64>,
    pub outer_strides_lines: SmallVec<[Option<u64>; MAX_RANK]>,
}

/// Rescaled layout values for [`widened`] once a target width has been selected.
#[derive(Clone, Debug, PartialEq, Eq)]
struct WidenedPlan {
    pub width_values: usize,
    pub rows: RowArrangement,
    pub window_start_lines: u32,
    pub inner_shape_lines: u32,
    pub inner_origin_lines: i32,
    pub inner_extent_lines: u32,
    pub inner_bound_lines: u32,
    pub outer_strides_lines: SmallVec<[u32; MAX_RANK]>,
}

impl WidenedPlan {
    /// Widest legal power-of-two widening plan for `window` under `properties`, or the first
    /// condition that refuses one: the device's features, then `window`'s kind, layout and
    /// logical extent, then whether the device offers a wider load, then the values the width walk
    /// reads, then the width walk itself, each wider width in turn.
    fn choose(
        window: &WidenedWindow<'_>,
        properties: Option<&cubecl::ir::DeviceProperties>,
    ) -> Result<Self, WideningRefusal> {
        let properties = properties.ok_or(WideningRefusal::NoDeviceProperties)?;
        if !properties.features.memory_reinterpret {
            return Err(WideningRefusal::NoMemoryReinterpret);
        }
        if !(properties.features.alignment || properties.features.unaligned_io) {
            return Err(WideningRefusal::NoAlignedAccess);
        }
        if let Some(refusal) = widening_refusal(window, &WIDENING_CONDITIONS) {
            return Err(refusal);
        }
        let mut wider = properties
            .io_optimized_vector_sizes(window.elem_bytes)
            .filter(|&width| width > window.old_width_values)
            .peekable();
        if wider.peek().is_none() {
            return Err(WideningRefusal::AtWidestLoad);
        }
        if let Some(refusal) = widening_refusal(window, &WIDER_LOAD_CONDITIONS) {
            return Err(refusal);
        }
        wider
            .find_map(|width| Self::at_width(window, width))
            .ok_or(WideningRefusal::NoDividingWidth)
    }

    /// Rescaled plan for `window` at `width`, or `None` if `width` does not satisfy alignment,
    /// slice geometry, or divisibility invariants.
    fn at_width(window: &WidenedWindow<'_>, width: usize) -> Option<Self> {
        if !width.is_power_of_two() || !width.is_multiple_of(window.old_width_values) {
            return None;
        }
        let ratio = width / window.old_width_values;
        let logical = window.logical_inner_extent_values?;
        if !logical.is_multiple_of(width) {
            return None;
        }
        let slice = window.slice?;
        if !slice_admits(
            slice,
            window.old_width_values,
            width * window.elem_bytes,
            ratio,
        ) {
            return None;
        }
        let rows = widened_rows(window.rows, ratio)?;
        let outer_strides_lines = window
            .outer_strides_lines
            .iter()
            .map(|&stride| div_exact::<u32>(stride, ratio))
            .collect::<Option<SmallVec<[u32; MAX_RANK]>>>()?;
        Some(Self {
            width_values: width,
            rows,
            window_start_lines: div_exact::<u32>(window.window_start_lines, ratio)?,
            inner_shape_lines: div_exact::<u32>(window.inner_shape_lines, ratio)?,
            inner_origin_lines: div_exact::<i32>(window.inner_origin_lines, ratio)?,
            inner_extent_lines: div_exact::<u32>(window.inner_extent_lines, ratio)?,
            inner_bound_lines: div_exact::<u32>(window.inner_bound_lines, ratio)?,
            outer_strides_lines,
        })
    }
}

/// A condition a window meets to be widened, with the refusal its failure names.
type WideningCondition = (fn(&WidenedWindow<'_>) -> bool, WideningRefusal);

/// The conditions under which a window's kind, layout and logical extent admit widening to a larger
/// line width, in the order they are tested.
const WIDENING_CONDITIONS: [WideningCondition; 15] = [
    (
        |window| window.address == AddressSpace::Shared,
        WideningRefusal::NotShared,
    ),
    (
        |window| window.packing == Packing::Plain,
        WideningRefusal::Packed,
    ),
    (
        |window| !window.has_stored_tiles,
        WideningRefusal::StoredTiles,
    ),
    (
        |window| window.storage == WindowStorage::Stored(Storage::Strided),
        WideningRefusal::NotStrided,
    ),
    (
        |window| window.overhang == Overhang::Never,
        WideningRefusal::Overhangs,
    ),
    (
        |window| window.projection.is_direct(),
        WideningRefusal::IndirectProjection,
    ),
    (
        |window| !window.layout_projection.is_tiled(),
        WideningRefusal::TiledLayout,
    ),
    (
        |window| window.order == StageOrder::AsSource,
        WideningRefusal::Reordered,
    ),
    (|window| !window.paged, WideningRefusal::Paged),
    (
        |window| !window.reads_through_source,
        WideningRefusal::ReadsThroughSource,
    ),
    (|window| !window.signed, WideningRefusal::Signed),
    (|window| !window.has_boundaries, WideningRefusal::Bounded),
    (
        |window| window.old_width_values > 0 && window.old_width_values.is_power_of_two(),
        WideningRefusal::WidthNotPowerOfTwo,
    ),
    (
        |window| window.inner_stride_lines == Some(1),
        WideningRefusal::InnerStrideNotOne,
    ),
    (
        |window| {
            window
                .inner_shape_lines
                .and_then(|lines| usize::try_from(lines).ok())
                .and_then(|lines| lines.checked_mul(window.old_width_values))
                == window.logical_inner_extent_values
        },
        WideningRefusal::InnerExtentMismatch,
    ),
];

/// The conditions on what the width walk reads, tested in this order once the device offers a
/// wider load, each naming a cause the walk would otherwise report as
/// [`WideningRefusal::NoDividingWidth`].
const WIDER_LOAD_CONDITIONS: [WideningCondition; 4] = [
    (
        |window| window.slice.is_some(),
        WideningRefusal::ServedByCall,
    ),
    (known_at_expansion, WideningRefusal::UnknownAtExpansion),
    (
        |window| {
            window
                .slice
                .is_some_and(|slice| slice.vector_width_values == Some(window.old_width_values))
        },
        WideningRefusal::SliceWidthMismatch,
    ),
    (
        |window| window.rows.swizzle().is_none(),
        WideningRefusal::Swizzled,
    ),
];

/// Whether every value the width walk reads is known as `window`'s kernel expands: its slice, and
/// each value [`WideningRefusal::UnknownAtExpansion`] lists.
fn known_at_expansion(window: &WidenedWindow<'_>) -> bool {
    window.logical_inner_extent_values.is_some()
        && window.slice.is_some_and(|slice| {
            slice.vector_width_values.is_some()
                && slice.alignment_bytes.is_some()
                && slice.offset_lines.is_some()
                && slice.length_lines.is_some()
                && slice.array_lines.is_some()
        })
        && window.window_start_lines.is_some()
        && window.inner_shape_lines.is_some()
        && window.inner_origin_lines.is_some()
        && window.inner_extent_lines.is_some()
        && window.inner_bound_lines.is_some()
        && window.outer_strides_lines.iter().all(Option::is_some)
}

/// The refusal of the first of `conditions` that `window` fails, each tested only once every
/// earlier one holds; `None` where every one holds.
fn widening_refusal(
    window: &WidenedWindow<'_>,
    conditions: &[WideningCondition],
) -> Option<WideningRefusal> {
    conditions
        .iter()
        .find(|(holds, _)| !holds(window))
        .map(|&(_, refusal)| refusal)
}

/// Whether `slice`'s backing vector width, alignment, and static line extents admit reinterpreting
/// at `required_align` bytes and dividing lines by `ratio`.
fn slice_admits(
    slice: SliceGeometry,
    old_width_values: usize,
    required_align: usize,
    ratio: usize,
) -> bool {
    let width_matches = slice.vector_width_values == Some(old_width_values);
    let aligned = slice
        .alignment_bytes
        .is_some_and(|align| align >= required_align);
    let divisible = slice.offset_lines.is_some_and(|v| v.is_multiple_of(ratio))
        && slice.length_lines.is_some_and(|v| v.is_multiple_of(ratio))
        && slice.array_lines.is_some_and(|v| v.is_multiple_of(ratio));
    width_matches && aligned && divisible
}

/// Rescaled row arrangement for `rows` widened by `ratio`, admitting both in-order and padded
/// stages whose padded line count stays divisible.
fn widened_rows(rows: RowArrangement, ratio: usize) -> Option<RowArrangement> {
    match rows {
        RowArrangement::InOrder => Some(RowArrangement::InOrder),
        RowArrangement::Padded { lines } if lines.is_multiple_of(ratio) => {
            Some(RowArrangement::Padded {
                lines: lines / ratio,
            })
        }
        RowArrangement::Padded { .. } | RowArrangement::Swizzled(_) => None,
    }
}

/// Divides a static non-negative coordinate by `ratio` when known and exact, fitting in `T`.
fn div_exact<T: TryFrom<usize>>(value: Option<u64>, ratio: usize) -> Option<T> {
    let raw = usize::try_from(value?).ok()?;
    raw.is_multiple_of(ratio)
        .then(|| T::try_from(raw / ratio).ok())
        .flatten()
}

/// Innermost logical extent of `space` when non-empty and static.
fn static_inner_extent(space: &Space) -> Option<usize> {
    let rank = space.rank();
    if rank == 0 {
        return None;
    }
    let dim = space.dimension_at(rank - 1);
    (!space.is_dynamic(dim)).then(|| space.extent(dim))
}

/// Chooses a [`WidenedPlan`] from `scope`'s device properties and `this`'s geometry, or the
/// first condition that refuses one.
fn choose_widened_plan(
    scope: &Scope,
    this: &MemoryExpand,
    space: &Space,
    elem_bytes: usize,
) -> Result<WidenedPlan, WideningRefusal> {
    let rank = this.projection().physical_rank();
    let layout = this.layout();
    let window_ref = this.window();
    if rank == 0 {
        return Err(WideningRefusal::NoAxes);
    }
    if space.rank() != rank
        || layout.physical_shape.__expand_len_method(scope) != rank
        || layout.physical_strides.__expand_len_method(scope) != rank
        || window_ref.origin.__expand_len_method(scope) != rank
        || window_ref.extent.__expand_len_method(scope) != rank
        || window_ref.bound.__expand_len_method(scope) != rank
    {
        return Err(WideningRefusal::RankMismatch);
    }
    let last = rank - 1;
    let store = this.store();
    let outer_strides_lines = (0..last)
        .map(|p| {
            crate::algebra::constant::constant(
                &layout.physical_strides.__expand_at_method(scope, p.into()),
            )
        })
        .collect::<SmallVec<[Option<u64>; MAX_RANK]>>();
    let window = WidenedWindow {
        address: this.address(),
        old_width_values: store.vector_size(),
        elem_bytes,
        packing: store.packing(),
        has_stored_tiles: !store.stored_tiles().is_empty(),
        storage: this.access().storage,
        overhang: this.access().overhang,
        projection: this.projection(),
        layout_projection: &layout.projection,
        rows: layout.rows,
        order: layout.order,
        paged: layout.paging.is_some(),
        reads_through_source: this.reads_through_source(),
        signed: window_ref.signed,
        has_boundaries: window_ref.boundaries.iter().any(Option::is_some),
        slice: store.slice_geometry(scope),
        window_start_lines: crate::algebra::constant::constant(
            &this.__expand_window_start_method(scope),
        ),
        logical_inner_extent_values: static_inner_extent(space),
        inner_shape_lines: crate::algebra::constant::constant(
            &layout.physical_shape.__expand_at_method(scope, last.into()),
        ),
        inner_stride_lines: crate::algebra::constant::constant(
            &layout
                .physical_strides
                .__expand_at_method(scope, last.into()),
        ),
        inner_origin_lines: crate::algebra::constant::constant(
            &window_ref.origin.__expand_at_method(scope, last.into()),
        ),
        inner_extent_lines: crate::algebra::constant::constant(
            &window_ref.extent.__expand_at_method(scope, last.into()),
        ),
        inner_bound_lines: crate::algebra::constant::constant(
            &window_ref.bound.__expand_at_method(scope, last.into()),
        ),
        outer_strides_lines,
    };
    WidenedPlan::choose(&window, scope.state().device_properties.as_deref())
}

/// Applies a validated [`WidenedPlan`] to `this`, re-viewing its shared-memory backing at
/// `plan.width_values` values per line.
#[cube]
fn apply_widened_plan<H: Numeric>(this: &Memory, #[comptime] plan: WidenedPlan) -> Memory {
    let rank = comptime!(this.projection().physical_rank());
    let last = rank - 1;
    let mut physical_shape = Coords::<u32>::new();
    let mut physical_strides = Coords::<u32>::new();
    let mut origin = Coords::<i32>::new();
    let mut extent = Coords::<u32>::new();
    let mut bound = Coords::<u32>::new();

    #[unroll]
    for p in 0..last {
        physical_shape.push(this.layout().physical_shape.at(p));
        physical_strides.push(plan.outer_strides_lines[p].runtime());
        origin.push(this.window().origin.at(p));
        extent.push(this.window().extent.at(p));
        bound.push(this.window().bound.at(p));
    }
    physical_shape.push(plan.inner_shape_lines.runtime());
    physical_strides.push(1u32);
    origin.push(plan.inner_origin_lines.runtime());
    extent.push(plan.inner_extent_lines.runtime());
    bound.push(plan.inner_bound_lines.runtime());

    let size!(W) = plan.width_values;
    let store = this.store().widened::<H, W>();
    let layout = BufferLayout {
        physical_shape,
        physical_strides,
        projection: comptime!(this.layout().projection.clone()),
        rows: plan.rows,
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
    let window_start = plan.window_start_lines.runtime();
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

/// Queries [`choose_widened_plan`] during kernel expansion, for a buffer holding `H`.
#[cube]
fn widened_plan<H: Numeric>(
    this: &Memory,
    #[comptime] space: &Space,
) -> comptime_type!(Result<WidenedPlan, WideningRefusal>) {
    let elem_bytes = H::size().comptime();
    intrinsic!(|scope| choose_widened_plan(scope, this, space, elem_bytes))
}

/// Re-views `this` at the widest vector width the scope's device properties, buffer alignment, and
/// layout allow, returning `this` unchanged when widening does not apply.
///
/// # Assumptions
///
/// - `H` is the element `this`'s buffer holds, and `space` is its tile's logical Space.
#[cube]
pub fn widened<H: Numeric>(this: &Memory, #[comptime] space: &Space) -> Memory {
    let plan = widened_plan::<H>(this, space);
    if comptime!(plan.is_ok()) {
        apply_widened_plan::<H>(this, comptime!(plan.unwrap()))
    } else {
        this.clone()
    }
}

/// What [`widened`] makes of `this`: the vector size it re-views `this` at, or the first condition
/// that refuses a wider one.
///
/// # Assumptions
///
/// - `H` is the element `this`'s buffer holds, and `space` is its tile's logical Space.
#[cube]
pub fn widening<H: Numeric>(this: &Memory, #[comptime] space: &Space) -> comptime_type!(Widening) {
    let plan = widened_plan::<H>(this, space);
    comptime!(match plan {
        Ok(plan) => Widening::Wider {
            vector_size: plan.width_values,
        },
        Err(refusal) => Widening::Refused(refusal),
    })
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
    let rank = proj.physical_rank();
    let at = comptime!(placed_axis(&proj, dimension).unwrap_or_else(|| panic!(
        "Memory::within: placing a window at an element needs one axis of the buffer to be \
         {dimension:?} alone"
    )));
    comptime!(assert!(
        outside_a_load(at, rank, this.store().vector_size()),
        "Memory::within: a window bounds {dimension:?} by elements, and this operand is read \
         {} a line along it",
        this.store().vector_size()
    ));

    // Past `until` the window reads zero.
    let boundaries = comptime!(zeroed_alone(&this.window().boundaries, rank, at));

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

/// What [`RunAxis::of`] reads of a window to move it onto a run of its buffer.
struct RunWindow<'a> {
    /// The mapping its coordinates are read through.
    coordinates: &'a Projection,
    rows: &'a RowArrangement,
    order: StageOrder,
    paged: bool,
    strided: bool,
    reads_through_source: bool,
    /// The values one load holds.
    width_values: usize,
    unpacked: bool,
    boundaries: &'a [Option<Boundary>],
}

/// The axis of the buffer a run lies along, and the window's boundaries once it masks there.
#[derive(Debug, Clone, PartialEq, Eq)]
struct RunAxis {
    physical: usize,
    boundaries: SmallVec<[Option<Boundary>; MAX_RANK]>,
}

impl RunAxis {
    /// # Panics
    ///
    /// Where `window` breaks an Assumption of [`Tile::rebased_along`](crate::Tile::rebased_along).
    fn of(window: &RunWindow<'_>, dimension: Dimension) -> Self {
        assert!(
            !window.coordinates.is_tiled() && !window.paged && window.strided,
            "Memory::rebased_along: only a strided buffer, addressed from its one start, can be \
             rebased"
        );
        assert!(
            !window.reads_through_source && window.unpacked,
            "Memory::rebased_along: a window holding a source window or an index table, or packed \
             values, has offsets the move would leave behind"
        );
        assert!(
            window.rows.swizzle().is_none() && window.order == StageOrder::AsSource,
            "Memory::rebased_along: a stage whose rows are swizzled, or laid in another order than \
             its Space's, moves with its coordinates"
        );
        let rank = window.coordinates.physical_rank();
        let physical = window.coordinates.sole_axis(dimension);
        assert!(
            outside_a_load(physical, rank, window.width_values),
            "Memory::rebased_along: the buffer starts at an element along {dimension:?}, and this \
             operand is read {} a line along it",
            window.width_values
        );
        RunAxis {
            physical,
            boundaries: zeroed_alone(window.boundaries, rank, physical),
        }
    }
}

#[cube]
pub fn rebased_along<H: Numeric>(
    this: &Memory,
    #[comptime] dimension: Dimension,
    from: usize,
    shift: i32,
    extent: usize,
) -> Memory {
    let proj = comptime!(this.projection().clone());
    let run = comptime!(RunAxis::of(
        &RunWindow {
            coordinates: &proj,
            rows: &this.layout().rows,
            order: this.layout().order,
            paged: this.layout().paging.is_some(),
            strided: matches!(
                this.access().storage,
                WindowStorage::Stored(Storage::Strided)
            ),
            reads_through_source: this.reads_through_source(),
            width_values: this.store().vector_size(),
            unpacked: this.store().packing().as_stored(),
            boundaries: &this.window().boundaries,
        },
        dimension,
    ));
    let rank = proj.physical_rank();
    let (at, boundaries) = comptime!((run.physical, run.boundaries));

    let span = run_in_buffer(
        from.cast::<u32>(),
        extent.cast::<u32>(),
        this.layout().physical_shape.at(at),
    );
    let mut origin = Coords::<i32>::new();
    let mut bound = Coords::<u32>::new();
    #[unroll]
    for p in 0..rank {
        let (start, edge) = rebased_axis(this, p, at, shift, span.extent);
        origin.push(start);
        bound.push(edge);
    }

    let first_line = span.start.times(dimension_offset(
        &this.layout().projection,
        comptime!(Dimension(at as u8)),
        1u32.runtime(),
        &this.layout().physical_shape,
        &this.layout().physical_strides,
    ));
    this.rebased(
        this.store()
            .starting_at_line::<H>(first_line.cast::<usize>()),
        this.layout().clone(),
        Window::new(
            origin,
            this.window().extent.clone(),
            bound,
            comptime!(true),
            boundaries.clone(),
        ),
        proj.clone(),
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

/// Where a run is read in its buffer.
#[derive(CubeType, CubeLaunch, CubeHarness, Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunSpan {
    /// The row the buffer is sliced from, one of its own even where the run starts past them.
    pub start: u32,
    /// The rows of the run the buffer holds.
    pub extent: u32,
}

/// The run of `extent` rows from `from` of a buffer `len` rows long, kept inside it: a masked
/// read still loads the row it is clamped to.
#[cube(harness)]
fn run_in_buffer(from: u32, extent: u32, len: u32) -> RunSpan {
    let within = from.min_with(len);
    RunSpan {
        start: from.min_with(len.max_with(1u32).minus(1u32)),
        extent: extent.min_with(len.minus(within)),
    }
}

/// Axis `p` of a window [`rebased_along`](Memory::rebased_along) axis `at`: its origin and its
/// bound.
#[cube]
fn rebased_axis(
    this: &Memory,
    #[comptime] p: usize,
    #[comptime] at: usize,
    shift: i32,
    extent: u32,
) -> (i32, u32) {
    if p == at {
        (this.window().origin.at(p).plus(shift), extent)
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
        let start = match comptime!(cut.level.tile(dimension)) {
            Some(edge) => map.digit_starts.at(i).plus(
                cut.coord(dimension)
                    .cast::<u32>()
                    .times(comptime!(edge as u32).runtime()),
            ),
            None => map.digit_starts.at(i),
        };
        starts.push(start);
    }
    starts
}

/// One gathered physical axis's descent: its window move, leftover phase and receptive field.
/// A digit term moves no window and spans the whole digit ([`digit_starts_descent`]).
/// A term carrying an uncut dynamic dimension moves nothing; when every term on the axis is
/// dynamic, the whole axis carries through unmoved, matching [`direct_descent`].
#[cube]
fn gathered_dimension_descent(
    #[comptime] projection: &Projection,
    cut: &Step,
    #[comptime] space: &Space,
    map: &RuntimeMap,
    #[comptime] vector_size: usize,
    #[comptime] pa: usize,
    parent_extent: u32,
) -> AxisDescent {
    let axis_map = projection.physical_axis(pa);
    let (all_dynamic, any_dynamic) = comptime!({
        let terms = axis_map.as_stated().terms;
        let all = !terms.is_empty()
            && terms
                .iter()
                .all(|term| matches!(cut.level.extent_in(space, term.dimension), Extent::Dynamic));
        let any = terms
            .iter()
            .any(|term| matches!(cut.level.extent_in(space, term.dimension), Extent::Dynamic));
        (all, any)
    });
    match comptime!((all_dynamic, any_dynamic)) {
        (true, _) => AxisDescent {
            moved: 0u32.runtime(),
            residue: map.residues.at(pa),
            span: parent_extent,
        },
        (false, true) => gathered_dynamic_axis_descent(
            projection,
            cut,
            space,
            map,
            vector_size,
            pa,
            parent_extent,
        ),
        (false, false) => {
            gathered_static_dimension_descent(projection, cut, space, map, vector_size, pa)
        }
    }
}

/// [`gathered_dimension_descent`] when axis `pa` mixes at least one uncut dynamic term with at
/// least one static-extent term: sums only the static terms' moves and keeps `parent_extent` as
/// the receptive-field span.
#[cube]
fn gathered_dynamic_axis_descent(
    #[comptime] projection: &Projection,
    cut: &Step,
    #[comptime] space: &Space,
    map: &RuntimeMap,
    #[comptime] vector_size: usize,
    #[comptime] pa: usize,
    parent_extent: u32,
) -> AxisDescent {
    let axis_map = projection.physical_axis(pa);
    let n = axis_map.as_stated().terms.len();
    let picks = comptime!((0..n).collect::<Vec<_>>());
    let lined = pa == projection.physical_rank() - 1;
    let mut terms = Coords::<u32>::new();
    #[unroll]
    for t in 0..n {
        let term = comptime!(axis_map.as_stated().terms[t]);
        terms.push(term_move(
            cut,
            space,
            map,
            projection,
            term,
            lined,
            vector_size,
            pa,
            t,
        ));
    }
    dynamic_span_descent(projection, map, terms.sum(picks), pa, parent_extent)
}

/// [`gathered_dimension_descent`] when every term on axis `pa` has a static cut extent in `space`,
/// including broadcast axes with no terms.
#[cube]
fn gathered_static_dimension_descent(
    #[comptime] projection: &Projection,
    cut: &Step,
    #[comptime] space: &Space,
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
        let edge = comptime!(cut.level.extent_in(space, term.dimension).get());
        let (moved, span) = term_descent(
            cut,
            space,
            map,
            projection,
            term,
            edge,
            lined,
            vector_size,
            pa,
            t,
        );
        terms.push(moved);
        spans.push(span);
    }
    let advance = terms.sum(picks);

    if !axis_map.as_stated().is_rational() {
        whole_descent(
            projection,
            cut,
            space,
            &spans,
            advance,
            lined,
            vector_size,
            pa,
        )
    } else {
        rational_descent(projection, map, &spans, advance, pa)
    }
}

/// The descent of gathered axis `pa` when at least one of its terms carries an uncut dynamic
/// dimension: `advance` still moves the static terms, and the receptive-field span stays
/// `parent_extent`.
#[cube]
fn dynamic_span_descent(
    #[comptime] projection: &Projection,
    map: &RuntimeMap,
    advance: u32,
    #[comptime] pa: usize,
    parent_extent: u32,
) -> AxisDescent {
    let axis_map = projection.physical_axis(pa);
    if !axis_map.as_stated().is_rational() {
        AxisDescent {
            moved: advance,
            residue: 0u32,
            span: parent_extent,
        }
    } else {
        divided_descent_with_span(
            advance.plus(map.residues.at(pa)),
            axis_divisor(projection, map, pa),
            parent_extent,
        )
    }
}

/// The divisor of rational gathered axis `pa`, read from `projection` when static or from
/// `map.coefficients` when dynamic.
///
/// # Assumptions
///
/// Axis `pa` of `projection` has a divisor, and when dynamic its divisor index is in bounds of
/// `map.coefficients`.
#[cube]
fn axis_divisor(
    #[comptime] projection: &Projection,
    map: &RuntimeMap,
    #[comptime] pa: usize,
) -> u32 {
    let axis_map = projection.physical_axis(pa);
    match axis_map.as_stated().divisor {
        Divisor::Static(d) => comptime!(d as u32).runtime(),
        Divisor::Dynamic { .. } => map.coefficients.at(projection
            .dynamic_divisor_index(pa)
            .expect("Projection: a dynamic-divisor axis should have a dynamic divisor index")),
    }
}

/// Window move of term `t` on gathered axis `pa` when its cut extent in `space` is static, or `0`
/// when dynamic or a digit term.
#[cube]
fn term_move(
    cut: &Step,
    #[comptime] space: &Space,
    map: &RuntimeMap,
    #[comptime] projection: &Projection,
    #[comptime] term: DimensionTerm,
    #[comptime] lined: bool,
    #[comptime] vector_size: usize,
    #[comptime] pa: usize,
    #[comptime] t: usize,
) -> u32 {
    match comptime!((
        cut.level.extent_in(space, term.dimension),
        term.scale,
        term.digit
    )) {
        (Extent::Dynamic, _, _) | (_, Scale::Static(_), Some(_)) => 0u32.runtime(),
        (Extent::Static(edge), Scale::Static(s), None) => {
            static_term_move(cut, space, term, edge, s, lined, vector_size)
        }
        (Extent::Static(edge), Scale::Dynamic { .. }, _) => dynamic_term_move(
            cut,
            term,
            edge,
            dynamic_scale_coefficient(projection, map, pa, t),
        ),
    }
}

/// Term `t` of gathered axis `pa`, `edge` wide under the cut: its move and its receptive-field
/// span, in lines of `vector_size` where the axis is `lined`.
#[cube]
fn term_descent(
    cut: &Step,
    #[comptime] space: &Space,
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
        (Scale::Static(s), None) => static_term(cut, space, term, edge, s, lined, vector_size),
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
    divided_descent(numerator, field, axis_divisor(projection, map, pa))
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

/// A non-digit term's window move under static `scale` over a cut `edge` wide, in lines of
/// `vector_size` where it is `lined`.
#[cube]
fn static_term_move(
    cut: &Step,
    #[comptime] space: &Space,
    #[comptime] term: DimensionTerm,
    #[comptime] edge: usize,
    #[comptime] scale: isize,
    #[comptime] lined: bool,
    #[comptime] vector_size: usize,
) -> u32 {
    let step_sign = scale.signum();
    let s = scale.unsigned_abs();
    let step = comptime!(term_step(space, term, edge, s, lined, vector_size));
    // A backward step wraps to its two's complement, so the sum subtracts it.
    let step = comptime!((step as isize * step_sign) as u32);
    cut.coord(term.dimension).cast::<u32>().times(step)
}

/// A term's move under static `scale` and its receptive-field span over a cut `edge` wide, in
/// lines of `vector_size` where it is `lined`.
#[cube]
fn static_term(
    cut: &Step,
    #[comptime] space: &Space,
    #[comptime] term: DimensionTerm,
    #[comptime] edge: usize,
    #[comptime] scale: isize,
    #[comptime] lined: bool,
    #[comptime] vector_size: usize,
) -> (u32, u32) {
    (
        static_term_move(cut, space, term, edge, scale, lined, vector_size),
        comptime!(((edge - 1) * scale.unsigned_abs()) as u32).runtime(),
    )
}

/// Dynamic scale coefficient of term `t` on gathered axis `pa`.
///
/// # Assumptions
///
/// Term `t` on axis `pa` of `projection` has a dynamic scale, and its coefficient index is in
/// bounds of `map.coefficients`.
#[cube]
fn dynamic_scale_coefficient(
    #[comptime] projection: &Projection,
    map: &RuntimeMap,
    #[comptime] pa: usize,
    #[comptime] t: usize,
) -> u32 {
    map.coefficients.at(projection
        .dynamic_scale_index(pa, t)
        .expect("Projection: a dynamic-scale term should have a dynamic scale index"))
}

/// A term's window move under its dynamic `coefficient` over a cut `edge` wide.
#[cube]
fn dynamic_term_move(
    cut: &Step,
    #[comptime] term: DimensionTerm,
    #[comptime] edge: usize,
    coefficient: u32,
) -> u32 {
    cut.coord(term.dimension)
        .cast::<u32>()
        .times(comptime!(edge as u32).runtime())
        .times(coefficient)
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
    let coefficient = dynamic_scale_coefficient(projection, map, pa, t);
    (
        dynamic_term_move(cut, term, edge, coefficient),
        comptime!((edge - 1) as u32).runtime().times(coefficient),
    )
}

/// The descent of axis `pa` when no divisor divides it: its `advance`, no phase, and its
/// receptive field, counted in lines of `vector_size` where it is `lined`.
#[cube]
fn whole_descent(
    #[comptime] projection: &Projection,
    cut: &Step,
    #[comptime] space: &Space,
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
            space,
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

/// The descent of an axis `divisor` divides while keeping `span`: the window move and leftover
/// phase of `numerator`, with `span` unchanged.
#[cube(harness)]
fn divided_descent_with_span(numerator: u32, divisor: u32, span: u32) -> AxisDescent {
    AxisDescent {
        moved: numerator.divided_by(divisor),
        residue: numerator.remainder(divisor),
        span,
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
    let span = if lined { s.div_ceil(vector_size) } else { s };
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

/// [`zeroed_along`], refused where another axis reads a monoid's identity: a masked read fills
/// every axis with one value.
fn zeroed_alone(
    boundaries: &[Option<Boundary>],
    rank: usize,
    at: usize,
) -> SmallVec<[Option<Boundary>; MAX_RANK]> {
    let boundaries = zeroed_along(boundaries, rank, at);
    assert!(
        BoundaryModes { modes: &boundaries }.identity().is_none(),
        "Memory: a window reads zero past its bound along axis {at}, so no other axis of it should \
         read a monoid's identity but the sum's past its edge; it reads {:?}'s",
        BoundaryModes { modes: &boundaries }.identity()
    );
    boundaries
}

/// `boundaries` over `rank` axes, every axis unchecked where it names none, with axis `at` zeroed
/// past its bound.
fn zeroed_along(
    boundaries: &[Option<Boundary>],
    rank: usize,
    at: usize,
) -> SmallVec<[Option<Boundary>; MAX_RANK]> {
    let mut boundaries: SmallVec<[Option<Boundary>; MAX_RANK]> = SmallVec::from(boundaries);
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
            reads_through_source: false,
            width: 1,
            unpacked: true,
            boundaries,
            masks: true,
        }
    }

    /// A window of `[A, S, B]` a run can be read from.
    fn run_window<'a>(
        projection: &'a Projection,
        boundaries: &'a [Option<Boundary>],
    ) -> RunWindow<'a> {
        RunWindow {
            coordinates: projection,
            rows: &RowArrangement::InOrder,
            order: StageOrder::AsSource,
            paged: false,
            strided: true,
            reads_through_source: false,
            width_values: 1,
            unpacked: true,
            boundaries,
        }
    }

    #[test]
    fn a_run_past_its_buffer_is_cut_to_the_rows_it_holds() {
        let span = run_in_buffer::harness::<TestRuntime>(18, 6, 20);
        let want = RunSpan {
            start: 18,
            extent: 2,
        };
        assert_eq!(span, want);
    }

    #[test]
    fn an_empty_run_at_the_end_starts_on_a_row_of_its_buffer() {
        let span = run_in_buffer::harness::<TestRuntime>(20, 0, 20);
        let want = RunSpan {
            start: 19,
            extent: 0,
        };
        assert_eq!(span, want);
    }

    #[test]
    #[should_panic(expected = "addressed from its one start")]
    fn a_window_not_strided_holds_no_run() {
        let projection = Projection::direct(&[A, S, B]);
        let window = RunWindow {
            strided: false,
            ..run_window(&projection, &[])
        };
        RunAxis::of(&window, S);
    }

    #[test]
    #[should_panic(expected = "offsets the move would leave behind")]
    fn a_packed_window_holds_no_run() {
        let projection = Projection::direct(&[A, S, B]);
        let window = RunWindow {
            unpacked: false,
            ..run_window(&projection, &[])
        };
        RunAxis::of(&window, S);
    }

    #[test]
    #[should_panic(expected = "moves with its coordinates")]
    fn a_stage_laid_along_a_run_holds_no_run() {
        let projection = Projection::direct(&[A, S, B]);
        let window = RunWindow {
            order: StageOrder::AlongRun {
                dimension: B,
                run: 4,
            },
            ..run_window(&projection, &[])
        };
        RunAxis::of(&window, S);
    }

    #[test]
    #[should_panic(expected = "read a monoid's identity")]
    fn a_window_reading_an_identity_holds_no_run() {
        let projection = Projection::direct(&[A, S, B]);
        let boundaries = [None, None, Some(Boundary::Identity(Monoid::Max))];
        RunAxis::of(&run_window(&projection, &boundaries), S);
    }

    #[test]
    fn a_run_masks_its_axis_whatever_the_window_stated() {
        let projection = Projection::direct(&[A, S, B]);
        let run = RunAxis::of(&run_window(&projection, &[]), S);
        assert_eq!(run.physical, 1);
        assert_eq!(
            run.boundaries.as_slice(),
            [None, Some(Boundary::Zero), None]
        );
    }

    #[test]
    #[should_panic(expected = "addressed from its one start")]
    fn a_paged_window_holds_no_run() {
        let projection = Projection::direct(&[A, S, B]);
        let window = RunWindow {
            paged: true,
            ..run_window(&projection, &[])
        };
        RunAxis::of(&window, S);
    }

    #[test]
    #[should_panic(expected = "offsets the move would leave behind")]
    fn a_window_holding_a_source_window_holds_no_run() {
        let projection = Projection::direct(&[A, S, B]);
        let window = RunWindow {
            reads_through_source: true,
            ..run_window(&projection, &[])
        };
        RunAxis::of(&window, S);
    }

    #[test]
    #[should_panic(expected = "read 2 a line along it")]
    fn a_run_does_not_start_inside_a_load() {
        let projection = Projection::direct(&[A, S, B]);
        let window = RunWindow {
            width_values: 2,
            ..run_window(&projection, &[])
        };
        RunAxis::of(&window, B);
    }

    #[test]
    #[should_panic(expected = "addresses no physical axis")]
    fn a_dimension_on_no_axis_holds_no_run() {
        let projection = Projection::new(
            &[A, S, B],
            &[PhysicalAxisMap::of(A), PhysicalAxisMap::of(S)],
        );
        RunAxis::of(&run_window(&projection, &[]), B);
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
            reads_through_source: true,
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

    fn device_with_reinterpret(max_vector_size: usize) -> cubecl::ir::DeviceProperties {
        let mut device = crate::test_scope::bare_device();
        device.features.memory_reinterpret = true;
        device.features.alignment = true;
        device.hardware.max_vector_size = max_vector_size;
        device
    }

    fn scope_with_reinterpret(max_vector_size: usize) -> Scope {
        use std::sync::Arc;
        let scope = crate::test_scope::test_scope();
        scope.state_mut().device_properties =
            Some(Arc::new(device_with_reinterpret(max_vector_size)));
        scope
    }

    fn scope_without_reinterpret() -> Scope {
        use std::sync::Arc;
        let scope = crate::test_scope::test_scope();
        scope.state_mut().device_properties = Some(Arc::new(crate::test_scope::bare_device()));
        scope
    }

    fn plain_widened_window(projection: &Projection) -> WidenedWindow<'_> {
        WidenedWindow {
            address: AddressSpace::Shared,
            old_width_values: 1,
            elem_bytes: 2,
            packing: Packing::Plain,
            has_stored_tiles: false,
            storage: WindowStorage::Stored(Storage::Strided),
            overhang: Overhang::Never,
            projection,
            layout_projection: projection,
            rows: RowArrangement::InOrder,
            order: StageOrder::AsSource,
            paged: false,
            reads_through_source: false,
            signed: false,
            has_boundaries: false,
            slice: Some(SliceGeometry {
                offset_lines: Some(0),
                length_lines: Some(64),
                array_lines: Some(64),
                vector_width_values: Some(1),
                alignment_bytes: Some(128),
            }),
            window_start_lines: Some(0),
            logical_inner_extent_values: Some(16),
            inner_shape_lines: Some(16),
            inner_stride_lines: Some(1),
            inner_origin_lines: Some(0),
            inner_extent_lines: Some(16),
            inner_bound_lines: Some(16),
            outer_strides_lines: SmallVec::from_slice(&[Some(16)]),
        }
    }

    fn dense_smem_bf16(scope: &Scope, space: Space) -> crate::tile::base::TileExpand {
        let stage = SmemStage {
            space,
            vector_size: 1,
            storage: StageStorage::STRIDED,
            units: None,
            alignment: Some(crate::operand::copy_engine::CopyEngine::TMA_STAGE_ALIGNMENT),
            owner: StageOwner::CUBE,
        };
        Memory::__expand_smem_owned::<half::bf16>(scope, &stage)
    }

    #[test]
    fn widened_raises_dense_strided_smem_to_io_width() {
        let scope = scope_with_reinterpret(usize::MAX);
        let tile = dense_smem_bf16(&scope, Space::new(&[(A, 4), (S, 2), (B, 16)]));
        let wide = tile.__expand_widened_method(&scope);
        assert_eq!(wide.__expand_vector_size_method(&scope), 8);
    }

    #[test]
    fn widened_is_idempotent_across_repeated_calls() {
        let scope = scope_with_reinterpret(usize::MAX);
        let tile = dense_smem_bf16(&scope, Space::new(&[(A, 4), (S, 2), (B, 16)]));
        let first = tile.__expand_widened_method(&scope);
        let second = first.__expand_widened_method(&scope);
        assert_eq!(second.__expand_vector_size_method(&scope), 8);
    }

    #[test]
    fn widened_tile_preserves_width_through_restriction() {
        let scope = scope_with_reinterpret(usize::MAX);
        let tile = dense_smem_bf16(&scope, Space::new(&[(A, 4), (S, 2), (B, 16)]));
        let wide = tile.__expand_widened_method(&scope);
        let role0 = wide.__expand_restricted_method(&scope, S, 0);
        let role1 = wide.__expand_restricted_method(&scope, S, 1);
        assert_eq!(role0.__expand_vector_size_method(&scope), 8);
        assert_eq!(role1.__expand_vector_size_method(&scope), 8);
    }

    #[test]
    fn widened_after_restriction_uses_widest_dividing_offset() {
        let scope = scope_with_reinterpret(usize::MAX);
        let tile = dense_smem_bf16(&scope, Space::new(&[(A, 4), (S, 2), (B, 12)]));
        let role1 = tile.__expand_restricted_method(&scope, S, 1);
        let wide = role1.__expand_widened_method(&scope);
        assert_eq!(wide.__expand_vector_size_method(&scope), 4);
    }

    #[test]
    fn widened_leaves_tile_unchanged_without_memory_reinterpret() {
        let scope = scope_without_reinterpret();
        let tile = dense_smem_bf16(&scope, Space::new(&[(A, 4), (S, 2), (B, 16)]));
        let wide = tile.__expand_widened_method(&scope);
        assert_eq!(wide.__expand_vector_size_method(&scope), 1);
    }

    #[test]
    fn widened_leaves_tile_unchanged_without_alignment_support() {
        use std::sync::Arc;
        let scope = crate::test_scope::test_scope();
        let mut device = crate::test_scope::bare_device();
        device.features.memory_reinterpret = true;
        device.features.alignment = false;
        device.features.unaligned_io = false;
        scope.state_mut().device_properties = Some(Arc::new(device));
        let tile = dense_smem_bf16(&scope, Space::new(&[(A, 4), (S, 2), (B, 16)]));
        let wide = tile.__expand_widened_method(&scope);
        assert_eq!(wide.__expand_vector_size_method(&scope), 1);
    }

    #[test]
    fn widened_caps_width_at_device_max_vector_size() {
        let scope = scope_with_reinterpret(4);
        let tile = dense_smem_bf16(&scope, Space::new(&[(A, 4), (B, 16)]));
        let wide = tile.__expand_widened_method(&scope);
        assert_eq!(wide.__expand_vector_size_method(&scope), 4);
    }

    #[test]
    fn widening_names_the_width_widened_gives() {
        let scope = scope_with_reinterpret(usize::MAX);
        let tile = dense_smem_bf16(&scope, Space::new(&[(A, 4), (S, 2), (B, 16)]));
        let width = tile
            .__expand_widened_method(&scope)
            .__expand_vector_size_method(&scope);
        assert_eq!(
            tile.__expand_widening_method(&scope),
            Widening::Wider { vector_size: width }
        );
    }

    #[test]
    fn a_window_addressing_no_axis_is_not_widened() {
        let scope = scope_with_reinterpret(usize::MAX);
        let tile = dense_smem_bf16(&scope, Space::new(&[(B, 16)]));
        let held = tile.__expand_restricted_method(&scope, B, 3);
        assert_eq!(
            held.__expand_widening_method(&scope),
            Widening::Refused(WideningRefusal::NoAxes)
        );
    }

    #[test]
    fn a_storage_tiled_stage_is_not_widened() {
        let scope = scope_with_reinterpret(usize::MAX);
        let stage = SmemStage {
            space: Space::new(&[(A, 16), (B, 16)]),
            vector_size: 1,
            storage: StageStorage::Tiled {
                block: vec![(A, 8), (B, 8)],
                chunks: crate::layout::row_arrangement::base::RowChunks::InOrder,
                order: StageOrder::AsSource,
            },
            units: None,
            alignment: Some(crate::operand::copy_engine::CopyEngine::TMA_STAGE_ALIGNMENT),
            owner: StageOwner::CUBE,
        };
        let tile = Memory::__expand_smem_owned::<half::bf16>(&scope, &stage);
        assert_eq!(
            tile.__expand_widening_method(&scope),
            Widening::Refused(WideningRefusal::RankMismatch)
        );
    }

    #[test]
    fn a_scope_stating_no_device_is_not_widened() {
        let projection = Projection::direct(&[A, B]);
        assert_eq!(
            WidenedPlan::choose(&plain_widened_window(&projection), None),
            Err(WideningRefusal::NoDeviceProperties)
        );
    }

    #[test]
    fn a_device_without_memory_reinterpret_does_not_widen() {
        let device = crate::test_scope::bare_device();
        let projection = Projection::direct(&[A, B]);
        assert_eq!(
            WidenedPlan::choose(&plain_widened_window(&projection), Some(&device)),
            Err(WideningRefusal::NoMemoryReinterpret)
        );
    }

    #[test]
    fn a_device_without_aligned_or_unaligned_access_does_not_widen() {
        let mut device = device_with_reinterpret(usize::MAX);
        device.features.alignment = false;
        device.features.unaligned_io = false;
        let projection = Projection::direct(&[A, B]);
        assert_eq!(
            WidenedPlan::choose(&plain_widened_window(&projection), Some(&device)),
            Err(WideningRefusal::NoAlignedAccess)
        );
    }

    #[test]
    fn a_window_failing_two_conditions_names_the_one_tested_first() {
        let device = device_with_reinterpret(usize::MAX);
        let projection = Projection::direct(&[A, B]);
        let mut window = plain_widened_window(&projection);
        window.paged = true;
        window.signed = true;
        assert_eq!(
            WidenedPlan::choose(&window, Some(&device)),
            Err(WideningRefusal::Paged)
        );
    }

    #[test]
    fn a_tile_at_the_widest_load_the_device_offers_is_not_widened() {
        let scope = scope_with_reinterpret(usize::MAX);
        let wide =
            dense_smem_bf16(&scope, Space::new(&[(A, 4), (B, 16)])).__expand_widened_method(&scope);
        assert_eq!(
            wide.__expand_widening_method(&scope),
            Widening::Refused(WideningRefusal::AtWidestLoad)
        );
    }

    #[test]
    fn widened_composes_with_padded_row_arrangement() {
        let device = device_with_reinterpret(usize::MAX);
        let projection = Projection::direct(&[A, B]);
        let mut window = plain_widened_window(&projection);
        window.rows = RowArrangement::Padded { lines: 8 };
        window.slice = Some(SliceGeometry {
            offset_lines: Some(0),
            length_lines: Some(96),
            array_lines: Some(96),
            vector_width_values: Some(1),
            alignment_bytes: Some(128),
        });
        window.outer_strides_lines = SmallVec::from_slice(&[Some(24)]);
        let plan = WidenedPlan::choose(&window, Some(&device)).expect("padded window should widen");
        assert_eq!(plan.width_values, 8);
        assert_eq!(plan.rows, RowArrangement::Padded { lines: 1 });
        assert_eq!(plan.outer_strides_lines.as_slice(), &[3]);
    }

    #[test]
    fn widened_caps_width_at_padded_row_divisibility() {
        let device = device_with_reinterpret(usize::MAX);
        let projection = Projection::direct(&[A, B]);
        let mut window = plain_widened_window(&projection);
        window.rows = RowArrangement::Padded { lines: 6 };
        window.slice = Some(SliceGeometry {
            offset_lines: Some(0),
            length_lines: Some(88),
            array_lines: Some(88),
            vector_width_values: Some(1),
            alignment_bytes: Some(128),
        });
        window.outer_strides_lines = SmallVec::from_slice(&[Some(22)]);
        let plan = WidenedPlan::choose(&window, Some(&device)).expect("padded window should cap");
        assert_eq!(plan.width_values, 2);
        assert_eq!(plan.rows, RowArrangement::Padded { lines: 3 });
        assert_eq!(plan.outer_strides_lines.as_slice(), &[11]);
    }

    #[test]
    fn widened_refuses_underaligned_landing_buffer() {
        let scope = scope_with_reinterpret(usize::MAX);
        let (tile, _shared) =
            Memory::__expand_landing::<half::bf16>(&scope, &Space::new(&[(A, 4), (B, 16)]), 32, 2);
        let wide = tile.__expand_widened_method(&scope);
        assert_eq!(wide.__expand_vector_size_method(&scope), 1);
    }

    #[test]
    fn widened_refuses_plane_owned_runtime_slice_offset() {
        let scope = scope_with_reinterpret(usize::MAX);
        let stage = SmemStage {
            space: Space::new(&[(A, 2), (B, 16)]),
            vector_size: 1,
            storage: StageStorage::STRIDED,
            units: None,
            alignment: Some(crate::operand::copy_engine::CopyEngine::TMA_STAGE_ALIGNMENT),
            owner: StageOwner::Plane { planes: 2 },
        };
        let tile = Memory::__expand_smem_owned::<half::bf16>(&scope, &stage);
        let wide = tile.__expand_widened_method(&scope);
        assert_eq!(wide.__expand_vector_size_method(&scope), 1);
    }

    #[test]
    fn widened_refuses_non_divisible_logical_inner_extent() {
        let scope = scope_with_reinterpret(usize::MAX);
        let stage = SmemStage {
            space: Space::new(&[(A, 2), (B, 15)]),
            vector_size: 2,
            storage: StageStorage::STRIDED,
            units: None,
            alignment: Some(crate::operand::copy_engine::CopyEngine::TMA_STAGE_ALIGNMENT),
            owner: StageOwner::CUBE,
        };
        let tile = Memory::__expand_smem_owned::<f32>(&scope, &stage);
        let wide = tile.__expand_widened_method(&scope);
        assert_eq!(wide.__expand_vector_size_method(&scope), 2);
    }

    #[test]
    fn widened_plan_rejects_boundary_clamp() {
        let device = device_with_reinterpret(usize::MAX);
        let projection = Projection::direct(&[A, B]);
        let mut window = plain_widened_window(&projection);
        window.has_boundaries = true;
        assert_eq!(
            WidenedPlan::choose(&window, Some(&device)),
            Err(WideningRefusal::Bounded)
        );
    }

    #[test]
    fn widened_plan_rejects_global_address_space() {
        let device = device_with_reinterpret(usize::MAX);
        let projection = Projection::direct(&[A, B]);
        let mut window = plain_widened_window(&projection);
        window.address = AddressSpace::Global;
        assert_eq!(
            WidenedPlan::choose(&window, Some(&device)),
            Err(WideningRefusal::NotShared)
        );
    }

    #[test]
    fn widened_plan_rejects_packed_values() {
        let device = device_with_reinterpret(usize::MAX);
        let projection = Projection::direct(&[A, B]);
        let mut window = plain_widened_window(&projection);
        window.packing = Packing::Packed {
            field: Field::Index { bits: 4 },
        };
        assert_eq!(
            WidenedPlan::choose(&window, Some(&device)),
            Err(WideningRefusal::Packed)
        );
    }

    #[test]
    fn widened_plan_rejects_window_cut_by_a_run() {
        let device = device_with_reinterpret(usize::MAX);
        let projection = Projection::direct(&[A, B]);
        let mut window = plain_widened_window(&projection);
        window.overhang = Overhang::Run;
        assert_eq!(
            WidenedPlan::choose(&window, Some(&device)),
            Err(WideningRefusal::Overhangs)
        );
    }

    #[test]
    fn widened_plan_rejects_indirect_projection() {
        let device = device_with_reinterpret(usize::MAX);
        let projection = Projection::direct(&[A, B]);
        let transposed = Projection::tiled(&[A, B], &[(B, 0), (A, 0)]);
        let mut window = plain_widened_window(&projection);
        window.projection = &transposed;
        assert_eq!(
            WidenedPlan::choose(&window, Some(&device)),
            Err(WideningRefusal::IndirectProjection)
        );
    }

    #[test]
    fn widened_plan_rejects_stage_laid_along_a_run() {
        let device = device_with_reinterpret(usize::MAX);
        let projection = Projection::direct(&[A, B]);
        let mut window = plain_widened_window(&projection);
        window.order = StageOrder::AlongRun {
            dimension: A,
            run: 4,
        };
        assert_eq!(
            WidenedPlan::choose(&window, Some(&device)),
            Err(WideningRefusal::Reordered)
        );
    }

    #[test]
    fn widened_plan_rejects_window_read_through_its_source() {
        let device = device_with_reinterpret(usize::MAX);
        let projection = Projection::direct(&[A, B]);
        let mut window = plain_widened_window(&projection);
        window.reads_through_source = true;
        assert_eq!(
            WidenedPlan::choose(&window, Some(&device)),
            Err(WideningRefusal::ReadsThroughSource)
        );
    }

    #[test]
    fn widened_plan_rejects_width_not_power_of_two() {
        let device = device_with_reinterpret(usize::MAX);
        let projection = Projection::direct(&[A, B]);
        let mut window = plain_widened_window(&projection);
        window.old_width_values = 3;
        assert_eq!(
            WidenedPlan::choose(&window, Some(&device)),
            Err(WideningRefusal::WidthNotPowerOfTwo)
        );
    }

    #[test]
    fn widened_plan_rejects_inner_stride_past_one_line() {
        let device = device_with_reinterpret(usize::MAX);
        let projection = Projection::direct(&[A, B]);
        let mut window = plain_widened_window(&projection);
        window.inner_stride_lines = Some(2);
        assert_eq!(
            WidenedPlan::choose(&window, Some(&device)),
            Err(WideningRefusal::InnerStrideNotOne)
        );
    }

    #[test]
    fn widened_plan_rejects_mismatched_inner_extent() {
        let device = device_with_reinterpret(usize::MAX);
        let projection = Projection::direct(&[A, B]);
        let mut window = plain_widened_window(&projection);
        window.logical_inner_extent_values = Some(15);
        assert_eq!(
            WidenedPlan::choose(&window, Some(&device)),
            Err(WideningRefusal::InnerExtentMismatch)
        );
    }

    #[test]
    fn widened_plan_rejects_swizzled_rows() {
        let device = device_with_reinterpret(usize::MAX);
        let projection = Projection::direct(&[A, B]);
        let mut window = plain_widened_window(&projection);
        let swizzle = crate::layout::row_arrangement::ChunkSwizzle::new(
            &[8, 64],
            crate::layout::row_arrangement::LineBytes(16),
            2,
        )
        .expect("8x64 of 16B lines should swizzle");
        window.rows = RowArrangement::Swizzled(swizzle);
        assert_eq!(
            WidenedPlan::choose(&window, Some(&device)),
            Err(WideningRefusal::Swizzled)
        );
    }

    #[test]
    fn widened_plan_rejects_mismatched_slice_vector_width() {
        let device = device_with_reinterpret(usize::MAX);
        let projection = Projection::direct(&[A, B]);
        let mut window = plain_widened_window(&projection);
        window.old_width_values = 2;
        window.inner_shape_lines = Some(8);
        window.inner_extent_lines = Some(8);
        window.inner_bound_lines = Some(8);
        window.outer_strides_lines = SmallVec::from_slice(&[Some(8)]);
        assert_eq!(
            WidenedPlan::choose(&window, Some(&device)),
            Err(WideningRefusal::SliceWidthMismatch)
        );
    }

    #[test]
    fn widened_plan_rejects_a_window_a_call_serves() {
        let device = device_with_reinterpret(usize::MAX);
        let projection = Projection::direct(&[A, B]);
        let mut window = plain_widened_window(&projection);
        window.slice = None;
        assert_eq!(
            WidenedPlan::choose(&window, Some(&device)),
            Err(WideningRefusal::ServedByCall)
        );
    }

    #[test]
    fn widened_plan_rejects_slice_offset_unknown_at_expansion() {
        let device = device_with_reinterpret(usize::MAX);
        let projection = Projection::direct(&[A, B]);
        let mut window = plain_widened_window(&projection);
        window.slice = Some(SliceGeometry {
            offset_lines: None,
            length_lines: Some(64),
            array_lines: Some(64),
            vector_width_values: Some(1),
            alignment_bytes: Some(128),
        });
        assert_eq!(
            WidenedPlan::choose(&window, Some(&device)),
            Err(WideningRefusal::UnknownAtExpansion)
        );
    }

    #[test]
    fn widened_plan_rejects_inner_extent_no_wider_width_divides() {
        let device = device_with_reinterpret(usize::MAX);
        let projection = Projection::direct(&[A, B]);
        let mut window = plain_widened_window(&projection);
        window.logical_inner_extent_values = Some(3);
        window.inner_shape_lines = Some(3);
        window.inner_extent_lines = Some(3);
        window.inner_bound_lines = Some(3);
        window.outer_strides_lines = SmallVec::from_slice(&[Some(3)]);
        assert_eq!(
            WidenedPlan::choose(&window, Some(&device)),
            Err(WideningRefusal::NoDividingWidth)
        );
    }

    fn coords_const_u32(scope: &Scope, values: &[u32]) -> crate::space::CoordsExpand<u32> {
        let mut coords = Coords::__expand_new(scope);
        for &v in values {
            coords.__expand_push_method(scope, v.into_expand(scope));
        }
        coords
    }

    fn tiled_memory_with_unit_carriers(scope: &Scope) -> MemoryExpand {
        use crate::layout::projection::buffer_layout::BufferLayoutExpand;

        let stage = SmemStage {
            space: Space::new(&[(A, 16), (B, 64)]),
            vector_size: 4,
            storage: StageStorage::STRIDED,
            units: None,
            alignment: None,
            owner: StageOwner::CUBE,
        };
        let tile = Memory::__expand_smem_owned::<u32>(scope, &stage);
        let TileKindExpand::Memory(base) = tile.kind() else {
            panic!("smem_owned should produce a memory tile");
        };
        let positional = Projection::axes()
            .axis(PhysicalAxisMap::piece_of(Dimension(0), 0))
            .axis(PhysicalAxisMap::piece_of(Dimension(1), 0))
            .axis(PhysicalAxisMap::piece_of(Dimension(0), 1))
            .axis(PhysicalAxisMap::piece_of(Dimension(0), 2))
            .axis(PhysicalAxisMap::piece_of(Dimension(1), 1))
            .axis(PhysicalAxisMap::piece_of(Dimension(1), 2))
            .axis(PhysicalAxisMap::piece_of(Dimension(1), 3))
            .build()
            .positional();
        let layout = BufferLayoutExpand {
            physical_shape: coords_const_u32(scope, &[2, 2, 8, 1, 2, 1, 1]),
            physical_strides: coords_const_u32(scope, &[32, 64, 2, 0, 1, 1, 0]),
            projection: positional,
            rows: RowArrangement::InOrder,
            order: StageOrder::AsSource,
            paging: ComptimeOptionExpand::None,
        };
        base.__expand_relaid_method(
            scope,
            layout,
            base.__expand_window_method(scope).clone(),
            0u32.into_expand(scope),
            base.__expand_map_method(scope).clone(),
            base.__expand_access_method(scope),
            base.__expand_unit_share_method(scope),
            base.__expand_split_share_method(scope),
        )
    }

    #[test]
    fn contiguous_layout_skips_consumed_unit_carriers() {
        let scope = crate::test_scope::test_scope();
        let tiled = tiled_memory_with_unit_carriers(&scope);
        let contiguous = contiguous_layout::expand(&scope, &tiled);
        assert_eq!(contiguous.physical_strides.constant_at(&scope, 0), Some(2));
        assert_eq!(contiguous.physical_strides.constant_at(&scope, 1), Some(1));
    }

    #[test]
    fn row_stride_at_skips_consumed_unit_carriers() {
        let scope = crate::test_scope::test_scope();
        let tiled = tiled_memory_with_unit_carriers(&scope);
        let row_stride = row_stride_at::expand(&scope, &tiled, 0);
        assert_eq!(row_stride.__expand_constant_method(&scope), Some(8));
    }

    #[test]
    fn row_stride_at_reads_direct_untiled_stride() {
        let scope = crate::test_scope::test_scope();
        let stage = SmemStage {
            space: Space::new(&[(A, 4), (B, 16)]),
            vector_size: 4,
            storage: StageStorage::STRIDED,
            units: None,
            alignment: None,
            owner: StageOwner::CUBE,
        };
        let tile = Memory::__expand_smem_owned::<u32>(&scope, &stage);
        let TileKindExpand::Memory(mem) = tile.kind() else {
            panic!("smem_owned should produce a memory tile");
        };
        let row_stride = row_stride_at::expand(&scope, mem, 0);
        assert_eq!(row_stride.__expand_constant_method(&scope), Some(16));
    }

    #[test]
    fn row_stride_at_reads_gathered_second_to_last_axis() {
        let scope = crate::test_scope::test_scope();
        let stage = SmemStage {
            space: Space::new(&[(B, 16), (S, 8)]),
            vector_size: 2,
            storage: StageStorage::STRIDED,
            units: None,
            alignment: None,
            owner: StageOwner::CUBE,
        };
        let tile = Memory::__expand_smem_owned::<u32>(&scope, &stage);
        let TileKindExpand::Memory(base) = tile.kind() else {
            panic!("smem_owned should produce a memory tile");
        };
        let gathered_proj = Projection::new(
            &[A, S, B],
            &[PhysicalAxisMap::of(B), PhysicalAxisMap::of(S)],
        );
        let gathered = base.__expand_rebased_method(
            &scope,
            base.__expand_store_method(&scope).clone(),
            base.__expand_layout_method(&scope).clone(),
            base.__expand_window_method(&scope).clone(),
            gathered_proj,
            0u32.into_expand(&scope),
            RuntimeMap::__expand_integral(&scope, 2),
            base.__expand_access_method(&scope),
            base.__expand_unit_share_method(&scope),
            base.__expand_split_share_method(&scope),
        );
        let row_stride = row_stride_at::expand(&scope, &gathered, 1);
        assert_eq!(row_stride.__expand_constant_method(&scope), Some(8));
    }

    #[test]
    #[should_panic(expected = "should")]
    fn row_stride_at_panics_when_row_is_vectorized() {
        let scope = crate::test_scope::test_scope();
        let tiled = tiled_memory_with_unit_carriers(&scope);
        let _ = row_stride_at::expand(&scope, &tiled, 1);
    }

    fn gathered_swapped_memory_and_step(
        scope: &Scope,
    ) -> (MemoryExpand, crate::space::step::StepExpand) {
        use crate::space::partition::{Count, Coverage, Level, Spread};
        use crate::space::step::Step;

        let stage = SmemStage {
            space: Space::new(&[(B, 16), (S, 4)]),
            vector_size: 1,
            storage: StageStorage::STRIDED,
            units: None,
            alignment: None,
            owner: StageOwner::CUBE,
        };
        let tile = Memory::__expand_smem_owned::<u32>(scope, &stage);
        let TileKindExpand::Memory(base) = tile.kind() else {
            panic!("smem_owned should produce a memory tile");
        };
        let gathered_proj = Projection::new(
            &[A, S, B],
            &[PhysicalAxisMap::of(B), PhysicalAxisMap::of(S)],
        );
        assert!(!gathered_proj.is_direct());
        let gathered = base.__expand_rebased_method(
            scope,
            base.__expand_store_method(scope).clone(),
            base.__expand_layout_method(scope).clone(),
            base.__expand_window_method(scope).clone(),
            gathered_proj,
            0u32.into_expand(scope),
            RuntimeMap::__expand_integral(scope, 2),
            base.__expand_access_method(scope),
            base.__expand_unit_share_method(scope),
            base.__expand_split_share_method(scope),
        );
        let acc_space = Space::new(&[(A, 8), (B, 16)]);
        let level = Level::new(
            Coverage::Walk,
            &[
                (A, 4, Count::All, Spread::Contiguous),
                (B, 8, Count::All, Spread::Contiguous),
            ],
        );
        let step = Step::__expand_new(scope, coords_const_u32(scope, &[1, 1]), acc_space, level, 0);
        (gathered, step)
    }

    #[test]
    fn gathered_at_descends_with_static_uncut_dimension() {
        let scope = crate::test_scope::test_scope();
        let (gathered, step) = gathered_swapped_memory_and_step(&scope);
        let static_operand = Space::new(&[(A, 8), (S, 4), (B, 16)]);
        let descended = at::expand(&scope, &gathered, &step, &static_operand);
        let win = descended.__expand_window_method(&scope);
        assert_eq!(win.origin.constant_at(&scope, 0), Some(8));
        assert_eq!(win.origin.constant_at(&scope, 1), Some(0));
        assert_eq!(win.extent.constant_at(&scope, 0), Some(8));
        assert_eq!(win.extent.constant_at(&scope, 1), Some(4));
    }

    #[test]
    fn gathered_at_carries_all_dynamic_axis_unmoved() {
        let scope = crate::test_scope::test_scope();
        let (gathered, step) = gathered_swapped_memory_and_step(&scope);
        let dynamic_operand = Space::from_extents(&[
            (A, Extent::Static(8)),
            (S, Extent::Dynamic),
            (B, Extent::Static(16)),
        ]);
        let descended = at::expand(&scope, &gathered, &step, &dynamic_operand);
        let win = descended.__expand_window_method(&scope);
        assert_eq!(win.origin.constant_at(&scope, 0), Some(8));
        assert_eq!(win.origin.constant_at(&scope, 1), Some(0));
        assert_eq!(win.extent.constant_at(&scope, 0), Some(8));
        assert_eq!(win.extent.constant_at(&scope, 1), Some(4));
    }

    #[test]
    fn divided_descent_with_span_keeps_parent_span() {
        let descent = divided_descent_with_span::harness::<TestRuntime>(7, 3, 19);
        let want = AxisDescent {
            moved: 2,
            residue: 1,
            span: 19,
        };
        assert_eq!(descent, want);
    }

    fn mixed_axis_step(scope: &Scope, coord_a: u32) -> (Space, crate::space::step::StepExpand) {
        use crate::space::partition::{Count, Coverage, Level, Spread};
        use crate::space::step::Step;

        let space = Space::from_extents(&[(A, Extent::Static(16)), (S, Extent::Dynamic)]);
        let level = Level::new(Coverage::Walk, &[(A, 4, Count::All, Spread::Contiguous)]);
        let step = Step::__expand_new(
            scope,
            coords_const_u32(scope, &[coord_a]),
            Space::new(&[(A, 16)]),
            level,
            0,
        );
        (space, step)
    }

    #[test]
    fn gathered_dimension_descent_moves_static_term_on_mixed_integral_axis() {
        let scope = crate::test_scope::test_scope();
        let (space, step) = mixed_axis_step(&scope, 3);
        let projection = Projection::new(&[A, S], &[PhysicalAxisMap::affine(&[(A, 2), (S, 1)])]);
        let map = RuntimeMap::__expand_integral(&scope, 1);
        let descent = gathered_dimension_descent::expand(
            &scope,
            &projection,
            &step,
            &space,
            &map,
            1,
            0,
            50u32.into_expand(&scope),
        );
        assert_eq!(descent.moved.__expand_constant_method(&scope), Some(24));
        assert_eq!(descent.residue.__expand_constant_method(&scope), Some(0));
        assert_eq!(descent.span.__expand_constant_method(&scope), Some(50));
    }

    #[test]
    fn gathered_dimension_descent_divides_mixed_axis_with_static_divisor() {
        use crate::layout::projection::runtime_map::RuntimeMapExpand;

        let scope = crate::test_scope::test_scope();
        let (space, step) = mixed_axis_step(&scope, 2);
        let projection = Projection::new(
            &[A, S],
            &[PhysicalAxisMap::affine(&[(A, 2), (S, 1)]).over(Divisor::Static(5))],
        );
        let map = RuntimeMapExpand {
            coefficients: Coords::__expand_new(&scope),
            residues: coords_const_u32(&scope, &[2]),
            digit_starts: Coords::__expand_new(&scope),
            digit_radices: Coords::__expand_new(&scope),
        };
        let descent = gathered_dimension_descent::expand(
            &scope,
            &projection,
            &step,
            &space,
            &map,
            1,
            0,
            50u32.into_expand(&scope),
        );
        assert_eq!(descent.moved.__expand_constant_method(&scope), Some(3));
        assert_eq!(descent.residue.__expand_constant_method(&scope), Some(3));
        assert_eq!(descent.span.__expand_constant_method(&scope), Some(50));
    }

    #[test]
    fn gathered_dimension_descent_divides_mixed_axis_with_dynamic_divisor() {
        use crate::layout::projection::runtime_map::RuntimeMapExpand;

        let scope = crate::test_scope::test_scope();
        let (space, step) = mixed_axis_step(&scope, 2);
        let projection = Projection::new(
            &[A, S],
            &[PhysicalAxisMap::affine(&[(A, 2), (S, 1)]).over(Divisor::Dynamic { min: 2 })],
        );
        let map = RuntimeMapExpand {
            coefficients: coords_const_u32(&scope, &[3]),
            residues: coords_const_u32(&scope, &[1]),
            digit_starts: Coords::__expand_new(&scope),
            digit_radices: Coords::__expand_new(&scope),
        };
        let descent = gathered_dimension_descent::expand(
            &scope,
            &projection,
            &step,
            &space,
            &map,
            1,
            0,
            50u32.into_expand(&scope),
        );
        assert_eq!(descent.moved.__expand_constant_method(&scope), Some(5));
        assert_eq!(descent.residue.__expand_constant_method(&scope), Some(2));
        assert_eq!(descent.span.__expand_constant_method(&scope), Some(50));
    }

    #[test]
    fn digit_starts_descent_carries_uncut_dynamic_digit_dimension() {
        use crate::layout::projection::axis_map::{Digit, Quotient, Radix};
        use crate::layout::projection::runtime_map::RuntimeMapExpand;
        use crate::space::partition::{Count, Coverage, Level, Spread};
        use crate::space::step::Step;

        let scope = crate::test_scope::test_scope();
        let projection = Projection::new(
            &[A, S],
            &[
                PhysicalAxisMap::of(A),
                PhysicalAxisMap::digit_of(
                    S,
                    Digit {
                        place_value: Radix::Dynamic,
                        extent: Radix::Dynamic,
                        quotient: Quotient::Whole,
                    },
                ),
            ],
        );
        let level = Level::new(Coverage::Walk, &[(A, 4, Count::All, Spread::Contiguous)]);
        let step = Step::__expand_new(
            &scope,
            coords_const_u32(&scope, &[2]),
            Space::new(&[(A, 16)]),
            level,
            0,
        );
        let map = RuntimeMapExpand {
            coefficients: Coords::__expand_new(&scope),
            residues: coords_const_u32(&scope, &[0, 0]),
            digit_starts: coords_const_u32(&scope, &[11]),
            digit_radices: Coords::__expand_new(&scope),
        };
        let starts = digit_starts_descent::expand(&scope, &projection, &step, &map);
        assert_eq!(starts.constant_at(&scope, 0), Some(11));
    }

    #[test]
    fn static_span_rounds_sub_vector_innermost_extent_up_to_one_line() {
        use crate::space::partition::{Count, Coverage, Level, Spread};

        let projection = Projection::direct(&[A, B]);
        let space = Space::new(&[(A, 8), (B, 2)]);
        let level = Level::new(Coverage::Walk, &[(A, 4, Count::All, Spread::Contiguous)]);
        assert_eq!(static_span(&projection, &level, &space, true, 4, 1), 1);
    }

    #[test]
    fn gathered_at_keeps_broadcast_axis_constant_span_one() {
        use crate::space::partition::{Count, Coverage, Level, Spread};
        use crate::space::step::Step;

        let scope = crate::test_scope::test_scope();
        let stage = SmemStage {
            space: Space::new(&[(A, 8), (B, 1)]),
            vector_size: 1,
            storage: StageStorage::STRIDED,
            units: None,
            alignment: None,
            owner: StageOwner::CUBE,
        };
        let tile = Memory::__expand_smem_owned::<f32>(&scope, &stage);
        let TileKindExpand::Memory(base) = tile.kind() else {
            panic!("smem_owned should produce a memory tile");
        };
        // Global broadcast tensors start with a runtime window extent; a broadcast axis has
        // zero terms and must still fold its descended span to comptime constant `1`.
        let mut runtime_extent = Coords::__expand_new(&scope);
        runtime_extent.__expand_push_method(&scope, 8u32.into_expand(&scope));
        runtime_extent
            .__expand_push_method(&scope, 1u32.into_expand(&scope).create_mut_place(&scope));
        let mut runtime_window = base.__expand_window_method(&scope).clone();
        runtime_window.extent = runtime_extent;
        let broadcast_proj = Projection::new(
            &[A, B],
            &[PhysicalAxisMap::of(A), PhysicalAxisMap::broadcast()],
        );
        let gathered = base.__expand_rebased_method(
            &scope,
            base.__expand_store_method(&scope).clone(),
            base.__expand_layout_method(&scope).clone(),
            runtime_window,
            broadcast_proj,
            0u32.into_expand(&scope),
            RuntimeMap::__expand_integral(&scope, 2),
            base.__expand_access_method(&scope),
            base.__expand_unit_share_method(&scope),
            base.__expand_split_share_method(&scope),
        );

        let space = Space::new(&[(A, 8), (B, 16)]);
        let level = Level::new(Coverage::Walk, &[(A, 4, Count::All, Spread::Contiguous)]);
        let step = Step::__expand_new(
            &scope,
            coords_const_u32(&scope, &[1, 0]),
            space.clone(),
            level,
            0,
        );

        let descended = at::expand(&scope, &gathered, &step, &space);
        let win = descended.__expand_window_method(&scope);
        assert_eq!(win.origin.constant_at(&scope, 0), Some(4));
        assert_eq!(win.origin.constant_at(&scope, 1), Some(0));
        assert_eq!(win.extent.constant_at(&scope, 0), Some(4));
        assert_eq!(win.extent.constant_at(&scope, 1), Some(1));
    }
}
