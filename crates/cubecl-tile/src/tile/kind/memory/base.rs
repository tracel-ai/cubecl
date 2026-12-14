//! What a [`Memory`] is: its [`Backing`], its [`Store`], and how it may be touched ([`Access`]).

use crate::operand::copy_engine::CopyEngine;
use crate::operand::storage::{Schedule, Storage};
use crate::space::extent::Extent;
use crate::tile::kind::memory::view::windowed::PastEdge;
use cubecl::prelude::*;
use cubecl::zspace::SmallVec;

use cubecl_std::tensor::{
    AsView, AsViewExpand, AsViewMut, AsViewMutExpand, ErasedTensor, View, ViewMut, WriteOnly,
    layout::{Coordinates, Coords1d, CoordsDyn},
};

use crate::algebra::monoid::Monoid;
use crate::algebra::semiring::Semiring;
use crate::algebra::unit_share::UnitShare;
use crate::layout::compaction::step::CompactionStep;
use crate::layout::paging::page_entry::PageEntry;
use crate::layout::projection::base::Projection;
use crate::layout::projection::buffer_layout::{BufferLayout, BufferLayoutExpand};
use crate::layout::projection::in_kernel::ProjectionInKernel;
use crate::layout::projection::runtime_map::RuntimeMap;
use crate::layout::storage::vector_tile::VectorTile;
use crate::operand::boundary::Boundary;
use crate::operand::packing::Packing;
use crate::operand::storage::Write;
use crate::ops::matmul::software_matmul::SoftwareMatmul;
use crate::space::base::{MAX_RANK, Space};
use crate::space::coords::Coords;
use crate::space::dimension::Dimension;
use crate::space::matrix::MatrixDimensions;
use crate::space::partition::compute_scope::ComputeScope;
use crate::space::partition::level::Level;
use crate::space::share::SplitShare;
use crate::space::step::Step;
use crate::stage::base::StageStorage;
use crate::stage::pipeline::payload::base::StageRequest;
use crate::stage::staged;
use crate::stage::staged::StageElement;
use crate::stage::transport::base::Scan;
use crate::stage::transport::prefetch;
use crate::stage::transport::scanned;
use crate::stage::transport::straight;
use crate::stage::transport::transposed;
use crate::stage::transport::transposed::RunBlocks;
use crate::tile::accumulator::accumulate_view::{AccumulateView, InitFrom};
use crate::tile::base::Tile;
use crate::tile::index;
use crate::tile::index::IndexTable;
use crate::tile::kind::memory::access;
use crate::tile::kind::memory::access::Widening;
use crate::tile::kind::memory::codebook::{Codebook, CodebookExpand};
use crate::tile::kind::memory::global;
use crate::tile::kind::memory::global::GlobalOperand;
use crate::tile::kind::memory::slices;
use crate::tile::kind::memory::stage;
use crate::tile::kind::memory::stage::{SmemStage, StageForm, StageOwner};
use crate::tile::kind::memory::view::flat::{FlatView, FlatViewMut};
use crate::tile::kind::memory::view::masked::Masked;
use crate::tile::kind::memory::view::masked_mut::MaskedMut;
use crate::tile::kind::memory::view::matrix::{MatrixViewMut, ProjectedMatrix};
use crate::tile::kind::memory::view::projected::TileLayout;
use crate::tile::kind::memory::window::{SourceWindow, Window, WindowExpand};
use crate::tile::kind::procedural::kind::Procedural;
use crate::tile::kind::raw::{Raw, RawCall, Slice, SliceGeometry};
use crate::tile::slices::Broadcast;

/// A lifetime-erased buffer, its fixed `layout`, and the window this tile looks at. The buffer
/// holds its element as data; what reads or writes it names the element ([`Store::buffer`]).
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct Memory {
    /// Which memory the bytes sit in.
    #[cube(comptime)]
    address: AddressSpace,
    /// What the bytes are and mean.
    store: Store,
    /// How a logical coordinate becomes a buffer offset; fixed at construction.
    layout: BufferLayout,
    /// The region of the physical buffer this tile covers; narrowed by [`at`](Tile::at).
    window: Window,
    /// How the tile's dimensions address the buffer's physical ones; fixed at construction.
    #[cube(comptime)]
    projection: Projection,
    /// The runtime half of [`projection`](Self::projection): its coefficients and window phase.
    map: RuntimeMap,
    /// The runtime constant terms of the projection, one signed value per dynamic-offset dimension,
    /// read by position.
    offsets: Coords<i32>,
    /// The window origin's line offset, accumulated across [`at`](Tile::at)s.
    window_start: u32,
    /// How this store may be touched; decided at construction.
    #[cube(comptime)]
    access: Access,
    /// What this window holds for accumulation and contraction.
    #[cube(comptime)]
    accumulation: AccumulationState,
    /// Optional source metadata attached to this window (gathered source, codebook, index table).
    decorations: SourceDecorations,
}

/// What a [`Memory`] window holds for accumulation and contraction: unit and instance sharing,
/// initial fill, and any stated contraction.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct AccumulationState {
    /// What the plane's units are to these cells, stamped across [`at`](Tile::at)s.
    pub unit_share: UnitShare,
    /// What one instance holds of these cells; read by accumulators only.
    pub split_share: SplitShare,
    /// What the accumulation being lowered starts from ([`InitFrom`]).
    pub init_from: InitFrom,
    /// How a contraction into this window runs ([`Tile::accumulating`](crate::Tile::accumulating));
    /// `None` until stated.
    pub contraction: Option<WindowContraction>,
}

impl AccumulationState {
    /// A fresh accumulation state held as `split_share` says, repeated across units, starting from
    /// existing cells, with no stated contraction.
    pub fn new(split_share: SplitShare) -> Self {
        Self {
            unit_share: UnitShare::Repeated,
            split_share,
            init_from: InitFrom::Cell,
            contraction: None,
        }
    }

    /// This state with updated `unit_share` and `split_share`, keeping `init_from` and
    /// `contraction`.
    pub fn with_shares(self, unit_share: UnitShare, split_share: SplitShare) -> Self {
        Self {
            unit_share,
            split_share,
            ..self
        }
    }
}

/// Optional source metadata attached to a [`Memory`] tile: where a gathered stage came from, any
/// codebook its codes index, and any table placing its window.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct SourceDecorations {
    /// Where this tile's cells sit in the buffer they were filled from; `Some` only for a gathered
    /// stage.
    pub source_window: ComptimeOption<SourceWindow>,
    /// The table these values index ([`Tile::lookup`](crate::Tile::lookup)); empty when none.
    pub codebook: Codebook,
    /// The table that places this window ([`Indexing`](crate::Indexing)); `None` for an operand
    /// read where its windows are cut.
    pub index: ComptimeOption<IndexTable>,
}

#[cube]
impl SourceDecorations {
    /// Decorations carrying `source_window`, with no codebook or index table.
    pub fn from_source_window(source_window: ComptimeOption<SourceWindow>) -> SourceDecorations {
        SourceDecorations {
            source_window,
            codebook: Codebook::none(),
            index: ComptimeOption::new_None(),
        }
    }
}

impl SourceDecorationsExpand {
    /// Whether the window these decorate reads through a gathered stage's source window or an
    /// index table, readable as the kernel expands.
    pub fn reads_through_source(&self) -> bool {
        self.source_window.is_some() || self.index.is_some()
    }
}

/// How a contraction into a memory window runs: the software matmul a unit's share is contracted
/// by, and the semiring it sums under.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct WindowContraction {
    pub matmul: SoftwareMatmul,
    pub semiring: Semiring,
}

/// Which memory a [`Memory`] tile's buffer sits in.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum AddressSpace {
    Global,
    Shared,
}

/// What backs a [`Memory`]'s values: an addressable buffer or an erased call.
/// Address-shaped operations on a call are a comptime panic.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
#[allow(dead_code)] // Built through the derived `new_*` expand constructors.
pub enum Backing {
    /// Bytes this kernel addresses directly, grouped into lines at `vector_size`.
    Buffer(Raw<Slice>),
    /// Bytes this kernel addresses directly and only reads: an operand served from a
    /// [`TileTensor`] taken by `&` ([`TileTensor::tile`]), which its launch declares read-only.
    ReadBuffer(Raw<Slice>),
    /// A write-only destination that is not memory (an erased tensor).
    WriteCall(RawCall<WriteOnly>),
    /// A read-only producer that is not memory.
    ReadCall(RawCall<ReadOnly>),
}

/// The decline of a write into a tile served from a [`TileTensor`] taken by `&`.
///
/// The launch declares such an operand's buffers read-only, and a launch that fails before it
/// runs fails the reads of only the buffers it declares written: a write through `&` would leave
/// its output unclaimed, read back as whatever the allocation held.
pub const READ_ONLY: &str = "a tile served from a `TileTensor` taken by `&` is read-only: \
    take the operand by `&mut` and serve it with `TileTensor::tile_mut`";

/// What a [`Memory`]'s values are: their backing, line width and packing.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct Store {
    /// What backs the values.
    backing: Backing,
    /// Physical line size of the destination, `1` when unvectorized.
    #[cube(comptime)]
    vector_size: usize,
    /// How the buffer's values sit in it, from [`TileSpec::packed`].
    #[cube(comptime)]
    packing: Packing,
    /// Whether float codes in this store are read placed (un-lifted), their lift carried by the
    /// reader's factor ([`Tile::placed`](crate::Tile::placed)).
    #[cube(comptime)]
    placed: bool,
    /// How the buffer is stored: its stated storage tiles, finest first
    /// ([`TileSpec::stored_tiles`]); empty for a plain buffer and every stage. What one load of it
    /// covers follows from these and the width ([`Tile::vector_tile`]). Read in order.
    #[cube(comptime)]
    stored_tiles: Vec<(Dimension, usize)>,
}

#[cube]
impl Memory {
    /// A window over the whole of a buffer in `address`, its values `store`, laid by `layout` and
    /// addressed through `projection` and its runtime half `map` past the constant `offsets`,
    /// touched as `access` says and held as `split_share` says; `source_window` places a gathered
    /// stage's cells in the buffer they were filled from. Its units repeat its cells, it starts at
    /// its buffer's first line, an accumulation into it starts from its cells, and it states no
    /// contraction, codebook or index.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        #[comptime] address: AddressSpace,
        store: Store,
        layout: BufferLayout,
        window: Window,
        #[comptime] projection: Projection,
        map: RuntimeMap,
        offsets: Coords<i32>,
        #[comptime] access: Access,
        #[comptime] split_share: SplitShare,
        source_window: ComptimeOption<SourceWindow>,
    ) -> Memory {
        Memory {
            address,
            store,
            layout,
            window,
            projection,
            map,
            offsets,
            window_start: 0u32,
            access,
            accumulation: comptime!(AccumulationState::new(split_share)),
            decorations: SourceDecorations::from_source_window(source_window),
        }
    }

    /// This store over `layout`, `window` and the rest given, the buffer unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn relaid(
        &self,
        layout: BufferLayout,
        window: Window,
        window_start: u32,
        map: RuntimeMap,
        #[comptime] access: Access,
        #[comptime] unit_share: UnitShare,
        #[comptime] split_share: SplitShare,
    ) -> Memory {
        self.rebased(
            self.store.clone(),
            layout,
            window,
            comptime!(self.projection.clone()),
            window_start,
            map,
            access,
            unit_share,
            split_share,
        )
    }

    /// Which memory the bytes sit in.
    pub fn address(&self) -> comptime_type!(AddressSpace) {
        comptime!(self.address)
    }

    /// What the bytes are and mean.
    pub fn store(&self) -> &Store {
        &self.store
    }

    /// What the bytes are and mean, to write through.
    pub fn store_mut(&mut self) -> &mut Store {
        &mut self.store
    }

    /// How a logical coordinate becomes a buffer offset.
    pub fn layout(&self) -> &BufferLayout {
        &self.layout
    }

    /// The region of the physical buffer this tile covers.
    pub fn window(&self) -> &Window {
        &self.window
    }

    /// How the tile's dimensions address the buffer's physical ones.
    pub fn projection(&self) -> comptime_type!(Projection) {
        comptime!(self.projection.clone())
    }

    /// The runtime half of the projection: its coefficients and window phase.
    pub fn map(&self) -> &RuntimeMap {
        &self.map
    }

    /// The runtime half of the projection, to change.
    pub fn map_mut(&mut self) -> &mut RuntimeMap {
        &mut self.map
    }

    /// The runtime constant terms of the projection, one signed value per dynamic-offset dimension,
    /// read by position.
    pub fn offsets(&self) -> &Coords<i32> {
        &self.offsets
    }

    /// The window origin's line offset.
    pub fn window_start(&self) -> u32 {
        self.window_start
    }

    /// How this store may be touched.
    pub fn access(&self) -> comptime_type!(Access) {
        comptime!(self.access.clone())
    }

    /// What the plane's units are to these cells.
    pub fn unit_share(&self) -> comptime_type!(UnitShare) {
        comptime!(self.accumulation.unit_share)
    }

    /// What one instance holds of these cells.
    pub fn split_share(&self) -> comptime_type!(SplitShare) {
        comptime!(self.accumulation.split_share)
    }

    /// What the accumulation being lowered starts from.
    pub fn init_from(&self) -> comptime_type!(InitFrom) {
        comptime!(self.accumulation.init_from)
    }

    /// How a contraction into this window runs, where stated.
    pub fn contraction(&self) -> comptime_type!(Option<WindowContraction>) {
        comptime!(self.accumulation.contraction)
    }

    /// Where this tile's cells sit in the buffer they were filled from; `Some` only for a
    /// gathered stage.
    pub fn source_window(&self) -> &ComptimeOption<SourceWindow> {
        &self.decorations.source_window
    }

    /// Where this tile's cells sit in the buffer they were filled from, to move.
    pub fn source_window_mut(&mut self) -> &mut ComptimeOption<SourceWindow> {
        &mut self.decorations.source_window
    }

    /// The table these values index; empty when none.
    pub fn codebook(&self) -> &Codebook {
        &self.decorations.codebook
    }

    /// The table that places this window; `None` for an operand read where its windows are cut.
    pub fn index(&self) -> &ComptimeOption<IndexTable> {
        &self.decorations.index
    }

    /// Whether this window reads through a gathered stage's source window or an index table.
    pub fn reads_through_source(&self) -> comptime_type!(bool) {
        intrinsic!(|_| self.reads_through_source())
    }

    /// State what the accumulation being lowered starts from.
    pub fn set_init_from(&mut self, #[comptime] init_from: InitFrom) {
        comptime!({
            self.accumulation.init_from = init_from;
        });
    }

    /// State how a contraction into this window runs.
    pub fn set_contraction(&mut self, #[comptime] contraction: WindowContraction) {
        comptime!({
            self.accumulation.contraction = Some(contraction);
        });
    }

    /// What one vector load of this memory covers over a window spanning `space`: the stored tiles
    /// that hold [`vector_size`](Store::vector_size) values, a run along the innermost dimension
    /// where none are stated ([`VectorTile::new`]).
    pub fn vector_tile(&self, #[comptime] space: &Space) -> comptime_type!(VectorTile) {
        let width = comptime!(self.store.vector_size);
        comptime!(
            VectorTile::new(
                &self.store.stored_tiles,
                space.dimension_at(space.rank() - 1),
                width
            )
            .unwrap_or_else(|why| panic!("Memory: {width} values a load: {why}"))
        )
    }

    /// The width of a load of this window over `space`, for `reader` stepping its slices
    /// ([`StatedVectorTile::width_along_slices`]).
    ///
    /// [`StatedVectorTile::width_along_slices`]: crate::layout::storage::vector_tile::StatedVectorTile::width_along_slices
    pub fn load_width(
        &self,
        #[comptime] space: &Space,
        #[comptime] length: usize,
        #[comptime] reader: &str,
    ) -> comptime_type!(usize) {
        let load = self.vector_tile(space);
        comptime!(load.as_stated().width_along_slices(
            space.dimension_at(space.rank() - 1),
            length,
            reader
        ))
    }

    /// How a contraction into this window runs, as stated with
    /// [`Tile::accumulating`](crate::Tile::accumulating). Refuses a window never stated.
    pub fn stated_contraction(&self) -> comptime_type!(WindowContraction) {
        comptime!(self.accumulation.contraction.unwrap_or_else(|| panic!(
            "Tile::mma: a memory window contracts under the register block and semiring it is \
             stated with; state them with Tile::accumulating(block, semiring)"
        )))
    }

    /// Zero this window; a checked window skips cells past the logical bound.
    pub fn zero<T: Numeric>(&mut self) {
        access::zero::<T>(self)
    }

    /// Initialize this window with `val`; a checked window skips cells past the logical bound.
    pub fn init<T: Numeric>(&mut self, val: T) {
        access::init::<T>(self, val)
    }

    /// What a stage of this store holds: its values if plain, its words if packed several fields
    /// a word. Staged as words, a packed operand takes a fraction of the shared memory its values
    /// would; a field as wide as its word takes the same either way, so it is staged decoded, as
    /// the values a reader asks for, which a matrix fragment can load where words it cannot.
    pub fn stage_element(&self) -> comptime_type!(StageElement) {
        access::stage_element(self)
    }

    /// How this store's values sit in memory, as stated at construction.
    pub fn packing(&self) -> comptime_type!(Packing) {
        access::packing(self)
    }

    /// This buffer's byte length: the transaction count a TMA fill into it lands.
    pub fn size_bytes<T: Numeric>(&self) -> u32 {
        access::size_bytes::<T>(self)
    }

    /// The base layout: a `[grid…, tile…]` split (`levels > 0`) or plain strided (`levels = 0`).
    pub fn base(&self) -> BufferLayout {
        access::base(self)
    }

    /// The backing as a [`View`] over the buffer's own coordinates, the base composed under the
    /// split of each into its pieces ([`BufferLayout::split`]).
    pub fn coordinate_view<T: Numeric, W: Size>(&self) -> View<'_, Vector<T, W>, CoordsDyn> {
        access::coordinate_view::<T, W>(self)
    }

    /// [`window_view`](Memory::window_view) at the storage element `I`, grouped `WP` wide.
    pub fn window_view_storage<I: Numeric, WP: Size>(
        &self,
        #[comptime] guard: Guard,
    ) -> View<'_, Vector<I, WP>, CoordsDyn> {
        access::window_view_storage::<I, WP>(self, guard)
    }

    /// The mutable twin of [`lines_storage`](Memory::lines_storage).
    pub fn lines_storage_mut<I: Numeric, W: Size>(&mut self) -> &mut [Vector<I, W>] {
        access::lines_storage_mut::<I, W>(self)
    }

    /// The buffer from the window origin on, rows stepping by [`row_stride`](Memory::row_stride).
    pub fn window_slice<T: Numeric>(&self) -> &[T] {
        access::window_slice::<T>(self)
    }

    /// The mutable twin of [`window_slice`](Memory::window_slice).
    pub fn window_slice_mut<T: Numeric>(&mut self) -> &mut [T] {
        access::window_slice_mut::<T>(self)
    }

    /// Scalar stride between matrix rows, `row` the coordinate a direct window's rows step along:
    /// its axis in an untiled store, its innermost carrier in a tiled one. A gathered window steps
    /// along its second-to-last axis.
    pub fn row_stride_at(&self, #[comptime] row: usize) -> u32 {
        access::row_stride_at(self, row)
    }

    /// Whether each row of this window is one run of cells, the next row a fixed stride on: a
    /// direct, untiled store laid down in its source's order, its rows unswizzled and never paged,
    /// read with no overhang to mask, and every dimension of `space` but the last two a single cell. The second-to-last dimension
    /// then steps through the rows by [`row_stride_at`](Memory::row_stride_at) and the last through
    /// a row's cells, so a cell lies its row times the stride plus its column past the first.
    pub fn rows_step_by_stride(&self, #[comptime] space: &Space) -> comptime_type!(bool) {
        access::rows_step_by_stride(self, space)
    }

    /// Re-view this buffer through `layout` as a [`Masked`] carrying its own mask flag.
    pub fn masked<T: Numeric, W: Size, C: Coordinates, L: TileLayout<C>>(
        &self,
        layout: L,
        #[comptime] guard: Guard,
    ) -> Masked<'_, Vector<T, W>, C> {
        access::masked::<T, W, C, L>(self, layout, guard)
    }

    /// `view` masked as `check` says, reading past the edge the identity of the monoid this
    /// operand's window names ([`Boundary::Identity`]), or zero where it names none. A stage
    /// filled through the registers reads its source this way too, so it holds what a read of
    /// the operand would.
    pub fn edged<'b, T: Numeric, W: Size, C: Coordinates + 'b>(
        &self,
        view: View<'b, Vector<T, W>, C>,
        #[comptime] check: bool,
    ) -> Masked<'b, Vector<T, W>, C> {
        access::edged::<T, W, C>(self, view, check)
    }

    /// The mutable twin of [`masked`](Memory::masked).
    pub fn masked_mut<T: Numeric, W: Size, C: Coordinates, L: TileLayout<C>>(
        &mut self,
        layout: L,
    ) -> MaskedMut<'_, Vector<T, W>, C> {
        access::masked_mut::<T, W, C, L>(self, layout)
    }

    /// Re-view this buffer as a flat 1-D [`FlatView`] over its [`Window`] extent.
    ///
    /// # Assumptions
    ///
    /// The operand's projection steps no axis backward: a backward coefficient reaches below the
    /// window's physical box.
    ///
    /// # Panics
    ///
    /// As the kernel expands, where the projection breaks that Assumption.
    pub fn flat<T: Numeric, W: Size>(&self) -> FlatView<'_, Vector<T, W>> {
        access::flat::<T, W>(self)
    }

    /// [`flat`](Memory::flat) unpacked through [`Packing`]; `WP` is the physical line.
    pub fn flat_unpacked<T: Numeric, WP: Size, W: Size>(&self) -> FlatView<'_, Vector<T, W>> {
        access::flat_unpacked::<T, WP, W>(self)
    }

    /// [`masked`](Memory::masked) unpacked through [`Packing`].
    /// `WP` is the physical line, `W` the served one.
    pub fn unpacked<T: Numeric, WP: Size, W: Size, C: Coordinates + 'static, L: TileLayout<C>>(
        &self,
        layout: L,
        #[comptime] guard: Guard,
    ) -> Masked<'_, Vector<T, W>, C> {
        access::unpacked::<T, WP, W, C, L>(self, layout, guard)
    }

    /// [`unpacked`](Memory::unpacked) with the physical line taken from this store's [`Packing`].
    pub fn packed<T: Numeric, W: Size, C: Coordinates + 'static, L: TileLayout<C>>(
        &self,
        layout: L,
        #[comptime] guard: Guard,
    ) -> Masked<'_, Vector<T, W>, C> {
        access::packed::<T, W, C, L>(self, layout, guard)
    }

    /// The raw words of a packed store over the tile's whole logical box.
    pub fn nd_words<WP: Size>(
        &self,
        layout: ProjectionInKernel,
        #[comptime] guard: Guard,
    ) -> Masked<'_, Vector<u32, WP>, CoordsDyn> {
        access::nd_words::<WP>(self, layout, guard)
    }

    /// [`nd_words`](Memory::nd_words) read as `I`, an element a caller binds to `u32` at
    /// expansion: what a register fetch holds a packed load in, its registers typed by the walk.
    pub fn nd_words_as<I: Numeric, WP: Size>(
        &self,
        layout: ProjectionInKernel,
        #[comptime] guard: Guard,
    ) -> Masked<'_, Vector<I, WP>, CoordsDyn> {
        access::nd_words_as::<I, WP>(self, layout, guard)
    }

    /// The mutable twin of [`nd_words`](Memory::nd_words): a packed store's raw words, each written
    /// whole by a writer that packed every field of it.
    pub fn nd_words_mut<WP: Size>(
        &mut self,
        layout: ProjectionInKernel,
    ) -> MaskedMut<'_, Vector<u32, WP>, CoordsDyn> {
        access::nd_words_mut::<WP>(self, layout)
    }

    /// The identity step over this window's physical box, for callers that evaluate the map
    /// themselves. It masks against the physical box only: the caller owes in-range logical
    /// coordinates.
    ///
    /// # Assumptions
    ///
    /// As [`flat`](Memory::flat).
    ///
    /// # Panics
    ///
    /// As [`flat`](Memory::flat).
    pub fn physical_box(&self) -> CompactionStep {
        access::physical_box(self)
    }

    /// The `i`-th batch matrix of this window over `dimensions`, through the operand's mapping.
    pub fn batch_matrix(
        &self,
        #[comptime] space: &Space,
        #[comptime] dimensions: MatrixDimensions,
        i: usize,
    ) -> ProjectedMatrix {
        access::batch_matrix(self, space, dimensions, i)
    }

    /// This window's whole logical box as a `rows x cols` matrix, through the operand's mapping.
    pub fn whole_matrix(
        &self,
        #[comptime] space: &Space,
        #[comptime] rows: usize,
        #[comptime] cols: usize,
    ) -> ProjectedMatrix {
        access::whole_matrix(self, space, rows, cols)
    }

    /// The operand's [`Projection`] applied to this window's logical box: the N-D read surface,
    /// each dimension counted in this memory's loads ([`vector_tile`](Memory::vector_tile)).
    pub fn dimension_projection(&self, #[comptime] space: &Space) -> ProjectionInKernel {
        access::projection_in_kernel(self, space)
    }

    /// The mutable twin of [`flat`](Memory::flat).
    ///
    /// # Assumptions
    ///
    /// As [`flat`](Memory::flat).
    ///
    /// # Panics
    ///
    /// As [`flat`](Memory::flat).
    pub fn flat_mut<T: Numeric, W: Size>(&mut self) -> FlatViewMut<'_, Vector<T, W>> {
        access::flat_mut::<T, W>(self)
    }

    /// The `i`-th batch matrix as a writable 2-D view.
    pub fn matrix_mut<'a, T: Numeric, W: Size>(
        &'a mut self,
        i: usize,
        #[comptime] dimensions: MatrixDimensions,
        #[comptime] space: &'a Space,
    ) -> MatrixViewMut<'a, Vector<T, W>> {
        access::matrix_mut::<T, W>(self, i, dimensions, space)
    }

    /// The [`AccumulateView`] over batch matrix `i`, carrying its share, [`Monoid`] and init.
    pub fn matrix_accumulate<'a, T: Numeric, W: Size>(
        &'a mut self,
        i: usize,
        #[comptime] dimensions: MatrixDimensions,
        #[comptime] space: &'a Space,
        #[comptime] monoid: Monoid,
    ) -> AccumulateView<'a, T, W> {
        access::matrix_accumulate::<T, W>(self, i, dimensions, space, monoid)
    }

    /// The [`AccumulateView`] over flat elements.
    pub fn flat_accumulate<T: Numeric, W: Size>(
        &mut self,
        #[comptime] monoid: Monoid,
    ) -> AccumulateView<'_, T, W, Coords1d> {
        access::flat_accumulate::<T, W>(self, monoid)
    }

    /// Window down to the region `step` names, re-boxing the same buffer; `bound` carries through.
    pub fn at(&self, step: &Step, #[comptime] space: &Space) -> Memory {
        access::at(self, step, space)
    }

    /// This store taking its pages from `entry` where a cut names its cell
    /// ([`Tile::with_page_entry`]).
    pub fn with_page_entry(&self, entry: &PageEntry) -> Memory {
        access::with_page_entry(self, entry)
    }

    /// This window filled by the units of `holder` where they are fewer than the ones that fill
    /// its buffer: a plane's window of a buffer the cube fills is the plane's to fill.
    pub fn filled_by(&self, #[comptime] holder: ComputeScope) -> Memory {
        access::filled_by(self, holder)
    }

    /// This window one wide at `coord` on `dimension`, read one value a line where that is the
    /// innermost: what a level
    /// cutting the dimension to one would hand out at that coordinate, read off data instead. The
    /// dimension is one axis of the buffer, which the storage tiling of the others leaves whole, so
    /// the window moves by its stride.
    #[allow(dead_code)] // Reached through its expand, from [`Tile::indexed_at`](crate::Tile::indexed_at).
    pub fn placed_at(&self, #[comptime] dimension: Dimension, coord: u32) -> Memory {
        access::placed_at(self, dimension, coord)
    }

    /// This window placed at element `from` on `dimension`, reading up to `until` (zero past it). A
    /// `from` known at expansion to be 0 keeps the window's pages.
    pub fn within(&self, #[comptime] dimension: Dimension, from: usize, until: usize) -> Memory {
        access::within(self, dimension, from, until)
    }

    /// This window at `index` along `dimension`, as a window of the same buffer over its other
    /// dimensions: the buffer from the line that index lands on, read through the map and the
    /// window without `dimension`'s axis. `H` is the element the buffer holds.
    ///
    /// # Assumptions
    ///
    /// As [`Tile::restricted`](crate::Tile::restricted)'s.
    ///
    /// # Guarantees
    ///
    /// The same buffer, its origin moved by `index` along `dimension`, which no coordinate
    /// reaches any more.
    ///
    /// # Panics
    ///
    /// As the kernel expands, as [`Tile::restricted`](crate::Tile::restricted) says.
    pub fn restricted<H: Numeric>(
        &self,
        #[comptime] dimension: Dimension,
        #[comptime] index: usize,
    ) -> Memory {
        access::restricted::<H>(self, dimension, index)
    }

    /// This shared-memory window re-viewed at the widest vector width the scope's device
    /// properties, buffer alignment, and layout allow, without copying.
    ///
    /// # Assumptions
    ///
    /// - `H` is the element this memory's buffer holds, and `space` is this tile's logical Space.
    ///
    /// # Guarantees
    ///
    /// - Returns an alias of `self` with `vector_size >= self.store().vector_size()` over the same
    ///   cells, leaving `self` unchanged when widening does not apply.
    pub fn widened<H: Numeric>(&self, #[comptime] space: &Space) -> Memory {
        access::widened::<H>(self, space)
    }

    /// What [`widened`](Memory::widened) makes of this window: the vector size it re-views the
    /// window at, or the first condition that refuses a wider one.
    ///
    /// # Assumptions
    ///
    /// - `H` is the element this memory's buffer holds, and `space` is this tile's logical Space.
    pub fn widening<H: Numeric>(&self, #[comptime] space: &Space) -> comptime_type!(Widening) {
        access::widening::<H>(self, space)
    }

    /// The memory tile a launched operand becomes, its top window boxed over the physical axes.
    // The unrolled loop over the buffer's axes indexes a compile-time list by the axis.
    #[allow(clippy::needless_range_loop)]
    pub fn global(operand: GlobalOperand) -> Memory {
        global::global(operand)
    }

    /// A fresh unit-local tile over `space`, serving one value a line, using no shared memory.
    pub fn local_owned<T: Numeric>(#[comptime] space: &Space) -> Tile {
        stage::local_owned::<T>(space)
    }

    /// Whether this memory tile is backed by a writable buffer (as opposed to a read-only call or
    /// read-only buffer).
    pub fn is_writable_buffer(&self) -> comptime_type!(bool) {
        self.store.is_writable_buffer()
    }

    /// Combine every cell of this window over `space` with `rhs` via `op`, executed by `holder`.
    pub(crate) fn apply_procedural<T: Numeric>(
        &mut self,
        rhs: &Procedural,
        #[comptime] space: &Space,
        #[comptime] holder: ComputeScope,
        #[comptime] op: crate::tile::kind::procedural::kind::ProceduralBinaryOp,
    ) {
        slices::apply_procedural::<T>(self, rhs, space, holder, op)
    }

    /// `self[i, s] = self[i, s] · scale + bias[i, s]` over this window over `space`, `dimension`
    /// its innermost.
    pub fn scale_add_along<E: Float>(
        &mut self,
        scale: E,
        bias: &Procedural,
        #[comptime] space: &Space,
        #[comptime] dimension: Dimension,
    ) {
        slices::scale_add_along::<E>(self, scale, bias, space, dimension)
    }

    /// `self[i, s] = self[i, s] · exp(bias[i, s])` over this window over `space`, `dimension`
    /// its innermost ([`DimensionSlices::mul_exp`]).
    pub fn mul_exp_along<E: Float>(
        &mut self,
        bias: &Procedural,
        #[comptime] space: &Space,
        #[comptime] dimension: Dimension,
    ) {
        slices::mul_exp_along::<E>(self, bias, space, dimension)
    }

    /// Each slice's max over this window over `space`, `dimension` its innermost, starting from
    /// `seed`'s.
    pub fn maxima_along<E: Float>(
        &self,
        seed: &Array<E>,
        #[comptime] space: &Space,
        #[comptime] dimension: Dimension,
    ) -> Array<E> {
        slices::maxima_along::<E>(self, seed, space, dimension)
    }

    /// `self[i, s] = 2^(self[i, s] · scale − offsets[i])` over this window over `space`,
    /// `dimension` its innermost ([`DimensionSlices::exp2_scaled_minus_cell`]).
    pub fn exp2_scaled_minus_along<E: Float>(
        &mut self,
        scale: E,
        offsets: &Array<E>,
        #[comptime] space: &Space,
        #[comptime] dimension: Dimension,
    ) {
        slices::exp2_scaled_minus_along::<E>(self, scale, offsets, space, dimension)
    }

    /// Each slice's sum over this window over `space`, `dimension` its innermost.
    pub fn sums_along<E: Float>(
        &self,
        #[comptime] space: &Space,
        #[comptime] dimension: Dimension,
    ) -> Array<E> {
        slices::sums_along::<E>(self, space, dimension)
    }

    /// `self[i, s] *= factors[i]` over this window over `space`, `dimension` its innermost.
    pub fn mul_along<E: Float>(
        &mut self,
        factors: &Array<E>,
        #[comptime] space: &Space,
        #[comptime] dimension: Dimension,
    ) {
        slices::mul_along::<E>(self, factors, space, dimension)
    }

    /// `self[c] = exp(self[c] · scale + bias[c] − logsumexp[c])` over this window over `space`,
    /// `logsumexp` the cells of a tile it broadcasts over ([`DimensionSlices::probabilities`]).
    pub fn probabilities_along<E: Float>(
        &mut self,
        scale: E,
        bias: &Procedural,
        logsumexp: &Array<E>,
        #[comptime] space: &Space,
        #[comptime] broadcast: Broadcast,
    ) {
        slices::probabilities_along::<E>(self, scale, bias, logsumexp, space, broadcast)
    }

    /// `self[c] = probabilities[c] · (self[c] − delta[c])` over this window and `probabilities`,
    /// both over `space`, `delta` the cells of a tile they broadcast over
    /// ([`DimensionSlices::softmax_gradient`]).
    pub fn softmax_gradient_along<E: Float>(
        &mut self,
        probabilities: &Memory,
        delta: &Array<E>,
        #[comptime] space: &Space,
        #[comptime] broadcast: Broadcast,
    ) {
        slices::softmax_gradient_along::<E>(self, probabilities, delta, space, broadcast)
    }

    /// The `count` cells of this window in order, every unit of its holder reading them all: a
    /// window holding one value a slice of something else, as the rows of a softmax.
    pub fn cells<E: Float>(&self, #[comptime] count: usize) -> Array<E> {
        slices::cells::<E>(self, count)
    }

    /// Write `values` over the `count` cells of this window, held by `holder`: every unit writes
    /// its own window, and a plane's first unit the plane's.
    pub fn set_cells<E: Float>(
        &mut self,
        values: &Array<E>,
        #[comptime] count: usize,
        #[comptime] holder: ComputeScope,
    ) {
        slices::set_cells::<E>(self, values, count, holder)
    }

    /// Allocate a shared-memory tile over `space` at physical `vector_size`.
    /// `units` is the launch's cube size, `0` when unknown.
    pub fn smem<T: Numeric>(
        #[comptime] space: &Space,
        #[comptime] vector_size: usize,
        #[comptime] storage: StageStorage,
        #[comptime] units: usize,
    ) -> Tile {
        stage::smem::<T>(space, vector_size, storage, units)
    }

    /// [`smem`](Memory::smem) for the stage its `owner` holds: the cube's one, or the calling
    /// plane's own copy, its buffer aligned never below [`RowChunks::STAGE_ALIGNMENT_BYTES`]: an
    /// `ldmatrix` row address needs a chunk, and the copy engine a whole sector.
    pub fn smem_owned<T: Numeric>(#[comptime] stage: &SmemStage) -> Tile {
        stage::smem_owned::<T>(stage)
    }

    /// [`smem`](Memory::smem) for a gathered operand: the compacted physical window its sub-tile
    /// reads ([`Compaction`]), still addressed by the operand's own [`Projection`], filled by the
    /// units of the cube its `owner` names or landed whole by the TMA engine.
    pub fn smem_gathered<T: Numeric>(
        #[comptime] stage: &SmemStage,
        #[comptime] projection: Projection,
        map: &RuntimeMap,
        #[comptime] signed: bool,
        #[comptime] boundaries: SmallVec<[Option<Boundary>; MAX_RANK]>,
    ) -> Tile {
        stage::smem_gathered::<T>(stage, projection, map, signed, boundaries)
    }

    /// [`smem`](Memory::smem) over the words a [`packed`](Packing::Packed) operand is stored in.
    ///
    /// The buffer is aligned never below [`RowChunks::STAGE_ALIGNMENT_BYTES`]: an `ldmatrix` row
    /// address needs a chunk, the copy engine a whole sector, and a TMA box the descriptor's
    /// swizzle span.
    pub fn smem_packed<T: Numeric>(
        #[comptime] stage: &SmemStage,
        #[comptime] packing: Packing,
    ) -> Tile {
        stage::smem_packed::<T>(stage, packing)
    }

    /// The whole-buffer window over a shared-memory `backing` laid out as `form`, a write past
    /// its extent masked where `overhang` says a region larger than the buffer writes into it.
    #[allow(clippy::too_many_arguments)]
    pub fn smem_backed<T: Numeric>(
        #[comptime] space: &Space,
        #[comptime] vector_size: usize,
        #[comptime] fill: Level,
        backing: Backing,
        #[comptime] packing: Packing,
        #[comptime] form: StageForm,
        map: RuntimeMap,
        source: ComptimeOption<SourceWindow>,
        #[comptime] write: Write,
        #[comptime] overhang: Overhang,
    ) -> Tile {
        stage::smem_backed::<T>(
            space,
            vector_size,
            fill,
            backing,
            packing,
            form,
            map,
            source,
            write,
            overhang,
        )
    }

    /// One plane's landing: a dense scalar stage over `space`, one window per plane in one buffer.
    /// The buffer is returned beside the tile.
    pub fn landing<T: Numeric>(
        #[comptime] space: &Space,
        #[comptime] units: usize,
        #[comptime] planes: usize,
    ) -> (Tile, Shared<[T]>) {
        stage::landing::<T>(space, units, planes)
    }

    /// Cooperatively materialize a procedural source into this plain, direct scalar tile.
    /// Every unit its fill's level names ([`Level::copied_by`]) must own this window.
    pub fn fill_procedural<T: Numeric>(&mut self, src: &Procedural, #[comptime] space: &Space) {
        staged::fill_procedural::<T>(self, src, space)
    }

    /// Allocate a tile staging one `divide()` sub-tile of `operand`, laid out as `request.storage`
    /// and served `request.width` wide where stated, for `owner`: the cube, or each plane a copy
    /// of its own, which only a plain stage of served values is. A reader that names the element
    /// it decodes into, `request.decoded`, is staged values where it could be staged words
    /// ([`stage_element_for`](Tile::stage_element_for)). A plain operand staged as it lies is laid
    /// out in the order the fragments reading it take, `request.contracted` the Dimension its
    /// caller states a contraction sums it along ([`StageStorage::ordered_for_fragments`]).
    pub fn stage<S: Numeric>(
        operand: &Tile,
        #[comptime] level: &Level,
        #[comptime] request: StageRequest,
        #[comptime] owner: StageOwner,
    ) -> Tile {
        staged::stage::<S>(operand, level, request, owner)
    }

    /// Scalars of this stage one unit holds in registers between fetch and store, unless its share
    /// is unknown.
    #[allow(dead_code)] // Reached through its expand, from the register-held ring.
    pub fn fetched_scalars(&self) -> comptime_type!(Option<usize>) {
        prefetch::fetched_scalars(self)
    }

    /// Whether this stage is filled from `src` by copying its lines as they lie, each unit's share
    /// known, in its source's order: all [`fetch_straight`](Memory::fetch_straight) moves.
    #[allow(dead_code)] // Reached through its expand, from `Tile::fetches_straight_from`.
    pub fn fetches_straight(&self, src: &Memory) -> comptime_type!(bool) {
        prefetch::fetches_straight(self, src)
    }

    /// This stage's line count.
    pub fn stage_lines(&self) -> usize {
        prefetch::stage_lines(self)
    }

    /// Read this unit's lines of `src` into `fetched`; only a plain, direct, whole stage at its
    /// source's width.
    #[allow(dead_code)] // Reached through its expand, from `Stages::prefetched`.
    pub fn fetch_straight<T: Numeric, W: Size>(
        &self,
        src: &Memory,
        #[comptime] space: &Space,
        fetched: &mut Array<Vector<T, W>>,
    ) {
        prefetch::fetch_straight::<T, W>(self, src, space, fetched)
    }

    /// Write this unit's `fetched` lines into the stage. The caller must synchronize the stage's owner
    /// before (after the stage's last read) and after (before the next read): the cube, or the plane
    /// for a stage a plane owns.
    #[allow(dead_code)] // Reached through its expand, from `Stages::prefetched`.
    pub fn store_fetched<T: Numeric, W: Size>(&mut self, fetched: &Array<Vector<T, W>>) {
        prefetch::store_fetched::<T, W>(self, fetched)
    }

    /// General path of [`fill_from`](Memory::fill_from); `scan` is what the source hands out.
    pub fn fill_scanned<T: Numeric, W: Size>(&mut self, src: &Memory, #[comptime] scan: Scan) {
        scanned::fill_scanned::<T, W>(self, src, scan)
    }

    /// A copy of `src` into this window with a cast, `S` down (or up) to `T`, one line for one
    /// line: what a sum held in a wider buffer becomes when it lands in its output. The two are
    /// the same box, plain, and served at one width; the same cyclic scan across the units that
    /// share the window as [`fill_scanned`](Memory::fill_scanned), each casting the lines it moves.
    pub fn fill_cast_from<T: Numeric, S: Numeric>(
        &mut self,
        src: &Memory,
        #[comptime] space: &Space,
    ) {
        scanned::fill_cast_from::<T, S>(self, src, space)
    }

    /// Straight half of [`fill_from`](Memory::fill_from); `I2`/`WP2` are the storage element and
    /// width.
    pub fn fill_straight<I2: Numeric, WP2: Size>(
        &mut self,
        src: &Memory,
        #[comptime] space: &Space,
    ) {
        straight::fill_straight::<I2, WP2>(self, src, space)
    }

    /// The blocks this stage over `space`, laid along a run, deals its fill's units, filled from
    /// `width`-wide source lines of `elem_bits`-bit values ([`RunBlocks::new`]).
    pub fn run_blocks(
        &self,
        #[comptime] space: &Space,
        #[comptime] width: usize,
        #[comptime] elem_bits: usize,
    ) -> comptime_type!(RunBlocks) {
        transposed::run_blocks(self, space, width, elem_bits)
    }

    /// Fill this stage over `space`, laid along a run, from `src`'s `SW`-wide lines: blocks of
    /// source lines along the run dealt to the units the fill names ([`Walk::copy`]), each block
    /// transposed in registers and stored a line of the run a column. Every unit reads all of its
    /// blocks before it stores any where each takes as many, its turns are written out and their
    /// lines fit the device's prefetch register budget
    /// ([`register_budget`](crate::stage::transport::prefetch::register_budget)); block by block
    /// otherwise.
    pub fn fill_transposed<T: Numeric, SW: Size>(
        &mut self,
        src: &Memory,
        #[comptime] space: &Space,
    ) {
        transposed::fill_transposed::<T, SW>(self, src, space)
    }

    /// Whether this stage over `space`, laid along a run, is filled from `src` by the blocks a
    /// register fetch can hold ([`fetch_blocks`](Memory::fetch_blocks)): a plain, whole stage
    /// one value a line that replaces, filled by the units' own loads from a plain, direct source
    /// of `elem_bits`-bit values, each unit's share known.
    #[allow(dead_code)] // Reached through its expand, from `Tile::fetches_transposed_from`.
    pub fn fetches_transposed(
        &self,
        src: &Memory,
        #[comptime] space: &Space,
        #[comptime] elem_bits: usize,
    ) -> comptime_type!(bool) {
        transposed::fetches_transposed(self, src, space, elem_bits)
    }

    /// Read this unit's blocks of `src` into `fetched`: the register fetch of a stage over
    /// `space` laid along a run, its blocks transposed at the store
    /// ([`store_blocks`](Memory::store_blocks)).
    #[allow(dead_code)] // Reached through its expand, from `Tile::fetch_transposed_from`.
    pub fn fetch_blocks<T: Numeric, W: Size>(
        &self,
        src: &Memory,
        #[comptime] space: &Space,
        fetched: &mut Array<Vector<T, W>>,
    ) {
        transposed::fetch_blocks_from::<T, W>(self, src, space, fetched)
    }

    /// Transpose and store what [`fetch_blocks`](Memory::fetch_blocks) read into this stage over
    /// `space`. The caller synchronizes the stage's owner as around any register store.
    #[allow(dead_code)] // Reached through its expand, from `Tile::store_transposed`.
    pub fn store_blocks<T: Numeric, W: Size>(
        &mut self,
        #[comptime] space: &Space,
        fetched: &Array<Vector<T, W>>,
    ) {
        transposed::store_fetched_blocks::<T, W>(self, space, fetched)
    }

    /// The bound a walk reads off axis `p`: the window's, or its run's length where an index placed
    /// a run along it, so a walk over the window steps the run alone.
    pub fn walked_bound(&self, #[comptime] p: usize) -> u32 {
        index::walked_bound(self, p)
    }
}

#[cube]
impl Memory {
    /// Whether an index placed a run along axis `p` of this window.
    pub fn runs_along(&self, #[comptime] p: usize) -> comptime_type!(bool) {
        index::runs_along(self, p)
    }
}

impl MemoryExpand {
    /// Which memory the bytes sit in, readable as the kernel expands.
    pub fn address(&self) -> AddressSpace {
        self.address
    }

    /// What the bytes are and mean, readable as the kernel expands.
    pub fn store(&self) -> &StoreExpand {
        &self.store
    }

    /// What the bytes are and mean, to change as the kernel expands.
    pub fn store_mut(&mut self) -> &mut StoreExpand {
        &mut self.store
    }

    /// How a logical coordinate becomes a buffer offset, readable as the kernel expands.
    pub fn layout(&self) -> &BufferLayoutExpand {
        &self.layout
    }

    /// The region of the physical buffer this tile covers, readable as the kernel expands.
    pub fn window(&self) -> &WindowExpand {
        &self.window
    }

    /// Where this tile's cells sit in the buffer they were filled from, readable as the kernel
    /// expands.
    pub fn source_window(&self) -> &ComptimeOptionExpand<SourceWindow> {
        &self.decorations.source_window
    }

    /// Where this tile's cells sit in the buffer they were filled from, to move as the kernel
    /// expands.
    pub fn source_window_mut(&mut self) -> &mut ComptimeOptionExpand<SourceWindow> {
        &mut self.decorations.source_window
    }

    /// The table that places this window, readable as the kernel expands.
    pub fn index(&self) -> &ComptimeOptionExpand<IndexTable> {
        &self.decorations.index
    }

    /// Whether this window reads through a gathered stage's source window or an index table,
    /// readable as the kernel expands.
    pub fn reads_through_source(&self) -> bool {
        self.decorations.reads_through_source()
    }

    /// How the tile's dimensions address the buffer's physical ones, readable as the kernel
    /// expands.
    pub fn projection(&self) -> &Projection {
        &self.projection
    }

    /// How this store may be touched, readable as the kernel expands.
    pub fn access(&self) -> &Access {
        &self.access
    }

    /// How this store may be touched, to change as the kernel expands.
    pub fn access_mut(&mut self) -> &mut Access {
        &mut self.access
    }

    /// What the plane's units are to these cells, readable as the kernel expands.
    pub fn unit_share(&self) -> UnitShare {
        self.accumulation.unit_share
    }

    /// What one instance holds of these cells, readable as the kernel expands.
    pub fn split_share(&self) -> SplitShare {
        self.accumulation.split_share
    }

    /// What the accumulation being lowered starts from, readable as the kernel expands.
    pub fn init_from(&self) -> InitFrom {
        self.accumulation.init_from
    }

    /// How a contraction into this window runs, readable as the kernel expands.
    pub fn contraction(&self) -> Option<WindowContraction> {
        self.accumulation.contraction
    }

    /// The table these values index, readable as the kernel expands.
    pub fn codebook(&self) -> &CodebookExpand {
        &self.decorations.codebook
    }

    /// Gives these values `codebook` to index.
    pub fn set_codebook(&mut self, codebook: CodebookExpand) {
        self.decorations.codebook = codebook;
    }

    /// Places this window through `index`.
    pub fn set_index(&mut self, index: ComptimeOptionExpand<IndexTable>) {
        self.decorations.index = index;
    }
}

#[cube]
impl Memory {
    /// This window over `store`, laid by `layout` as `window` cuts it and addressed through
    /// `projection` and `map` from line `window_start` on, touched as `access` says and shared as
    /// `unit_share` and `split_share` say: the rest carried as it is.
    #[allow(clippy::too_many_arguments)]
    pub fn rebased(
        &self,
        store: Store,
        layout: BufferLayout,
        window: Window,
        #[comptime] projection: Projection,
        window_start: u32,
        map: RuntimeMap,
        #[comptime] access: Access,
        #[comptime] unit_share: UnitShare,
        #[comptime] split_share: SplitShare,
    ) -> Memory {
        Memory {
            address: comptime!(self.address),
            store,
            layout,
            window,
            projection,
            map,
            offsets: self.offsets.clone(),
            window_start,
            access,
            accumulation: comptime!(self.accumulation.with_shares(unit_share, split_share)),
            decorations: self.decorations.clone(),
        }
    }
}

#[cfg(test)]
impl MemoryExpand {
    /// Moves this window into `address`: a test's stand-in for a buffer of global memory, which
    /// only a launch argument binds.
    pub(crate) fn set_address(&mut self, address: AddressSpace) {
        self.address = address;
    }
}

#[cube]
impl Store {
    /// A store of `backing`'s values, `vector_size` a line, sitting in it by `packing`, its
    /// buffer stored in `stored_tiles`, finest first.
    pub fn new(
        backing: Backing,
        #[comptime] vector_size: usize,
        #[comptime] packing: Packing,
        #[comptime] stored_tiles: Vec<(Dimension, usize)>,
    ) -> Store {
        Store {
            backing,
            vector_size,
            packing,
            placed: false,
            stored_tiles,
        }
    }

    /// A store whose buffer is laid down in rows, stored in no tiles: every stage.
    pub fn untiled(
        backing: Backing,
        #[comptime] vector_size: usize,
        #[comptime] packing: Packing,
    ) -> Store {
        Store::new(backing, vector_size, packing, comptime!(Vec::new()))
    }

    /// Physical line size of the destination, `1` when unvectorized.
    pub fn vector_size(&self) -> comptime_type!(usize) {
        comptime!(self.vector_size)
    }

    /// How the buffer's values sit in it.
    pub fn packing(&self) -> comptime_type!(Packing) {
        comptime!(self.packing)
    }

    /// Whether float codes in this store are read placed (un-lifted), their lift carried by the
    /// reader's factor.
    pub fn is_placed(&self) -> comptime_type!(bool) {
        comptime!(self.placed)
    }

    /// The buffer's stated storage tiles, finest first; empty for a plain buffer and every stage.
    pub fn stored_tiles(&self) -> comptime_type!(Vec<(Dimension, usize)>) {
        comptime!(self.stored_tiles.clone())
    }

    /// The backing as a [`ViewMut`] addressed by `layout`: the write path.
    pub fn write_view<T: Numeric, W: Size>(
        &mut self,
        layout: BufferLayout,
    ) -> ViewMut<'_, Vector<T, W>, CoordsDyn> {
        match &mut self.backing {
            Backing::Buffer(buffer) => buffer
                .at_mut::<T>()
                .as_vectorized_mut()
                .with_vector_size_mut::<W>()
                .view_mut(layout),
            Backing::ReadBuffer(_) => panic!("{}", READ_ONLY),
            Backing::WriteCall(destination) => ViewMut::new::<
                &mut ErasedTensor<T, WriteOnly>,
                Coords1d,
            >(destination.call_mut::<T>(), layout),
            Backing::ReadCall(_) => panic!(
                "Memory::write_view: this tile's backing is read through a call, which is \
                 read-only"
            ),
        }
    }

    /// The backing as a [`View`] addressed by `layout`: the read path.
    pub fn read_view<T: Numeric, W: Size>(
        &self,
        layout: BufferLayout,
    ) -> View<'_, Vector<T, W>, CoordsDyn> {
        match &self.backing {
            Backing::Buffer(buffer) | Backing::ReadBuffer(buffer) => buffer
                .at::<T>()
                .as_vectorized()
                .with_vector_size::<W>()
                .view(layout),
            Backing::ReadCall(producer) => {
                View::new::<&ErasedTensor<T, ReadOnly>, Coords1d>(producer.call::<T>(), layout)
            }
            Backing::WriteCall(_) => panic!(
                "Memory::read_view: this tile's backing is written through a call, and is never \
                 read"
            ),
        }
    }

    /// What a checked read past the edge of a global window over these values does: a launched
    /// source's read runs its caller's code, so it runs only where it has a value to give.
    pub fn past_edge(&self) -> comptime_type!(PastEdge) {
        match &self.backing {
            Backing::Buffer(_) | Backing::ReadBuffer(_) | Backing::WriteCall(_) => {
                comptime!(PastEdge::Clamp)
            }
            Backing::ReadCall(_) => comptime!(PastEdge::Skip),
        }
    }

    /// Whether these values sit in a writable buffer.
    pub fn is_writable_buffer(&self) -> comptime_type!(bool) {
        match &self.backing {
            Backing::Buffer(_) => comptime!(true),
            Backing::ReadBuffer(_) | Backing::WriteCall(_) | Backing::ReadCall(_) => {
                comptime!(false)
            }
        }
    }

    /// Whether these values sit at an address, which a slice-shaped read or write such as a
    /// fragment's store intrinsic needs; a call has none.
    pub fn addressed(&self) -> comptime_type!(bool) {
        match &self.backing {
            Backing::Buffer(_) | Backing::ReadBuffer(_) => comptime!(true),
            Backing::WriteCall(_) | Backing::ReadCall(_) => comptime!(false),
        }
    }

    /// The bytes, for a destination that has an address.
    // `Box<[T]>` is cubecl's owned-slice handle, not a Rust box; `&[T]` is a different kernel type.
    #[allow(clippy::borrowed_box)]
    pub fn buffer<T: Numeric>(&self) -> &Box<[T]> {
        match &self.backing {
            Backing::Buffer(buffer) | Backing::ReadBuffer(buffer) => buffer.at::<T>(),
            Backing::WriteCall(_) => panic!(
                "Store::buffer: this tile's backing is written through a call, which has no \
                 address, it can only be written through its layout"
            ),
            Backing::ReadCall(_) => panic!(
                "Store::buffer: this tile's backing is read through a call, which has no \
                 address, it can only be read through its layout (Memory::coordinate_view), so the \
                 slice-shaped paths (a dense run, a re-typed quant storage, a tensor-map load) \
                 are closed to it"
            ),
        }
    }

    /// The bytes of the shared memory a buffer backing is held in, as declared; a call holds
    /// none.
    pub fn declared_bytes(&self) -> comptime_type!(usize) {
        match &self.backing {
            Backing::Buffer(buffer) | Backing::ReadBuffer(buffer) => buffer.declared_bytes(),
            Backing::WriteCall(_) | Backing::ReadCall(_) => comptime!(0usize),
        }
    }

    /// Free the shared memory a buffer backing is held in, for what is declared after it to take;
    /// a call holds none.
    pub fn free(&self) {
        match &self.backing {
            Backing::Buffer(buffer) | Backing::ReadBuffer(buffer) => buffer.free(),
            Backing::WriteCall(_) | Backing::ReadCall(_) => {}
        }
    }

    /// The mutable twin of [`buffer`](Self::buffer).
    #[allow(clippy::borrowed_box)]
    pub fn buffer_mut<T: Numeric>(&mut self) -> &mut Box<[T]> {
        match &mut self.backing {
            Backing::Buffer(buffer) => buffer.at_mut::<T>(),
            Backing::ReadBuffer(_) => panic!("{}", READ_ONLY),
            Backing::WriteCall(_) => panic!(
                "Store::buffer_mut: this tile's backing is written through a call, which has no \
                 address, it can only be written through its layout"
            ),
            Backing::ReadCall(_) => panic!(
                "Store::buffer_mut: this tile's backing is read through a call, which is \
                 read-only"
            ),
        }
    }
}

#[cube]
impl Store {
    /// This store's buffer from line `start` on, held at `H`: the same bytes, read and written
    /// as before, its first line moved to `start`. A slice of the buffer counts in its lines,
    /// [`vector_size`](StoreExpand::vector_size) values each.
    ///
    /// # Assumptions
    ///
    /// - The store is backed by a buffer, not reached through a call, as a fused read or write
    ///   is.
    /// - The buffer holds `H` and `start` lies in it.
    ///
    /// # Panics
    ///
    /// As the kernel expands, where the first Assumption is broken: a call has no address to
    /// move.
    pub fn starting_at_line<H: Numeric>(&self, start: usize) -> Store {
        let backing = match &self.backing {
            Backing::Buffer(buffer) => Backing::new_Buffer(raw_from::<H>(buffer, start)),
            Backing::ReadBuffer(buffer) => Backing::new_ReadBuffer(raw_from::<H>(buffer, start)),
            Backing::WriteCall(_) | Backing::ReadCall(_) => panic!(
                "Store::starting_at_line: this tile's backing is reached through a call, which has no \
                 address to move; restrict the buffer the call writes or reads instead"
            ),
        };
        Store {
            backing,
            vector_size: comptime!(self.vector_size),
            packing: comptime!(self.packing),
            placed: comptime!(self.placed),
            stored_tiles: comptime!(self.stored_tiles.clone()),
        }
    }

    /// This store's buffer re-viewed at `W` values per line.
    ///
    /// # Assumptions
    ///
    /// - The store is backed by a plain (unpacked) buffer holding `H`, aligned to at least
    ///   `W * size_of::<H>()` bytes, whose underlying slice vector size matches
    ///   [`vector_size`](Self::vector_size), and whose slice offset, length, and backing array
    ///   length are divisible by `W / self.vector_size()`.
    /// - `W` is a positive power-of-two multiple of [`vector_size`](Self::vector_size), and the
    ///   target supports reinterpreting the backing pointer at width `W`.
    ///
    /// # Guarantees
    ///
    /// - Returns a `Store` aliasing the same buffer at line width `W`, preserving its read/write
    ///   backing kind, packing, placed state, and stored tiles.
    ///
    /// # Panics
    ///
    /// As the kernel expands, if the store is packed, if `W` is not a positive power-of-two
    /// multiple of [`vector_size`](Self::vector_size), or if the store is call-backed.
    pub fn widened<H: Numeric, W: Size>(&self) -> Store {
        let target = W::value();
        comptime!(assert!(
            self.packing == Packing::Plain,
            "Store::widened: packed stores cannot be widened directly"
        ));
        comptime!(assert!(
            target > 0 && target.is_power_of_two() && target.is_multiple_of(self.vector_size),
            "Store::widened: target width {target} must be a positive power-of-two multiple of {}",
            self.vector_size
        ));
        let backing = match &self.backing {
            Backing::Buffer(buffer) => Backing::new_Buffer(raw_widened::<H, W>(buffer)),
            Backing::ReadBuffer(buffer) => Backing::new_ReadBuffer(raw_widened::<H, W>(buffer)),
            Backing::WriteCall(_) | Backing::ReadCall(_) => panic!(
                "Store::widened: this tile's backing is reached through a call, which has no \
                 buffer to widen"
            ),
        };
        Store {
            backing,
            vector_size: comptime!(target),
            packing: comptime!(self.packing),
            placed: comptime!(self.placed),
            stored_tiles: comptime!(self.stored_tiles.clone()),
        }
    }
}

/// `buffer`, holding `H`, from line `start` to its end.
#[cube]
fn raw_from<H: Numeric>(buffer: &Raw<Slice>, start: usize) -> Raw<Slice> {
    let all = buffer.at::<H>();
    Raw::<Slice>::of::<H>(unsafe { all.slice(start, all.len()).as_boxed_unchecked() })
}

/// `buffer`, holding `H`, re-viewed at `W` values per line.
#[cube]
fn raw_widened<H: Numeric, W: Size>(buffer: &Raw<Slice>) -> Raw<Slice> {
    let widened = buffer.at::<H>().as_vectorized().with_vector_size::<W>();
    Raw::<Slice>::of::<H>(unsafe { widened.downcast_unchecked::<H>().as_boxed_unchecked() })
}

impl StoreExpand {
    /// Physical line size of the destination, readable as the kernel expands.
    pub fn vector_size(&self) -> usize {
        self.vector_size
    }

    /// How the buffer's values sit in it, readable as the kernel expands.
    pub fn packing(&self) -> Packing {
        self.packing
    }

    /// The buffer's stated storage tiles, finest first, readable as the kernel expands.
    pub fn stored_tiles(&self) -> &[(Dimension, usize)] {
        &self.stored_tiles
    }

    /// Whether float codes in this store are read placed (un-lifted), readable as the kernel
    /// expands.
    pub fn is_placed(&self) -> bool {
        self.placed
    }

    /// Serves the buffer's values as sitting in it by `packing`.
    pub fn set_packing(&mut self, packing: Packing) {
        self.packing = packing;
    }

    /// Serves the buffer's values placed (un-lifted), leaving their lift to the reader's factor.
    pub fn serve_placed(&mut self) {
        self.placed = true;
    }

    /// Static slice geometry of a buffer backing, or `None` for a call backing.
    pub fn slice_geometry(&self, scope: &Scope) -> Option<SliceGeometry> {
        match &self.backing {
            BackingExpand::Buffer(buffer) | BackingExpand::ReadBuffer(buffer) => {
                Some(buffer.slice_geometry(scope))
            }
            BackingExpand::WriteCall(_) | BackingExpand::ReadCall(_) => None,
        }
    }
}

/// How a [`Memory`] may be touched; plain comptime data.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Access {
    /// Whether the window still covers the whole buffer.
    pub whole: bool,
    pub overhang: Overhang,
    /// What a write here does to the cell it lands on.
    pub write: Write,
    /// The level a cooperative copy into or out of this window deals its lines by
    /// ([`Level::copied_by`]).
    pub copy: Level,
    /// What the storage tiles are to this window.
    pub storage: WindowStorage,
    /// Who moves this tile's lines into a stage filled from it. Stated by the operand's spec and
    /// carried down its windows; a stage copied onward is copied by its units.
    pub delivery: CopyEngine,
}

/// An accumulation drained into a write: the write, how the accumulation's cells are split, and
/// the monoid that combines them.
#[derive(Clone, Copy, Debug)]
pub struct AccumulationDrain {
    pub write: Write,
    pub split: SplitShare,
    pub monoid: Monoid,
}

impl AccumulationDrain {
    /// Panics, naming `site`, on an accumulation `split` leaves in pieces unless `write` adds
    /// them, a relay whose
    /// partials the planes of one cube write at once, which no turn across cubes serializes, and
    /// a `monoid` other than a sum into a destination that adds.
    pub fn assert_admitted(&self, site: &str) {
        let (write, split, monoid) = (self.write, self.split, self.monoid);
        match (write, monoid) {
            (Write::Accumulate | Write::Exclusive(_), Monoid::Prod | Monoid::Max | Monoid::Min) => {
                panic!(
                    "{site}: this destination adds ({write:?}), atomically or relayed, so a \
                 {monoid:?} accumulation into it would come out summed. Drain it into a \
                 replacing destination, combining the partials first where they are split."
                )
            }
            (Write::Accumulate | Write::Exclusive(_), Monoid::Sum) | (Write::Replace, _) => {}
        }
        match (split, write) {
            (SplitShare::Whole, _)
            | (
                SplitShare::PartialAcrossCubes | SplitShare::PartialAcrossPlanes,
                Write::Accumulate,
            )
            | (SplitShare::PartialAcrossCubes, Write::Exclusive(Schedule::Sequential))
            | (SplitShare::PartialAcrossPlanes, Write::Exclusive(Schedule::Cyclic)) => {}
            (SplitShare::PartialAcrossCubes, Write::Exclusive(Schedule::Cyclic)) => panic!(
                "{site}: this accumulator's cells are split across cubes and its destination \
                 takes its writers in cyclic rounds, which a cube barrier orders: it orders the \
                 planes of one cube, never cubes. Take the cubes' turns through a `Relay`, or \
                 combine them atomically."
            ),
            (SplitShare::PartialAcrossPlanes, Write::Exclusive(Schedule::Sequential)) => panic!(
                "{site}: this accumulator's cells are split across the planes of one cube and its \
                 destination is relayed, a plain read and write taken one cube at a time; the planes \
                 would write the same line at once and lose each other's partial. \
                 Drain into an atomic destination (bind it as an `AccumulateArg`), or combine \
                 the planes' partials in the cube before its turn at the relay, atomically or in \
                 cyclic rounds (`planes_output`)."
            ),
            (SplitShare::PartialAcrossCubes | SplitShare::PartialAcrossPlanes, Write::Replace) => {
                panic!(
                    "{site}: this accumulator's cells are split across planes or cubes and its \
                 destination replaces rather than accumulates, so every partial but one would be \
                 lost. \
                 A contracted dimension distributed across planes or cubes gives each instance a \
                 slice of the contraction, and none of them holds a whole cell. \
                 Drain into an accumulating destination (bind it as an `AccumulateArg`), \
                 distribute the contraction across the plane's units instead \
                 (`distribute(units(n), ..)`, combined in the plane's registers), or give the \
                 output a dimension of its own for the split."
                )
            }
        }
    }
}

/// How a store relates to the window overhanging its valid data (past [`Window`]'s `bound`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Overhang {
    /// Impossible: the buffer is allocated to exactly the tile (smem).
    Never,
    /// Excluded at launch: every shape divides its tiling (unchecked gmem).
    Fits,
    /// Reads/writes past `bound` are masked per the window's [`Boundary`].
    Masked,
    /// Masked past the end of a run ([`Memory::within`]) and nowhere else: a stage the walk proves
    /// inside the run reads it as [`Fits`](Overhang::Fits).
    Run,
}

impl Overhang {
    /// The flag a [`Masked`] is built with.
    pub fn masks(&self) -> bool {
        matches!(self, Overhang::Masked | Overhang::Run)
    }
}

/// Whether a read still proves its own bounds, stated by the reader.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Guard {
    /// Mask the overhang and apply the window's [`Boundary`] on every access.
    Checked,
    /// The reader proved its whole box is in bounds; reading past it is out of bounds, not masked.
    Proved,
}

impl Guard {
    /// Whether this guard still costs a test per access.
    pub fn checks(self) -> bool {
        matches!(self, Guard::Checked)
    }
}

/// What a storage tile is to the window an operand is read through.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum WindowStorage {
    /// As the buffer is stored.
    Stored(Storage),
    /// Storage-tiled and inside one storage tile: one contiguous run from its origin.
    Contiguous,
}

impl WindowStorage {
    /// The storage tiling one level down: through the storage tile's own level, inside one tile.
    pub fn below(self, depth: usize, level: &Level, space: &Space) -> WindowStorage {
        match self {
            WindowStorage::Contiguous
            | WindowStorage::Stored(Storage::Strided | Storage::Tiled(None)) => self,
            WindowStorage::Stored(Storage::Tiled(Some(tiled_at))) => {
                self.below_tiled_at(tiled_at, depth, level, space)
            }
        }
    }
}

impl WindowStorage {
    /// [`below`](Self::below) for a window above or at its storage tile, the tile of level
    /// `tiled_at`.
    fn below_tiled_at(
        self,
        tiled_at: usize,
        depth: usize,
        level: &Level,
        space: &Space,
    ) -> WindowStorage {
        assert!(
            depth <= tiled_at,
            "Memory::at: this window is above its storage tile, the tile of level \
             {tiled_at}, yet the descent is at depth {depth}; the storage tile's level was \
             skipped past"
        );
        if depth < tiled_at {
            return self;
        }
        for dimension in space.dimensions() {
            assert!(
                matches!(level.extent_in(space, dimension), Extent::Static(_)),
                "Memory::at: level {tiled_at} hands {dimension:?} down dynamic, so its tile is \
                 no storage tile"
            );
        }
        WindowStorage::Contiguous
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::operand::storage::Schedule;

    fn admit(write: Write, split: SplitShare, monoid: Monoid) {
        AccumulationDrain {
            write,
            split,
            monoid,
        }
        .assert_admitted("test");
    }

    /// The message `admit` panics with, `None` where it admits the drain.
    fn refusal(write: Write, split: SplitShare, monoid: Monoid) -> Option<String> {
        std::panic::catch_unwind(|| admit(write, split, monoid))
            .err()
            .map(|payload| {
                payload
                    .downcast_ref::<String>()
                    .cloned()
                    .expect("assert_admitted should panic with a formatted message")
            })
    }

    /// A relay takes one cube at a time, so the cubes of a split meet it in turns.
    #[test]
    fn a_relay_takes_a_split_across_cubes() {
        admit(
            Write::Exclusive(Schedule::Sequential),
            SplitShare::PartialAcrossCubes,
            Monoid::Sum,
        );
    }

    /// An atomic destination combines every write, so it takes a split at either scope.
    #[test]
    fn an_atomic_destination_takes_a_split_at_either_scope() {
        for split in [
            SplitShare::PartialAcrossCubes,
            SplitShare::PartialAcrossPlanes,
        ] {
            admit(Write::Accumulate, split, Monoid::Sum);
        }
    }

    /// A cube barrier orders the planes of one cube, so cyclic rounds take a split across them.
    #[test]
    fn cyclic_rounds_take_a_split_across_planes() {
        admit(
            Write::Exclusive(Schedule::Cyclic),
            SplitShare::PartialAcrossPlanes,
            Monoid::Sum,
        );
    }

    /// The planes of one cube write a cell at once, which no turn across cubes serializes.
    #[test]
    #[should_panic(expected = "split across the planes of one cube")]
    fn a_relay_refuses_a_split_across_planes() {
        admit(
            Write::Exclusive(Schedule::Sequential),
            SplitShare::PartialAcrossPlanes,
            Monoid::Sum,
        );
    }

    /// A cube barrier orders no cubes, so cyclic rounds refuse a split across them.
    #[test]
    #[should_panic(expected = "split across cubes and its destination takes its writers in cyclic")]
    fn cyclic_rounds_refuse_a_split_across_cubes() {
        admit(
            Write::Exclusive(Schedule::Cyclic),
            SplitShare::PartialAcrossCubes,
            Monoid::Sum,
        );
    }

    /// A replacing destination keeps one partial of a split and loses the rest.
    #[test]
    #[should_panic(expected = "replaces rather than accumulates")]
    fn a_replacing_destination_refuses_a_split() {
        admit(Write::Replace, SplitShare::PartialAcrossPlanes, Monoid::Sum);
    }

    /// A destination that adds, atomically or relayed, sums whatever it is handed, so it takes
    /// only a sum.
    #[test]
    fn an_adding_destination_refuses_a_max() {
        for write in [Write::Accumulate, Write::Exclusive(Schedule::Sequential)] {
            let refused = refusal(write, SplitShare::Whole, Monoid::Max);
            assert!(
                refused.is_some_and(|message| message.contains("would come out summed")),
                "{write:?}"
            );
        }
    }

    /// A replacing destination takes any monoid: each cell is its writer's own.
    #[test]
    fn a_replacing_destination_takes_any_monoid() {
        for monoid in [Monoid::Sum, Monoid::Prod, Monoid::Max, Monoid::Min] {
            admit(Write::Replace, SplitShare::Whole, monoid);
        }
    }

    #[test]
    fn accumulation_state_new_starts_repeated_from_cell_with_no_contraction() {
        let state = AccumulationState::new(SplitShare::PartialAcrossPlanes);
        assert_eq!(state.unit_share, UnitShare::Repeated);
        assert_eq!(state.split_share, SplitShare::PartialAcrossPlanes);
        assert_eq!(state.init_from, InitFrom::Cell);
        assert_eq!(state.contraction, None);
    }

    #[test]
    fn accumulation_state_with_shares_preserves_init_from_and_contraction() {
        let contraction = WindowContraction {
            matmul: SoftwareMatmul::with_register_budget(16),
            semiring: Semiring::SumProd,
        };
        let state = AccumulationState {
            unit_share: UnitShare::Repeated,
            split_share: SplitShare::Whole,
            init_from: InitFrom::Identity,
            contraction: Some(contraction),
        };
        let updated = state.with_shares(UnitShare::Plane, SplitShare::PartialAcrossCubes);
        assert_eq!(updated.unit_share, UnitShare::Plane);
        assert_eq!(updated.split_share, SplitShare::PartialAcrossCubes);
        assert_eq!(updated.init_from, InitFrom::Identity);
        assert_eq!(updated.contraction, Some(contraction));
    }

    #[test]
    #[should_panic(expected = "positive power-of-two multiple")]
    fn store_widened_refuses_non_power_of_two_width() {
        use crate::tile::kind::base::TileKindExpand;

        let scope = crate::test_scope::test_scope();
        let tile = Memory::__expand_smem::<f32>(
            &scope,
            &Space::new(&[(Dimension(0), 12)]),
            1,
            StageStorage::STRIDED,
            0,
        );
        let TileKindExpand::Memory(memory) = tile.kind() else {
            panic!("expected memory tile");
        };
        let _ = memory
            .store
            .__expand_widened_method::<f32, Const<3>>(&scope);
    }

    #[test]
    fn a_placed_store_moved_to_a_later_line_stays_placed() {
        use crate::tile::kind::base::TileKindExpand;

        let scope = crate::test_scope::test_scope();
        let tile = Memory::__expand_smem::<f32>(
            &scope,
            &Space::new(&[(Dimension(0), 12)]),
            1,
            StageStorage::STRIDED,
            0,
        );
        let TileKindExpand::Memory(memory) = tile.kind() else {
            panic!("expected memory tile");
        };
        let mut store = memory.store.clone();
        store.serve_placed();
        let start: NativeExpand<usize> = 4usize.into_expand(&scope);

        let moved = store.__expand_starting_at_line_method::<f32>(&scope, start);

        assert!(moved.is_placed());
    }
}
