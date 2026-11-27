//! Reading, writing and windowing a [`Memory`]: cooperative fills, the views a leaf reads and
//! writes through, and [`at`](Memory::at).
//! Cooperative fills assume every unit their destination's level names ([`Level::copied_by`])
//! runs them: the
//! cube's, or, for a stage one plane owns, that plane's.

use cubecl::prelude::*;
use cubecl::zspace::SmallVec;

use cubecl_std::tensor::{
    AsView, AsViewExpand, AsViewMut, AsViewMutExpand, ErasedTensor, View, ViewMut, WriteOnly,
    layout::{Coordinates, Coords1d, Coords2d, CoordsDyn},
};

use crate::*;

#[cube]
impl Tile {
    /// A read [`View`] over `Vector<T, W>` lines through the base layout and `Window`.
    /// `W` is the line width (`self.store.vector_size`).
    pub fn view<T: Numeric, W: Size>(&self) -> View<'_, Vector<T, W>, CoordsDyn> {
        let g = self.mem("view");
        if comptime!(!g.store.packing.as_stored()) {
            panic!(
                "Tile::view: a packed tile only serves values its read unpacks (Tile::copy_from, \
                 Tile::matrix_packed)"
            )
        }
        g.window_view::<T, W>(comptime!(Guard::Checked))
    }

    /// Scalars of this stage one unit holds in registers across a contraction; none for a tile
    /// that is not a memory window or whose share is unknown.
    #[allow(dead_code)] // Reached through its expand, from `Stages::prefetches_in_registers`.
    pub(crate) fn fetched_scalars(&self) -> comptime_type!(Option<usize>) {
        match &self.kind {
            TileKind::Memory(m) => m.fetched_scalars(),
            TileKind::PlaneTile(_)
            | TileKind::PlanePartition(_)
            | TileKind::TmaGmem(_)
            | TileKind::Procedural(_)
            | TileKind::Lines(_) => comptime!(None),
        }
    }

    /// Free the shared memory this stage is held in; a stage of a call has none.
    pub(crate) fn free_stage(&self) {
        self.mem("free_stage").store.free();
        self.free_scales();
    }

    /// This unit's share of filling this stage from `src`, read into `fetched` but not yet written.
    #[allow(dead_code)] // Reached through its expand, from `Stages::prefetched`.
    pub(crate) fn fetch_from<T: Numeric, W: Size>(
        &self,
        src: &Tile,
        fetched: &mut Array<Vector<T, W>>,
    ) {
        let space = comptime!(self.place.space.clone());
        self.mem("fetch_from")
            .fetch_straight(src.mem("fetch_from"), &space, fetched);
    }

    /// Write what [`fetch_from`](Tile::fetch_from) read into this stage.
    #[allow(dead_code)] // Reached through its expand, from `Stages::prefetched`.
    pub(crate) fn store_fetched<T: Numeric, W: Size>(&mut self, fetched: &Array<Vector<T, W>>) {
        self.mem_mut("store_fetched").store_fetched(fetched);
    }

    pub fn view_mut<T: Numeric, W: Size>(&mut self) -> ViewMut<'_, Vector<T, W>, CoordsDyn> {
        let g = self.mem_mut("view_mut");
        comptime!({
            if !g.store.packing.as_stored() {
                panic!("Tile::view_mut: a packed tile's words are not the values a write means")
            }
        });
        g.write_check();
        g.window_view_mut::<T, W>(comptime!(Guard::Checked))
    }
}

#[cube]
impl Memory {
    /// State what the accumulation being lowered starts from.
    pub(crate) fn set_init_from(&mut self, #[comptime] init_from: InitFrom) {
        comptime!({
            self.init_from = init_from;
        });
    }

    /// State how a contraction into this window runs.
    pub(crate) fn set_contraction(&mut self, #[comptime] contraction: WindowContraction) {
        comptime!({
            self.contraction = Some(contraction);
        });
    }

    /// Zero this window; a checked window skips cells past the logical bound.
    pub(crate) fn zero<T: Numeric>(&mut self) {
        self.init::<T>(T::from_int(0));
    }

    /// Initialize this window with `val`; a checked window skips cells past the logical bound.
    pub(crate) fn init<T: Numeric>(&mut self, val: T) {
        let size!(W) = comptime!(self.store.vector_size);
        let mut d = self.flat_mut::<T, W>();
        let total = d.shape();
        for i in 0..total {
            d.write(i, Vector::<T, W>::cast_from(val));
        }
    }

    /// What a stage of this store holds: its values if plain, its words if packed several fields
    /// a word. Staged as words, a packed operand takes a fraction of the shared memory its values
    /// would; a field as wide as its word takes the same either way, so it is staged decoded, as
    /// the values a reader asks for, which a matrix fragment can load where words it cannot.
    pub(crate) fn stage_element(&self) -> comptime_type!(StageElement) {
        comptime!(match self.store.packing {
            Packing::Plain | Packing::Words { .. } => StageElement::Served,
            Packing::Packed { field } if field.per_word() == 1 => StageElement::Decoded,
            Packing::Packed { .. } => StageElement::Stored,
        })
    }

    /// How this store's values sit in memory, as stated at construction.
    pub(crate) fn packing(&self) -> comptime_type!(Packing) {
        comptime!(self.store.packing)
    }

    /// This buffer's byte length: the transaction count a TMA fill into it lands.
    pub(crate) fn size_bytes<T: Numeric>(&self) -> u32 {
        let wp = comptime!(self.store.packing.physical(self.store.vector_size) as u32);
        match comptime!(self.store.packing) {
            Packing::Plain | Packing::Words { .. } => {
                self.store.buffer::<T>().len() as u32 * T::size().comptime() as u32 * wp
            }
            Packing::Packed { field: _ } => {
                self.store.buffer::<u32>().len() as u32 * u32::size().comptime() as u32 * wp
            }
        }
    }

    /// The base layout: a `[grid…, tile…]` split (`levels > 0`) or plain strided (`levels = 0`).
    pub(crate) fn base(&self) -> BufferLayout {
        self.layout.clone()
    }

    fn window(&self) -> Window {
        self.window.clone()
    }

    /// The window extent, for shape-only readers that must not regroup the buffer.
    fn extent(&self) -> Coords<u32> {
        self.window.extent.clone()
    }

    /// The buffer re-grouped into `Vector<T, W>` lines; buffers only.
    fn lines<T: Numeric, W: Size>(&self) -> &[Vector<T, W>] {
        self.store
            .buffer::<T>()
            .as_vectorized()
            .with_vector_size::<W>()
    }

    /// The mutable twin of [`lines`](Memory::lines); buffers only.
    fn lines_mut<T: Numeric, W: Size>(&mut self) -> &mut [Vector<T, W>] {
        self.store
            .buffer_mut::<T>()
            .as_vectorized_mut()
            .with_vector_size_mut::<W>()
    }

    /// The backing as a [`ViewMut`] addressed by `layout`: the write path.
    fn write_view<T: Numeric, W: Size>(
        &mut self,
        layout: BufferLayout,
    ) -> ViewMut<'_, Vector<T, W>, CoordsDyn> {
        // Two sequences may share a page, and an entry past the pool is read as its last.
        comptime!(assert!(
            layout.paging.is_none(),
            "Memory::write_view: a pool of pages is read through its table, never written \
             through it; write the pool where it lies"
        ));
        match &mut self.store.backing {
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
    fn read_view<T: Numeric, W: Size>(
        &self,
        layout: BufferLayout,
    ) -> View<'_, Vector<T, W>, CoordsDyn> {
        match &self.store.backing {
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

    /// What a checked read past this window's edge does: a launched source's read runs its
    /// caller's code ([`GlobalOperand::source`]), so it runs only where it has a value to give.
    /// A source over shared memory is this crate's, and only loads.
    fn past_edge(&self) -> comptime_type!(PastEdge) {
        let backing = match &self.store.backing {
            Backing::Buffer(_) | Backing::ReadBuffer(_) | Backing::WriteCall(_) => {
                comptime!(PastEdge::Clamp)
            }
            Backing::ReadCall(_) => comptime!(PastEdge::Skip),
        };
        comptime!(match self.address {
            AddressSpace::Global => backing,
            AddressSpace::Shared => PastEdge::Clamp,
        })
    }

    /// The window as a view over its own coordinates, served at `T` grouped `W` wide: a
    /// storage-tiled buffer's coordinates split into its pieces under the window
    /// ([`coordinate_view`](Memory::coordinate_view)).
    fn window_view<T: Numeric, W: Size>(
        &self,
        #[comptime] guard: Guard,
    ) -> View<'_, Vector<T, W>, CoordsDyn> {
        match comptime!(self.access.storage) {
            WindowStorage::Contiguous => {
                let start = self.window_start.cast::<usize>();
                let all = self.lines::<T, W>();
                all.slice(start, all.len()).view(self.contiguous_layout())
            }
            WindowStorage::Stored(_) => WindowedView::new(
                self.coordinate_view::<T, W>(),
                self.window().with_guard(guard),
                self.past_edge(),
            )
            .view(),
        }
    }

    /// [`window_view`](Memory::window_view) at the storage element `I`, grouped `WP` wide.
    pub(crate) fn window_view_storage<I: Numeric, WP: Size>(
        &self,
        #[comptime] guard: Guard,
    ) -> View<'_, Vector<I, WP>, CoordsDyn> {
        match comptime!(self.access.storage) {
            WindowStorage::Contiguous => {
                let start = self.window_start.cast::<usize>();
                let all = self.lines_storage::<I, WP>();
                all.slice(start, all.len()).view(self.contiguous_layout())
            }
            WindowStorage::Stored(_) => {
                let buffer = self.lines_storage::<I, WP>().view(self.base());
                let buffer = if comptime!(self.layout.projection.is_tiled()) {
                    buffer.view(self.layout.split())
                } else {
                    buffer
                };
                WindowedView::new(
                    buffer,
                    self.window().with_guard(guard),
                    comptime!(PastEdge::Clamp),
                )
                .view()
            }
        }
    }

    /// The mutable twin of [`window_view`](Memory::window_view).
    fn window_view_mut<T: Numeric, W: Size>(
        &mut self,
        #[comptime] guard: Guard,
    ) -> ViewMut<'_, Vector<T, W>, CoordsDyn> {
        match comptime!(self.access.storage) {
            WindowStorage::Contiguous => {
                let start = self.window_start.cast::<usize>();
                let layout = self.contiguous_layout();
                let all = self.lines_mut::<T, W>();
                let len = all.len();
                all.slice_mut(start, len).view_mut(layout)
            }
            WindowStorage::Stored(_) => {
                let base = self.base();
                let window = self.window().with_guard(guard);
                let buffer = if comptime!(self.layout.projection.is_tiled()) {
                    let split = self.layout.split();
                    self.write_view::<T, W>(base).view_mut(split)
                } else {
                    self.write_view::<T, W>(base)
                };
                WindowedViewMut::new(buffer, window).view_mut()
            }
        }
    }

    /// The backing as a [`View`] over the buffer's own coordinates: the base composed under the
    /// split of each coordinate into its pieces where it is storage-tiled
    /// ([`BufferLayout::split`]).
    pub(crate) fn coordinate_view<T: Numeric, W: Size>(&self) -> View<'_, Vector<T, W>, CoordsDyn> {
        let buffer = self.read_view::<T, W>(self.base());
        if comptime!(self.layout.projection.is_tiled()) {
            buffer.view(self.layout.split())
        } else {
            buffer
        }
    }

    /// Whether a read of this window lands on the pieces of a storage-tiled buffer through the
    /// operand's own map ([`in_kernel_projection`](Memory::in_kernel_projection)), rather than
    /// on coordinates split below the window.
    pub(crate) fn reads_pieces(&self) -> comptime_type!(bool) {
        comptime!(
            matches!(self.access.storage, WindowStorage::Stored(_))
                && self.layout.projection.is_tiled()
        )
    }

    /// The map a read of this window evaluates in the kernel: the operand's own
    /// ([`projection`](Memory::projection)), or for a window over a storage-tiled buffer its
    /// tiled form ([`Projection::pieces_as_digits`]), which reaches the pieces themselves.
    pub(crate) fn in_kernel_projection(&self) -> comptime_type!(Projection) {
        let pieces = self.reads_pieces();
        let radices = self.layout.radices();
        comptime!(match pieces {
            true => self
                .projection
                .pieces_as_digits(&self.layout.projection, &radices),
            false => self.projection.clone(),
        })
    }

    /// The runtime map [`in_kernel_projection`](Memory::in_kernel_projection) is evaluated with:
    /// for a window over a storage-tiled buffer, the window's origin as the start of each
    /// coordinate's digits and the radices read off the buffer.
    ///
    /// # Assumptions
    ///
    /// - A storage-tiled window's origin is non-negative.
    pub(crate) fn in_kernel_map(&self) -> RuntimeMap {
        let pieces = self.reads_pieces();
        if comptime!(pieces) {
            let projection = self.in_kernel_projection();
            let digits = comptime!(projection.digit_dimensions());
            let mut digit_starts = Coords::<u32>::new();
            #[unroll]
            for d in 0..digits.len() {
                let coordinate = comptime!(self.projection.carriers(digits[d])[0]);
                digit_starts.push(self.window.origin.at(coordinate).cast::<u32>());
            }
            RuntimeMap {
                coefficients: self.map.coefficients.clone(),
                residues: Coords::constant(comptime!(vec![0; projection.physical_rank()])),
                digit_starts,
                digit_radices: self.layout.digit_radices(&comptime!(projection.clone())),
            }
        } else {
            self.map.clone()
        }
    }

    /// The box of a storage-tiled buffer's pieces, its origin at the buffer's: what a read
    /// through [`in_kernel_projection`](Memory::in_kernel_projection) lands in. Each coarsest
    /// piece is past its extent exactly where its coordinate is past the window's bound, and each
    /// finer one never is, so it masks where the window did.
    fn piece_box(&self) -> Window {
        let rank = comptime!(self.layout.projection.physical_rank());
        let shape = self.layout.physical_shape.clone();
        let mut origin = Coords::<i32>::new();
        #[unroll]
        for _ in 0..rank {
            origin.push(0i32);
        }
        Window::new(
            origin,
            shape.clone(),
            shape,
            false,
            comptime!(SmallVec::new()),
        )
    }

    /// The view a read through [`in_kernel_projection`](Memory::in_kernel_projection) lands in:
    /// the window itself, or the piece box ([`piece_box`](Memory::piece_box)) over a
    /// storage-tiled buffer.
    fn physical_view<T: Numeric, W: Size>(
        &self,
        #[comptime] guard: Guard,
    ) -> View<'_, Vector<T, W>, CoordsDyn> {
        let pieces = self.reads_pieces();
        if comptime!(pieces) {
            WindowedView::new(
                self.read_view::<T, W>(self.base()),
                self.piece_box().with_guard(guard),
                self.past_edge(),
            )
            .view()
        } else {
            self.window_view::<T, W>(guard)
        }
    }

    /// [`physical_view`](Memory::physical_view) at the storage element `I`, grouped `WP` wide.
    fn physical_view_storage<I: Numeric, WP: Size>(
        &self,
        #[comptime] guard: Guard,
    ) -> View<'_, Vector<I, WP>, CoordsDyn> {
        let pieces = self.reads_pieces();
        if comptime!(pieces) {
            WindowedView::new(
                self.lines_storage::<I, WP>().view(self.base()),
                self.piece_box().with_guard(guard),
                comptime!(PastEdge::Clamp),
            )
            .view()
        } else {
            self.window_view_storage::<I, WP>(guard)
        }
    }

    /// The mutable twin of [`physical_view`](Memory::physical_view).
    fn physical_view_mut<T: Numeric, W: Size>(
        &mut self,
        #[comptime] guard: Guard,
    ) -> ViewMut<'_, Vector<T, W>, CoordsDyn> {
        let pieces = self.reads_pieces();
        if comptime!(pieces) {
            let base = self.base();
            let window = self.piece_box().with_guard(guard);
            WindowedViewMut::new(self.write_view::<T, W>(base), window).view_mut()
        } else {
            self.window_view_mut::<T, W>(guard)
        }
    }

    /// The layout of a window inside one storage tile, relative to its origin.
    fn contiguous_layout(&self) -> BufferLayout {
        comptime!(assert!(
            !self.access.overhang.masks(),
            "Memory: a window inside one storage tile reads unmasked; a storage-tiled tensor is \
             padded to whole storage tiles"
        ));
        comptime!(self.layout.rows.assert_in_order(
            "Memory::contiguous_layout",
            "a window inside one storage tile is addressed as one run"
        ));
        let positional = comptime!(self.layout.projection.clone());
        let rank = positional.coordinate_rank();
        let mut strides = Coords::<u32>::new();
        #[unroll]
        for c in 0..rank {
            let dimension = comptime!(positional.dimensions()[c]);
            let inner = comptime!(*positional.carriers(dimension).last().unwrap());
            strides.push(self.layout.physical_strides.at(inner));
        }
        BufferLayout {
            physical_shape: self.window.extent.clone(),
            physical_strides: strides,
            projection: comptime!(Projection::direct(positional.dimensions())),
            rows: RowArrangement::InOrder,
            order: StageOrder::AsSource,
            paging: ComptimeOption::new_None(),
        }
    }

    /// [`lines`](Memory::lines) re-typed to the storage element `I` (`u32` words when packed).
    fn lines_storage<I: Numeric, W: Size>(&self) -> &[Vector<I, W>] {
        self.store
            .buffer::<I>()
            .as_vectorized()
            .with_vector_size::<W>()
    }

    /// The mutable twin of [`lines_storage`](Memory::lines_storage).
    pub(crate) fn lines_storage_mut<I: Numeric, W: Size>(&mut self) -> &mut [Vector<I, W>] {
        self.store
            .buffer_mut::<I>()
            .as_vectorized_mut()
            .with_vector_size_mut::<W>()
    }

    /// The buffer from the window origin on, rows stepping by [`row_stride`](Memory::row_stride).
    pub(crate) fn window_slice<T: Numeric>(&self) -> &[T] {
        let offset = self.window_offset();
        self.store
            .buffer::<T>()
            .slice(offset, self.store.buffer::<T>().len())
    }

    /// The mutable twin of [`window_slice`](Memory::window_slice).
    pub(crate) fn window_slice_mut<T: Numeric>(&mut self) -> &mut [T] {
        let offset = self.window_offset();
        let end = self.store.buffer::<T>().len();
        self.store.buffer_mut::<T>().slice_mut(offset, end)
    }

    /// Line offset of the window origin; the window must be one contiguous region.
    fn window_offset(&self) -> usize {
        // A base and a row stride step past a page into whichever page lies next in the pool.
        // Ahead of the overhang's: a pool's table-set extents always mask.
        comptime!(assert!(
            self.layout.paging.is_none(),
            "Memory::window_offset: a pool of pages is read through its table one line at a \
             time, never as one raw run; stage it"
        ));
        comptime!(assert!(
            !self.access.overhang.masks(),
            "Memory::window_offset: cmma cannot mask an overhang"
        ));
        // A base and row stride above a storage tile would silently read another tile's cells.
        match comptime!(self.access.storage) {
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
            self.layout
                .rows
                .assert_rows_are_runs("Memory::window_slice")
        );
        // A raw window would hand a packed store's words over as served values.
        if comptime!(!self.store.packing.as_stored()) {
            panic!(
                "Memory::window_slice: a packed store has no raw element window; a fragment \
                 load reads it through Tile::matrix_packed"
            )
        }
        self.window_start.cast::<usize>()
    }

    /// Scalar stride between matrix rows, `row` the coordinate a direct window's rows step along:
    /// its axis in an untiled store, its innermost carrier in a tiled one. A gathered window steps
    /// along its second-to-last axis.
    pub(crate) fn row_stride_at(&self, #[comptime] row: usize) -> u32 {
        let rank = comptime!(self.layout.projection.physical_rank());
        let row = comptime!({
            let positional = &self.layout.projection;
            match (self.projection.is_direct(), positional.is_tiled()) {
                (true, true) => *positional
                    .carriers(positional.dimensions()[row])
                    .last()
                    .unwrap(),
                (true, false) => row,
                (false, _) => rank - 2,
            }
        });
        self.layout
            .physical_strides
            .at(row)
            .times(comptime!(self.store.vector_size as u32).runtime())
    }

    /// Whether each row of this window is one run of cells, the next row a fixed stride on: a
    /// direct, untiled store laid down in its source's order, its rows unswizzled and never paged,
    /// read with no overhang to mask, and every dimension of `space` but the last two a single cell. The second-to-last dimension
    /// then steps through the rows by [`row_stride_at`](Memory::row_stride_at) and the last through
    /// a row's cells, so a cell lies its row times the stride plus its column past the first.
    pub(crate) fn rows_step_by_stride(&self, #[comptime] space: &Space) -> comptime_type!(bool) {
        comptime!({
            let rank = space.rank();
            self.access.storage == WindowStorage::Stored(Storage::Strided)
                && self.projection.is_direct()
                && !self.layout.projection.is_tiled()
                && self.layout.paging.is_none()
                && self.layout.rows.rows_are_runs()
                && self.layout.order == StageOrder::AsSource
                && !self.access.overhang.masks()
                && self.store.packing == Packing::Plain
                && rank >= 2
                && (0..rank - 2)
                    .all(|p| !space.is_dynamic(space.dimension_at(p)) && space.extent_at(p) == 1)
        })
    }

    /// Re-view this buffer through `layout` as a [`Masked`] carrying its own mask flag.
    pub(crate) fn masked<T: Numeric, W: Size, C: Coordinates, L: TileLayout<C>>(
        &self,
        layout: L,
        #[comptime] guard: Guard,
    ) -> Masked<'_, Vector<T, W>, C> {
        if comptime!(!self.store.packing.as_stored()) {
            panic!(
                "Tile::matrix: a packed tile only serves values its read unpacks \
                 (Tile::matrix_packed)"
            )
        }
        self.edged::<T, W, C>(
            self.physical_view::<T, W>(guard).view(layout),
            comptime!(guard.checks() && self.access.overhang.masks()),
        )
    }

    /// `view` masked as `check` says, reading past the edge the identity of the monoid this
    /// operand's window names ([`Boundary::Identity`]), or zero where it names none. A stage
    /// filled through the registers reads its source this way too, so it holds what a read of
    /// the operand would.
    pub(crate) fn edged<'b, T: Numeric, W: Size, C: Coordinates + 'b>(
        &self,
        view: View<'b, Vector<T, W>, C>,
        #[comptime] check: bool,
    ) -> Masked<'b, Vector<T, W>, C> {
        let identity = comptime!(Boundary::edge_identity(&self.window.boundaries));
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
    fn write_check(&self) -> comptime_type!(bool) {
        // Whole-operand on purpose: one clamped dimension already lands two cells on one.
        comptime!(assert!(
            !self.window.boundaries.contains(&Some(Boundary::Clamp))
                || !self.access.overhang.masks(),
            "Memory: a Boundary::Clamp operand is read-only, a clamped write aliases the edge cell"
        ));
        comptime!(self.access.overhang.masks())
    }

    /// The mutable twin of [`masked`](Memory::masked).
    pub(crate) fn masked_mut<T: Numeric, W: Size, C: Coordinates, L: TileLayout<C>>(
        &mut self,
        layout: L,
    ) -> MaskedMut<'_, Vector<T, W>, C> {
        if comptime!(!self.store.packing.as_stored()) {
            panic!("Tile::matrix_mut: writing a packed tile requires repacking")
        }
        let check = self.write_check();
        MaskedMut::new(
            self.physical_view_mut::<T, W>(comptime!(Guard::Checked))
                .view_mut(layout),
            check,
        )
    }

    /// Re-view this buffer as a flat 1-D [`FlatView`] over its [`Window`] extent.
    pub(crate) fn flat<T: Numeric, W: Size>(&self) -> FlatView<'_, Vector<T, W>> {
        comptime!(self.projection.refuse_backward("Memory::flat"));
        self.edged::<T, W, Coords1d>(
            self.window_view::<T, W>(comptime!(Guard::Checked))
                .view(FlatLayout::new(self.window.extent.clone())),
            comptime!(self.access.overhang.masks()),
        )
    }

    /// [`flat`](Memory::flat) unpacked through [`Packing`]; `WP` is the physical line.
    pub(crate) fn flat_unpacked<T: Numeric, WP: Size, W: Size>(
        &self,
    ) -> FlatView<'_, Vector<T, W>> {
        let flat = FlatLayout::new(self.window.extent.clone());
        let pieces = self.reads_pieces();
        if comptime!(pieces) {
            // The window's coordinates split into the pieces they lie in, from its origin.
            let rank = comptime!(self.layout.projection.coordinate_rank());
            let mut origin = Coords::<u32>::new();
            #[unroll]
            for c in 0..rank {
                origin.push(self.window.origin.at(c).cast::<u32>());
            }
            let pieces = self.layout.pieces(&origin, self.window.extent.clone());
            self.unpacked::<T, WP, W, Coords1d, Projected<FlatLayout>>(
                Projected::new(flat, pieces),
                comptime!(Guard::Checked),
            )
        } else {
            self.unpacked::<T, WP, W, Coords1d, FlatLayout>(flat, comptime!(Guard::Checked))
        }
    }

    /// [`masked`](Memory::masked) unpacked through [`Packing`].
    /// `WP` is the physical line, `W` the served one.
    pub(crate) fn unpacked<
        T: Numeric,
        WP: Size,
        W: Size,
        C: Coordinates + 'static,
        L: TileLayout<C>,
    >(
        &self,
        layout: L,
        #[comptime] guard: Guard,
    ) -> Masked<'_, Vector<T, W>, C> {
        let packing = self.packing();
        match comptime!(packing) {
            Packing::Plain | Packing::Words { .. } => self.masked::<T, W, C, L>(layout, guard),
            Packing::Packed { field } => {
                let words = self
                    .physical_view_storage::<u32, WP>(comptime!(Guard::Checked))
                    .view(layout);
                let values = PackedView::<WP, T, W, C>::new(words, comptime!(field));
                self.edged::<T, W, C>(
                    values.view(),
                    comptime!(guard.checks() && self.access.overhang.masks()),
                )
            }
        }
    }

    /// [`unpacked`](Memory::unpacked) with the physical line taken from this store's [`Packing`].
    pub(crate) fn packed<T: Numeric, W: Size, C: Coordinates + 'static, L: TileLayout<C>>(
        &self,
        layout: L,
        #[comptime] guard: Guard,
    ) -> Masked<'_, Vector<T, W>, C> {
        let packing = self.packing();
        let physical = comptime!(packing.physical(self.store.vector_size));
        // `size!` binds inside each arm: hoisted, a packed read lands on the wrong field.
        match comptime!(packing) {
            Packing::Plain | Packing::Words { .. } => {
                let size!(WP) = physical;
                self.unpacked::<T, WP, W, C, L>(layout, guard)
            }
            Packing::Packed { field: _ } => {
                let size!(WP) = physical;
                self.unpacked::<T, WP, W, C, L>(layout, guard)
            }
        }
    }

    /// The raw words of a packed store over the tile's whole logical box.
    pub(crate) fn nd_words<WP: Size>(
        &self,
        layout: ProjectionInKernel,
        #[comptime] guard: Guard,
    ) -> Masked<'_, Vector<u32, WP>, CoordsDyn> {
        self.nd_words_as::<u32, WP>(layout, guard)
    }

    /// [`nd_words`](Memory::nd_words) read as `I`, an element a caller binds to `u32` at
    /// expansion: what a register fetch holds a packed load in, its registers typed by the walk.
    pub(crate) fn nd_words_as<I: Numeric, WP: Size>(
        &self,
        layout: ProjectionInKernel,
        #[comptime] guard: Guard,
    ) -> Masked<'_, Vector<I, WP>, CoordsDyn> {
        comptime!(assert!(
            matches!(self.store.packing, Packing::Packed { .. }),
            "Memory::nd_words: only a packed store holds words"
        ));
        let words = self.physical_view_storage::<I, WP>(guard).view(layout);
        Masked::new(
            words,
            comptime!(guard.checks() && self.access.overhang.masks()),
        )
    }

    /// The mutable twin of [`nd_words`](Memory::nd_words): a packed store's raw words, each written
    /// whole by a writer that packed every field of it.
    pub(crate) fn nd_words_mut<WP: Size>(
        &mut self,
        layout: ProjectionInKernel,
    ) -> MaskedMut<'_, Vector<u32, WP>, CoordsDyn> {
        comptime!(assert!(
            matches!(self.store.packing, Packing::Packed { .. }),
            "Memory::nd_words_mut: only a packed store holds words"
        ));
        let check = self.write_check();
        MaskedMut::new(
            self.physical_view_mut::<u32, WP>(comptime!(Guard::Checked))
                .view_mut(layout),
            check,
        )
    }

    /// The identity step over this window's physical box, for callers that evaluate the map
    /// themselves ([`in_kernel_projection`](Memory::in_kernel_projection)): the window's extent,
    /// or the piece box of a storage-tiled buffer. It masks against the physical box only: the
    /// caller owes in-range logical coordinates.
    pub(crate) fn physical_box(&self) -> CompactionStep {
        comptime!(self.projection.refuse_backward("Memory::physical_box"));
        let projection = self.in_kernel_projection();
        let rank = comptime!(projection.physical_rank());
        let pieces = self.reads_pieces();
        let extent = if comptime!(pieces) {
            self.layout.physical_shape.clone()
        } else {
            self.window.extent.clone()
        };
        CompactionStep::new(extent, comptime!(vec![1; rank]))
    }

    /// The `i`-th batch matrix of this window over `dimensions`, through the operand's mapping.
    pub(crate) fn batch_matrix(
        &self,
        #[comptime] space: &Space,
        #[comptime] dimensions: MatrixDimensions,
        i: usize,
    ) -> ProjectedMatrix {
        let bound = self.extent();
        let load = self.vector_tile(space);
        ProjectedMatrix::new(
            TileMatrix::batch(
                &bound,
                space,
                comptime!(self.projection.composition()),
                comptime!(&load),
                dimensions,
                i,
            ),
            self.dimension_projection(space),
        )
    }

    /// This window's whole logical box as a `rows x cols` matrix, through the operand's mapping.
    pub(crate) fn whole_matrix(
        &self,
        #[comptime] space: &Space,
        #[comptime] rows: usize,
        #[comptime] cols: usize,
    ) -> ProjectedMatrix {
        let vector_size = comptime!(self.store.vector_size);
        let projection = self.in_kernel_projection();
        ProjectedMatrix::new(
            TileMatrix::whole(space, vector_size, rows, cols),
            dimension_projection(
                comptime!(space),
                &comptime!(projection),
                self.in_kernel_map(),
                vector_size,
            ),
        )
    }

    /// The operand's [`Projection`] applied to this window's logical box: the N-D read surface,
    /// each dimension counted in this memory's loads ([`vector_tile`](Memory::vector_tile)).
    pub(crate) fn dimension_projection(&self, #[comptime] space: &Space) -> ProjectionInKernel {
        let load = self.vector_tile(space);
        ProjectionInKernel::new(
            Coords::constant(comptime!(load.counts(space))),
            self.in_kernel_map(),
            space.clone(),
            self.in_kernel_projection(),
            comptime!(load.values()),
        )
    }

    /// The mutable twin of [`flat`](Memory::flat).
    pub(crate) fn flat_mut<T: Numeric, W: Size>(&mut self) -> FlatViewMut<'_, Vector<T, W>> {
        comptime!(self.projection.refuse_backward("Memory::flat_mut"));
        if comptime!(!self.store.packing.as_stored()) {
            panic!("Tile::flat_mut: writing a packed tile requires repacking")
        }
        let extent = self.window.extent.clone();
        let check = self.write_check();
        FlatViewMut::new(
            self.window_view_mut::<T, W>(comptime!(Guard::Checked))
                .view_mut(FlatLayout::new(extent)),
            check,
        )
    }

    /// The `i`-th batch matrix as a writable 2-D view.
    pub(crate) fn matrix_mut<T: Numeric, W: Size>(
        &mut self,
        i: usize,
        #[comptime] dimensions: MatrixDimensions,
        #[comptime] space: &Space,
    ) -> MatrixViewMut<'_, Vector<T, W>> {
        // Only an overlapping map aliases a cell under a write.
        comptime!(assert!(
            self.projection.composition() != Composition::Overlapping,
            "Memory::matrix_mut: an overlapping operand aliases under a write"
        ));
        let layout = self.batch_matrix(space, dimensions, i);
        self.masked_mut::<T, W, Coords2d, ProjectedMatrix>(layout)
    }

    /// The [`AccumulateView`] over batch matrix `i`, carrying its share, [`Monoid`] and init.
    pub(crate) fn matrix_accumulate<T: Numeric, W: Size>(
        &mut self,
        i: usize,
        #[comptime] dimensions: MatrixDimensions,
        #[comptime] space: &Space,
        #[comptime] monoid: Monoid,
    ) -> AccumulateView<'_, T, W> {
        let unit_share = comptime!(self.unit_share);
        let split_share = comptime!(self.split_share);
        let write = comptime!(self.access.write);
        let init_from = comptime!(self.init_from);
        AccumulateView::new(
            self.matrix_mut::<T, W>(i, dimensions, space),
            unit_share,
            split_share,
            write,
            monoid,
            init_from,
        )
    }

    /// The [`AccumulateView`] over flat elements.
    pub(crate) fn flat_accumulate<T: Numeric, W: Size>(
        &mut self,
        #[comptime] monoid: Monoid,
    ) -> AccumulateView<'_, T, W, Coords1d> {
        // Only under a direct, untiled mapping is the flat logical index the physical cell.
        comptime!(assert!(
            !self.layout.projection.is_tiled(),
            "Memory::flat_accumulate: a storage-tiled window has no flat logical accumulator view"
        ));
        comptime!(assert!(
            self.projection.is_direct(),
            "Memory::flat_accumulate: a gathered window has no flat logical accumulator view"
        ));
        let unit_share = comptime!(self.unit_share);
        let split_share = comptime!(self.split_share);
        let write = comptime!(self.access.write);
        let init_from = comptime!(self.init_from);
        AccumulateView::new(
            self.flat_mut::<T, W>(),
            unit_share,
            split_share,
            write,
            monoid,
            init_from,
        )
    }

    /// Window down to the region `step` names, re-boxing the same buffer; `bound` carries through.
    pub(crate) fn at(&self, step: &Step, #[comptime] space: &Space) -> Memory {
        let rank = comptime!(self.projection.physical_rank());
        let (origin, extent, advances, map) = if comptime!(self.projection.is_direct()) {
            self.direct_descent(step, space)
        } else {
            self.gathered_descent(step)
        };
        let start = self
            .window_start
            .plus(advances.sum(comptime!((0..rank).collect::<Vec<_>>())));
        // The window's extent along each axis in loads where the level fixes it; it is direct, so
        // these are the edges `direct_descent` cut.
        let edges = comptime!(match self.projection.is_direct() {
            true => {
                let width = self.store.vector_size;
                let load = VectorTile::new(
                    &self.store.stored_tiles,
                    space.dimension_at(space.rank() - 1),
                    width,
                )
                .unwrap_or_else(|why| panic!("Memory: {width} values a load: {why}"));
                Some(
                    (0..rank)
                        .map(|p| {
                            let dimension = space.dimension_at(p);
                            match step.level.extent_in(space, dimension) {
                                Extent::Dynamic => None,
                                edge => Some(load.loads_in(
                                    dimension,
                                    edge.get(),
                                    space.extent_raw(dimension),
                                )),
                            }
                        })
                        .collect::<Vec<_>>(),
                )
            }
            false => None,
        });
        let cut = comptime!(match edges {
            None => {
                assert!(
                    self.layout.paging.is_none(),
                    "Memory::at: a pool of pages is read through a direct mapping only"
                );
                // A gathered origin moves by runtime amounts.
                WindowCut::Shifted
            }
            Some(edges) => {
                // `space` is the box being cut: a level that does not overhang it keeps its tiles
                // inside it.
                let nested = self.layout.paging.is_some()
                    && (0..rank).all(|p| {
                        let dimension = space.dimension_at(p);
                        edges[p].is_none()
                            || (matches!(space.extent_raw(dimension), Extent::Static(_))
                                && !step.level.overhangs(space, dimension))
                    });
                WindowCut::Level { edges, nested }
            }
        });

        self.moved_to(
            Window::new(
                origin,
                extent,
                self.window.bound.clone(),
                comptime!(self.window.signed),
                comptime!(self.window.boundaries.clone()),
            ),
            comptime!(cut),
            start,
            map,
            // No longer covers the buffer, so no straight-through fill.
            comptime!(Access {
                whole: false,
                overhang: self.access.overhang,
                write: self.access.write,
                copy: self.access.copy.clone(),
                storage: self.access.storage.below(step.depth, &step.level, space),
                delivery: self.access.delivery,
            }),
            comptime!(UnitShare::new(&step.level, space).under(self.unit_share)),
            // Per level: the level's space still has the dimension the projection dropped.
            comptime!(SplitShare::new(&step.level, &step.space, space).under(self.split_share)),
        )
    }

    /// One level down under the direct mapping: per-dimension origin, extent, advance, and integral
    /// map.
    fn direct_descent(
        &self,
        step: &Step,
        #[comptime] space: &Space,
    ) -> (Coords<i32>, Coords<u32>, Coords<u32>, RuntimeMap) {
        let mut origin = Coords::<i32>::new();
        let mut extent = Coords::<u32>::new();
        let mut advances = Coords::<u32>::new();
        let rank = comptime!(self.projection.physical_rank());
        let load = self.vector_tile(space);

        #[unroll]
        for p in 0..rank {
            let dimension = space.dimension_at(p);
            // A whole dimension over a dynamic extent carries through unmoved.
            if comptime!(matches!(
                step.level.extent_in(space, dimension),
                Extent::Dynamic
            )) {
                origin.push(self.window.origin.at(p));
                extent.push(self.window.extent.at(p));
                advances.push(0u32);
            } else {
                // The edge counts loads: along a dimension a load spans, over its extent there.
                let edge = comptime!(load.loads_in(
                    dimension,
                    step.level.extent_in(space, dimension).get(),
                    space.extent_raw(dimension)
                ));
                let index = step.coord(dimension);
                let from = self.window.origin.at(p);
                let moved = index.times(edge).cast::<u32>();

                origin.push(from.plus(moved.cast::<i32>()));
                extent.push(comptime!(edge as u32).runtime());
                let projection = comptime!(self.layout.projection.clone());
                let coordinate = comptime!(Dimension(p as u8));
                let shape = &self.layout.physical_shape;
                let strides = &self.layout.physical_strides;
                // Over a storage-tiled dimension the offset is not linear in the coordinate: a step
                // into the next stored tile lands at that tile's stride, so the advance is the
                // difference of the two offsets.
                let advance = if projection.carriers(coordinate).len() > 1 {
                    let from = from.cast::<u32>();
                    dimension_offset(&projection, coordinate, from.plus(moved), shape, strides)
                        .minus(dimension_offset(
                            &projection,
                            coordinate,
                            from,
                            shape,
                            strides,
                        ))
                } else {
                    index.cast::<u32>().times(dimension_offset(
                        &projection,
                        coordinate,
                        comptime!(edge as u32).runtime(),
                        shape,
                        strides,
                    ))
                };
                advances.push(advance);
            }
        }
        (origin, extent, advances, RuntimeMap::integral(rank))
    }

    /// [`direct_descent`](Memory::direct_descent) under a gathering mapping.
    fn gathered_descent(&self, step: &Step) -> (Coords<i32>, Coords<u32>, Coords<u32>, RuntimeMap) {
        let mut origin = Coords::<i32>::new();
        let mut extent = Coords::<u32>::new();
        let mut advances = Coords::<u32>::new();
        let mut residues = Coords::<u32>::new();
        let rank = comptime!(self.projection.physical_rank());
        let w = comptime!(self.store.vector_size);

        #[unroll]
        for pa in 0..rank {
            let (moved, residue, span) =
                gathered_dimension_descent(&self.projection, step, &self.map, w, pa);
            origin.push(self.window.origin.at(pa).plus(moved.cast::<i32>()));
            residues.push(residue);
            extent.push(span);
            // `Projection::validate` keeps a gathered operand untiled: one dimension step is one
            // stride.
            advances.push(moved.times(self.layout.physical_strides.at(pa)));
        }
        let map = RuntimeMap {
            coefficients: self.map.coefficients.clone(),
            residues,
            digit_starts: digit_starts_descent(&self.projection, step, &self.map),
            digit_radices: self.map.digit_radices.clone(),
        };
        (origin, extent, advances, map)
    }

    /// This store looking at `window` from line `window_start` on; buffer unchanged, and the layout
    /// pinned at the window where it reads a pool of pages, cut from this one as `cut` says.
    #[allow(clippy::too_many_arguments)]
    fn moved_to(
        &self,
        window: Window,
        #[comptime] cut: WindowCut,
        window_start: u32,
        map: RuntimeMap,
        #[comptime] access: Access,
        #[comptime] unit_share: UnitShare,
        #[comptime] split_share: SplitShare,
    ) -> Memory {
        let layout = self.layout.pinned_at(&window.origin, cut);
        self.relaid(
            layout,
            window,
            window_start,
            map,
            access,
            unit_share,
            split_share,
        )
    }

    /// This store taking its pages from `entry` where a cut names its cell
    /// ([`Tile::with_page_entry`]).
    pub(crate) fn with_page_entry(&self, entry: &PageEntry) -> Memory {
        self.relaid(
            self.layout.with_page_entry(entry),
            self.window.clone(),
            self.window_start,
            self.map.clone(),
            comptime!(self.access.clone()),
            comptime!(self.unit_share),
            comptime!(self.split_share),
        )
    }

    /// This store over `layout`, `window` and the rest given, the buffer unchanged.
    #[allow(clippy::too_many_arguments)]
    fn relaid(
        &self,
        layout: BufferLayout,
        window: Window,
        window_start: u32,
        map: RuntimeMap,
        #[comptime] access: Access,
        #[comptime] unit_share: UnitShare,
        #[comptime] split_share: SplitShare,
    ) -> Memory {
        Memory {
            address: comptime!(self.address),
            store: self.store.clone(),
            layout,
            window,
            projection: comptime!(self.projection.clone()),
            source_window: self.source_window.clone(),
            map,
            offsets: self.offsets.clone(),
            window_start,
            access,
            unit_share,
            split_share,
            init_from: comptime!(self.init_from),
            contraction: comptime!(self.contraction),
            codebook: self.codebook.clone(),
            index: self.index.clone(),
        }
    }

    /// This window filled by the units of `holder` where they are fewer than the ones that fill
    /// its buffer: a plane's window of a buffer the cube fills is the plane's to fill.
    pub(crate) fn filled_by(&self, #[comptime] holder: ComputeScope) -> Memory {
        let fill = comptime!(self.access.copy.clone().held_by(holder));
        self.moved_to(
            self.window.clone(),
            comptime!(WindowCut::Unmoved),
            self.window_start,
            self.map.clone(),
            comptime!(Access {
                copy: fill,
                ..self.access.clone()
            }),
            comptime!(self.unit_share),
            comptime!(self.split_share),
        )
    }

    /// This window one wide at `coord` on `dimension`, read one value a line where that is the
    /// innermost: what a level
    /// cutting the dimension to one would hand out at that coordinate, read off data instead. The
    /// dimension is one axis of the buffer, which the storage tiling of the others leaves whole, so
    /// the window moves by its stride.
    #[allow(dead_code)] // Reached through its expand, from [`Tile::indexed_at`](crate::Tile::indexed_at).
    pub(crate) fn placed_at(&self, #[comptime] dimension: Dimension, coord: u32) -> Memory {
        let proj = comptime!(self.projection.clone());
        let rank = proj.physical_rank();
        let at = comptime!(
            placed_axis(&proj, dimension)
                .filter(|&at| self.layout.projection.carriers(Dimension(at as u8)).len() == 1)
                .unwrap_or_else(|| panic!("{}", Decline::IndexOfAStatedLayout))
        );

        let mut origin = Coords::<i32>::new();
        let mut extent = Coords::<u32>::new();
        #[unroll]
        for p in 0..rank {
            if p == at {
                origin.push(self.window.origin.at(p).plus(coord.cast::<i32>()));
                extent.push(1u32.runtime());
            } else {
                origin.push(self.window.origin.at(p));
                extent.push(self.window.extent.at(p));
            }
        }

        let start = self.window_start.plus(coord.times(dimension_offset(
            &self.layout.projection,
            comptime!(Dimension(at as u8)),
            1u32.runtime(),
            &self.layout.physical_shape,
            &self.layout.physical_strides,
        )));

        self.moved_to(
            Window::new(
                origin,
                extent,
                self.window.bound.clone(),
                comptime!(self.window.signed),
                comptime!(self.window.boundaries.clone()),
            ),
            comptime!(WindowCut::Shifted),
            start,
            self.map.clone(),
            comptime!(Access {
                whole: false,
                ..self.access.clone()
            }),
            comptime!(self.unit_share),
            comptime!(self.split_share),
        )
    }

    /// This window placed at element `from` on `dimension`, reading up to `until` (zero past it). A
    /// `from` known at expansion to be 0 keeps the window's pages.
    pub(crate) fn within(
        &self,
        #[comptime] dimension: Dimension,
        from: usize,
        until: usize,
    ) -> Memory {
        let first = from.constant();
        let moved = comptime!(first != Some(0));
        let proj = comptime!(self.projection.clone());
        comptime!(assert!(
            proj.untiled().is_direct() && !proj.is_tiled(),
            "Memory::within: placing a window at an element needs a direct, untiled mapping"
        ));
        let rank = proj.physical_rank();
        let at = proj.position(dimension);
        comptime!(assert!(
            !moved || at + 1 < rank || self.store.vector_size == 1,
            "Memory::within: a window moves along {dimension:?} by elements, and this operand is read \
             {} a line along it",
            self.store.vector_size
        ));

        let mut origin = Coords::<i32>::new();
        let mut bound = Coords::<u32>::new();
        #[unroll]
        for p in 0..rank {
            if p == at {
                origin.push(self.window.origin.at(p).plus(from.cast::<i32>()));
                bound.push(self.window.bound.at(p).min_with(until.cast::<u32>()));
            } else {
                origin.push(self.window.origin.at(p));
                bound.push(self.window.bound.at(p));
            }
        }

        let start = self
            .window_start
            .plus(from.cast::<u32>().times(dimension_offset(
                &self.layout.projection,
                comptime!(Dimension(at as u8)),
                1u32.runtime(),
                &self.layout.physical_shape,
                &self.layout.physical_strides,
            )));

        self.moved_to(
            Window::new(
                origin,
                self.window.extent.clone(),
                bound,
                comptime!(self.window.signed),
                comptime!({
                    let mut boundaries = self.window.boundaries.clone();
                    if boundaries.is_empty() {
                        boundaries = (0..rank).map(|_| None).collect();
                    }
                    boundaries[at] = Some(Boundary::Zero);
                    boundaries
                }),
            ),
            comptime!(match moved {
                true => WindowCut::Shifted,
                false => WindowCut::Unmoved,
            }),
            start,
            self.map.clone(),
            // `until` is a runtime bound, so the window masks from here down; where it masked
            // nothing before, only the run's end needs it.
            comptime!(Access {
                whole: false,
                overhang: match self.access.overhang {
                    Overhang::Never | Overhang::Fits => Overhang::Run,
                    overhang => overhang,
                },
                write: self.access.write,
                copy: self.access.copy.clone(),
                storage: self.access.storage,
                delivery: self.access.delivery,
            }),
            comptime!(self.unit_share),
            comptime!(self.split_share),
        )
    }
}

/// Where the cut starts along each folded dimension: the window's start plus the cut's.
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
) -> (u32, u32, u32) {
    let axis_map = projection.physical_axis(pa);
    let n = axis_map.terms().len();
    let picks = comptime!((0..n).collect::<Vec<_>>());
    let lined = pa == projection.physical_rank() - 1;

    let mut terms = Coords::<u32>::new();
    // Receptive-field terms `(edge - 1) * |scale|`; each branch adds the leading `1`.
    let mut spans = Coords::<u32>::new();
    #[unroll]
    for t in 0..n {
        let term = comptime!(axis_map.terms()[t]);
        let edge = comptime!(cut.level.extent_in(&cut.space, term.dimension).get());
        match term.scale {
            Scale::Static(s) if term.digit.is_some() => {
                terms.push(comptime!(0u32).runtime());
                spans.push(
                    comptime!((term.largest_coordinate(edge) * s.unsigned_abs()) as u32).runtime(),
                );
            }
            Scale::Static(s) => {
                let step_sign = comptime!(s.signum());
                let s = comptime!(s.unsigned_abs());
                let step = comptime!(if lined {
                    assert!(
                        (edge * s).is_multiple_of(vector_size)
                            || matches!(cut.space.extent_raw(term.dimension), Extent::Static(x) if x == edge),
                        "Memory::at: the innermost edge {edge} of {:?} is neither a whole number \
                         of {vector_size}-wide lines nor the dimension's whole extent, so a step would \
                         start mid-line",
                        term.dimension
                    );
                    edge * s / vector_size
                } else {
                    edge * s
                });
                // A backward step wraps to its two's complement, so the sum subtracts it.
                let step = comptime!((step as isize * step_sign) as u32);
                terms.push(cut.coord(term.dimension).cast::<u32>().times(step));
                spans.push(comptime!(((edge - 1) * s) as u32).runtime());
            }
            // No line division: `Projection::validate` keeps the innermost dimension a static
            // identity.
            Scale::Dynamic { .. } => {
                let coefficient = map
                    .coefficients
                    .at(projection.dynamic_scale_index(pa, t).unwrap());
                terms.push(
                    cut.coord(term.dimension)
                        .cast::<u32>()
                        .times(comptime!(edge as u32).runtime())
                        .times(coefficient),
                );
                spans.push(comptime!((edge - 1) as u32).runtime().times(coefficient));
            }
        }
    }
    let advance = terms.sum(picks.clone());

    if !axis_map.is_rational() {
        let span = if !axis_map.has_dynamic_scale() {
            comptime!({
                let s = projection.span(pa, |a| cut.level.extent_in(&cut.space, a).get());
                (if lined { s / vector_size } else { s }) as u32
            })
            .runtime()
        } else {
            spans.sum(picks.clone()).plus(1)
        };
        (advance, 0u32, span)
    } else {
        // No `/ vector_size`: `Projection::validate` forces width `1` on a rational innermost
        // dimension.
        let numerator = advance.plus(map.residues.at(pa));
        let field = spans.sum(picks.clone());
        match axis_map.divisor() {
            Divisor::Static(d) => {
                let d = comptime!(d as u32);
                let residue = numerator.remainder(d);
                (
                    numerator.divided_by(d),
                    residue,
                    field.plus(residue).divided_by(d).plus(1),
                )
            }
            Divisor::Dynamic { .. } => {
                let d = map
                    .coefficients
                    .at(projection.dynamic_divisor_index(pa).unwrap());
                let residue = numerator.remainder(d);
                (
                    numerator.divided_by(d),
                    residue,
                    field.plus(residue).divided_by(d).plus(1),
                )
            }
        }
    }
}
