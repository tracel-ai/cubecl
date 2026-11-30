//! What a [`Memory`] is: its [`Backing`], its [`Store`], and how it may be touched ([`Access`]).

use cubecl::prelude::*;

use cubecl_std::tensor::{
    AsView, AsViewExpand, AsViewMut, AsViewMutExpand, ErasedTensor, View, ViewMut, WriteOnly,
    layout::{Coords1d, CoordsDyn},
};

use crate::*;

/// A lifetime-erased buffer, its fixed `layout`, and the window this tile looks at. The buffer
/// holds its element as data; what reads or writes it names the element ([`Store::buffer`]).
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct Memory {
    /// Which memory the bytes sit in.
    #[cube(comptime)]
    pub address: AddressSpace,
    /// What the bytes are and mean.
    pub store: Store,
    /// How a logical coordinate becomes a buffer offset; fixed at construction.
    pub layout: BufferLayout,
    /// The region of the physical buffer this tile covers; narrowed by [`at`](Tile::at).
    pub window: Window,
    /// How the tile's dimensions address the buffer's physical ones; fixed at construction.
    #[cube(comptime)]
    pub projection: Projection,
    /// The runtime half of [`projection`](Self::projection): its coefficients and window phase.
    pub map: RuntimeMap,
    /// The runtime constant terms of the projection, one signed value per dynamic-offset dimension.
    pub offsets: Coords<i32>,
    /// The window origin's line offset, accumulated across [`at`](Tile::at)s.
    pub window_start: u32,
    /// How this store may be touched; decided at construction.
    #[cube(comptime)]
    pub access: Access,
    /// What the plane's units are to these cells, stamped across [`at`](Tile::at)s.
    #[cube(comptime)]
    pub unit_share: UnitShare,
    /// What one instance holds of these cells; read by accumulators only.
    #[cube(comptime)]
    pub split_share: SplitShare,
    /// What the accumulation being lowered starts from ([`InitFrom`]).
    #[cube(comptime)]
    pub init_from: InitFrom,
    /// How a contraction into this window runs ([`Tile::accumulating`](crate::Tile::accumulating));
    /// `None` until stated.
    #[cube(comptime)]
    pub contraction: Option<WindowContraction>,
    /// Where this tile's cells sit in the buffer they were filled from; `Some` only for a gathered
    /// stage.
    pub source_window: ComptimeOption<SourceWindow>,
    /// The table these values index ([`Tile::lookup`](crate::Tile::lookup)); empty when none.
    pub codebook: Codebook,
    /// The table that places this window ([`Indexing`]); `None` for an operand read where its
    /// windows are cut.
    pub index: ComptimeOption<IndexTable>,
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
    /// How the buffer is stored: its stated storage tiles, finest first
    /// ([`TileSpec::stored_tiles`]); empty for a plain buffer and every stage. What one load of it
    /// covers follows from these and the width ([`Tile::vector_tile`]).
    #[cube(comptime)]
    stored_tiles: Vec<(Dimension, usize)>,
}

#[cube]
impl Memory {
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
    /// ([`VectorTile::width_along_slices`]).
    pub fn load_width(
        &self,
        #[comptime] space: &Space,
        #[comptime] length: usize,
        #[comptime] reader: &str,
    ) -> comptime_type!(usize) {
        let load = self.vector_tile(space);
        comptime!(load.width_along_slices(space.dimension_at(space.rank() - 1), length, reader))
    }

    /// How a contraction into this window runs, as stated with
    /// [`Tile::accumulating`](crate::Tile::accumulating). Refuses a window never stated.
    pub fn stated_contraction(&self) -> comptime_type!(WindowContraction) {
        comptime!(self.contraction.unwrap_or_else(|| panic!(
            "Tile::mma: a memory window contracts under the register block and semiring it is \
             stated with; state them with Tile::accumulating(block, semiring)"
        )))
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
                 address, it can only be read through its layout (Memory::read_view), so the \
                 slice-shaped paths (a dense run, a re-typed quant storage, a tensor-map load) \
                 are closed to it"
            ),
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

    /// Serves the buffer's values as sitting in it by `packing`.
    pub fn set_packing(&mut self, packing: Packing) {
        self.packing = packing;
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
    pub delivery: Delivery,
}

/// What a write to a store does to the cell it lands on; stated by the binding operand. `Replace`
/// is the writer's own cell, `Accumulate` adds atomically so writers need not know of each other,
/// `Exclusive` adds with a plain read and write, one writer at a cell at a time in the order its
/// [`Schedule`] sets.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Write {
    /// Replaces the cell.
    Replace,
    /// Adds into the cell, atomically: the writers' partials land in any order.
    Accumulate,
    /// Replaces the cell on its first writer's turn and adds into it, reading it and writing the
    /// sum back a line at a time, on every later one. One writer reaches a cell at a time, in the
    /// order the schedule sets, so the sum is the same bits from run to run.
    Exclusive(Schedule),
}

/// The order a destination's [`Exclusive`](Write::Exclusive) writers take their turns at a cell in.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Schedule {
    /// One writer at a time over the whole box, in the order of their runs, handed on through a
    /// counter: the cubes of a split taking turns at a [`Relay`](crate::launch::Relay)'s carry.
    Sequential,
    /// Every writer every round, each on its own chunk of the box: in round `r`, writer `w` takes
    /// chunk `(w + r) mod writers`, a cube barrier between rounds. The planes of one cube meeting
    /// in shared memory ([`SmemCyclicAccumulation`](crate::kind::SmemCyclicAccumulation)), where a
    /// barrier orders them.
    Cyclic,
}

impl Write {
    /// Refuse an accumulation `split` leaves in pieces unless this write adds them, a relay whose
    /// partials the planes of one cube write at once, which no turn across cubes serializes, and
    /// a `monoid` other than a sum into a destination that adds.
    pub(crate) fn admits(self, split: SplitShare, monoid: Monoid, site: &str) {
        match (self, monoid) {
            (Write::Accumulate | Write::Exclusive(_), Monoid::Prod | Monoid::Max | Monoid::Min) => {
                panic!(
                    "{site}: this destination adds ({self:?}), atomically or relayed, so a \
                 {monoid:?} accumulation into it would come out summed. Drain it into a \
                 replacing destination, combining the partials first where they are split."
                )
            }
            (Write::Accumulate | Write::Exclusive(_), Monoid::Sum) | (Write::Replace, _) => {}
        }
        match (split, self) {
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
                 cyclic rounds (`smem_cyclic_accumulation`)."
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

/// Boundary handling mode for out-of-bounds reads/writes, carried by `Window`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Boundary {
    /// Out-of-bounds reads return zero; writes are skipped.
    Zero,
    /// Out-of-bounds reads return the identity of the monoid that combines the operand, so a read
    /// past the problem's edge leaves the combined value unchanged; writes are skipped.
    Identity(Monoid),
    /// Out-of-bounds reads clamp to the edge cell; an operand bound so is never written.
    Clamp,
}

impl Boundary {
    /// The monoid whose identity a read past the edge returns, over an operand's per-axis
    /// `boundaries`: the one an [`Identity`](Boundary::Identity) names, or `None` where every
    /// edge reads zero or clamps.
    pub(crate) fn edge_identity(boundaries: &[Option<Boundary>]) -> Option<Monoid> {
        boundaries
            .iter()
            .flatten()
            .find_map(|boundary| match boundary {
                Boundary::Identity(monoid) => Some(*monoid),
                Boundary::Zero | Boundary::Clamp => None,
            })
    }

    /// Whether a position past the edge is masked (read as a fill, written nowhere), as `Zero` and
    /// `Identity` mask it, rather than clamped onto the edge cell.
    pub const fn masks(self) -> bool {
        !matches!(self, Boundary::Clamp)
    }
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

/// How an operand's buffer is stored: what a launched spec states.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Storage {
    /// Untiled storage: every window lies inside the one storage tile.
    Strided,
    /// Storage-tiled, and the window may span several tiles.
    /// The level is the one whose tile the storage tile is; `None` if no level's.
    Tiled(Option<usize>),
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

    /// A relay takes one cube at a time: the cubes of a split meet it in turns, and an atomic
    /// destination takes a split at either scope.
    #[test]
    fn a_relay_takes_a_split_across_cubes() {
        Write::Exclusive(Schedule::Sequential).admits(
            SplitShare::PartialAcrossCubes,
            Monoid::Sum,
            "test",
        );
        Write::Accumulate.admits(SplitShare::PartialAcrossCubes, Monoid::Sum, "test");
        Write::Accumulate.admits(SplitShare::PartialAcrossPlanes, Monoid::Sum, "test");
    }

    /// The planes of one cube write a cell at once, which no turn across cubes serializes.
    #[test]
    #[should_panic(expected = "split across the planes of one cube")]
    fn a_relay_refuses_a_split_across_planes() {
        Write::Exclusive(Schedule::Sequential).admits(
            SplitShare::PartialAcrossPlanes,
            Monoid::Sum,
            "test",
        );
    }

    /// A destination that adds sums whatever it is handed, so it takes only a sum.
    #[test]
    #[should_panic(expected = "would come out summed")]
    fn an_atomic_destination_refuses_a_max() {
        Write::Accumulate.admits(SplitShare::Whole, Monoid::Max, "test");
    }

    #[test]
    #[should_panic(expected = "would come out summed")]
    fn a_relay_refuses_a_max() {
        Write::Exclusive(Schedule::Sequential).admits(
            SplitShare::PartialAcrossCubes,
            Monoid::Max,
            "test",
        );
    }

    /// A replacing destination takes any monoid: each cell is its writer's own.
    #[test]
    fn a_replacing_destination_takes_any_monoid() {
        for monoid in [Monoid::Sum, Monoid::Prod, Monoid::Max, Monoid::Min] {
            Write::Replace.admits(SplitShare::Whole, monoid, "test");
        }
    }
}
