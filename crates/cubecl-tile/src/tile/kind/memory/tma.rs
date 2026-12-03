//! The TMA backing store ([`TmaData`]): a tensor-map source bulk-copied into shared memory.

use cubecl::{prelude::barrier::Barrier, prelude::*};

use cubecl_std::tensor::{
    ViewMut, ViewMutExpand, VirtualViewMutExpand,
    layout::{CoordsDyn, VirtualLayout},
};

use crate::*;

/// A TMA tensor-map source: the launch-built tensor map and where a position lands in it, the
/// current box origin and the logical bound.
///
/// A packed source is moved as the words it is stored in, so the stage it lands in holds them
/// ([`packing`](Self::packing)); the scales it rides under are ones a stage keeps beside the words,
/// since the engine lands bytes as they lie and decodes nothing.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct TmaData {
    /// The tensor map, at the element it holds.
    map: Raw<TiledMap>,
    /// Where a position in the operand's space lands in the map.
    layout: VirtualLayout<CoordsDyn, Sequence<i32>>,
    /// Where the box starts in the map, one coordinate per dimension, read by position.
    pos: CoordsDyn,
    /// The operand's logical extent, one per dimension, read by position.
    bound: CoordsDyn,
    /// The launch's cube size, `0` when unknown ([`TileSpec::units`](crate::TileSpec)).
    #[cube(comptime)]
    units: usize,
    /// How the values sit in the cells the descriptor moves.
    #[cube(comptime)]
    packing: Packing,
    /// The instructions of the device the cells are read on, which a stage it fills takes.
    #[cube(comptime)]
    instructions: DecodeInstructions,
    /// The cells a line of a stage it fills holds ([`TileTensorLaunch::served_wide`]).
    #[cube(comptime)]
    width: usize,
    /// How the operand's dimensions lie in what the descriptor moves: direct, or a gather's,
    /// whose stage is the compacted window it reads
    /// ([`TileTensorLaunch::tensor_map_with_coordinates_through`]).
    #[cube(comptime)]
    projection: Projection,
    /// Whether a box may be stored into the map: one served from a `TileTensor` taken by `&` is
    /// read-only ([`READ_ONLY`]).
    #[cube(comptime)]
    writable: bool,
}

#[cube]
impl TmaData {
    /// Wrap a TMA tensor `map`, `layout` landing a position in it, as a `TmaGmem` tile payload of
    /// the operand `spec` states, positioned at the origin.
    pub fn from_tensor_map<T: Numeric>(
        map: TensorMap<T, Tiled>,
        layout: VirtualLayout<CoordsDyn, Sequence<i32>>,
        #[comptime] rank: usize,
        #[comptime] spec: &TileSpec,
        #[comptime] width: usize,
        #[comptime] writable: bool,
    ) -> TmaData {
        let bound = layout.shape();
        let mut pos = CoordsDyn::new();
        #[unroll]
        for _ in 0..rank {
            pos.push(0u32);
        }
        TmaData {
            map: Raw::<TiledMap>::of::<T>(map),
            layout,
            pos,
            bound,
            units: spec.units(),
            packing: spec.packing(),
            instructions: spec.decode_instructions(),
            width,
            projection: spec.projection().clone(),
            writable,
        }
    }

    /// The logical bound of the operand, one extent a dimension.
    pub fn bound(&self) -> &CoordsDyn {
        &self.bound
    }

    /// The launch's cube size, `0` when unknown.
    pub fn units(&self) -> comptime_type!(usize) {
        comptime!(self.units)
    }

    /// How the values sit in the cells the descriptor moves.
    pub fn packing(&self) -> comptime_type!(Packing) {
        comptime!(self.packing)
    }

    /// The instructions of the device the cells are read on.
    pub fn decode_instructions(&self) -> comptime_type!(DecodeInstructions) {
        comptime!(self.instructions)
    }

    /// The cells a line of a stage it fills holds.
    pub fn width(&self) -> comptime_type!(usize) {
        comptime!(self.width)
    }

    /// How the operand's dimensions lie in what the descriptor moves.
    pub fn projection(&self) -> comptime_type!(Projection) {
        comptime!(self.projection.clone())
    }

    /// Issue the `tensor_map_load` into `dst` on `barrier` without arriving or waiting; who issues
    /// it, and when, is the TMA engine's ([`issue_box`](crate::stage::issue_box)).
    pub fn stage_into<T: Numeric>(&self, dst: &mut Memory, barrier: &Shared<Barrier>) {
        // A box lands its rows dense, swizzled by the descriptor where the stage keeps them
        // swizzled; the launch built the descriptor off the same answer
        // (`StageStorage::tma_swizzle`).
        comptime!(
            dst.layout()
                .rows
                .tma_swizzle()
                .unwrap_or_else(|why| panic!("TmaData::stage_into: a TMA box cannot land {why}"))
        );
        // A packed stage holds the words the box moves, which the descriptor names at `T`.
        match comptime!(dst.store().packing()) {
            Packing::Plain | Packing::Words { .. } => self.view::<T>().tensor_map_load(
                barrier,
                dst.store_mut().buffer_mut::<T>(),
                self.pos.clone(),
            ),
            Packing::Packed { .. } => self.load_words::<T>(dst, barrier),
        }
    }

    /// Bulk-copy shared-memory `src` out to this box, once every unit of the cube has written its
    /// share of `src`: every unit fences its writes into the async proxy the engine reads through
    /// and meets the others on a cube barrier, then one unit issues the store and waits until the
    /// engine has read `src`, and the cube meets again, so no unit writes `src` before the engine
    /// is done with it. What lies past the tensor is not written: the descriptor clips the box.
    pub fn store_from<T: Numeric>(&self, src: &Memory) {
        comptime!(assert!(self.writable, "TmaData::store_from: {READ_ONLY}"));
        comptime!(assert!(
            src.address() == AddressSpace::Shared,
            "TmaData::store_from: a tensor map bulk-copies out of shared memory only"
        ));
        comptime!(
            src.layout()
                .rows
                .assert_in_order("TmaData::store_from", "a descriptor stores a box dense")
        );
        sync_async_proxy_shared();
        sync_cube();
        if UNIT_POS == 0 {
            self.store_box::<T>(src);
        }
        sync_cube();
    }

    /// Window down to `step`: advance the global box origin by each dimension's tile offset.
    // The layout is `Copy`, but its expand is an `Arc` that the expansion moves: clone it.
    #[allow(clippy::clone_on_copy)]
    pub fn at(&self, step: &Step, #[comptime] space: &Space) -> TmaData {
        let mut pos = CoordsDyn::new();

        #[unroll]
        for p in 0..space.rank() {
            let dimension = space.dimension_at(p);
            match comptime!(step.level.tile(dimension)) {
                Some(tile) => pos.push(self.pos[p] + (step.coord(dimension) * tile) as u32),
                None => pos.push(self.pos[p]),
            }
        }

        TmaData {
            map: self.map.clone(),
            layout: self.layout.clone(),
            pos,
            bound: self.bound.clone(),
            units: self.units,
            packing: self.packing,
            instructions: self.instructions,
            width: self.width,
            projection: comptime!(self.projection.clone()),
            writable: self.writable,
        }
    }
}

#[cube]
impl TmaData {
    /// Issue the store of `src` into this box and wait until the engine has read it.
    fn store_box<T: Numeric>(&self, src: &Memory) {
        // As `stage_into`: a packed stage holds words the descriptor names at `T`.
        match comptime!(src.store().packing()) {
            Packing::Plain | Packing::Words { .. } => self
                .view::<T>()
                .tensor_map_store(src.store().buffer::<T>(), self.pos.clone())
                .wait(),
            Packing::Packed { .. } => self.store_words::<T>(src),
        }
    }

    /// Issue the load of the words a packed `dst` holds, named at `T` by the descriptor.
    fn load_words<T: Numeric>(&self, dst: &mut Memory, barrier: &Shared<Barrier>) {
        let words = unsafe {
            dst.store_mut()
                .buffer_mut::<u32>()
                .downcast_mut_unchecked::<T>()
        };
        self.view::<T>()
            .tensor_map_load(barrier, words, self.pos.clone())
    }

    /// Issue the store of the words a packed `src` holds, named at `T` by the descriptor, and
    /// wait until the engine has read them.
    fn store_words<T: Numeric>(&self, src: &Memory) {
        let words = unsafe { src.store().buffer::<u32>().downcast_unchecked::<T>() };
        self.view::<T>()
            .tensor_map_store(words, self.pos.clone())
            .wait()
    }
}

#[cube]
impl TmaData {
    /// The view a box is moved through, the map named at `T`, the element it holds.
    fn view<T: Numeric>(&self) -> ViewMut<'static, T, CoordsDyn> {
        intrinsic!(|scope| {
            let map = *self.map.__expand_at_method::<T>(scope);
            let view =
                VirtualViewMutExpand::<T, CoordsDyn, Sequence<i32>, TensorMap<T, Tiled>>::new(
                    map,
                    self.layout.clone(),
                );
            ViewMutExpand::new(scope, view)
        })
    }
}

impl TmaDataExpand {
    /// The launch's cube size, readable as the kernel expands.
    pub fn units(&self) -> usize {
        self.units
    }

    /// How the values sit in the cells the descriptor moves, readable as the kernel expands.
    pub fn packing(&self) -> Packing {
        self.packing
    }

    /// The instructions of the device the cells are read on, readable as the kernel expands.
    pub fn decode_instructions(&self) -> DecodeInstructions {
        self.instructions
    }

    /// The cells a line of a stage it fills holds, readable as the kernel expands.
    pub fn width(&self) -> usize {
        self.width
    }

    /// How the operand's dimensions lie in what the descriptor moves, readable as the kernel
    /// expands.
    pub fn projection(&self) -> &Projection {
        &self.projection
    }
}
