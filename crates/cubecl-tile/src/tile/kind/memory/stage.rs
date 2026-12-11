//! Shared-memory stages: the [`StageForm`] a stage takes and the `smem*` constructors.

use crate::tile::kind::memory::base::{Access, Overhang, WindowStorage};
use crate::tile::kind::memory::span::plane_span;
use cubecl::prelude::*;
use cubecl::zspace::SmallVec;

use crate::layout::compaction::base::Compaction;
use crate::layout::projection::axis_map::Composition;
use crate::layout::projection::base::Projection;
use crate::layout::projection::buffer_layout::BufferLayout;
use crate::layout::projection::runtime_map::RuntimeMap;
use crate::layout::row_arrangement::base::{LineBytes, RowArrangement, RowChunks};
use crate::layout::row_arrangement::stage_order::StageOrder;
use crate::operand::boundary::Boundary;
use crate::operand::copy_engine::CopyEngine;
use crate::operand::packing::Packing;
use crate::operand::storage::{Storage, Write};
use crate::space::base::{MAX_RANK, Space};
use crate::space::coords::Coords;
use crate::space::dimension::Dimension;
use crate::space::partition::compute_scope::ComputeScope;
use crate::space::partition::level::Level;
use crate::space::share::SplitShare;
use crate::stage::base::StageStorage;
use crate::tile::base::Tile;
use crate::tile::factor::Factor;
use crate::tile::kind::base::TileKind;
use crate::tile::kind::memory::base::{AddressSpace, Backing, Memory, Store};
use crate::tile::kind::memory::window::{SourceWindow, Window};
use crate::tile::kind::raw::{Raw, Slice};
use crate::tile::placement::Placement;

/// Who a shared-memory stage belongs to: the whole cube, or each of its planes. It decides how
/// many copies of the stage one cube holds, and which units fill each.
///
/// Read off the levels a walk sits under ([`Stages::smem`]), never stated: a walk below a level
/// that hands each plane a region of its own is that plane's, and so are the stages it fills.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum StageOwner {
    /// One stage for the cube, filled by the `fillers` planes it sets aside to fill its stages,
    /// or by every unit of it where it sets none aside.
    Cube { fillers: usize },
    /// One stage for each of the cube's `planes` planes, laid side by side in one allocation,
    /// each filled by its own plane's units and read by nobody else.
    Plane { planes: usize },
}

impl StageOwner {
    /// One stage for the cube, filled by every unit of it.
    pub const CUBE: Self = StageOwner::Cube { fillers: 0 };

    /// The owner of a stage run by `scope` in a cube of `planes` planes, `fillers` of which the
    /// walk sets aside to fill its stages.
    ///
    /// # Panics
    ///
    /// A unit's scope: a stage is filled cooperatively, and one unit has nobody to fill it with.
    pub fn new(scope: ComputeScope, planes: usize, fillers: usize) -> Self {
        match scope {
            ComputeScope::Cube => StageOwner::Cube { fillers },
            ComputeScope::Plane => StageOwner::Plane { planes },
            ComputeScope::PlaneGroup { .. } => panic!(
                "StageOwner: this walk hands each plane group a region of its own, and a stage \
                 is not yet laid out per plane group: stage it from the cube above the groups"
            ),
            ComputeScope::Unit => panic!(
                "StageOwner: this walk hands each unit a region of its own, and a stage is \
                 filled cooperatively: stage it from the plane or the cube above the units"
            ),
        }
    }

    /// The owner of a stage filled along a walk whose scope facts are `walk_scope`.
    pub fn of_walk(walk_scope: crate::space::walk::base::WalkScope) -> Self {
        Self::new(
            walk_scope.scope,
            walk_scope.plane_count,
            walk_scope.filler_count,
        )
    }

    /// Refuse a plane its own copy of a stage `form` describes: only a plain shared-memory stage of
    /// served values is laid out one copy per plane.
    pub fn refuse_for_a_plane(self, form: &str) {
        assert!(
            matches!(self, StageOwner::Cube { .. }),
            "Memory::stage: this walk hands each plane a stage of its own, which is laid out only \
             for a plain shared-memory stage of served values, and this one is {form}; stage the \
             operand plain, or walk it from the cube"
        );
    }

    /// The units that fill one copy of the stage, where the cube holds `cube_units` (`None` when
    /// unknown): all of them, the filling planes', or one plane's share. A share that is not a
    /// whole count is unknown, which a fill walks rolled.
    pub fn fill(self, cube_units: Option<usize>) -> Level {
        match self {
            StageOwner::Cube { fillers: 0 } => Level::copied_by(ComputeScope::Cube, cube_units),
            StageOwner::Cube { fillers: planes } => Level::copied_by_fillers(planes),
            StageOwner::Plane { planes } => {
                Level::copied_by(ComputeScope::Plane, plane_share(cube_units, planes))
            }
        }
    }
}

/// The units each of `planes` planes takes of a cube of `cube_units`, where that is a whole,
/// known count.
fn plane_share(cube_units: Option<usize>, planes: usize) -> Option<usize> {
    cube_units
        .filter(|units| units.is_multiple_of(planes))
        .map(|units| units / planes)
}

/// A shared-memory stage to allocate.
#[derive(Clone, Debug)]
pub struct SmemStage {
    /// The box the stage spans.
    pub space: Space,
    /// The cells each line of the stage holds.
    pub vector_size: usize,
    /// The storage the stage is laid out as.
    pub storage: StageStorage,
    /// The launch's units per cube, in units; `None` when unknown.
    pub units: Option<usize>,
    /// The least byte alignment of the stage's buffer, in bytes; `None` for the element's own.
    pub alignment: Option<usize>,
    /// Who holds the stage.
    pub owner: StageOwner,
}

impl SmemStage {
    /// The byte alignment a stage laid out for matrix loads starts on: the stated one, never below
    /// [`RowChunks::STAGE_ALIGNMENT_BYTES`].
    pub fn matrix_alignment_bytes(&self) -> usize {
        self.alignment
            .map_or(RowChunks::STAGE_ALIGNMENT_BYTES, |bytes| {
                bytes.max(RowChunks::STAGE_ALIGNMENT_BYTES)
            })
    }
}

/// `units` is the launch's cube size, `0` when unknown.
#[cube]
pub fn smem<T: Numeric>(
    #[comptime] space: &Space,
    #[comptime] vector_size: usize,
    #[comptime] storage: StageStorage,
    #[comptime] units: usize,
) -> Tile {
    let stage = comptime!(SmemStage {
        space: space.clone(),
        vector_size,
        storage,
        units: (units > 0).then_some(units),
        alignment: None,
        owner: StageOwner::CUBE,
    });
    Memory::smem_owned::<T>(&stage)
}

#[cube]
pub fn smem_owned<T: Numeric>(#[comptime] stage: &SmemStage) -> Tile {
    let stage = comptime!(SmemStage {
        alignment: Some(stage.matrix_alignment_bytes()),
        ..stage.clone()
    });
    let elem_bytes = T::size().comptime();
    let form = comptime!(StageForm::dense(
        &stage.space,
        stage.vector_size,
        stage.storage.clone(),
        LineBytes(stage.vector_size * elem_bytes)
    ));
    let map = RuntimeMap::integral(form.projection.physical_rank());
    smem_with_form::<T>(&stage, form, map, ComptimeOption::new_None())
}

#[cube]
pub fn smem_gathered<T: Numeric>(
    #[comptime] stage: &SmemStage,
    #[comptime] projection: Projection,
    map: &RuntimeMap,
    #[comptime] signed: bool,
    #[comptime] boundaries: SmallVec<[Option<Boundary>; MAX_RANK]>,
) -> Tile {
    let form = comptime!(StageForm::gathered(
        &stage.space,
        stage.vector_size,
        stage.storage.clone(),
        &projection
    ));
    let stage_map = RuntimeMap {
        coefficients: map.coefficients.clone(),
        residues: Coords::constant(comptime!(vec![0; form.projection.physical_rank()])),
        // A compacted stage reads no digits: `Compaction::new` refuses them.
        digit_starts: Coords::<u32>::new(),
        digit_radices: Coords::<u32>::new(),
    };
    let stage_map = if form.projection.is_rational() || form.projection.has_dynamic_scales() {
        stage_map.stored()
    } else {
        stage_map
    };
    let source =
        pending_source_window(form.steps.clone(), comptime!(signed), comptime!(boundaries));
    smem_with_form::<T>(stage, form, stage_map, ComptimeOption::new_Some(source))
}

/// The body every plain smem constructor shares, `stage` laid out as `form`; an alignment of `0`
/// is the element's own.
///
/// A stage each plane owns is one allocation of a copy per plane, the calling plane's copy
/// windowed out by its position on the launch's `y` ([`Partitioning::cube_dim`]), each copy
/// starting on the whole buffer's alignment.
#[cube]
fn smem_with_form<T: Numeric>(
    #[comptime] stage: &SmemStage,
    #[comptime] form: StageForm,
    map: RuntimeMap,
    source: ComptimeOption<SourceWindow>,
) -> Tile {
    let SmemStage {
        space,
        vector_size,
        units,
        alignment,
        owner,
        ..
    } = stage.clone();
    let size!(W) = vector_size;
    let cells = form.cells();
    let smem = match owner {
        StageOwner::Cube { .. } => shared_lines::<T, W>(cells, alignment),
        StageOwner::Plane { planes } => plane_copy::<T, W>(cells, vector_size, alignment, planes),
    };
    smem_over::<T, _, _>(
        &space,
        vector_size,
        owner.fill(units),
        &smem,
        comptime!(Packing::Plain),
        form,
        map,
        source,
    )
}

#[cube]
pub fn smem_packed<T: Numeric>(
    #[comptime] stage: &SmemStage,
    #[comptime] packing: Packing,
) -> Tile {
    let alignment = stage.matrix_alignment_bytes();
    let SmemStage {
        space,
        vector_size,
        storage,
        units,
        owner,
        ..
    } = stage.clone();
    let word_bytes = u32::size().comptime();
    let form = comptime!(StageForm::dense(
        &space,
        vector_size,
        storage,
        LineBytes(packing.physical(vector_size) * word_bytes)
    ));
    let size!(WP) = packing.physical(vector_size);
    let smem = Shared::<[Vector<u32, WP>]>::new_aligned_slice(form.cells(), alignment);
    let map = RuntimeMap::integral(form.projection.physical_rank());
    smem_over::<T, _, _>(
        &space,
        vector_size,
        owner.fill(units),
        &smem,
        comptime!(packing),
        form,
        map,
        ComptimeOption::new_None(),
    )
}

/// The body every smem constructor shares: scalar-erases `smem` and windows the whole buffer,
/// filled by the units `fill` names.
#[cube]
fn smem_over<T: Numeric, H: Numeric, S: CubePrimitive<Scalar = H>>(
    #[comptime] space: &Space,
    #[comptime] vector_size: usize,
    #[comptime] fill: Level,
    smem: &Shared<[S]>,
    #[comptime] packing: Packing,
    #[comptime] form: StageForm,
    map: RuntimeMap,
    source: ComptimeOption<SourceWindow>,
) -> Tile {
    // Held at the element it is declared at: `u32` words under a packing.
    let backing = Backing::new_Buffer(Raw::<Slice>::of::<H>(unsafe {
        smem.inner_ref()
            .downcast_unchecked::<H>()
            .as_boxed_unchecked()
    }));
    Memory::smem_backed::<T>(
        space,
        vector_size,
        fill,
        backing,
        packing,
        form,
        map,
        source,
        comptime!(Write::Replace),
        comptime!(Overhang::Never),
    )
}

#[cube]
pub fn local_owned<T: Numeric>(#[comptime] space: &Space) -> Tile {
    let elem_bytes = T::size().comptime();
    let form = comptime!(StageForm::dense(
        space,
        1,
        StageStorage::STRIDED,
        LineBytes(elem_bytes)
    ));
    let mut local = Array::<T>::new(comptime!(form.cells()));
    let backing = Backing::new_Buffer(Raw::<Slice>::of::<T>(unsafe {
        local
            .slice_mut(0usize, comptime!(form.cells()))
            .as_boxed_unchecked()
    }));
    let map = RuntimeMap::integral(form.projection.physical_rank());
    Memory::smem_backed::<T>(
        space,
        1usize,
        comptime!(Level::copied_by(ComputeScope::Unit, Some(1))),
        backing,
        comptime!(Packing::Plain),
        form,
        map,
        ComptimeOption::new_None(),
        comptime!(Write::Replace),
        comptime!(Overhang::Never),
    )
}

#[cube]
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
    let (physical_shape, physical_strides) = storage_layout(form.clone());
    let (origin, extent) = full_window(form.clone());
    // The bound is the buffer's extent: a region past it is one a masked write skips.
    let bound = extent.clone();
    let gmem_projection = form.positional.clone();
    Tile::from_parts(
        TileKind::new_Memory(Memory::new(
            comptime!(AddressSpace::Shared),
            Store::untiled(backing, vector_size, packing),
            BufferLayout {
                physical_shape,
                physical_strides,
                projection: gmem_projection,
                rows: form.rows,
                order: form.order,
                paging: ComptimeOption::new_None(),
            },
            // Empty: a list over the buffer's own axes would misalign one level down.
            Window::new(origin, extent, bound, false, comptime!(SmallVec::new())),
            form.projection,
            map,
            Coords::<i32>::new(),
            comptime!(Access {
                whole: true,
                overhang,
                write,
                copy: fill,
                storage: WindowStorage::Stored(Storage::Strided),
                // Read as a source, a stage is copied out by the units that read it.
                delivery: CopyEngine::Units,
            }),
            comptime!(SplitShare::Whole),
            source,
        )),
        Factor::none(),
        comptime!(Placement::new(space.clone(), 0usize, Vec::new())),
        elem_type_of::<T>(),
    )
}

#[cube]
pub fn landing<T: Numeric>(
    #[comptime] space: &Space,
    #[comptime] units: usize,
    #[comptime] planes: usize,
) -> (Tile, Shared<[T]>) {
    let cells = comptime!(
        (0..space.rank())
            .map(|p| space.extent_at(p))
            .product::<usize>()
    );
    let span = plane_span(PLANE_POS, cells, cells);
    let window = Shared::<[T]>::new_slice(cells * planes).map(|all| &all[span.start..span.end]);
    let elem_bytes = T::size().comptime();
    let form = comptime!(StageForm::dense(
        space,
        1,
        StageStorage::STRIDED,
        LineBytes(elem_bytes)
    ));
    let map = RuntimeMap::integral(form.projection.physical_rank());
    let tile = smem_over::<T, _, _>(
        space,
        1usize,
        comptime!(Level::copied_by_cube(units)),
        &window,
        comptime!(Packing::Plain),
        form,
        map,
        ComptimeOption::new_None(),
    );
    (tile, window)
}

/// An unfilled [`SourceWindow`] for a gathered stage; each [`fill_from`](Memory::fill_from)
/// writes its origin and bound.
#[cube]
fn pending_source_window(
    #[comptime] steps: SmallVec<[usize; MAX_RANK]>,
    #[comptime] signed: bool,
    #[comptime] boundaries: SmallVec<[Option<Boundary>; MAX_RANK]>,
) -> SourceWindow {
    let rank = steps.len();
    let mut origin = Coords::<i32>::new();
    let mut bound = Coords::<u32>::new();
    #[unroll]
    for _ in 0..rank {
        origin.push(0i32);
        bound.push(0u32);
    }
    SourceWindow {
        origin,
        bound,
        steps: comptime!(steps),
        signed: comptime!(signed),
        boundaries: comptime!(boundaries),
    }
}

/// A stage of `cells` lines in shared memory, aligned to `alignment` bytes (`None` the element's
/// own).
#[cube]
fn shared_lines<T: Numeric, W: Size>(
    #[comptime] cells: usize,
    #[comptime] alignment: Option<usize>,
) -> Shared<[Vector<T, W>]> {
    match alignment {
        Some(bytes) => Shared::<[Vector<T, W>]>::new_aligned_slice(cells, bytes),
        None => Shared::<[Vector<T, W>]>::new_slice(cells),
    }
}

/// The calling plane's copy of a stage of `cells` lines each of `planes` planes owns: one
/// allocation of a copy per plane, the copy windowed out by the plane's position on the launch's
/// `y`, each copy starting on the whole buffer's `alignment`.
#[cube]
fn plane_copy<T: Numeric, W: Size>(
    #[comptime] cells: usize,
    #[comptime] vector_size: usize,
    #[comptime] alignment: Option<usize>,
    #[comptime] planes: usize,
) -> Shared<[Vector<T, W>]> {
    let line_bytes = comptime!(vector_size * T::size().comptime());
    let copy = comptime!(aligned_cells(cells, line_bytes, alignment));
    let span = plane_span(UNIT_POS_Y, copy, cells);
    shared_lines::<T, W>(copy * planes, alignment).map(|all| &all[span.start..span.end])
}

/// The whole-buffer window of a stage: zero origin, its extents along the dimensions its buffer is
/// addressed by ([`window_extents`](StageForm::window_extents)).
#[cube]
#[allow(clippy::needless_range_loop)] // `#[unroll]` requires a range loop.
fn full_window(#[comptime] form: StageForm) -> (Coords<i32>, Coords<u32>) {
    let mut origin = Coords::<i32>::new();
    let mut extent = Coords::<u32>::new();
    let extents = form.window_extents();

    #[unroll]
    for p in 0..extents.len() {
        origin.push(0);
        extent.push(comptime!(extents[p] as u32).runtime());
    }

    (origin, extent)
}

/// The [`Compaction`] of a gathered source's map, which `dst` must be addressed by; `None` when
/// neither side gathers. Panics if `dst` is not that compaction's projection.
pub fn stage_compaction(
    src: &Projection,
    dst: &Projection,
    vector_size: usize,
    space: &Space,
) -> Option<Compaction> {
    // Direct in coordinate space means no gather, tiled buffers included.
    if src.is_direct() && dst.is_direct() {
        return None;
    }
    // A partition stages like a direct operand: nothing aliases.
    if src.composition() == Composition::Disjoint && dst.is_direct() {
        return None;
    }
    let compaction = Compaction::new(src, vector_size, |dimension| space.extent(dimension));
    assert!(
        compaction.projection() == dst,
        "stage_compaction: a gathered source fills the compacted stage of its own \
         projection, addressed by {:?}, but the destination is addressed by {dst:?}",
        compaction.projection()
    );
    Some(compaction)
}

/// A stage's buffer: its physical extents and the two mappings that address them.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct StageForm {
    /// Physical extents in lines, read by the axis's position.
    extents: Vec<usize>,
    /// The buffer's own per-position map.
    positional: Projection,
    /// How the staged tile's dimensions address those extents.
    projection: Projection,
    /// Per physical axis, what a stage coordinate is multiplied by to land on the source, read
    /// by the axis's position.
    steps: SmallVec<[usize; MAX_RANK]>,
    /// Where each line of a block row is kept.
    rows: RowArrangement,
    /// The order the buffer lays its axes down in.
    order: StageOrder,
    /// The physical axis laid innermost, which carries the buffer's rows and their padding: the
    /// last one in the source's order, the moved Dimension's finest one otherwise.
    innermost: usize,
}

impl StageForm {
    /// A dense copy of the logical tile, one `[grid…, block…]` split per `nesting` block.
    pub fn dense(
        space: &Space,
        vector_size: usize,
        stage: StageStorage,
        line: LineBytes,
    ) -> StageForm {
        let (extents, rows, blocks, innermost) =
            StageForm::dense_layout(space, vector_size, &stage, line);
        StageForm {
            extents,
            rows,
            order: stage.order(),
            innermost,
            positional: StageForm::positional(space.rank(), blocks + 1),
            // A dense stage addresses its own buffer directly, whatever its operand was gathered
            // through.
            projection: Projection::direct_over(space),
            steps: SmallVec::new(),
        }
    }

    /// Where each line of a block row is kept.
    pub fn rows(&self) -> &RowArrangement {
        &self.rows
    }

    /// The buffer's rank: how many physical axes its layout addresses.
    pub fn physical_rank(&self) -> usize {
        self.projection.physical_rank()
    }

    pub fn cells(&self) -> usize {
        self.pitched().iter().product()
    }

    /// Lines a dense stage over `space` holds, its rows' padding among them: the count of the
    /// form [`dense`](Self::dense) builds, without the projections it addresses its lines
    /// through, which a stage's size never reads.
    pub fn dense_cells(
        space: &Space,
        vector_size: usize,
        stage: &StageStorage,
        line: LineBytes,
    ) -> usize {
        let (extents, rows, _, innermost) =
            StageForm::dense_layout(space, vector_size, stage, line);
        StageForm::pitched_over(&extents, &rows, innermost)
            .iter()
            .product()
    }
}

impl StageForm {
    /// The compacted row-major window a gathered operand stages into ([`Compaction`]).
    fn gathered(
        space: &Space,
        vector_size: usize,
        stage: StageStorage,
        projection: &Projection,
    ) -> StageForm {
        assert!(
            matches!(
                stage,
                StageStorage::Strided {
                    order: StageOrder::AsSource
                }
            ),
            "StageForm: a gathered operand stages into a plain row-major window, but {stage:?} \
             storage was asked for"
        );
        let compaction =
            Compaction::new(projection, vector_size, |dimension| space.extent(dimension));
        let extents = compaction.line_extents(vector_size);
        StageForm {
            rows: RowArrangement::InOrder,
            order: StageOrder::AsSource,
            innermost: extents.len() - 1,
            positional: StageForm::positional(extents.len(), 1),
            projection: compaction.projection().clone(),
            steps: compaction.steps().iter().copied().collect(),
            extents,
        }
    }

    /// The extent in lines along each dimension the buffer is addressed by, a window's dimensions:
    /// what the physical extents carrying that dimension hold between them, so a buffer tiled into
    /// `[grid…, block…]` is still windowed one coordinate a dimension.
    fn window_extents(&self) -> Vec<usize> {
        (0..self.positional.coordinate_rank())
            .map(|c| {
                self.positional
                    .carriers(Dimension(c as u8))
                    .iter()
                    .map(|&p| self.extents[p])
                    .product()
            })
            .collect()
    }

    /// Strides over [`extents`](StageForm::extents) laid down in the buffer's order, the
    /// innermost axis last, rows pitched past their padding: row-major in the source's order.
    fn strides(&self) -> Vec<usize> {
        let pitched = self.pitched();
        let laid = StageForm::laid_order(pitched.len(), self.innermost);
        let mut strides = vec![0; pitched.len()];
        for (at, &axis) in laid.iter().enumerate() {
            strides[axis] = laid[at + 1..].iter().map(|&inner| pitched[inner]).product();
        }
        strides
    }

    /// [`extents`](StageForm::extents) with each row widened by its padding lines.
    fn pitched(&self) -> Vec<usize> {
        StageForm::pitched_over(&self.extents, &self.rows, self.innermost)
    }

    /// The physical axes of a buffer of `axes` from the outermost laid down to the innermost:
    /// in order, `innermost` moved last.
    fn laid_order(axes: usize, innermost: usize) -> Vec<usize> {
        (0..axes)
            .filter(|&axis| axis != innermost)
            .chain([innermost])
            .collect()
    }

    /// A dense stage's physical line extents and row arrangement over `space` held as `stage`,
    /// the count of storage blocks its grid nests, and the physical axis it lays innermost.
    ///
    /// # Panics
    ///
    /// - Where a stage in another order than the source's is served wider than one value a line.
    fn dense_layout(
        space: &Space,
        vector_size: usize,
        stage: &StageStorage,
        line: LineBytes,
    ) -> (Vec<usize>, RowArrangement, usize, usize) {
        let nesting = stage.nesting(space);
        let extents = StageForm::dense_extents(space, vector_size, nesting.as_slice());
        let innermost = StageForm::innermost_axis(space, vector_size, stage.order(), extents.len());
        // The rows run along the innermost laid axis, so the arrangement reads the extents in the
        // order they are laid down in.
        let laid: Vec<usize> = StageForm::laid_order(extents.len(), innermost)
            .into_iter()
            .map(|axis| extents[axis])
            .collect();
        let rows = StageForm::dense_rows(stage, &laid, line, space.rank());
        (extents, rows, nesting.iter().count(), innermost)
    }

    /// The physical axis of a stage of `axes` over `space`, its finest block's axes last, that
    /// `order` lays innermost.
    fn innermost_axis(space: &Space, vector_size: usize, order: StageOrder, axes: usize) -> usize {
        match order {
            StageOrder::AsSource => axes - 1,
            StageOrder::AlongRun { dimension, .. } => {
                StageForm::run_axis(space, vector_size, dimension, axes)
            }
        }
    }

    /// The physical axis of a stage of `axes` over `space` laid along a run of `dimension`: that
    /// dimension's axis in the finest block.
    fn run_axis(space: &Space, vector_size: usize, dimension: Dimension, axes: usize) -> usize {
        assert!(
            vector_size == 1,
            "StageForm: a stage laid along a run should hold one value a line, not {vector_size}"
        );
        axes - space.rank() + space.position(dimension)
    }

    /// How a dense stage held as `stage` lays its rows over its line `extents`, the last
    /// `block_axes` of them one block's.
    fn dense_rows(
        stage: &StageStorage,
        extents: &[usize],
        line: LineBytes,
        block_axes: usize,
    ) -> RowArrangement {
        match stage {
            StageStorage::Tiled { chunks, .. } => {
                RowArrangement::new(*chunks, extents, line, block_axes)
            }
            StageStorage::Strided { .. } | StageStorage::Lines { .. } => RowArrangement::InOrder,
        }
    }

    /// `extents` with each row along `innermost` widened by the padding lines `rows` lays after
    /// it.
    fn pitched_over(extents: &[usize], rows: &RowArrangement, innermost: usize) -> Vec<usize> {
        let mut pitched = extents.to_vec();
        if let Some(row) = pitched.get_mut(innermost) {
            *row += rows.padding();
        }
        pitched
    }

    /// A stage's buffer addressed by position: `rank` synthetic dimensions, each split into
    /// `pieces` axes.
    fn positional(rank: usize, pieces: usize) -> Projection {
        let dimensions: Vec<Dimension> = (0..rank).map(|p| Dimension(p as u8)).collect();
        let pieces = crate::layout::storage::partitioning::StatedStoragePartitioning::level_major(
            &dimensions,
            &vec![pieces; rank],
        );
        Projection::tiled(&dimensions, &pieces)
    }

    /// A dense stage's physical line extents: `[extents…]` or `[grid…, …, block…]`.
    fn dense_extents(space: &Space, vector_size: usize, nesting: &[Space]) -> Vec<usize> {
        let rank = space.rank();
        let mut extents = Vec::new();
        let mut outer = space;
        for block in nesting {
            for p in 0..rank {
                let (e, b) = (outer.extent_at(p), block.extent_at(p));
                assert!(
                    e.is_multiple_of(b),
                    "Memory::smem: a {b}-element storage block must divide the {e}-element block \
                     enclosing it on dimension {p}"
                );
                extents.push(e / b);
            }
            outer = block;
        }
        for p in 0..rank {
            extents.push(outer.extent_at(p));
        }
        // Rounded up: the last line's spare units are padding.
        let last = extents.len() - 1;
        extents[last] = extents[last].div_ceil(vector_size);
        extents
    }
}

/// A stage's physical shape and strides, in lines.
#[cube]
fn storage_layout(#[comptime] form: StageForm) -> (Coords<u32>, Coords<u32>) {
    let strides_c = form.strides();

    let mut shape = Coords::<u32>::new();
    let mut strides = Coords::<u32>::new();
    #[allow(clippy::needless_range_loop)]
    #[unroll]
    for p in 0..form.extents.len() {
        shape.push(comptime!(form.extents[p] as u32));
        strides.push(comptime!(strides_c[p] as u32));
    }

    (shape, strides)
}

/// Lines one plane's copy of a stage of `cells` lines, each `line_bytes` long, spans in a buffer
/// of one copy per plane: rounded up so the next copy starts on `alignment` bytes (`None` = the
/// element's own, which every line already keeps).
fn aligned_cells(cells: usize, line_bytes: usize, alignment: Option<usize>) -> usize {
    match alignment {
        Some(bytes) if bytes > line_bytes && bytes.is_multiple_of(line_bytes) => {
            cells.next_multiple_of(bytes / line_bytes)
        }
        _ => cells,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::projection::axis_map::PhysicalAxisMap;
    use crate::operand::decline::Decline;
    use crate::space::partition::levels::Levels;

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);
    const K: Dimension = Dimension(2);

    /// `16 -> 8 -> 4` on both dimensions: three distinct block shapes.
    fn space() -> (Space, Vec<Level>) {
        (
            Space::new(&[(M, 16), (N, 16)]),
            Levels::leaf(&[(M, 4), (N, 4)])
                .walk(&[(M, 2), (N, 2)])
                .walk_every(&[M, N])
                .build(),
        )
    }

    /// [`space`] plus an ungathered innermost dimension, cut to `8 x 8 x 4`.
    fn gathered_space() -> Space {
        Space::new(&[(M, 8), (N, 8), (K, 4)])
    }

    /// No nesting is the plain row-major buffer.
    #[test]
    fn flat_nesting_is_the_space_itself() {
        let (space, _) = space();
        assert_eq!(StageForm::dense_extents(&space, 1, &[]), vec![16, 16]);
        assert_eq!(StageForm::dense_extents(&space, 4, &[]), vec![16, 4]);
    }

    /// One block is the `[grid…, tile…]` split.
    #[test]
    fn one_block_splits_grid_and_tile() {
        let (space, levels) = space();
        assert_eq!(
            StageForm::dense_extents(&space, 1, &[space.leaf(&levels)]),
            vec![4, 4, 4, 4]
        );
    }

    /// Two nested blocks add a middle grid: `16 = 2 x (8 = 2 x (4))`.
    #[test]
    fn two_blocks_nest() {
        let (space, levels) = space();
        let nesting = [levels[0].child(&space), space.leaf(&levels)];
        let extents = StageForm::dense_extents(&space, 1, &nesting);
        assert_eq!(extents, vec![2, 2, 2, 2, 4, 4]);
        assert_eq!(extents.iter().product::<usize>(), space.cells());
    }

    /// A buffer's extents imply row-major strides.
    #[test]
    fn a_form_strides_row_major() {
        let (space, levels) = space();
        let form = StageForm::dense(&space, 4, StageStorage::STRIDED, LineBytes(16));
        assert_eq!(form.extents, vec![16, 4]);
        assert_eq!(form.strides(), vec![4, 1]);
        assert_eq!(form.cells(), space.cells() / 4);

        let tiled = StageForm::dense(
            &space,
            1,
            StageStorage::Tiled {
                block: space.leaf(&levels).extents().collect(),
                chunks: RowChunks::InOrder,
                order: StageOrder::AsSource,
            },
            LineBytes(4),
        );
        assert_eq!(tiled.extents, vec![4, 4, 4, 4]);
        assert_eq!(tiled.strides(), vec![64, 16, 4, 1]);
    }

    /// A stage's bytes are its lines, and a padded block's rows each a chunk longer: `16 × 16`
    /// `f16` values in 8-byte lines are 512 bytes, and 768 with 16 bytes after each of the 16 rows.
    #[test]
    fn a_stage_holds_its_lines_and_its_padding() {
        let (space, _) = space();
        assert_eq!(StageStorage::STRIDED.bytes(&space, 4, 16), 512);
        let padded = StageStorage::Tiled {
            block: space.extents().collect(),
            chunks: RowChunks::Padded,
            order: StageOrder::AsSource,
        };
        assert_eq!(padded.bytes(&space, 4, 16), 768);
    }

    /// A stage's size counts what the form it is laid out in holds, whatever the storage and the
    /// line: `dense_cells` is the count of `dense`'s form, without its projections.
    #[test]
    fn a_stage_counts_the_lines_of_its_form() {
        let (space, levels) = space();
        let storages = [
            StageStorage::STRIDED,
            StageStorage::Tiled {
                block: space.leaf(&levels).extents().collect(),
                chunks: RowChunks::InOrder,
                order: StageOrder::AsSource,
            },
            StageStorage::Tiled {
                block: space.leaf(&levels).extents().collect(),
                chunks: RowChunks::Swizzled,
                order: StageOrder::AsSource,
            },
            StageStorage::Tiled {
                block: space.leaf(&levels).extents().collect(),
                chunks: RowChunks::Padded,
                order: StageOrder::AsSource,
            },
            StageStorage::Tiled {
                block: space.extents().collect(),
                chunks: RowChunks::Padded,
                order: StageOrder::AsSource,
            },
        ];
        for storage in storages {
            for (vector_size, line) in [(1, 2), (2, 4), (4, 8), (8, 16)] {
                let line = LineBytes(line);
                assert_eq!(
                    StageForm::dense_cells(&space, vector_size, &storage, line),
                    StageForm::dense(&space, vector_size, storage.clone(), line).cells(),
                    "{storage:?} at {vector_size} values a line"
                );
            }
        }
    }

    /// A swizzled block keeps in-order extents and strides, swizzling only 16-byte lines.
    #[test]
    fn a_swizzled_block_is_laid_out_as_one_in_order() {
        let (space, levels) = space();
        let swizzled = |line_bytes| {
            let line = LineBytes(line_bytes);
            StageForm::dense(
                &space,
                1,
                StageStorage::Tiled {
                    block: space.leaf(&levels).extents().collect(),
                    chunks: RowChunks::Swizzled,
                    order: StageOrder::AsSource,
                },
                line,
            )
        };
        assert_eq!(swizzled(4).extents, vec![4, 4, 4, 4]);
        assert_eq!(swizzled(4).strides(), vec![64, 16, 4, 1]);
        assert_eq!(swizzled(4).rows, RowArrangement::InOrder);
        let RowArrangement::Swizzled(swizzle) = swizzled(16).rows else {
            panic!("rows of four 16-byte lines are swizzled")
        };
        assert_eq!((swizzle.row_axis(), swizzle.line_axis()), (2, 3));
    }

    /// One box lands a stage whose blocks stack whole rows, swizzled as the stage keeps them by
    /// the engine's span for the row's bytes; blocks splitting a row, or padded rows, it cannot.
    #[test]
    fn a_box_lands_a_stage_of_whole_rows_swizzled_by_their_span() {
        let tiled = |k_block, chunks| StageStorage::Tiled {
            block: vec![(M, 16), (K, k_block)],
            chunks,
            order: StageOrder::AsSource,
        };
        let stage = |k| Space::new(&[(M, 64), (K, k)]);
        let f16_bits = 16;
        for (k, mode) in [
            (16, TensorMapSwizzle::B32),
            (32, TensorMapSwizzle::B64),
            (64, TensorMapSwizzle::B128),
        ] {
            assert_eq!(
                tiled(k, RowChunks::Swizzled).tma_swizzle(&stage(k), 1, f16_bits),
                Ok(mode)
            );
        }
        assert_eq!(
            tiled(32, RowChunks::InOrder).tma_swizzle(&stage(32), 1, f16_bits),
            Ok(TensorMapSwizzle::None)
        );
        assert_eq!(
            StageStorage::STRIDED.tma_swizzle(&stage(32), 8, f16_bits),
            Ok(TensorMapSwizzle::None)
        );
        assert!(matches!(
            tiled(16, RowChunks::Swizzled).tma_swizzle(&stage(32), 1, f16_bits),
            Err(Decline::BoxSplitsStageBlocks { dimension: K, .. })
        ));
        assert!(matches!(
            tiled(32, RowChunks::Padded).tma_swizzle(&stage(32), 1, f16_bits),
            Err(Decline::RowsNoDescriptorLands { .. })
        ));
        assert!(matches!(
            tiled(128, RowChunks::Swizzled).tma_swizzle(&stage(128), 1, f16_bits),
            Err(Decline::RowsNoDescriptorLands { .. })
        ));
    }

    /// A swizzled box keys its rows off their place in the stage, so a block of rows the swizzle
    /// does not repeat over lands its later blocks under the wrong keys.
    #[test]
    fn a_swizzled_box_refuses_blocks_off_the_swizzles_period() {
        let storage = StageStorage::Tiled {
            block: vec![(M, 4), (K, 32)],
            chunks: RowChunks::Swizzled,
            order: StageOrder::AsSource,
        };
        assert_eq!(
            storage.tma_swizzle(&Space::new(&[(M, 64), (K, 32)]), 1, 16),
            Err(Decline::BoxSplitsStageBlocks {
                dimension: K,
                rows: 4,
                period: 8
            })
        );
    }

    /// A stage laid along its `k` lays that axis innermost, its rows of `k` pitched past their
    /// padding, the source's innermost axis a row apart.
    #[test]
    fn a_stage_laid_along_a_run_pads_and_strides_its_physical_rows() {
        let space = Space::new(&[(K, 16), (N, 16)]);
        let storage = StageStorage::Tiled {
            block: vec![(K, 16), (N, 16)],
            chunks: RowChunks::Padded,
            order: StageOrder::AlongRun {
                dimension: K,
                run: 8,
            },
        };
        let form = StageForm::dense(&space, 1, storage, LineBytes(2));
        // A row of 16 `f16` is 32 bytes, padded by one 16-byte chunk: eight values.
        assert_eq!(form.rows, RowArrangement::Padded { lines: 8 });
        assert_eq!(form.strides(), vec![1, 24]);
        assert_eq!(form.cells(), 16 * 24);
    }

    /// A padded block pitches its rows one chunk further apart.
    #[test]
    fn a_padded_block_pitches_its_rows_past_a_chunk() {
        let (space, levels) = space();
        let padded = StageForm::dense(
            &space,
            1,
            StageStorage::Tiled {
                block: space.leaf(&levels).extents().collect(),
                chunks: RowChunks::Padded,
                order: StageOrder::AsSource,
            },
            LineBytes(16),
        );
        assert_eq!(padded.extents, vec![4, 4, 4, 4]);
        assert_eq!(padded.rows, RowArrangement::Padded { lines: 1 });
        assert_eq!(padded.strides(), vec![80, 20, 5, 1]);
        assert_eq!(padded.cells(), 320);
    }

    /// A gathered stage is the compacted window, not the logical tile.
    #[test]
    fn a_gathered_form_is_the_compacted_window() {
        let space = gathered_space();
        let projection = Projection::new(
            &[M, N, K],
            &[
                PhysicalAxisMap::affine(&[(M, 1), (N, 1)]),
                PhysicalAxisMap::of(K),
            ],
        );
        let form = StageForm::gathered(&space, 1, StageStorage::STRIDED, &projection);
        // 8 x 8 logical cells over 1 + 7 + 7 physical ones, times 4 of `K`.
        assert_eq!(form.extents, vec![15, 4]);
        assert_eq!(form.cells(), 60);
        assert_eq!(form.projection, projection);
        assert!(form.positional.is_direct());
    }

    /// A gathered operand's stage refuses tiled storage.
    #[test]
    #[should_panic(expected = "plain row-major window")]
    fn a_gathered_form_refuses_tiled_storage() {
        let space = gathered_space();
        let projection = Projection::new(
            &[M, N, K],
            &[
                PhysicalAxisMap::affine(&[(M, 1), (N, 1)]),
                PhysicalAxisMap::of(K),
            ],
        );
        StageForm::gathered(
            &space,
            1,
            StageStorage::Tiled {
                block: vec![(M, 4), (N, 4), (K, 4)],
                chunks: RowChunks::InOrder,
                order: StageOrder::AsSource,
            },
            &projection,
        );
    }

    /// A block must divide the one enclosing it.
    #[test]
    #[should_panic(expected = "must divide")]
    fn a_block_must_divide_its_enclosing_block() {
        let (space, levels) = space();
        // Reversed: the coarse block sits inside the fine one.
        StageForm::dense_extents(&space, 1, &[space.leaf(&levels), levels[0].child(&space)]);
    }

    /// A `Tiled` stage groups the stated block, unless the space already is it.
    #[test]
    fn the_nesting_follows_the_layout() {
        let (space, levels) = space();
        let tiled = StageStorage::Tiled {
            block: space.leaf(&levels).extents().collect(),
            chunks: RowChunks::InOrder,
            order: StageOrder::AsSource,
        };
        assert_eq!(tiled.nesting(&space), Some(space.leaf(&levels)));
        assert_eq!(StageStorage::STRIDED.nesting(&space), None);
        assert_eq!(tiled.nesting(&space.leaf(&levels)), None);
    }

    /// A plane fills its own copy with its share of the cube's units, and a share that is not a
    /// whole count is read as unknown rather than rounded.
    #[test]
    fn a_plane_fills_with_its_share_of_the_units() {
        let plane = StageOwner::Plane { planes: 4 };
        assert_eq!(
            plane.fill(Some(128)),
            Level::copied_by(ComputeScope::Plane, Some(32))
        );
        assert_eq!(
            plane.fill(None),
            Level::copied_by(ComputeScope::Plane, None)
        );
        assert_eq!(
            plane.fill(Some(130)),
            Level::copied_by(ComputeScope::Plane, None)
        );
        assert_eq!(
            StageOwner::CUBE.fill(Some(128)),
            Level::copied_by(ComputeScope::Cube, Some(128))
        );
    }

    /// A cube's stage under planes set aside is filled by their units alone, the planes at the
    /// end of the cube, so the planes contracting never take a share of its fill.
    #[test]
    fn a_cube_setting_planes_aside_fills_with_their_units() {
        let fill = StageOwner::Cube { fillers: 1 }.fill(Some(160));
        assert_eq!(fill, Level::copied_by_fillers(1));
        assert_eq!(fill.copied_units().1, None);
    }

    /// Every plane's copy starts on the buffer's alignment: a copy of lines shorter than it is
    /// rounded up to whole alignments, and a line already as long keeps its count.
    #[test]
    fn every_planes_copy_starts_aligned() {
        assert_eq!(aligned_cells(5, 4, Some(16)), 8);
        assert_eq!(aligned_cells(8, 4, Some(16)), 8);
        assert_eq!(aligned_cells(5, 16, Some(16)), 5);
        assert_eq!(aligned_cells(5, 32, Some(16)), 5);
        assert_eq!(aligned_cells(5, 4, None), 5);
    }
}
