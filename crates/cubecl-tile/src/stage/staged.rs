//! Allocating the tile an operand is staged into, and filling a stage from a procedural source.

use crate::algebra::constant::{Integer, IntegerExpand};
use crate::tile::kind::base::TileKindExpand;
use cubecl::prelude::*;

use crate::layout::projection::base::Projection;
use crate::layout::row_arrangement::base::RowChunks;
use crate::operand::copy_engine::CopyEngine;
use crate::operand::packing::Packing;
use crate::space::base::Space;
use crate::space::dimension::Dimension;
use crate::space::partition::level::Level;
use crate::space::walk::base::Walk;
use crate::stage::base::{FactorStage, StageSource, StageStorage, UnitRead};
use crate::stage::pipeline::payload::base::StageRequest;
use crate::tile::base::Tile;
use crate::tile::factor::Factor;
use crate::tile::kind::base::TileKind;
use crate::tile::kind::memory::base::Memory;
use crate::tile::kind::memory::stage::{SmemStage, StageOwner};
use crate::tile::kind::plane::lines::Lines;
use crate::tile::kind::procedural::kind::Procedural;
use crate::tile::placement::Placement;

/// What a stage of an operand holds, and so how its fill lands it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum StageElement {
    /// The values the operand serves, which are what it stores: copied as they lie.
    Served,
    /// The values the operand serves, decoded by the fill: from scales, a codebook, packed fields
    /// as wide as their word, which take the same shared memory staged either way, or narrower
    /// ones for a reader that names the element it decodes them into.
    Decoded,
    /// The stored form, words of several packed fields: copied as they lie.
    Stored,
}

impl StageElement {
    /// Whether the stage holds the values the operand serves, rather than its words.
    pub fn holds_values(self) -> bool {
        self != Self::Stored
    }
}

#[cube]
pub fn fill_procedural<T: Numeric>(this: &mut Memory, src: &Procedural, #[comptime] space: &Space) {
    comptime!(assert!(
        this.store().packing().as_stored()
            && this.projection().is_direct()
            && this.store().vector_size() == 1,
        "Memory::fill_procedural: procedural sources require a plain, direct scalar destination"
    ));
    // Runtime window, so a Dynamic extent witnessed by another operand still works.
    let shape = this.window().extent.clone();
    let fill = comptime!(this.access().copy.clone());
    let mut dst = this.flat_mut::<T, Const<1>>();
    let total = dst.shape();
    for line in Walk::copy(&fill, total) {
        let i = line.copied_line();
        let pos = shape.unravel(i.cast::<u32>());
        // TODO: masked cells use Procedural's zero fallback, not the reduction's identity.
        dst.write(i, Vector::cast_from(src.read_masked::<T>(&pos, space)));
    }
}

#[cube]
pub fn stage<S: Numeric>(
    operand: &Tile,
    #[comptime] level: &Level,
    #[comptime] request: StageRequest,
    #[comptime] owner: StageOwner,
) -> Tile {
    match request.storage.clone() {
        // The plane holds the units at the depth of one region of `level`.
        StageStorage::Lines { read } => stage_in_units::<S>(operand, level, read, owner),
        _ => stage_memory::<S>(operand, level, request, owner),
    }
}

/// [`stage`](Memory::stage) in the plane's units, read as `read`.
#[cube]
fn stage_in_units<S: Numeric>(
    operand: &Tile,
    #[comptime] level: &Level,
    #[comptime] read: UnitRead,
    #[comptime] owner: StageOwner,
) -> Tile {
    owner.refuse_for_a_plane("held in the plane's units");
    Tile::from_parts(
        TileKind::new_Lines(Lines::new(operand, level, comptime!(read))),
        Factor::none(),
        comptime!(Placement::new(
            level.child(&operand.placement().space),
            operand.placement().depth + 1,
            operand.placement().levels.clone()
        )),
        elem_type_of::<S>(),
    )
}

/// [`stage`](Memory::stage) in shared memory.
#[cube]
fn stage_memory<S: Numeric>(
    operand: &Tile,
    #[comptime] level: &Level,
    #[comptime] request: StageRequest,
    #[comptime] owner: StageOwner,
) -> Tile {
    let element = operand.stage_element_for(request.decoded);
    let decodes = comptime!(element == StageElement::Decoded);
    let packing = operand.packing();
    let space = comptime!(level.child(&operand.placement().space));
    let factor = factor_stage::<S>(operand, &space, request.width, element, request.contracted);
    let target = comptime::target_properties().comptime();
    let ordered = comptime!(StageRequest {
        storage: request.storage.ordered_for_fragments(&factor, &target.mma),
        ..request.clone()
    });
    let stage = stage_memory_as_served::<S>(operand, level, ordered, owner, element, decodes);
    // Words are served as stored, so their stage holds them as they lie, still words.
    match comptime!(packing) {
        Packing::Words { .. } => stage.served_as(packing),
        Packing::Plain | Packing::Packed { .. } => stage,
    }
}

/// The facts of `operand`'s stage over `space` that the order its fragments read it in is
/// decided by, holding `element` and served `width` wide where stated, `contracted` the
/// Dimension its caller states a contraction sums it along.
#[cube]
fn factor_stage<S: Numeric>(
    operand: &Tile,
    #[comptime] space: &Space,
    #[comptime] width: Option<usize>,
    #[comptime] element: StageElement,
    #[comptime] contracted: Option<Dimension>,
) -> comptime_type!(FactorStage) {
    let packing = operand.packing();
    let quantized = operand.quantized();
    let memory = operand.is_memory();
    let projection = operand.projection();
    let delivery = operand.delivery();
    let source_width = operand.vector_size();
    let elem = elem_type_of::<S>();
    comptime!(FactorStage {
        space: space.clone(),
        contracted,
        elem_bits: elem.size_bits(),
        vector_value_count: source_width,
        delivery,
        source: StageSource {
            served: element == StageElement::Served,
            plain: packing == Packing::Plain && !quantized,
            own_width: width.is_none(),
            memory,
            direct: projection.is_direct(),
        },
    })
}

/// [`stage_memory`](Memory::stage_memory) before a stage of words is read as words, `request`
/// laid out in the order its fragments read it.
#[cube]
fn stage_memory_as_served<S: Numeric>(
    operand: &Tile,
    #[comptime] level: &Level,
    #[comptime] request: StageRequest,
    #[comptime] owner: StageOwner,
    #[comptime] element: StageElement,
    #[comptime] decodes: bool,
) -> Tile {
    match element {
        StageElement::Served | StageElement::Decoded => {
            stage_values::<S>(operand, level, request, owner, decodes)
        }
        StageElement::Stored => smem_stored::<S>(operand, level, request.storage, owner),
    }
}

/// [`stage_memory_as_served`](Memory::stage_memory_as_served) of a stage holding the values
/// the operand serves, decoded by its fill where `decodes`.
#[cube]
fn stage_values<S: Numeric>(
    operand: &Tile,
    #[comptime] level: &Level,
    #[comptime] request: StageRequest,
    #[comptime] owner: StageOwner,
    #[comptime] decodes: bool,
) -> Tile {
    let StageRequest { storage, width, .. } = request;
    let space = comptime!(level.child(&operand.placement().space));
    let projection = operand.projection();
    let units = operand.units();
    let source_width = operand.vector_size();
    let elem_bytes = stage_elem_bytes::<S>();
    let vector_size = comptime!(match width {
        Some(width) => padded_vector_size(source_width, width),
        None => unpadded_vector_size(
            &space,
            operand.placement().below_level(level),
            source_width,
            &storage,
            elem_bytes,
            decodes,
        ),
    });
    // A TMA-filled stage's buffer must be TMA-aligned, a gathered one's too: a box of
    // words a gather reads lands as the compacted window the gather stages.
    let delivery = operand.delivery();
    let alignment = comptime!(delivery.engine().stage_alignment);
    // A decoded stage is dense over the values' dimensions whatever the source's map,
    // and so is a tiled one, which an instruction reads as one matrix.
    let tiled = comptime!(matches!(storage, StageStorage::Tiled { .. }));
    let stage = comptime!(SmemStage {
        space,
        vector_size,
        storage,
        units: (units > 0).then_some(units),
        alignment: (alignment > 0).then_some(alignment),
        owner,
    });
    if comptime!(projection.is_direct() || decodes || tiled) {
        Memory::smem_owned::<S>(&stage)
    } else {
        stage_gathered::<S>(operand, &stage, projection)
    }
}

/// [`stage_values`](Memory::stage_values) of an operand whose projection gathers its cells.
#[cube]
fn stage_gathered<S: Numeric>(
    operand: &Tile,
    #[comptime] stage: &SmemStage,
    #[comptime] projection: Projection,
) -> Tile {
    stage.owner.refuse_for_a_plane("gathered");
    Memory::smem_gathered::<S>(
        stage,
        projection,
        &operand.runtime_map(),
        operand.window_signed(),
        operand.window_boundaries(),
    )
}

/// [`stage`](Memory::stage) in the element the operand is stored in, for the cube `owner`
/// names, whose units fill it.
#[cube]
fn smem_stored<S: Numeric>(
    operand: &Tile,
    #[comptime] level: &Level,
    #[comptime] storage: StageStorage,
    #[comptime] owner: StageOwner,
) -> Tile {
    owner.refuse_for_a_plane("kept in its stored form");
    let space = comptime!(level.child(&operand.placement().space));
    let vector_size = operand.vector_size();
    let units = operand.units();
    // A box lands where the descriptor's swizzle span starts.
    let (packing, alignment) = match &operand.kind() {
        TileKind::Memory(g) => comptime!((g.store().packing(), None)),
        TileKind::TmaGmem(t) => comptime!((t.packing(), Some(CopyEngine::TMA_STAGE_ALIGNMENT))),
        TileKind::PlaneTile(_) | TileKind::PlanePartition(_) => {
            panic!("Memory::smem_stored: a fragment is not a stage source")
        }
        TileKind::Procedural(_) | TileKind::Lines(_) => {
            panic!(
                "Memory::smem_stored: a procedural tile and the plane's units are not a stage source"
            )
        }
    };
    let stage = comptime!(SmemStage {
        space,
        vector_size,
        storage,
        units: (units > 0).then_some(units),
        alignment,
        owner,
    });
    match comptime!(packing) {
        Packing::Plain | Packing::Words { .. } => {
            // The values the bulk engine lands come packed; a plain stored stage keeps the
            // copy's alignment.
            let copied = comptime!(SmemStage {
                alignment: None,
                ..stage.clone()
            });
            Memory::smem_owned::<S>(&copied)
        }
        packing => Memory::smem_packed::<S>(&stage, packing),
    }
}

/// The values one line of a padded stage holds, `width`, its operand served `source_width` wide.
fn padded_vector_size(source_width: usize, width: usize) -> usize {
    assert!(
        source_width == 1,
        "Memory::stage: a padded stage assembles its lines from scalar \
         source cells, so the operand it pads must be unvectorized (it is \
         served {source_width} wide)"
    );
    assert!(
        width > 1,
        "Memory::stage: a padded stage width must widen the operand's own \
         1-wide lines (got {width})"
    );
    width
}

/// The size in bytes of `S`.
#[allow(clippy::extra_unused_type_parameters)] // Read by the expansion.
#[cube]
fn stage_elem_bytes<S: Numeric>() -> comptime_type!(usize) {
    intrinsic!(|scope| S::elem_type(scope).size())
}

/// The line width of a stage over `space` at no width of its own, from `source_width`-wide
/// source lines, laid in `storage`, holding `elem_bytes`-byte elements, its fill decoding where
/// `decodes`.
fn unpadded_vector_size(
    space: &Space,
    below: &[Level],
    source_width: usize,
    storage: &StageStorage,
    elem_bytes: usize,
    decodes: bool,
) -> usize {
    // A decoding fill writes the stage value by value, so its lines need only divide the
    // source's loads: as wide as every region below the stage cuts whole along its innermost
    // dimension (and at most one swizzle chunk where the stage swizzles its rows), or a step
    // would start mid-line. A stage laid along a run holds one value a line, of every source
    // line's.
    if decodes {
        decoded_vector_size(space, below, source_width, storage, elem_bytes)
    } else {
        storage.order().line_width(source_width)
    }
}

/// The values one line of a decoded stage over `space` holds, its operand served `source_width`
/// wide and cut by `below`, the levels under the stage: as wide as every region they cut whole
/// along its innermost dimension, narrowed to a swizzle chunk where `storage` swizzles rows.
fn decoded_vector_size(
    space: &Space,
    below: &[Level],
    source_width: usize,
    storage: &StageStorage,
    elem_bytes: usize,
) -> usize {
    let innermost = space.dimension_at(space.rank() - 1);
    let leaf_run = space.leaf(below).shape().whole_run(innermost, source_width);
    match storage {
        StageStorage::Tiled {
            chunks: RowChunks::Swizzled,
            ..
        } => {
            let chunk = (RowChunks::CHUNK_BYTES / elem_bytes).max(1);
            gcd(leaf_run, chunk)
        }
        StageStorage::Tiled { .. }
        | StageStorage::Strided { .. }
        | StageStorage::Lines { .. } => leaf_run,
    }
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[cfg(test)]
mod tests {
    use crate::space::base::Space;
    use crate::space::dimension::Dimension;
    use crate::stage::base::{FactorStage, StageStorage};
    use crate::test_scope::test_scope;
    use crate::tile::base::Tile;

    use super::StageElement;

    const M: Dimension = Dimension(0);
    const K: Dimension = Dimension(1);

    /// The facts the Lowering decides the order of a plain `[m, k]` `f32` operand's stage by,
    /// its caller stating `contracted` and the stage served `width` wide where stated.
    fn factor_stage(contracted: Option<Dimension>, width: Option<usize>) -> FactorStage {
        let scope = test_scope();
        let space = Space::new(&[(M, 16), (K, 16)]);
        let operand = Tile::__expand_shared::<f32>(&scope, space.clone(), StageStorage::STRIDED);
        super::factor_stage::expand::<f32>(
            &scope,
            &operand,
            &space,
            width,
            StageElement::Served,
            contracted,
        )
    }

    /// A matmul's caller states the Dimension its contraction sums the operand along.
    #[test]
    fn a_factor_stage_holds_the_contraction_its_caller_states() {
        assert_eq!(factor_stage(Some(K), None).contracted, Some(K));
    }

    /// An attention's caller states no contraction for its keys and values.
    #[test]
    fn a_factor_stage_holds_no_contraction_where_its_caller_states_none() {
        assert_eq!(factor_stage(None, None).contracted, None);
    }

    /// A plain operand of memory, served at its own width, is copied as it lies.
    #[test]
    fn a_plain_operand_at_its_own_width_is_copied_as_it_lies() {
        assert!(factor_stage(Some(K), None).source.copied_as_it_lies());
    }

    /// A stage served at a width of its own is not copied as it lies.
    #[test]
    fn a_stage_at_a_width_of_its_own_is_not_copied_as_it_lies() {
        assert!(!factor_stage(Some(K), Some(4)).source.copied_as_it_lies());
    }
}
