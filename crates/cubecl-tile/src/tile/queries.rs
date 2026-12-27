//! What a [`Tile`]'s kind and placement say about it: its store, element, delivery and vector width.

use cubecl::ir::FloatKind;
use cubecl::ir::types::Fp8Format;
use cubecl::prelude::*;
use cubecl::quant::scheme::QuantValue;

use cubecl_std::tensor::layout::CoordsDyn;

use cubecl::zspace::SmallVec;

use crate::layout::projection::axis_map::Composition;
use crate::layout::projection::base::Projection;
use crate::layout::projection::runtime_map::RuntimeMap;
use crate::layout::projection::witness::Witness;
use crate::layout::row_arrangement::stage_order::StageOrder;
use crate::layout::storage::vector_tile::VectorTile;
use crate::operand::boundary::Boundary;
use crate::operand::copy_engine::CopyEngine;
use crate::operand::packing::Packing;
use crate::operand::storage::Write;
use crate::ops::matmul::mma_io::KeyOrder;
use crate::space::base::{MAX_RANK, Space};
use crate::space::dimension::Dimension;
use crate::space::partition::level::Level;
use crate::stage::staged::StageElement;
use crate::tile::accumulator::accumulate_view::InitFrom;
use crate::tile::base::Tile;
use crate::tile::kind::base::{TileKind, TileKindExpand};
use crate::tile::kind::memory::base::{AddressSpace, Memory};
use crate::tile::kind::plane::cmma::FragmentDrain;
use crate::tile::kind::procedural::kind::Procedural;
use crate::tile::kind::procedural::normalization::Normalization;
use crate::tile::placement::Placement;

#[cube]
pub fn with_levels(this: &Tile, #[comptime] depth: usize, #[comptime] levels: Vec<Level>) -> Tile {
    Tile::from_parts(
        this.kind().clone(),
        this.carried_scales().clone(),
        comptime!(Placement::new(
            this.placement().space.clone(),
            depth,
            levels
        )),
        comptime!(this.element()),
    )
}

#[cube]
pub fn mem<'a>(this: &'a Tile, #[comptime] site: &str) -> &'a Memory {
    match &this.kind() {
        TileKind::Memory(g) => g,
        TileKind::PlaneTile(_) | TileKind::PlanePartition(_) => {
            panic!("Tile::{site}: a plane tile has no memory view")
        }
        TileKind::TmaGmem(_) => panic!("Tile::{site}: a tma source has no element view"),
        TileKind::Procedural(_) | TileKind::Lines(_) => {
            panic!("Tile::{site}: a procedural tile and the plane's units have no memory view")
        }
    }
}

#[cube]
pub fn recipe(this: &Tile) -> &Procedural {
    match &this.kind() {
        TileKind::Procedural(recipe) => recipe,
        TileKind::Memory(_)
        | TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::TmaGmem(_)
        | TileKind::Lines(_) => panic!("Tile::recipe: only a procedural tile has a recipe"),
    }
}

#[cube]
pub fn mem_mut<'a>(this: &'a mut Tile, #[comptime] site: &str) -> &'a mut Memory {
    match this.kind_mut() {
        TileKind::Memory(g) => g,
        TileKind::PlaneTile(_) | TileKind::PlanePartition(_) => {
            panic!("Tile::{site}: a plane tile has no memory view")
        }
        TileKind::TmaGmem(_) => panic!("Tile::{site}: a tma source is not writable"),
        TileKind::Procedural(_) | TileKind::Lines(_) => {
            panic!("Tile::{site}: a procedural tile and the plane's units are not writable")
        }
    }
}

#[cube]
pub fn delivery(this: &Tile) -> comptime_type!(CopyEngine) {
    match &this.kind() {
        TileKind::Memory(d) => comptime!(d.access().delivery),
        TileKind::TmaGmem(_) => comptime!(CopyEngine::Tma),
        TileKind::PlaneTile(_) | TileKind::PlanePartition(_) => {
            panic!("Tile::delivery: a resident fragment is not a stage source")
        }
        // A procedural tile's values, and a plane's own lines, are written by the units.
        TileKind::Procedural(_) | TileKind::Lines(_) => comptime!(CopyEngine::Units),
    }
}

#[cube]
pub fn fetches_straight_from(this: &Tile, src: &Tile) -> comptime_type!(bool) {
    match &this.kind() {
        TileKind::Memory(stage) => fetches_straight_into(this, src, stage),
        TileKind::TmaGmem(_)
        | TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => comptime!(false),
    }
}

/// [`fetches_straight_from`] into a window: `src` feeds the window `stage` as its lines lie, at
/// this tile's element.
#[cube]
fn fetches_straight_into(this: &Tile, src: &Tile, stage: &Memory) -> comptime_type!(bool) {
    let feeds = feeds_straight(src, stage);
    comptime!(this.element() == src.element() && feeds)
}

/// Whether these values fill `stage` as their lines lie: memory its fill does not decode.
#[cube]
pub fn feeds_straight(this: &Tile, stage: &Memory) -> comptime_type!(bool) {
    match &this.kind() {
        TileKind::Memory(source) => feeds_straight_from_memory(this, stage, source),
        TileKind::TmaGmem(_)
        | TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => comptime!(false),
    }
}

/// [`feeds_straight`] of values in the window `source`.
#[cube]
fn feeds_straight_from_memory(
    this: &Tile,
    stage: &Memory,
    source: &Memory,
) -> comptime_type!(bool) {
    let decodes = this.decodes();
    let straight = stage.fetches_straight(source);
    comptime!(!decodes && straight)
}

#[cube]
pub fn fragments_bounce(
    this: &Tile,
    #[comptime] in_place: bool,
    #[comptime] from_registers: bool,
) -> comptime_type!(bool) {
    match &this.kind() {
        TileKind::Memory(m) => window_bounces(m, in_place, from_registers),
        TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => comptime!(false),
    }
}

/// [`fragments_bounce`] into the window `m`.
#[cube]
fn window_bounces(
    m: &Memory,
    #[comptime] in_place: bool,
    #[comptime] from_registers: bool,
) -> comptime_type!(bool) {
    let addressed = m.store().addressed();
    comptime!(
        FragmentDrain::of(&m.access(), addressed, in_place, from_registers)
            == FragmentDrain::Bounce
    )
}

#[cube]
pub fn store_vector_size(this: &Tile) -> comptime_type!(usize) {
    match &this.kind() {
        TileKind::Memory(m) => comptime!(m.store().vector_size()),
        TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => comptime!(1usize),
    }
}

#[cube]
pub fn runtime_map(this: &Tile) -> RuntimeMap {
    match &this.kind() {
        TileKind::Memory(g) => g.map().clone(),
        TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => RuntimeMap::integral(comptime!(this.placement().space.rank())),
    }
}

#[cube]
pub fn units(this: &Tile) -> comptime_type!(usize) {
    let fill = this.copy_level();
    comptime!(fill.copied_units().1.unwrap_or(0))
}

#[cube]
pub fn copy_level(this: &Tile) -> comptime_type!(Level) {
    match &this.kind() {
        TileKind::Memory(d) => comptime!(d.access().copy.clone()),
        TileKind::TmaGmem(t) => comptime!(Level::copied_by_cube(t.units())),
        TileKind::Procedural(_)
        | TileKind::Lines(_)
        | TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_) => comptime!(Level::copied_by_cube(0)),
    }
}

#[cube]
pub fn vector_size(this: &Tile) -> comptime_type!(usize) {
    match &this.kind() {
        TileKind::Memory(d) => window_vector_size(d, &this.placement().space),
        TileKind::Lines(c) => c.line(),
        // The cells a line its readers take: words of a packed field's values.
        TileKind::TmaGmem(t) => comptime!(t.packing().served(t.width())),
        TileKind::PlaneTile(_) | TileKind::PlanePartition(_) | TileKind::Procedural(_) => {
            comptime!(1usize)
        }
    }
}

/// [`vector_size`] of the window `d` over `space`: the values its load runs along one dimension.
#[cube]
fn window_vector_size(d: &Memory, #[comptime] space: &Space) -> comptime_type!(usize) {
    let load = d.vector_tile(space);
    comptime!(
        load.as_stated()
            .along_one_dimension("a reader asking Tile::vector_size")
            .1
    )
}

#[cube]
pub fn vector_tile(this: &Tile) -> comptime_type!(VectorTile) {
    let space = comptime!(this.placement().space.clone());
    match &this.kind() {
        TileKind::Memory(d) => d.vector_tile(&space),
        TileKind::Lines(_)
        | TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_) => innermost_run(this, &space),
    }
}

/// [`vector_tile`] of a tile that is no window: a run of its vector size along the innermost
/// dimension of `space`.
#[cube]
fn innermost_run(this: &Tile, #[comptime] space: &Space) -> comptime_type!(VectorTile) {
    let width = this.vector_size();
    comptime!(VectorTile::run(space.dimension_at(space.rank() - 1), width))
}

/// [`request_init_from`] of the window `d`: what it opens from, the identity where it adds into
/// what it holds.
#[cube]
fn window_init_from(d: &mut Memory, #[comptime] init_from: InitFrom) -> comptime_type!(InitFrom) {
    let init_from = comptime!(match d.access().write {
        Write::Accumulate | Write::Exclusive(_) => InitFrom::Identity,
        Write::Replace => init_from,
    });
    d.set_init_from(comptime!(init_from));
    comptime!(init_from)
}

#[cube]
pub fn request_init_from(
    this: &mut Tile,
    #[comptime] init_from: InitFrom,
) -> comptime_type!(InitFrom) {
    match this.kind_mut() {
        TileKind::Memory(d) => window_init_from(d, init_from),
        TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => {
            comptime!(InitFrom::Cell)
        }
    }
}

#[cube]
pub fn stage_element(this: &Tile) -> comptime_type!(StageElement) {
    let decodes = this.decodes();
    let staged = kind_stage_element(this);
    comptime!(if decodes {
        StageElement::Decoded
    } else {
        staged
    })
}

/// The element `this`'s kind stages its values in, where they are not decoded.
#[cube]
fn kind_stage_element(this: &Tile) -> comptime_type!(StageElement) {
    match &this.kind() {
        TileKind::Memory(d) => d.stage_element(),
        TileKind::TmaGmem(t) => comptime!(match t.packing() {
            Packing::Plain | Packing::Words { .. } => StageElement::Served,
            Packing::Packed { .. } => StageElement::Stored,
        }),
        TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => {
            comptime!(StageElement::Served)
        }
    }
}

#[cube]
pub fn read_element(this: &Tile) -> comptime_type!(ElemType) {
    let packing = this.packing();
    comptime!(match packing {
        Packing::Plain | Packing::Words { .. } => this.element(),
        Packing::Packed { .. } => f32::elem_type_native(),
    })
}

/// Whether `packing` stores raw 8-bit float codes identical to `decoded`, so staging them
/// unscaled beside their block scales avoids a second rounding.
pub(crate) fn passthrough_fp8(packing: Packing, decoded: ElemType) -> bool {
    match (packing, decoded) {
        (Packing::Packed { field }, ElemType::Float(FloatKind::E4M3)) => {
            field.code() == Some(QuantValue::E4M3) || field.fp8() == Some(Fp8Format::E4M3)
        }
        (Packing::Packed { field }, ElemType::Float(FloatKind::E5M2)) => {
            field.code() == Some(QuantValue::E5M2) || field.fp8() == Some(Fp8Format::E5M2)
        }
        _ => false,
    }
}

#[cube]
pub fn stage_element_for(
    this: &Tile,
    #[comptime] decoded: Option<ElemType>,
) -> comptime_type!(StageElement) {
    let staged = this.stage_element();
    let memory = this.is_memory();
    let beside = this.scales_beside();
    let packing = this.packing();
    comptime!(match (staged, decoded) {
        (StageElement::Stored, Some(into))
            if memory && (!beside || passthrough_fp8(packing, into)) =>
        {
            StageElement::Decoded
        }
        (staged, _) => staged,
    })
}

#[cube]
pub fn decodes_into(this: &Tile, #[comptime] stage: Packing) -> comptime_type!(bool) {
    let staged = this.stage_element();
    let memory = this.is_memory();
    comptime!(match staged {
        StageElement::Decoded => true,
        StageElement::Stored => memory && !matches!(stage, Packing::Packed { .. }),
        StageElement::Served => false,
    })
}

#[cube]
pub fn staged_element(
    this: &Tile,
    #[comptime] decoded: Option<ElemType>,
) -> comptime_type!(ElemType) {
    let staged = this.stage_element_for(decoded);
    let read = this.read_element();
    comptime!(match staged {
        StageElement::Decoded => decoded.unwrap_or(read),
        StageElement::Served | StageElement::Stored => this.element(),
    })
}

#[cube]
pub fn packing(this: &Tile) -> comptime_type!(Packing) {
    match &this.kind() {
        TileKind::Memory(d) => d.packing(),
        TileKind::Lines(c) => c.packing(),
        TileKind::TmaGmem(t) => comptime!(t.packing()),
        TileKind::PlaneTile(_) | TileKind::PlanePartition(_) | TileKind::Procedural(_) => {
            comptime!(Packing::Plain)
        }
    }
}

#[cube]
pub fn gathered(this: &Tile) -> comptime_type!(bool) {
    let projection = this.projection();
    comptime!(projection.composition() != Composition::Disjoint)
}

#[cube]
pub fn is_procedural(this: &Tile) -> comptime_type!(bool) {
    match &this.kind() {
        TileKind::Procedural(_) => comptime!(true),
        TileKind::Memory(_)
        | TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::TmaGmem(_)
        | TileKind::Lines(_) => comptime!(false),
    }
}

#[cube]
pub fn is_zero(this: &Tile) -> comptime_type!(bool) {
    match &this.kind() {
        TileKind::Procedural(recipe) => recipe.is_zero(),
        TileKind::Memory(_)
        | TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::TmaGmem(_)
        | TileKind::Lines(_) => comptime!(false),
    }
}

#[cube]
pub fn is_memory(this: &Tile) -> comptime_type!(bool) {
    match &this.kind() {
        TileKind::Memory(_) => comptime!(true),
        TileKind::Procedural(_)
        | TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::TmaGmem(_)
        | TileKind::Lines(_) => comptime!(false),
    }
}

#[cube]
pub fn rhs_keys(this: &Tile) -> comptime_type!(KeyOrder) {
    let reordered = rhs_reorders(this);
    comptime!(if reordered {
        KeyOrder::AccumulatorRun
    } else {
        KeyOrder::AsLaid
    })
}

/// Whether `this`, read as the right-hand side, reorders its keys as the left-hand side does.
#[cube]
fn rhs_reorders(this: &Tile) -> comptime_type!(bool) {
    let define!(Held) = this.element();
    match &this.kind() {
        TileKind::PlanePartition(partition) => partition.reorders_as_a::<Held>(),
        TileKind::PlaneTile(tile) => tile.reorders_as_a::<Held>(),
        TileKind::Memory(_)
        | TileKind::Procedural(_)
        | TileKind::TmaGmem(_)
        | TileKind::Lines(_) => comptime!(false),
    }
}

#[cube]
pub fn stage_order(this: &Tile) -> comptime_type!(StageOrder) {
    match &this.kind() {
        TileKind::Memory(m) => comptime!(m.layout().order),
        TileKind::Procedural(_)
        | TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::TmaGmem(_)
        | TileKind::Lines(_) => comptime!(StageOrder::AsSource),
    }
}

#[cube]
pub fn is_shared(this: &Tile) -> comptime_type!(bool) {
    match &this.kind() {
        TileKind::Memory(m) => comptime!(m.address() == AddressSpace::Shared),
        TileKind::Procedural(_)
        | TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::TmaGmem(_)
        | TileKind::Lines(_) => comptime!(false),
    }
}

#[cube]
pub fn overhangs(this: &Tile) -> comptime_type!(bool) {
    match &this.kind() {
        TileKind::Memory(mem) => comptime!(
            mem.access().overhang.masks()
                || mem.window().signed
                || mem.window().boundaries.contains(&Some(Boundary::Clamp))
        ),
        TileKind::Procedural(_)
        | TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::TmaGmem(_)
        | TileKind::Lines(_) => comptime!(false),
    }
}

#[cube]
pub fn rows_step_by_stride(this: &Tile) -> comptime_type!(bool) {
    match &this.kind() {
        TileKind::Memory(m) => m.rows_step_by_stride(&this.placement().space),
        TileKind::Procedural(_)
        | TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::TmaGmem(_)
        | TileKind::Lines(_) => comptime!(false),
    }
}

#[cube]
pub fn factors(this: &Tile) -> comptime_type!(Option<usize>) {
    match &this.kind() {
        TileKind::Procedural(data) => data.factorization(),
        TileKind::Memory(_)
        | TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::TmaGmem(_)
        | TileKind::Lines(_) => comptime!(None),
    }
}

#[cube]
pub fn window_signed(this: &Tile) -> comptime_type!(bool) {
    match &this.kind() {
        TileKind::Memory(d) => comptime!(d.window().signed),
        _ => comptime!(false),
    }
}

#[cube]
pub fn window_boundaries(this: &Tile) -> comptime_type!(SmallVec<[Option<Boundary>; MAX_RANK]>) {
    match &this.kind() {
        TileKind::Memory(d) => comptime!(d.window().boundaries.clone()),
        _ => comptime!(SmallVec::new()),
    }
}

#[cube]
pub fn separable_boundaries(this: &Tile) -> comptime_type!(SmallVec<[Option<Boundary>; MAX_RANK]>) {
    match &this.kind() {
        TileKind::Memory(d) =>
        {
            #[comptime]
            match &d.source_window() {
                ComptimeOption::Some(source) => comptime!(source.boundaries.clone()),
                ComptimeOption::None => comptime!(match d.address() {
                    AddressSpace::Global => d.window().boundaries.clone(),
                    AddressSpace::Shared => SmallVec::new(),
                }),
            }
        }
        TileKind::Procedural(_)
        | TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::TmaGmem(_)
        | TileKind::Lines(_) => comptime!(SmallVec::new()),
    }
}

#[cube]
pub fn factor_normalization(this: &Tile) -> comptime_type!(Option<Normalization>) {
    match &this.kind() {
        TileKind::Procedural(data) => comptime!(data.normalization().clone()),
        TileKind::Memory(_)
        | TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::TmaGmem(_)
        | TileKind::Lines(_) => comptime!(None),
    }
}

#[cube]
pub fn separable_factor<T: Numeric>(this: &Tile, pos: CoordsDyn, #[comptime] factor: usize) -> T {
    match &this.kind() {
        TileKind::Procedural(data) => {
            data.read_factor_at::<T>(&pos, factor, &this.placement().space)
        }
        TileKind::Memory(_)
        | TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::TmaGmem(_)
        | TileKind::Lines(_) => {
            panic!(
                "Tile::separable_factor: a tile read from a buffer states no factorization, \
                 so `factors` answered `None` and there is no factor {factor} to evaluate"
            )
        }
    }
}

#[cube]
pub fn witnesses(this: &Tile, #[comptime] dimension: Dimension) -> comptime_type!(bool) {
    let bounded = crate::tile::navigation::bounded(this);
    let projection = this.projection();
    comptime!(
        bounded
            && this.placement().space.contains(dimension)
            && this.placement().space.is_dynamic(dimension)
            && Witness::new(&projection, dimension).is_some()
    )
}

#[cube]
pub fn projection(this: &Tile) -> comptime_type!(Projection) {
    match &this.kind() {
        TileKind::Memory(g) => comptime!(g.projection().clone()),
        TileKind::Lines(c) => c.projection(),
        TileKind::TmaGmem(t) => comptime!(t.projection().clone()),
        TileKind::PlaneTile(_) | TileKind::PlanePartition(_) | TileKind::Procedural(_) => {
            comptime!(Projection::direct_over(&this.placement().space))
        }
    }
}

#[cube]
pub fn nested_like(this: Tile, like: &Tile) -> Tile {
    Tile::from_parts(
        this.kind().clone(),
        this.carried_scales().clone(),
        comptime!(Placement::new(
            this.placement().space.clone(),
            like.placement().depth,
            like.placement().levels.clone()
        )),
        comptime!(this.element()),
    )
}

/// [`Tile::factor_dependencies`].
#[cube]
pub fn factor_dependencies(
    this: &Tile,
    #[comptime] factors: Option<usize>,
    #[comptime] row: Dimension,
    #[comptime] col: Dimension,
) -> comptime_type!(Option<Vec<(bool, bool)>>) {
    intrinsic!(|scope| factors.map(|factors| match &this.kind() {
        TileKindExpand::Procedural(data) => (0..factors)
            .map(|f| {
                (
                    data.__expand_factor_reads_method(scope, f, row),
                    data.__expand_factor_reads_method(scope, f, col),
                )
            })
            .collect(),
        TileKindExpand::Memory(_)
        | TileKindExpand::PlaneTile(_)
        | TileKindExpand::PlanePartition(_)
        | TileKindExpand::TmaGmem(_)
        | TileKindExpand::Lines(_) => (0..factors).map(|_| (true, true)).collect(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::operand::packing::Field;

    #[test]
    fn passthrough_fp8_matches_exact_fp8_code_format_only() {
        let e4m3 = ElemType::Float(FloatKind::E4M3);
        let e5m2 = ElemType::Float(FloatKind::E5M2);
        let f16 = ElemType::Float(FloatKind::F16);

        let packed_e4m3 = Packing::Packed {
            field: Field::from(QuantValue::E4M3),
        };
        let packed_e5m2 = Packing::Packed {
            field: Field::from(QuantValue::E5M2),
        };
        let packed_e2m1 = Packing::Packed {
            field: Field::from(QuantValue::E2M1),
        };

        assert!(passthrough_fp8(packed_e4m3, e4m3));
        assert!(passthrough_fp8(packed_e5m2, e5m2));
        assert!(!passthrough_fp8(packed_e4m3, e5m2));
        assert!(!passthrough_fp8(packed_e5m2, e4m3));
        assert!(!passthrough_fp8(packed_e4m3, f16));
        assert!(!passthrough_fp8(packed_e2m1, e4m3));
        assert!(!passthrough_fp8(Packing::Plain, e4m3));
    }
}
