//! A [`Tile`] filled from another, as stored, decoded, quantized or cast.

use crate::tile::kind::base::TileKindExpand;
use cubecl::prelude::*;

use cubecl_std::tensor::layout::CoordsDyn;

use crate::dialect::{CopyOp, DequantizeOp};
use crate::space::dimension::Dimension;
use crate::space::matrix::MatrixDimensions;
use crate::stage::engine::base::load_from;
use crate::stage::engine::tma::load_box;
use crate::tile::base::Tile;
use crate::tile::kind::base::TileKind;
use crate::tile::kind::memory::base::{AddressSpace, Memory};
use crate::tile::kind::memory::tma::TmaData;
use crate::tile::kind::plane::mma::base::DeepLoad;

#[cube]
pub fn copy_from(this: &mut Tile, src: &Tile) {
    intrinsic!(|scope| CopyOp::trace(scope, |scope| { copy_as_stored::expand(scope, this, src) }))
}

/// [`copy_from`](Tile::copy_from)'s copy, as tracing writes it inside the op.
#[cube]
pub fn copy_as_stored(this: &mut Tile, src: &Tile) {
    let decodes = src.decodes();
    comptime!(assert!(
        !decodes,
        "Tile::copy_from: this source carries scales or a table that a copy as stored cannot \
         keep; write it with them applied (`Tile::dequantize_from`)"
    ));
    let (beside, kept) = (src.scales_beside(), this.scales_beside());
    comptime!(assert!(
        !beside || kept,
        "Tile::copy_from: this source's scales are kept beside its values, which only a stage \
         that keeps them too takes as they are stored"
    ));
    let define!(Served) = this.element();
    let define!(Source) = src.element();
    copy_unscaled_from::<Served, Source>(this, src);
}

#[cube]
pub fn dequantize_from(this: &mut Tile, src: &Tile) {
    intrinsic!(|scope| DequantizeOp::trace(scope, |scope| {
        decode_from::expand(scope, this, src)
    }))
}

/// [`dequantize_from`](Tile::dequantize_from)'s decode, as tracing writes it inside the op.
#[cube]
pub fn decode_from(this: &mut Tile, src: &Tile) {
    match &src.kind() {
        TileKind::Memory(_) => decode_into_memory(this, src),
        TileKind::PlaneTile(_) | TileKind::PlanePartition(_) => src.drained_into(&this.clone()),
        TileKind::TmaGmem(_) | TileKind::Procedural(_) | TileKind::Lines(_) => panic!(
            "Tile::dequantize_from: values are decoded from memory, and a sum from its \
             fragments; a tensor-map source lands bytes as they lie, so stage it first"
        ),
    }
}

/// [`decode_from`] of a source in memory.
#[cube]
fn decode_into_memory(this: &mut Tile, src: &Tile) {
    let into_memory = this.is_memory();
    comptime!(assert!(
        into_memory,
        "Tile::dequantize_from: values are decoded into memory; to load them into \
         fragments, contract them: the fragment lands them"
    ));
    let define!(Served) = this.element();
    let define!(Source) = src.read_element();
    this.copy_scaled_from::<Served, Source>(src);
}

#[cube]
pub fn quantize_from(this: &mut Tile, src: &Tile) {
    let (from, into) = (src.is_memory(), this.is_memory());
    comptime!(assert!(
        from && into,
        "Tile::quantize_from: values are encoded from memory into memory"
    ));
    let define!(Source) = src.element();
    this.copy_quantized_from::<Source>(src);
}

#[cube]
pub fn copy_unscaled_from<S: Numeric, R: Numeric>(this: &mut Tile, src: &Tile) {
    // Bound before the match, which borrows the kind.
    let space = comptime!(this.placement().space.clone());
    let held = comptime!(this.placement().space.in_order_of(&src.placement().space));
    match &src.kind() {
        TileKind::PlanePartition(s) => match this.kind_mut() {
            TileKind::Memory(d) => s.fragment().store_window::<S>(d, &held),
            TileKind::PlaneTile(_)
            | TileKind::PlanePartition(_)
            | TileKind::TmaGmem(_)
            | TileKind::Procedural(_)
            | TileKind::Lines(_) => {
                panic!("Tile::copy_from: a fragment stores into memory")
            }
        },
        TileKind::Memory(_)
        | TileKind::PlaneTile(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => match (this.kind_mut(), &src.kind()) {
            (TileKind::Lines(d), TileKind::Memory(_)) => d.load::<R>(src),
            // A fragment loaded on its own holds `k` in the instruction's order.
            (TileKind::PlanePartition(d), TileKind::Memory(_)) => {
                d.fill_from::<S>(src, DeepLoad::Steps)
            }
            (TileKind::PlaneTile(d), TileKind::Memory(_)) => d.load_window::<S>(
                src,
                DeepLoad::Steps,
                comptime!(MatrixDimensions::edges(&src.placement().space).row_split),
            ),
            (TileKind::Memory(d), TileKind::PlaneTile(s)) => s.store_window::<S>(d, &held),
            (TileKind::Memory(d), TileKind::TmaGmem(s)) => load_box::<S>(d, s),
            (TileKind::TmaGmem(d), TileKind::Memory(s)) => d.store_from::<S>(s),
            (TileKind::Memory(d), TileKind::Memory(s)) => load_from::<S>(d, s, &space),
            (TileKind::Memory(d), TileKind::Procedural(s)) => d.fill_procedural::<S>(s, &space),
            (TileKind::PlaneTile(_), TileKind::PlaneTile(_)) => {
                panic!("Tile::copy_from: plane tile to plane tile cast not wired")
            }
            _ => panic!("Tile::copy_from: unsupported kind pairing"),
        },
    }
}

#[cube]
pub fn copy_cast_from(this: &mut Tile, src: &Tile) {
    let (decodes, beside) = (src.decodes(), src.scales_beside());
    comptime!(assert!(
        !decodes && !beside,
        "Tile::copy_cast_from: this source carries scales or a table, which a cast copy would \
         drop; write it with them applied (`Tile::dequantize_from`)"
    ));
    let define!(Served) = this.element();
    let define!(Source) = src.element();
    let space = comptime!(this.placement().space.clone());
    let held = comptime!(this.placement().space.in_order_of(&src.placement().space));
    let holder = comptime!(this.placement().holder());
    let elements = comptime!((this.element(), src.element()));
    match (this.kind_mut(), &src.kind()) {
        (TileKind::Memory(d), TileKind::PlaneTile(s)) => {
            s.store_cast_window::<Source, Served>(d, &held)
        }
        (TileKind::Memory(d), TileKind::PlanePartition(s)) => {
            s.fragment().store_cast_window::<Source, Served>(d, &held)
        }
        // A window its holder shares is filled by the holder's units, whoever filled the
        // buffer it windows: a plane's window of the cube's scratch is the plane's.
        (TileKind::Memory(d), TileKind::Memory(s)) => d
            .filled_by(holder)
            .fill_cast_from::<Served, Source>(s, &space),
        // The engine stores the box as it lies, so nothing casts on the way.
        (TileKind::TmaGmem(d), TileKind::Memory(s)) => store_box_uncast::<Served>(d, s, elements),
        (TileKind::PlanePartition(d), TileKind::Memory(_)) => {
            d.fill_cast_from::<Served, Source>(src)
        }
        (TileKind::PlaneTile(d), TileKind::Memory(_)) => d.load_cast_window::<Served, Source>(src),
        _ => panic!(
            "Tile::copy_cast_from: a fragment or a memory window stores into memory, or a \
             shared-memory box into a tensor map; nothing else casts"
        ),
    }
}

/// [`TmaData::store_from`] of `src`'s box into `this`, which the engine stores as it lies.
///
/// # Assumptions
///
/// The box holds the tensor map's element: `elements` are the map's then the box's, and they
/// agree.
///
/// # Panics
///
/// As the kernel expands, where `elements` disagree: a box of another element must be cast into
/// a staging box of the map's element first.
#[cube]
fn store_box_uncast<Served: Numeric>(
    this: &mut TmaData,
    src: &Memory,
    #[comptime] elements: (ElemType, ElemType),
) {
    let (served, source) = elements;
    comptime!(assert!(
        served == source,
        "Tile::copy_cast_from: a tensor map of {served:?} should be stored from a box of {served:?}, \
         not {source:?}: the engine stores the box's bytes as they lie, so cast it into a staging \
         box of {served:?} first"
    ));
    this.store_from::<Served>(src)
}

#[cube]
pub fn spill_to_scratch<S: Numeric>(this: &Tile) {
    match &this.kind() {
        TileKind::PlaneTile(t) => t.spill_to_scratch::<S>(),
        TileKind::PlanePartition(p) => p.fragment().spill_to_scratch::<S>(),
        TileKind::Memory(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_) => {
            panic!("Tile::spill_to_scratch: a plane-resident tile spills; nothing else does")
        }
    }
}

#[cube]
pub fn add_from_scratch<S: Numeric, R: Numeric>(this: &mut Tile, src: &Tile) {
    let space = comptime!(this.placement().space.in_order_of(&src.placement().space));
    match (this.kind_mut(), &src.kind()) {
        (TileKind::Memory(d), TileKind::PlaneTile(s)) => s.add_from_scratch::<R, S>(d, &space),
        (TileKind::Memory(d), TileKind::PlanePartition(s)) => {
            s.fragment().add_from_scratch::<R, S>(d, &space)
        }
        _ => panic!("Tile::add_from_scratch: a spilled plane tile adds into memory"),
    }
}

#[cube]
pub fn separable_physical_tap_in_bounds(
    this: &Tile,
    pos: &CoordsDyn,
    #[comptime] dimension: Dimension,
) -> bool {
    match &this.kind() {
        // A stage answers against the window it was filled from.
        TileKind::Memory(data) => window_tap_in_bounds(data, pos, dimension),
        TileKind::Procedural(data) => data.dimension_in_bounds(pos, dimension),
        TileKind::PlaneTile(_)
        | TileKind::PlanePartition(_)
        | TileKind::TmaGmem(_)
        | TileKind::Lines(_) => {
            panic!(
                "Tile::separable_physical_tap_in_bounds: a separable gather needs an addressable rhs"
            )
        }
    }
}

/// [`separable_physical_tap_in_bounds`] of a window, answered against the window a stage was
/// filled from.
#[cube]
fn window_tap_in_bounds(data: &Memory, pos: &CoordsDyn, #[comptime] dimension: Dimension) -> bool {
    let projection = comptime!(data.projection().clone());
    if !projection.addresses(dimension) {
        true.runtime()
    } else {
        #[comptime]
        match &data.source_window() {
            ComptimeOption::Some(source) => source.axes_in_bounds(
                &data.window().origin,
                pos,
                projection.carriers(dimension).to_vec(),
            ),
            ComptimeOption::None => match comptime!(data.address()) {
                AddressSpace::Global => data
                    .window()
                    .axes_in_bounds(pos, projection.carriers(dimension).to_vec()),
                AddressSpace::Shared => true.runtime(),
            },
        }
    }
}
