//! The scales a [`Tile`] carries: multiplied in, read, staged and freed.

use crate::algebra::constant::{Integer, IntegerExpand};
use crate::ops::matmul::leaf::scale::{check_scales_omit_rather_than_divide, check_scales_ride};
use crate::tile::kind::memory::base::Guard;
use cubecl::prelude::*;

use crate::layout::projection::base::Projection;
use crate::operand::packing::{Field, Packing};
use crate::ops::matmul::base::decodes_codes_as_loaded;
use crate::ops::matmul::instruction::FragmentSource;
use crate::ops::matmul::leaf::scale::Side;
use crate::space::base::Space;
use crate::space::coords::Coords;
use crate::space::dimension::Dimension;
use crate::space::matrix::MatrixDimensions;
use crate::stage::pipeline::payload::base::{StageOperand, StageSpec};
use crate::stage::rendezvous::base::Meeting;
use crate::stage::staged::StageElement;
use crate::tile::base::{Tile, TileExpand};
use crate::tile::factor::{FactorExpand, FactorReader, FactorReaderExpand};
use crate::tile::kind::base::{TileKind, TileKindExpand};
use crate::tile::kind::memory::base::MemoryExpand;
use crate::tile::kind::memory::codebook::{Codebook, CodebookExpand};
use crate::tile::kind::plane::base::{PlanePartitionExpand, PlaneTileExpand};
use crate::tile::kind::procedural::erased::Identity;
use crate::tile::kind::procedural::kind::Procedural;
use crate::tile::packing::decoder::{DecodeFacts, DecodeSite, Decoder, ScaleSplit};

/// [`Tile::mul`].
#[cube]
pub fn mul(this: &Tile, scale: &Tile) -> Tile {
    intrinsic!(|scope| {
        let mut out = this.clone();
        let carried = out.carried_scales().clone().and(scale);
        *out.carried_scales_mut() = carried;
        if !scale.is_one() {
            check_scale_varies_within(scope, &this.placement().space, scale);
        }
        out
    })
}

/// Refuses `scale` where it varies along a dimension `values` does not span: a dimension the
/// scales span without varying along it, or in a window of one position, is read at the window's
/// origin ([`scale_for`]), so a scale broadcasts by omission.
fn check_scale_varies_within(scope: &Scope, values: &Space, scale: &TileExpand) {
    let projection = scale.clone().__expand_projection_method(scope);
    let space = &scale.placement().space;
    let varied: Vec<Dimension> = space
        .dimensions()
        .filter(|&dimension| varies_inside(&projection, space, dimension))
        .collect();
    assert!(
        varied.iter().all(|&dimension| values.contains(dimension)),
        "Tile::mul: the scales vary along {varied:?} where the values span {:?}; a scale is \
         looked up at the value's coordinates, so every dimension the scales vary along is one of \
         the values'",
        values.dimensions().collect::<Vec<_>>()
    );
}

/// Whether scales laid out by `projection` hold more than one along `dimension` of their window
/// `space`.
fn varies_inside(projection: &Projection, space: &Space, dimension: Dimension) -> bool {
    projection.addresses(dimension) && (space.is_dynamic(dimension) || space.extent(dimension) > 1)
}

/// [`Tile::factor`].
#[cube]
pub fn factor(this: &Tile) -> (Tile, Tile) {
    intrinsic!(|scope| {
        if looks_up(this) {
            return (this.clone(), Procedural::__expand_one_tile(scope));
        }
        let mut values = this.clone();
        let (inner, outermost) = this.carried_scales().clone().split();
        *values.carried_scales_mut() = inner;
        (
            values,
            outermost.unwrap_or_else(|| Procedural::__expand_one_tile(scope)),
        )
    })
}

/// [`Tile::whole`].
#[cube]
pub fn whole(this: &Tile) -> f32 {
    intrinsic!(|scope| FactorExpand::of(this).__expand_whole_method(scope))
}

pub fn with_factor(this: &TileExpand, factor: FactorExpand) -> TileExpand {
    let mut under = this.clone();
    *under.carried_scales_mut() = factor;
    under
}

pub fn varies_along(this: &TileExpand, scope: &Scope, dimension: Dimension) -> bool {
    this.placement().space.contains(dimension)
        && this
            .clone()
            .__expand_projection_method(scope)
            .addresses(dimension)
}

pub fn is_one(this: &TileExpand) -> bool {
    match &this.kind() {
        TileKindExpand::Procedural(recipe) => recipe.states(Identity::One),
        TileKindExpand::Memory(_)
        | TileKindExpand::PlaneTile(_)
        | TileKindExpand::PlanePartition(_)
        | TileKindExpand::TmaGmem(_)
        | TileKindExpand::Lines(_) => false,
    }
}

/// [`Tile::reader`].
#[cube]
pub fn reader(
    this: &Tile,
    #[comptime] dimensions: MatrixDimensions,
    matrix: usize,
    #[comptime] side: Side,
    #[comptime] out: Space,
    #[comptime] acc_dimensions: MatrixDimensions,
) -> FactorReader {
    intrinsic!(|scope| {
        refuse_codebook(this, "a leaf's read");
        let values = this.placement().space.clone();
        let load = this.clone().__expand_vector_tile_method(scope);
        // A line is the run of a load along the column dimensions (`col_split..rank`).
        let vector_size: usize = (dimensions.col_split..values.rank())
            .map(|p| load.extent_along(values.dimension_at(p)))
            .product();
        let factor = this.carried_scales().clone();
        let (per_line, once) = factor.split_over(scope, &values);
        for scale in per_line.each_alone() {
            check_scales_read_per_line(
                &scale,
                scope,
                side,
                &values,
                &out,
                acc_dimensions,
                vector_size,
            );
        }
        // A tile read placed carries its values' lift in its factor: one multiply of the levels
        // read once, and every value read under the factor even where it has no scale.
        let placed = matches!(
            this.kind(),
            TileKindExpand::Memory(memory) if memory.store().is_placed()
        );
        let lift =
            DecodeFacts::of_scope(scope).packing_lift(this.__expand_packing_method(scope), placed);
        let once = once_under_lift(scope, once.at_origin(scope), lift);
        FactorReaderExpand {
            once,
            per_line,
            scaled: factor.scaled() || lift != 1.0,
            values,
            dimensions,
            vector_size,
            load,
            matrix,
        }
    })
}

/// Refuses scales `scale`, a level a leaf reads per line, that it cannot read under `values`:
/// scales that divide a dimension, that do not ride `side` of `out`, or that one line of
/// `vector_size` values spans several of.
fn check_scales_read_per_line(
    scale: &TileExpand,
    scope: &Scope,
    side: Side,
    values: &Space,
    out: &Space,
    acc_dimensions: MatrixDimensions,
    vector_size: usize,
) {
    let projection = scale.clone().__expand_projection_method(scope);
    check_scales_omit_rather_than_divide(&projection);
    check_scales_ride(side, &scale.placement().space, out, acc_dimensions);
    let innermost = values.dimension_at(values.rank() - 1);
    assert!(
        vector_size == 1 || !projection.addresses(innermost),
        "Tile::mul: a line runs {vector_size} values along {innermost:?}, which its \
         scales address, so one line lies under several scales; serve the factor one \
         value a line, or omit {innermost:?} from the scales"
    );
}

/// `once`, the levels read once, under the values' `lift`: as it is where the lift is one.
fn once_under_lift(scope: &Scope, once: NativeExpand<f32>, lift: f64) -> NativeExpand<f32> {
    if lift == 1.0 {
        once
    } else {
        lifted(scope, once, lift)
    }
}

/// `once` times the values' `lift`.
fn lifted(scope: &Scope, once: NativeExpand<f32>, lift: f64) -> NativeExpand<f32> {
    let lift: NativeExpand<f32> =
        cubecl::ir::ExpandValue::constant((lift as u64).into(), f32::elem_type(scope)).into();
    MulExpand::__expand_mul_method(once, scope, lift)
}

/// [`Tile::served_as`].
#[cube]
pub fn served_as(this: &Tile, #[comptime] packing: Packing) -> Tile {
    intrinsic!(|_| {
        let mut out = this.clone();
        match out.kind_mut() {
            TileKindExpand::Memory(memory) => memory.store_mut().set_packing(packing),
            _ => panic!("Tile::served_as: only memory holds its values in a packing"),
        }
        out
    })
}

/// [`Tile::placed`].
#[cube]
pub fn placed(this: &Tile) -> Tile {
    intrinsic!(|_| {
        let mut out = this.clone();
        if let TileKindExpand::Memory(memory) = out.kind_mut() {
            memory.store_mut().serve_placed();
        }
        out
    })
}

/// [`Tile::is_placed`].
#[cube]
pub fn is_placed(this: &Tile) -> comptime_type!(bool) {
    intrinsic!(|_| matches!(
        this.kind(),
        TileKindExpand::Memory(memory) if memory.store().is_placed()
    ))
}

/// Whether these values index a table ([`Tile::lookup`]).
pub fn looks_up(this: &TileExpand) -> bool {
    match &this.kind() {
        TileKindExpand::Memory(memory) => memory.codebook().present(),
        _ => false,
    }
}

/// [`Tile::quantized`].
#[cube]
pub fn quantized(this: &Tile) -> comptime_type!(bool) {
    intrinsic!(|_| looks_up(this) || this.carried_scales().scaled())
}

/// [`Tile::unscaled`].
#[cube]
pub fn unscaled(this: &Tile) -> Tile {
    intrinsic!(|_| this.with_factor(FactorExpand::default()))
}

/// [`Tile::take_whole_scale`].
#[cube]
pub fn take_whole_scale(this: &Tile) -> (Tile, f32) {
    let whole = this.carried_scales().whole();
    (this.unscaled(), whole)
}

/// [`Tile::decodes`].
#[cube]
pub fn decodes(this: &Tile) -> comptime_type!(bool) {
    intrinsic!(
        |scope| this.__expand_quantized_method(scope) && !this.__expand_scales_beside_method(scope)
    )
}

/// [`Tile::scales_beside`].
#[cube]
pub fn scales_beside(this: &Tile) -> comptime_type!(bool) {
    intrinsic!(|scope| !looks_up(this) && this.carried_scales().staged_beside(scope))
}

/// [`Tile::staged_fragment_source`].
#[cube]
pub fn staged_fragment_source(
    this: &Tile,
    #[comptime] decoded: Option<ElemType>,
) -> comptime_type!(FragmentSource) {
    let memory = this.is_memory();
    let staged = this.stage_element_for(decoded);
    let source = this.fragment_source();
    comptime!(match (memory, staged, decoded) {
        (true, StageElement::Decoded, Some(element)) => FragmentSource::Values(element),
        _ => source,
    })
}

/// [`Tile::fragment_source`].
#[cube]
pub fn fragment_source(this: &Tile) -> comptime_type!(FragmentSource) {
    intrinsic!(|scope| match &this.kind() {
        TileKindExpand::PlaneTile(tile) => fragment_of_tile(this, scope, tile),
        TileKindExpand::PlanePartition(partition) => fragments_of_partition(scope, partition),
        TileKindExpand::Memory(_) | TileKindExpand::Procedural(_) | TileKindExpand::Lines(_) => {
            values_fragment_source(this, scope, false)
        }
        TileKindExpand::TmaGmem(_) => values_fragment_source(this, scope, true),
    })
}

/// [`fragment_source`] of values a fragment loads from where they lie, `landed` where a tensor
/// map's box holds them.
fn values_fragment_source(this: &TileExpand, scope: &Scope, landed: bool) -> FragmentSource {
    match this.__expand_packing_method(scope) {
        Packing::Plain | Packing::Words { .. } if landed => FragmentSource::Landed(this.element()),
        Packing::Plain | Packing::Words { .. } => FragmentSource::Values(this.element()),
        Packing::Packed { field } => match field.code() {
            Some(code) if this.__expand_scales_beside_method(scope) => FragmentSource::Codes {
                code,
                scales: this
                    .__expand_innermost_factor_method(scope)
                    .__expand_word_field_method(scope),
            },
            Some(code) if this.carried_scales().is_kept_beside() => {
                FragmentSource::StoredCodes(code)
            }
            // Decoded by the fill: no single element is stated ahead of the partner operand.
            _ => FragmentSource::Decoded,
        },
    }
}

/// [`fragment_source`] of one fragment of a plane's.
fn fragment_of_tile(this: &TileExpand, scope: &Scope, tile: &PlaneTileExpand) -> FragmentSource {
    let edges = MatrixDimensions::edges(&this.placement().space);
    FragmentSource::Fragments {
        instruction: tile.__expand_instruction_method(scope),
        cell: [
            edges.rows(&this.placement().space),
            edges.cols(&this.placement().space),
        ],
    }
}

/// [`fragment_source`] of a plane's grid of fragments, laid as its first.
fn fragments_of_partition(scope: &Scope, partition: &PlanePartitionExpand) -> FragmentSource {
    let (rows, cols) = partition.edges();
    FragmentSource::Fragments {
        instruction: partition.__expand_fragment_instruction_method(scope),
        cell: [rows, cols],
    }
}

/// [`Tile::scales_kept_beside`].
#[cube]
pub fn scales_kept_beside(this: &Tile) -> Tile {
    intrinsic!(|_| this.with_factor(this.carried_scales().clone().kept_beside()))
}

/// [`Tile::with_scales_staged`].
#[cube]
pub fn with_scales_staged(this: &Tile, operand: &Tile, #[comptime] spec: StageSpec) -> Tile {
    intrinsic!(|scope| {
        let mut stage = this.clone();
        if operand.__expand_scales_beside_method(scope) {
            *stage.carried_scales_mut() = operand.carried_scales().staged(scope, &spec);
        }
        stage
    })
}

/// [`Tile::with_operand_scales`].
#[cube]
pub fn with_operand_scales(
    sum: &Tile,
    lhs: &Tile,
    rhs: &Tile,
    #[comptime] lhs_source: FragmentSource,
    #[comptime] rhs_source: FragmentSource,
) -> Tile {
    intrinsic!(|scope| {
        let lhs_split = opened_split(scope, sum, lhs, lhs_source, rhs_source);
        let rhs_split = opened_split(scope, sum, rhs, rhs_source, lhs_source);
        let lift_log2 = lhs_split.sum.and(rhs_split.sum).lift_log2;
        let levels =
            [(lhs, lhs_split), (rhs, rhs_split)]
                .into_iter()
                .flat_map(|(operand, split)| {
                    operand
                        .carried_scales()
                        .coarser()
                        .take(split.sum.outer_level_count)
                });
        let lift = (lift_log2 != 0)
            .then(|| Procedural::__expand_constant_tile::<f32>(scope, 2f64.powi(lift_log2)));
        let out = levels
            .chain(lift)
            .fold(sum.clone(), |out, scale| mul::expand(scope, &out, &scale));
        let (own, other) = match Side::of(&lhs.placement().space, &sum.placement().space) {
            Side::Lhs => (lhs_split, rhs_split),
            Side::Rhs => (rhs_split, lhs_split),
        };
        out.with_factor(out.carried_scales().clone().taking(own, other))
    })
}

/// The Scale Split of `operand` that `sum`, opened over it and `other`, decides once: a split
/// whose sum takes its share only where the sum's contraction and the operand's fragment loads
/// both decode its codes as they load them ([`FragmentSource::decodes_as_loaded`]), landing at
/// the element the contraction decodes them at. Every other operand keeps every scale.
fn opened_split(
    scope: &Scope,
    sum: &TileExpand,
    operand: &TileExpand,
    source: FragmentSource,
    other: FragmentSource,
) -> ScaleSplit {
    let takes = decodes_codes_as_loaded::expand(scope, sum) && source.decodes_as_loaded();
    ScaleSplit::of(
        operand.clone().__expand_packing_method(scope),
        &operand.carried_scales().scale_levels(scope),
        source.element(other),
        takes.then(|| sum.element()),
        DecodeFacts::of_scope(scope),
    )
}

/// [`Tile::read_following_sum`].
#[cube]
pub fn read_following_sum(this: &Tile, operand: &Tile) -> Tile {
    intrinsic!(|scope| {
        let side = Side::of(&operand.placement().space, &this.placement().space);
        let taken = this.carried_scales().taken_on(side);
        // Codes this contraction decodes as it loads them follow the sum; fragments loaded ahead
        // were loaded under the split they carry; any other read keeps every scale.
        let read = match fragment_source::expand(scope, operand).decodes_as_loaded() {
            true => taken,
            false => operand.carried_scales().decode_split(),
        };
        refuse_disagreeing_split(taken, read);
        operand.with_factor(operand.carried_scales().clone().following(read))
    })
}

/// Refuses a read that decodes its operand under `read` into a sum that decided `taken` for it:
/// a scale would drop, or apply twice.
fn refuse_disagreeing_split(taken: ScaleSplit, read: ScaleSplit) {
    assert!(
        taken == read,
        "Tile::mma: an operand should be read under the split the sum opened over it decided: \
         the sum decided {taken:?}, and the read decodes under {read:?}. Open the sum over the \
         operands it contracts, and hand it fragments loaded for it (`factor_fragments`)"
    );
}

/// [`Tile::decoded_as`].
#[cube]
pub fn decoded_as(this: &Tile, read: &Tile) -> Tile {
    intrinsic!(|_| this.with_factor(
        this.carried_scales()
            .clone()
            .following(read.carried_scales().decode_split())
    ))
}

/// [`Tile::kept_by_decode`].
#[cube]
pub fn kept_by_decode(this: &Tile) -> Tile {
    intrinsic!(|scope| this.with_factor(this.carried_scales().kept_by_decode(scope)))
}

/// [`Tile::fill_scales_from`].
#[cube]
pub fn fill_scales_from(this: &Tile, src: &Tile, meeting: &Meeting) {
    intrinsic!(|scope| {
        if this.carried_scales().staged_beside(scope) {
            this.carried_scales()
                .fill_from(scope, src.carried_scales(), meeting);
        }
    })
}

/// [`Tile::scale_operands`].
#[cube]
pub fn scale_operands(this: &Tile) -> comptime_type!(Vec<StageOperand>) {
    intrinsic!(|scope| {
        // A table the values have yet to read places the scales beside them too.
        let keys = this.pending_keys();
        if !this.__expand_scales_beside_method(scope) {
            return Vec::new();
        }
        this.carried_scales()
            .stage_operands(scope)
            .into_iter()
            .map(|scale| StageOperand {
                keys: keys.clone(),
                ..scale
            })
            .collect()
    })
}

/// [`Tile::free_scales`].
#[cube]
pub fn free_scales(this: &Tile) {
    intrinsic!(|scope| {
        if this.carried_scales().staged_beside(scope) {
            this.carried_scales().free_stage(scope);
        }
    })
}

/// [`Tile::staged_scales_bytes`].
#[cube]
pub fn staged_scales_bytes(this: &Tile) -> comptime_type!(usize) {
    intrinsic!(|scope| {
        if this.carried_scales().staged_beside(scope) {
            this.carried_scales().staged_bytes(scope)
        } else {
            0
        }
    })
}

/// [`Tile::lookup`].
#[cube]
pub fn lookup(this: &Tile, table: &Tile) -> Tile {
    intrinsic!(|_| {
        assert!(
            table.placement().space.rank() == 1,
            "Tile::lookup: a table is a tile of one dimension, its positions; this one spans {:?}",
            table.placement().space.dimensions().collect::<Vec<_>>()
        );
        let mut out = this.clone();
        match out.kind_mut() {
            TileKindExpand::Memory(memory) => index_table(memory, table),
            TileKindExpand::PlaneTile(_)
            | TileKindExpand::PlanePartition(_)
            | TileKindExpand::TmaGmem(_)
            | TileKindExpand::Procedural(_)
            | TileKindExpand::Lines(_) => {
                panic!("Tile::lookup: a table is indexed by values stored in memory")
            }
        }
        out
    })
}

/// [`Tile::with_codebook_staged`].
#[cube]
pub fn with_codebook_staged(this: &Tile) -> Tile {
    let staged = this.mem("Tile::with_codebook_staged").codebook().staged();
    indexing(this, &staged)
}

/// `this`, its values indexing `codebook` instead of the table they did.
#[cube]
fn indexing(this: &Tile, codebook: &Codebook) -> Tile {
    intrinsic!(|_| {
        let mut out = this.clone();
        let TileKindExpand::Memory(memory) = out.kind_mut() else {
            panic!("Tile::with_codebook_staged: a table is indexed by values stored in memory")
        };
        memory.set_codebook(codebook.clone());
        out
    })
}

/// [`lookup`] of values in `memory`: they index `table` through their index field.
fn index_table(memory: &mut MemoryExpand, table: &TileExpand) {
    let packing = memory.store().packing();
    let Packing::Packed {
        field: Field::Index { bits },
    } = packing
    else {
        panic!(
            "Tile::lookup: the values index a table through an index field \
             (`Field::Index`), and these are stored as {packing:?}"
        )
    };
    assert!(
        table.placement().space.extent_at(0) >= 1 << bits,
        "Tile::lookup: a {bits}-bit index names {} positions; the table holds {}",
        1usize << bits,
        table.placement().space.extent_at(0)
    );
    assert!(
        !memory.codebook().present(),
        "Tile::lookup: these values already index a table"
    );
    memory.set_codebook(CodebookExpand::of(table));
}

/// [`Tile::refuse_factor`].
#[cube]
pub fn refuse_factor(this: &Tile, #[comptime] site: &str) {
    intrinsic!(|_| {
        refuse_codebook(this, site);
        if let TileKindExpand::Memory(_) = &this.kind() {
            assert!(
                !this.carried_scales().scaled(),
                "{site}: this leaf takes its operands from registers, where scales have nowhere                  to land; contract through a fragment or in memory"
            );
        }
    })
}

/// Refuses values that index a table ([`Tile::lookup`]) at `site`.
pub fn refuse_codebook(this: &TileExpand, site: &str) {
    if let TileKindExpand::Memory(memory) = &this.kind() {
        assert!(
            !memory.codebook().present(),
            "{site}: these values are indices into a codebook (`TileTensorLaunch::codebook`), \
             which only a copy or a decoded read decodes; copy them into a stage first \
             (`stage.dequantize_from(&w)`), or read them `decoded`"
        );
    }
}

#[cube]
pub fn scale_at<S: Numeric>(this: &Tile, coords: &Coords<u32>, #[comptime] guard: Guard) -> S {
    let space = comptime!(this.placement().space.clone());
    match &this.kind() {
        TileKind::Lines(lines) => lines.read::<S>(coords),
        TileKind::Memory(_) => value_in_line::<S>(this, coords, guard),
        // A recipe's scale is its value at the coordinates, as the lift a sum takes is.
        TileKind::Procedural(recipe) => recipe.evaluate::<S>(coords, &space),
        TileKind::PlaneTile(_) | TileKind::PlanePartition(_) | TileKind::TmaGmem(_) => {
            panic!("Tile::scale_at: a scale is read from memory, a plane's units or a recipe")
        }
    }
}

#[cube]
pub fn scale_for<S: Numeric>(
    this: &Tile,
    coords: &Coords<u32>,
    #[comptime] values: &Space,
    #[comptime] guard: Guard,
) -> S {
    let own = this.scale_coords(coords, values);
    this.scale_at::<S>(&own, guard)
}

#[cube]
pub fn scale_coords(this: &Tile, coords: &Coords<u32>, #[comptime] values: &Space) -> Coords<u32> {
    let rank = comptime!(this.placement().space.rank());
    let projection = this.projection();
    let mut own = Coords::<u32>::new();
    #[unroll]
    for p in 0..rank {
        let dimension = comptime!(this.placement().space.dimension_at(p));
        if values.contains(dimension) {
            own.push(coords.at(values.position(dimension)));
        } else {
            push_unspanned(
                &mut own,
                comptime!(varies_inside(
                    &projection,
                    &this.placement().space,
                    dimension
                )),
                dimension,
            );
        }
    }
    own
}

/// The coordinate of scales along `dimension`, which the values they scale do not span: the
/// first, the scales not varying along it inside their window.
#[cube]
fn push_unspanned(
    own: &mut Coords<u32>,
    #[comptime] varies: bool,
    #[comptime] dimension: Dimension,
) {
    comptime!(assert!(
        !varies,
        "Tile::scale_for: these scales vary along {dimension:?}, which the values they \
         scale do not span"
    ));
    own.push(0u32);
}

/// Where the value at `coords` sits in the load holding it: its place counted across every
/// axis the load spans ([`value_in_line`](Tile::value_in_line)).
#[cube]
pub fn position_in_load(this: &Tile, coords: &Coords<u32>) -> u32 {
    let space = comptime!(this.placement().space.clone());
    let rank = space.rank();
    let load = this.vector_tile();
    let mut position = 0u32.runtime();
    #[unroll]
    for p in 0..rank {
        let axis = space.dimension_at(p);
        let extent = comptime!(load.extent_along(axis) as u32);
        if extent > 1 {
            position += coords
                .at(p)
                .remainder(extent)
                .times(comptime!(load.as_stated().step_along(axis) as u32));
        }
    }
    position
}

/// Where the packed field at `coords` sits within its `u32` word (in fields, `0..per_word`).
#[cube]
pub fn position_in_word(this: &Tile, coords: &Coords<u32>) -> u32 {
    let packing = this.packing();
    let per_word = comptime!(match packing {
        Packing::Packed { field } => field.per_word() as u32,
        Packing::Plain | Packing::Words { .. } => {
            panic!("Tile::position_in_word: only a packed tile packs fields in a word")
        }
    });
    position_in_load(this, coords).remainder(per_word)
}

#[cube]
pub fn scale_word_at(this: &Tile, coords: &Coords<u32>, #[comptime] guard: Guard) -> u32 {
    let packing = this.packing();
    match comptime!(packing) {
        Packing::Packed { field } => packed_word_at(this, coords, guard, field),
        Packing::Plain => plain_byte_at(this, coords, guard),
        Packing::Words { .. } => {
            panic!("Tile::scale_word_at: a tile holding whole words is read as its words")
        }
    }
}

/// [`scale_word_at`] of a tile packing its values into words as `field`: the word holding the
/// value at `coords`.
#[cube]
fn packed_word_at(
    this: &Tile,
    coords: &Coords<u32>,
    #[comptime] guard: Guard,
    #[comptime] field: Field,
) -> u32 {
    let space = comptime!(this.placement().space.clone());
    let load = this.vector_tile();
    let width = comptime!(load.values());
    let per_word = comptime!(field.per_word() as u32);
    let words_wide = comptime!(Packing::Packed { field }.physical(width));
    let size!(WP) = words_wide;
    let words = this.nd_words::<WP>(guard).read(load.index(coords, &space));
    if words_wide > 1 {
        words.extract_dynamic((position_in_load(this, coords) / per_word).cast::<usize>())
    } else {
        words.extract(0usize)
    }
}

/// [`scale_word_at`] of a tile storing its values plain, a byte each: the byte at `coords`, in
/// the low byte of its word.
#[cube]
fn plain_byte_at(this: &Tile, coords: &Coords<u32>, #[comptime] guard: Guard) -> u32 {
    let define!(Served) = this.element();
    let position = position_in_load(this, coords);
    let value = stored_value_in_line::<Served, Served>(this, coords, guard, position);
    u32::cast_from(u8::reinterpret(value))
}

#[cube]
pub fn scale_in_word<S: Numeric>(this: &Tile, word: u32, coords: &Coords<u32>) -> S {
    let packing = this.packing();
    match comptime!(packing) {
        Packing::Packed { field } => field_in_word::<S>(this, word, coords, field),
        Packing::Plain => {
            let define!(Served) = this.element();
            S::cast_from(Served::reinterpret(u8::cast_from(word)))
        }
        Packing::Words { .. } => {
            panic!("Tile::scale_in_word: a tile holding whole words is read as its words")
        }
    }
}

/// The raw 8-bit scale field at `coords` out of `word`, in its low byte (`0..=255`).
///
/// # Assumptions
///
/// - `this` stores 8-bit scales, packed four to a word or plain one byte each.
#[cube]
pub fn scale_byte_in_word(this: &Tile, word: u32, coords: &Coords<u32>) -> u32 {
    let packing = this.packing();
    match comptime!(packing) {
        Packing::Packed { field } => packed_scale_byte_in_word(this, word, coords, field),
        Packing::Plain => word & 0xFFu32,
        Packing::Words { .. } => {
            panic!("Tile::scale_byte_in_word: a tile holding whole words is read as its words")
        }
    }
}

/// [`scale_byte_in_word`] of a tile packing its 8-bit scales into words as `field`.
#[cube]
fn packed_scale_byte_in_word(
    this: &Tile,
    word: u32,
    coords: &Coords<u32>,
    #[comptime] field: Field,
) -> u32 {
    let (bits, per_word) = comptime!((field.size_bits() as u32, field.per_word() as u32));
    let position = position_in_load(this, coords);
    let shift = if per_word.is_power_of_two() && bits.is_power_of_two() {
        (position & (per_word - 1)) << bits.trailing_zeros()
    } else {
        (position % per_word) * bits
    };
    (word >> shift) & 0xFFu32
}

/// [`scale_in_word`] of a tile packing its values into words as `field`: the field at `coords`.
#[cube]
fn field_in_word<S: Numeric>(
    this: &Tile,
    word: u32,
    coords: &Coords<u32>,
    #[comptime] field: Field,
) -> S {
    let (bits, per_word) = comptime!((field.size_bits() as u32, field.per_word() as u32));
    let position = position_in_load(this, coords);
    let shifted = word >> ((position % per_word) * bits);
    let decoder = Decoder::new(
        comptime!(Packing::Packed { field }),
        comptime!(DecodeSite::Registers),
    );
    decoder.decode_field::<S>(shifted)
}

/// The one value at `coords` of a tile that serves lines: the load holding it, read whole, and
/// the value's place in it, whatever dimensions the load spans. A packed load decodes only the
/// field that value is, not the whole line.
#[cube]
pub fn value_in_line<S: Numeric>(this: &Tile, coords: &Coords<u32>, #[comptime] guard: Guard) -> S {
    let define!(Served) = this.element();
    let packing = this.packing();
    let position = position_in_load(this, coords);
    match comptime!(packing) {
        Packing::Plain | Packing::Words { .. } => {
            stored_value_in_line::<S, Served>(this, coords, guard, position)
        }
        Packing::Packed { field } => {
            packed_value_in_line::<S>(this, coords, guard, position, field)
        }
    }
}

/// [`value_in_line`] of a tile storing its values as they are served.
#[cube]
fn stored_value_in_line<S: Numeric, Served: Numeric>(
    this: &Tile,
    coords: &Coords<u32>,
    #[comptime] guard: Guard,
    position: u32,
) -> S {
    let space = comptime!(this.placement().space.clone());
    let load = this.vector_tile();
    let width = comptime!(load.values());
    let size!(W) = width;
    let line = this
        .nd_packed::<Served, W>(guard)
        .read(load.index(coords, &space));
    let value = if width > 1 {
        line.extract_dynamic(position.cast::<usize>())
    } else {
        line.extract(0usize)
    };
    S::cast_from(value)
}

/// [`value_in_line`] of a tile packing its values into words as `field`.
#[cube]
fn packed_value_in_line<S: Numeric>(
    this: &Tile,
    coords: &Coords<u32>,
    #[comptime] guard: Guard,
    position: u32,
    #[comptime] field: Field,
) -> S {
    let space = comptime!(this.placement().space.clone());
    let load = this.vector_tile();
    let width = comptime!(load.values());
    let packing = this.packing();
    let (bits, per_word) = comptime!((field.size_bits() as u32, field.per_word() as u32));
    let words_wide = comptime!(packing.physical(width));
    let size!(WP) = words_wide;
    let words = this.nd_words::<WP>(guard).read(load.index(coords, &space));
    let word = if words_wide > 1 {
        words.extract_dynamic((position / per_word).cast::<usize>())
    } else {
        words.extract(0usize)
    };
    let shifted = word >> ((position % per_word) * bits);
    let decoder = Decoder::new(
        comptime!(Packing::Packed { field }),
        comptime!(DecodeSite::Registers),
    );
    decoder.decode_field::<S>(shifted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::projection::axis_map::PhysicalAxisMap;
    use crate::layout::projection::runtime_map::RuntimeMap;
    use crate::stage::base::StageStorage;
    use crate::test_scope::test_scope;
    use crate::tile::kind::memory::base::Memory;
    use crate::tile::kind::memory::stage::{SmemStage, StageOwner};
    use crate::tile::packing::decoder::SumPart;
    use cubecl::ir::Scope;
    use cubecl::ir::types::Fp8Format;
    use cubecl::zspace::SmallVec;

    const TAKEN: ScaleSplit = ScaleSplit {
        narrow_lift_log2: Some(7),
        sum: SumPart {
            outer_level_count: 1,
            lift_log2: 7,
        },
    };

    /// A sum that took nothing refuses a read that leaves a scale, which would drop it.
    #[test]
    #[should_panic(expected = "should be read under the split the sum opened over it decided")]
    fn a_sum_taking_nothing_refuses_a_read_that_leaves_a_scale() {
        refuse_disagreeing_split(ScaleSplit::default(), TAKEN);
    }

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);
    const K: Dimension = Dimension(2);

    fn shared(scope: &Scope, space: &[(Dimension, usize)]) -> TileExpand {
        Tile::__expand_shared::<f32>(scope, Space::new(space), StageStorage::STRIDED)
    }

    fn packed(scope: &Scope, space: &[(Dimension, usize)], field: Field) -> TileExpand {
        Tile::__expand_smem::<u32>(
            scope,
            Space::new(space),
            field.per_word(),
            StageStorage::STRIDED,
            0,
        )
        .__expand_served_as_method(scope, Packing::Packed { field })
    }

    #[test]
    fn two_decoded_inputs_select_a_tf32_instruction() {
        use crate::ops::matmul::instruction::{
            Instruction,
            tests::{plain, shape},
        };
        use cubecl::ir::{ElemType, FloatKind};

        let scope = test_scope();
        let tf32 = ElemType::Float(FloatKind::TF32);
        let mut device = plain();
        let mut call = shape(16, 16, 8);
        call.a_type = tf32;
        call.b_type = tf32;
        device.features.matmul.cmma.insert(call);
        scope.device_properties(std::sync::Arc::new(device));

        let out = shared(&scope, &[(M, 16), (N, 16)]);
        let words = Field::Float(FloatKind::F32);
        let lhs = packed(&scope, &[(M, 16), (K, 8)], words);
        let rhs = packed(&scope, &[(N, 16), (K, 8)], words);
        let sum = out.__expand_accumulator_with_decoded_method::<f32>(
            &scope,
            &lhs,
            &rhs,
            crate::Semiring::SumProd,
            Some(tf32),
        );
        assert_eq!(
            sum.__expand_sum_instruction_method(&scope),
            Instruction::Cmma
        );
    }

    #[test]
    fn a_scaled_plain_input_selects_its_decoded_stage_element() {
        use crate::ops::matmul::instruction::{
            Instruction,
            tests::{F16, plain, shape},
        };

        let scope = test_scope();
        let mut device = plain();
        device.features.matmul.cmma.insert(shape(16, 16, 16));
        scope.device_properties(std::sync::Arc::new(device));

        let out = shared(&scope, &[(M, 16), (N, 16)]);
        let scale = Procedural::__expand_constant_tile::<f32>(&scope, 0.5);
        let lhs = shared(&scope, &[(M, 16), (K, 16)]).__expand_mul_method(&scope, &scale);
        let rhs = Tile::__expand_shared::<half::f16>(
            &scope,
            Space::new(&[(N, 16), (K, 16)]),
            StageStorage::STRIDED,
        );

        let sum = out.__expand_accumulator_with_decoded_method::<f32>(
            &scope,
            &lhs,
            &rhs,
            crate::Semiring::SumProd,
            Some(F16),
        );
        assert_eq!(
            sum.__expand_sum_instruction_method(&scope),
            Instruction::Cmma
        );
    }

    #[test]
    fn a_decoded_partner_leaves_the_outer_scale_on_the_sum() {
        // On RDNA4 a lane run is optional for one instruction and required for a deeper fragment.
        contract_with_decoded_partner(16);
        contract_with_decoded_partner(32);
    }

    /// Held fragments name no element, so a sum of them against packed values takes the one the
    /// values' fill decodes into.
    #[test]
    fn a_rescaled_sum_of_held_fragments_takes_the_decoded_element() {
        use crate::ops::matmul::instruction::tests::F16;
        use cubecl::quant::scheme::QuantValue;

        rescaled_sum_runs_on_fragments(F16, |scope, space| {
            packed(scope, space, Field::Quant(QuantValue::E2M1))
        });
    }

    #[test]
    fn a_rescaled_sum_against_values_staged_as_stored_keeps_their_element() {
        use cubecl::ir::{ElemType, FloatKind};

        rescaled_sum_runs_on_fragments(ElemType::Float(FloatKind::F32), |scope, space| {
            Tile::__expand_shared::<half::f16>(scope, Space::new(space), StageStorage::STRIDED)
        });
    }

    /// Opens a rescaled sum of held `f16` fragments against `values`, naming `decoded`, on a
    /// device whose fragments multiply `f16`.
    fn rescaled_sum_runs_on_fragments(
        decoded: cubecl::ir::ElemType,
        values: impl Fn(&Scope, &[(Dimension, usize)]) -> TileExpand,
    ) {
        use crate::ops::matmul::instruction::Instruction;
        use crate::ops::matmul::instruction::tests::rdna;
        use crate::tile::accumulator::base::Scratch;
        use cubecl::ir::amd::{AmdMatrixCore, AmdWmma};

        const D: Dimension = Dimension(3);
        let scope = test_scope();
        scope.device_properties(std::sync::Arc::new(rdna()));
        scope.state_mut().target_properties.mma =
            AmdMatrixCore::Wmma(AmdWmma::Rdna4).mma_properties();
        let query = Tile::__expand_shared::<half::f16>(
            &scope,
            Space::new(&[(M, 16), (D, 16)]),
            StageStorage::STRIDED,
        );
        let held = Tile::__expand_placed_accumulator::<f32>(
            &scope,
            Space::new(&[(M, 16), (K, 16)]),
            0,
            Vec::new(),
            &query,
        );
        let out = shared(&scope, &[(M, 16), (N, 16)]);

        let sum = out.__expand_rescaled_accumulator_method::<f32>(
            &scope,
            &held,
            &values(&scope, &[(N, 16), (K, 16)]),
            crate::Semiring::SumProd,
            Scratch::None,
            Some(decoded),
        );

        assert!(matches!(
            sum.__expand_sum_instruction_method(&scope),
            Instruction::Mma { .. }
        ));
    }

    fn contract_with_decoded_partner(k: usize) {
        use crate::Levels;
        use crate::ops::matmul::instruction::tests::{F16, rdna};
        use crate::stage::pipeline::payload::base::{StageRequest, stage_one};
        use crate::stage::rendezvous::base::MeetingExpand;
        use cubecl::ir::FloatKind;
        use cubecl::ir::amd::{AmdMatrixCore, AmdWmma};
        use cubecl::quant::scheme::QuantValue;

        let scope = test_scope();
        scope.device_properties(std::sync::Arc::new(rdna()));
        scope.state_mut().target_properties.mma =
            AmdMatrixCore::Wmma(AmdWmma::Rdna4).mma_properties();
        let out = shared(&scope, &[(M, 16), (N, 16)]);
        let blocks = packed(&scope, &[(M, 16)], Field::Fp8(Fp8Format::E4M3));
        let global = Procedural::__expand_constant_tile::<f32>(&scope, 0.5);
        let codes = packed(&scope, &[(M, 16), (K, k)], Field::Quant(QuantValue::E2M1))
            .__expand_mul_method(&scope, &blocks)
            .__expand_mul_method(&scope, &global)
            .__expand_scales_kept_beside_method(&scope);
        let rhs = packed(&scope, &[(N, 16), (K, k)], Field::Float(FloatKind::F32));

        let decoded = Some(F16);
        let mut sum = out.__expand_accumulator_with_decoded_method::<f32>(
            &scope,
            &codes,
            &rhs,
            crate::Semiring::SumProd,
            decoded,
        );
        let split = sum.carried_scales().taken_on(Side::Lhs);
        assert_eq!(split.sum.outer_level_count, 1);

        let spec = StageSpec {
            level: Levels::leaf(&[(K, k)]).walk_every(&[K]).level(),
            owner: StageOwner::CUBE,
            depth: 0,
            request: StageRequest {
                storage: StageStorage::STRIDED,
                width: None,
                contracted: Some(K),
                decoded,
            },
        };
        let mut left = stage_one::expand(&scope, &codes, spec.clone());
        let mut right = stage_one::expand(&scope, &rhs, spec);
        let meeting = MeetingExpand::Cube;
        meeting.__expand_fill_method(&scope, &mut left, &codes);
        meeting.__expand_fill_method(&scope, &mut right, &rhs);
        sum.__expand_mma_method(&scope, &left, &right);
    }

    /// A `4 × 8` sum over `M × N` that decided `TAKEN` for its `lhs` over `M × K`.
    fn sum_taking(scope: &Scope) -> TileExpand {
        let sum = shared(scope, &[(M, 4), (N, 8)]);
        sum.with_factor(
            sum.carried_scales()
                .clone()
                .taking(TAKEN, ScaleSplit::default()),
        )
    }

    /// `e2m1` codes over `M × K`, under block scales and one value over the operand.
    fn nvfp4_codes(scope: &Scope) -> TileExpand {
        let codes = shared(scope, &[(M, 4), (K, 16)]).__expand_served_as_method(
            scope,
            Packing::Packed {
                field: Field::Quant(cubecl::quant::scheme::QuantValue::E2M1),
            },
        );
        let blocks = shared(scope, &[(M, 4), (K, 16)]);
        let global = Procedural::__expand_constant_tile::<f32>(scope, 0.5);
        codes
            .__expand_mul_method(scope, &blocks)
            .__expand_mul_method(scope, &global)
    }

    /// `[N, K]` values under block scales nested in one scale a column.
    fn under_column_scales(scope: &Scope) -> TileExpand {
        let values = shared(scope, &[(N, 4), (K, 16)]);
        let blocks = shared(scope, &[(N, 4), (K, 16)]);
        let columns = shared(scope, &[(N, 4)]);
        values.__expand_mul_method(scope, &blocks.__expand_mul_method(scope, &columns))
    }

    /// The levels `split_over` reads per line and once over `values`, counted.
    fn split_counts(values: Space) -> (usize, usize) {
        let scope = test_scope();
        let factor = under_column_scales(&scope).carried_scales().clone();
        let (per_line, once) = factor.split_over(&scope, &values);
        (per_line.each_alone().len(), once.each_alone().len())
    }

    #[test]
    fn a_column_scale_over_several_columns_is_read_per_line() {
        assert_eq!(split_counts(Space::new(&[(N, 4), (K, 16)])), (2, 0));
    }

    #[test]
    fn a_column_scale_over_one_column_is_read_once() {
        assert_eq!(split_counts(Space::new(&[(N, 1), (K, 16)])), (1, 1));
    }

    #[test]
    fn a_column_scale_over_columns_of_runtime_extent_is_read_per_line() {
        let values = Space::new(&[(N, 1), (K, 16)]).with_dynamic(&[N]);
        assert_eq!(split_counts(values), (2, 0));
    }

    /// A stage over `space` whose cells `projection` addresses, as a gathered operand's stage is.
    fn gathered(scope: &Scope, space: &[(Dimension, usize)], projection: Projection) -> TileExpand {
        let stage = SmemStage {
            space: Space::new(space),
            vector_size: 1,
            storage: StageStorage::STRIDED,
            units: None,
            alignment: None,
            owner: StageOwner::CUBE,
        };
        let map = RuntimeMap::__expand_integral(scope, projection.physical_rank());
        Memory::__expand_smem_gathered::<f32>(
            scope,
            &stage,
            projection,
            &map,
            false,
            SmallVec::new(),
        )
    }

    /// The reader a leaf builds for `values`, the rhs of a `[M, N]` sum over `K`.
    fn read_as_rhs(scope: &Scope, values: &TileExpand) -> FactorReaderExpand {
        let (rows, cols, depth) = (4, 4, 16);
        let out = Space::new(&[(M, rows), (N, cols)]);
        let lhs = Space::new(&[(M, rows), (K, depth)]);
        let acc_dimensions = MatrixDimensions::accumulator(&out, &lhs);
        let dimensions = MatrixDimensions::trailing(&values.placement().space);
        let matrix = NativeExpand::from_lit(scope, 0usize);
        reader::expand(
            scope,
            values,
            dimensions,
            matrix,
            Side::Rhs,
            out,
            acc_dimensions,
        )
    }

    /// Values of `[M]` under scales of `[K, M]`, `held` of them along `K` in the window.
    fn scaled_through_a_dimension_the_values_lack(held: usize) -> TileExpand {
        let scope = test_scope();
        let of_both = Projection::new(&[K, M], &[PhysicalAxisMap::of(K), PhysicalAxisMap::of(M)]);
        let of_rows = Projection::new(&[M], &[PhysicalAxisMap::of(M)]);
        let values = gathered(&scope, &[(M, 4)], of_rows);
        let scales = gathered(&scope, &[(K, held), (M, 4)], of_both);
        mul::expand(&scope, &values, &scales)
    }

    /// A window one position wide along a dimension the values lack holds one scale a value.
    #[test]
    fn a_scale_held_at_one_position_of_a_dimension_the_values_lack_is_carried() {
        assert_eq!(
            scaled_through_a_dimension_the_values_lack(1)
                .carried_scales()
                .depth(),
            1
        );
    }

    #[test]
    #[should_panic(expected = "the scales vary along")]
    fn a_scale_varying_along_a_dimension_the_values_lack_is_refused() {
        scaled_through_a_dimension_the_values_lack(2);
    }

    /// Groups of `8` along `K` nested under block scales vary across the values, so the reader
    /// reads them per line, where a scale that divides a dimension is refused.
    #[test]
    #[should_panic(expected = "divides a dimension by")]
    fn a_coarser_scale_varying_across_the_values_refuses_dividing_a_dimension() {
        let scope = test_scope();
        let (cols, depth, group) = (4, 16, 8);
        let per_group = Projection::new(
            &[N, K],
            &[PhysicalAxisMap::of(N), PhysicalAxisMap::of(K).over(group)],
        );
        let groups = gathered(&scope, &[(N, cols), (K, depth)], per_group);
        let values = shared(&scope, &[(N, cols), (K, depth)]);
        let blocks = shared(&scope, &[(N, cols), (K, depth)]);

        let scaled =
            values.__expand_mul_method(&scope, &blocks.__expand_mul_method(&scope, &groups));

        read_as_rhs(&scope, &scaled);
    }

    /// Column scales spanning `M`, which only the lhs varies over, nested under block scales vary
    /// across the rhs's columns, so the reader reads them per line and refuses them.
    #[test]
    #[should_panic(expected = "ride the rhs but span [Dimension(0)]")]
    fn a_coarser_scale_varying_across_the_values_refuses_spanning_the_other_operand() {
        let scope = test_scope();
        let (rows, cols, depth) = (4, 4, 16);
        let per_column = Projection::new(&[M, N], &[PhysicalAxisMap::of(N)]);
        let columns = gathered(&scope, &[(M, rows), (N, cols)], per_column);
        let values = shared(&scope, &[(N, cols), (K, depth)]);
        let blocks = shared(&scope, &[(N, cols), (K, depth)]);

        let scaled =
            values.__expand_mul_method(&scope, &blocks.__expand_mul_method(&scope, &columns));

        read_as_rhs(&scope, &scaled);
    }

    /// Scales along `K` nested under block scales that hold one scale a column vary along the
    /// values' lines, so a line of several values lies under several of them.
    #[test]
    #[should_panic(expected = "which its scales address, so one line lies under several scales")]
    fn a_coarser_scale_varying_along_a_line_refuses_a_line_of_several_values() {
        let scope = test_scope();
        let (cols, depth, width) = (4, 16, 4);
        let space = Space::new(&[(N, cols), (K, depth)]);
        let values = Tile::__expand_smem::<f32>(&scope, space, width, StageStorage::STRIDED, 0);
        let per_column = Projection::new(&[N, K], &[PhysicalAxisMap::of(N)]);
        let blocks = gathered(&scope, &[(N, cols), (K, depth)], per_column);
        let depths = shared(&scope, &[(K, depth)]);

        let scaled =
            values.__expand_mul_method(&scope, &blocks.__expand_mul_method(&scope, &depths));

        read_as_rhs(&scope, &scaled);
    }

    /// Words of block scales nested under block scales vary across the values, so a line reads
    /// them one at a time, which they refuse.
    #[test]
    #[should_panic(expected = "these scales are words of block scales")]
    fn a_coarser_scale_of_words_varying_across_the_values_refuses_a_read_per_line() {
        let scope = test_scope();
        let (cols, depth) = (4, 16);
        let words = Packing::Words {
            field: Field::Fp8(Fp8Format::UE8M0),
        };
        let columns =
            Tile::__expand_shared::<u32>(&scope, Space::new(&[(N, cols)]), StageStorage::STRIDED)
                .__expand_served_as_method(&scope, words);
        let values = shared(&scope, &[(N, cols), (K, depth)]);
        let blocks = shared(&scope, &[(N, cols), (K, depth)]);
        let scaled =
            values.__expand_mul_method(&scope, &blocks.__expand_mul_method(&scope, &columns));
        let reader = read_as_rhs(&scope, &scaled);
        let mut origin = Coords::<u32>::__expand_new(&scope);
        for _ in 0..scaled.placement().space.rank() {
            origin.__expand_push_method(&scope, NativeExpand::from_lit(&scope, 0u32));
        }

        reader.per_line.__expand_at_coords_method(
            &scope,
            &origin,
            scaled.placement().space.clone(),
            Guard::Checked,
        );
    }

    /// Codes decoded as they load follow the split the sum decided, read where they lie or out
    /// of a stage that keeps their scales beside them alike.
    #[test]
    fn a_direct_read_and_a_stage_of_codes_follow_one_split() {
        let scope = test_scope();
        let sum = sum_taking(&scope);
        let codes = nvfp4_codes(&scope).__expand_scales_kept_beside_method(&scope);
        let stage = shared(&scope, &[(M, 4), (K, 16)])
            .__expand_served_as_method(&scope, codes.clone().__expand_packing_method(&scope))
            .with_factor(codes.carried_scales().clone());

        let direct = read_following_sum::expand(&scope, &sum, &codes);
        let staged = read_following_sum::expand(&scope, &sum, &stage);

        assert_eq!(direct.carried_scales().decode_split(), TAKEN);
        assert_eq!(staged.carried_scales().decode_split(), TAKEN);
    }

    /// Values a fill decoded keep every scale, so a sum that took some refuses them: the scale
    /// would apply twice.
    #[test]
    #[should_panic(expected = "should be read under the split the sum opened over it decided")]
    fn a_sum_that_took_scales_refuses_a_decoded_read() {
        let scope = test_scope();
        let decoded = shared(&scope, &[(M, 4), (K, 16)]);
        read_following_sum::expand(&scope, &sum_taking(&scope), &decoded);
    }

    /// Read one fragment at a time, codes the sum took the outer level and `2^7` of keep their
    /// block scales and `2^-7`, which the drain's `2^7` takes back.
    #[test]
    fn a_one_fragment_read_keeps_the_block_scales_and_divides_the_taken_lift_out() {
        let scope = test_scope();
        let codes = nvfp4_codes(&scope).__expand_scales_kept_beside_method(&scope);
        let read = read_following_sum::expand(&scope, &sum_taking(&scope), &codes);

        let kept = read.carried_scales().kept_by_decode(&scope);

        assert_eq!(kept.depth(), 2);
        assert_eq!(kept.decode_split(), ScaleSplit::default());
    }

    /// Read one fragment at a time, codes whose sum took nothing keep every level.
    #[test]
    fn a_one_fragment_read_under_no_split_keeps_every_level() {
        let scope = test_scope();
        let kept = nvfp4_codes(&scope).carried_scales().kept_by_decode(&scope);
        assert_eq!(kept.depth(), 2);
    }

    /// Absorbing a tile's whole scale strips its carried scales from the returned tile.
    #[test]
    fn take_whole_scale_strips_carried_scale() {
        let scope = test_scope();
        let values = shared(&scope, &[(M, 4), (K, 16)]);
        let global = Procedural::__expand_constant_tile::<f32>(&scope, 0.5);
        let scaled = values.__expand_mul_method(&scope, &global);
        assert!(scaled.carried_scales().scaled());

        let (stripped, _whole) = take_whole_scale::expand(&scope, &scaled);
        assert!(!stripped.carried_scales().scaled());
    }

    /// Absorbing a whole scale from a tile whose scale varies along a dimension panics at
    /// expansion.
    #[test]
    #[should_panic]
    fn take_whole_scale_refuses_varying_scale() {
        let scope = test_scope();
        let values = shared(&scope, &[(M, 4), (K, 16)]);
        let varying = shared(&scope, &[(M, 4), (K, 16)]);
        let scaled = values.__expand_mul_method(&scope, &varying);
        let _ = take_whole_scale::expand(&scope, &scaled);
    }
}
