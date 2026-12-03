//! The scales a [`Tile`] carries: multiplied in, read, staged and freed.

use cubecl::prelude::*;

use crate::ops::matmul::instruction::FragmentSource;
use crate::stage::pipeline::payload::base::{StageOperand, StageSpec};
use crate::*;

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
/// scales span without varying along it is read at its origin ([`scale_for`]), so a scale
/// broadcasts by omission.
fn check_scale_varies_within(scope: &Scope, values: &Space, scale: &TileExpand) {
    let projection = scale.clone().__expand_projection_method(scope);
    let varied: Vec<Dimension> = scale
        .placement()
        .space
        .dimensions()
        .filter(|&dimension| projection.addresses(dimension))
        .collect();
    assert!(
        varied.iter().all(|&dimension| values.contains(dimension)),
        "Tile::mul: the scales vary along {varied:?} where the values span {:?}; a scale is \
         looked up at the value's coordinates, so every dimension the scales vary along is one of \
         the values'",
        values.dimensions().collect::<Vec<_>>()
    );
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
    #[comptime] contracted_at: Option<ElemType>,
) -> FactorReader {
    intrinsic!(|scope| {
        refuse_codebook(this, "a leaf's read");
        let values = this.placement().space.clone();
        // A line is the run of a load along the innermost dimension; a load stored across several
        // columns is read as their runs, each placed at its own column.
        let vector_size = this.clone().__expand_vector_tile_method(scope).extents()[0].1;
        // The levels the sum takes, and the part of the lift it carries, are its own; the reader
        // multiplies in the rest.
        let split = sum_split(this, scope, contracted_at);
        let (factor, _) = this.carried_scales().split_by(scope, &split);
        if let Some(inner) = factor.innermost_tile() {
            check_innermost_scales(
                &inner,
                scope,
                side,
                &values,
                &out,
                acc_dimensions,
                vector_size,
            );
        }
        // A tile read placed carries its values' lift in its factor: one multiply of the coarse
        // levels, met once, and every value read under the factor even where it has no scale.
        let lift_log2 = this.__expand_codes_method(scope).lift_log2() - split.sum_lift_log2;
        let lift = 2f64.powi(lift_log2);
        let coarse = coarse_under_lift(scope, factor.coarse(scope), lift);
        FactorReaderExpand {
            coarse,
            inner: factor.innermost(),
            scaled: factor.scaled() || lift != 1.0,
            values,
            dimensions,
            vector_size,
            matrix,
        }
    })
}

/// Refuses innermost scales `inner` a leaf cannot read under `values`: scales that divide a
/// dimension, that do not ride `side` of `out`, or that one line of `vector_size` values spans
/// several of.
fn check_innermost_scales(
    inner: &TileExpand,
    scope: &Scope,
    side: Side,
    values: &Space,
    out: &Space,
    acc_dimensions: MatrixDimensions,
    vector_size: usize,
) {
    let projection = inner.clone().__expand_projection_method(scope);
    check_scales_omit_rather_than_divide(&projection);
    check_scales_ride(side, &inner.placement().space, out, acc_dimensions);
    let innermost = values.dimension_at(values.rank() - 1);
    assert!(
        vector_size == 1 || !projection.addresses(innermost),
        "Tile::mul: a line runs {vector_size} values along {innermost:?}, which its \
         scales address, so one line lies under several scales; serve the factor one \
         value a line, or omit {innermost:?} from the scales"
    );
}

/// `coarse` under the values' `lift`: as it is where the lift is one.
fn coarse_under_lift(scope: &Scope, coarse: NativeExpand<f32>, lift: f64) -> NativeExpand<f32> {
    if lift == 1.0 {
        coarse
    } else {
        lifted(scope, coarse, lift)
    }
}

/// `coarse` times the values' `lift`, a power of two.
fn lifted(scope: &Scope, coarse: NativeExpand<f32>, lift: f64) -> NativeExpand<f32> {
    let lift: NativeExpand<f32> =
        cubecl::ir::ExpandValue::constant(lift.into(), f32::elem_type(scope)).into();
    MulExpand::__expand_mul_method(coarse, scope, lift)
}

/// The split of these values' scales between a decode that lands them in `stage` and the sum
/// they are contracted into, as their [`Decoder`] plans it: the fill of a stage, a leaf's read and
/// the opening of the sum all take it from there.
fn split_of(
    this: &TileExpand,
    scope: &Scope,
    stage: Option<ElemType>,
    share: SumShare,
) -> ScaleSplit {
    let site = DecodeSite { into: stage, share };
    Decoder::of(this, scope, site, None).plan().split
}

/// [`Tile::with_kept_scales`].
#[cube]
pub fn with_kept_scales(this: &Tile, #[comptime] split: ScaleSplit) -> Tile {
    intrinsic!(|scope| {
        let (kept, _) = this.carried_scales().split_by(scope, &split);
        this.with_factor(kept)
    })
}

/// [`Tile::with_operand_scales`].
#[cube]
pub fn with_operand_scales(sum: &Tile, lhs: &Tile, rhs: &Tile) -> Tile {
    intrinsic!(|scope| {
        let mut out = sum.clone();
        let mut lift_log2 = 0;
        for (operand, other) in [(lhs, rhs), (rhs, lhs)] {
            let Some(split) = opened_split(operand, scope, other) else {
                continue;
            };
            let (_, taken) = operand.carried_scales().split_by(scope, &split);
            for scale in taken.each_alone() {
                out = mul::expand(scope, &out, &scale);
            }
            lift_log2 += split.sum_lift_log2;
        }
        if lift_log2 != 0 {
            let lift = Procedural::__expand_power_of_two_tile(scope, lift_log2);
            out = mul::expand(scope, &out, &lift);
        }
        let taking = out.carried_scales().clone().taking_operand_splits();
        *out.carried_scales_mut() = taking;
        out
    })
}

/// The split of `operand`'s scales a sum opened over it and `other` takes its part of, as the
/// reader of its source plans it ([`SumShare::of_source`]), contracted at the element their
/// fragments meet `other`'s at. `None` for codes a block-scaled instruction reads as stored, and
/// for a product held in fragments.
fn opened_split(operand: &TileExpand, scope: &Scope, other: &TileExpand) -> Option<ScaleSplit> {
    let source = fragment_source::expand(scope, operand);
    let other = fragment_source::expand(scope, other);
    let share = SumShare::of_source(source, other)?;
    Some(split_of(operand, scope, source.element(other), share))
}

/// The split of these values a leaf reads where its sum contracts them at `contracted_at`, as
/// the sum's opening computes it; every level kept where the sum takes none (`None`).
fn sum_split(this: &TileExpand, scope: &Scope, contracted_at: Option<ElemType>) -> ScaleSplit {
    match contracted_at {
        Some(stage) => split_of(this, scope, Some(stage), SumShare::Opened),
        None => ScaleSplit::whole(this.carried_scales().depth(), ProductsRead::Decoded),
    }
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

/// [`Tile::read_as`].
#[cube]
pub fn read_as(this: &Tile, #[comptime] codes: CodeDecode) -> Tile {
    intrinsic!(|_| {
        let mut out = this.clone();
        if let TileKindExpand::Memory(memory) = out.kind_mut() {
            memory.store_mut().set_read_as(codes);
        }
        out
    })
}

/// [`Tile::read_with`].
#[cube]
pub fn read_with(this: &Tile, #[comptime] instructions: DecodeInstructions) -> Tile {
    intrinsic!(|_| {
        let mut out = this.clone();
        if let TileKindExpand::Memory(memory) = out.kind_mut() {
            memory.store_mut().set_decode_instructions(instructions);
        }
        out
    })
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
            // Decoded by the fill: the element its stage holds where the reader stated it,
            // which then names the fragments whatever the other operand is.
            _ => match this.carried_scales().decoded_element() {
                Some(element) => FragmentSource::Values(element),
                None => FragmentSource::Decoded,
            },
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
        // A fill that decodes the operand under a split sending part of its scales to the sum
        // marks the stage, which a contraction into a sum that takes none refuses; so does a
        // stage of codes whose lane runs or steps leave the sum the levels outside the innermost.
        let packing = stage.__expand_packing_method(scope);
        let owes = match operand.__expand_decodes_into_method(scope, packing) {
            true => stage_fill_owes_sum(operand, scope, stage.element()),
            false => {
                operand.__expand_scales_beside_method(scope) && codes_stage_owes_sum(operand, scope)
            }
        };
        if owes {
            let owing = stage.carried_scales().clone().owing_sum();
            *stage.carried_scales_mut() = owing;
        }
        stage
    })
}

/// Whether a stage fill decoding `operand` into `element` leaves part of its scales to the sum,
/// as [`Tile::dequantize_stage_from`] splits them.
fn stage_fill_owes_sum(operand: &TileExpand, scope: &Scope, element: ElemType) -> bool {
    let levels = operand.carried_scales().scale_levels(scope);
    split_of(operand, scope, Some(element), SumShare::Opened).sends_to_sum(&levels)
}

/// Whether a stage of `operand`'s codes, its block scales kept beside them, leaves the sum the
/// levels outside the innermost, as a lane run or a step splits them; the element they land in is
/// the other operand's, which the stage does not know, so only the levels count, not the lift.
fn codes_stage_owes_sum(operand: &TileExpand, scope: &Scope) -> bool {
    let levels = operand.carried_scales().scale_levels(scope);
    split_of(operand, scope, None, SumShare::OpenedInnermost).sends_to_sum(&levels)
}

/// [`Tile::refuse_scales_the_sum_drops`].
#[cube]
pub fn refuse_scales_the_sum_drops(this: &Tile, lhs: &Tile, rhs: &Tile) {
    intrinsic!(|scope| {
        let takes = this.carried_scales().takes_operand_splits();
        // A sum in memory reads its operands under every level ([`Tile::reader`]); a sum its
        // planes hold reads them under the split.
        let reads_split = !matches!(this.kind(), TileKindExpand::Memory(_));
        for (operand, other) in [(lhs, rhs), (rhs, lhs)] {
            let read_split = reads_split
                && opened_split(operand, scope, other).is_some_and(|split| {
                    split.sends_to_sum(&operand.carried_scales().scale_levels(scope))
                });
            check_sum_takes_owed_scales(takes, operand.carried_scales().owes_sum() || read_split);
        }
    })
}

/// Refuses a contraction into a sum that takes no operand's sum-side scales (`takes`) of an
/// operand whose decode or read leaves part of its scales to the sum (`owes`).
pub(crate) fn check_sum_takes_owed_scales(takes: bool, owes: bool) {
    assert!(
        takes || !owes,
        "Tile::mma: the sum should take every scale its operands' decode leaves to it, and this \
         sum, opened by `stage_accumulator`, `placed_accumulator` or `held_factor_accumulator`, \
         or a window in memory, takes none, while an operand's fill or read leaves it a level \
         one value over the operand or part of its lift ([`ScaleSplit`]); open the sum with \
         `accumulator` or `rescaled_accumulator`, or bind the operand's outer scale on the sum \
         itself"
    );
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
        // A recipe's scale is its value at the coordinates, as the lift a split leaves the sum is.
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
            push_unspanned(&mut own, comptime!(&projection), dimension);
        }
    }
    own
}

/// The coordinate of scales along `dimension`, which the values they scale do not span: the
/// first, the scales `projection` lays out not varying along it.
#[cube]
fn push_unspanned(
    own: &mut Coords<u32>,
    #[comptime] projection: &Projection,
    #[comptime] dimension: Dimension,
) {
    comptime!(assert!(
        !projection.addresses(dimension),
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
    let decoder = this.field_decoder();
    match comptime!(packing) {
        Packing::Packed { field } => {
            let per_word = comptime!(field.per_word() as u32);
            let position = position_in_load(this, coords);
            decoder.decode_field::<S>(word, position % per_word)
        }
        Packing::Plain => decoder.decode_field::<S>(word, 0u32.runtime()),
        Packing::Words { .. } => {
            panic!("Tile::scale_in_word: a tile holding whole words is read as its words")
        }
    }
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
    let per_word = comptime!(field.per_word() as u32);
    let words_wide = comptime!(packing.physical(width));
    let size!(WP) = words_wide;
    let words = this.nd_words::<WP>(guard).read(load.index(coords, &space));
    let word = if words_wide > 1 {
        words.extract_dynamic((position / per_word).cast::<usize>())
    } else {
        words.extract(0usize)
    };
    this.field_decoder()
        .decode_field::<S>(word, position % per_word)
}

#[cfg(test)]
mod tests {
    use super::check_sum_takes_owed_scales;

    /// A sum opened taking its operands' sum-side scales takes what a fill leaves it.
    #[test]
    fn a_sum_taking_operand_splits_takes_an_owing_operand() {
        check_sum_takes_owed_scales(true, true);
    }

    /// A sum taking none contracts an operand whose decode keeps every level.
    #[test]
    fn a_sum_taking_none_takes_an_operand_owing_nothing() {
        check_sum_takes_owed_scales(false, false);
    }

    /// A stage accumulator, or a window in memory, refuses an operand whose fill or read leaves
    /// it a scale it would lose.
    #[test]
    #[should_panic(expected = "the sum should take every scale")]
    fn a_sum_taking_none_refuses_an_owing_operand() {
        check_sum_takes_owed_scales(false, true);
    }
}
