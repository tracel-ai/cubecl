//! The block-scaled manual mma: packed codes under block scales, contracted by the device's
//! block-scaled instruction of the form the blueprint states ([`BlockScaledOperands`]): NVFP4's
//! `e2m1` under `e4m3` scales of sixteen, MXFP4's and MXFP8's under `ue8m0` scales of
//! thirty-two, or any other the device takes.

use crate::algebra::constant::{Integer, IntegerExpand};
use crate::tile::kind::base::TileKindExpand;
use crate::tile::kind::memory::base::Guard;
use crate::tile::kind::plane::mma::base::{
    engine_under_io, fragment_move_engine, memory_of_window,
};
use cubecl::quant::scheme::QuantValue;
use cubecl::{
    cmma::{MatrixIdent, MatrixLayout, MmaDefinition},
    ir::{ElemType, FloatKind},
    prelude::*,
};

use cubecl_std::tensor::layout::CoordsDyn;

use super::widths::*;
use crate::operand::copy_engine::{CopyEngine, MemoryKind, MoveDestination, MoveFill, MoveSource};
use crate::operand::packing::{Field, Packing};
use crate::ops::matmul::instruction::{BlockScaledOperands, MmaShape, code_of};
use crate::space::base::Space;
use crate::space::dimension::Dimension;
use crate::space::matrix::MatrixDimensions;
use crate::tile::base::Tile;
use crate::tile::factor::Factor;
use crate::tile::kind::base::TileKind;
use crate::tile::kind::memory::view::masked::Masked;
use crate::tile::kind::memory::view::matrix::TileMatrix;
use crate::tile::kind::plane::load_matrix::{LDMATRIX_ROW_BYTES, ldmatrix_lane, window_cell};
use crate::tile::kind::plane::mma::base::MmaFragmentSpec;
use crate::tile::kind::raw::{Raw, Registers};

/// Words one `ldmatrix` row holds.
const LDMATRIX_ROW_WORDS: usize = LDMATRIX_ROW_BYTES / size_of::<u32>();

/// Bind a block-scaled fragment's widths in role `ident`: its values' and its scales'.
#[cube]
pub fn register_scaled_sizes(
    def: &MmaDefinition<LhsCodes, RhsCodes, f32>,
    #[comptime] ident: MatrixIdent,
) {
    let values = def.vector_size(ident);
    let scales = def.scales_vector_size();
    intrinsic!(|scope| {
        match ident {
            MatrixIdent::A => scope.register_size::<NLB>(values),
            MatrixIdent::B => scope.register_size::<NRB>(values),
            MatrixIdent::Accumulator => {
                panic!("MmaData::block_scaled: an accumulator carries no scales")
            }
        }
        scope.register_size::<NSB>(scales);
    });
}

/// Bind the elements `form` names: each role's codes and the scales', so either fragment's
/// instruction names both inputs.
#[cube]
pub fn register_scaled_elements(#[comptime] form: BlockScaledOperands) {
    intrinsic!(|scope| {
        scope.register_type::<LhsCodes>(ElemType::Float(form.lhs));
        scope.register_type::<RhsCodes>(ElemType::Float(form.rhs));
        scope.register_type::<BlockScale>(ElemType::Float(form.scales));
    });
}

/// The device's block-scaled instruction of `m × n × k` over `form`'s codes under its scales,
/// summing in `CD`: one scale every `form.block` values of `k`.
#[cube]
pub fn block_scaled_definition<CD: Numeric>(
    #[comptime] form: BlockScaledOperands,
    #[comptime] shape: MmaShape,
) -> MmaDefinition<LhsCodes, RhsCodes, CD> {
    let MmaShape { m, n, k } = shape;
    MmaDefinition::<LhsCodes, RhsCodes, CD>::new_scaled::<BlockScale>(
        m,
        n,
        k,
        k / form.block_value_count,
    )
}

/// Refuses `src`, loaded into a fragment of `T` in role `ident`, as an operand of the device's
/// block-scaled instruction of `m × n × k` over `form` ([`MmaOperands::BlockScaled`]) unless it
/// is one: packed codes in shared memory, the ones a register of the instruction holds for
/// `ident` and as many to a word, under one level of scales, one every `form.block` values of
/// `k`, served as stored, on a device that offers the instruction.
/// A fragment already loaded passes: it was refused or admitted as it loaded, and holds the
/// instruction's registers rather than the values it loaded them from.
///
/// The leaf reads each block's scale at its first value and hands it over as `form.scales`, so
/// the scales must cover `form.block` values of `k` or a multiple of it, each exact in that type.
/// Scales stored as [words](Packing::Words) are handed over a word at a time, so a word must be
/// of the instruction's scale type and hold a whole multiple of one step's scales. A per-tensor factor
/// above them is the product's to apply: the instruction holds one level.
///
/// # Assumptions
///
/// Word-packed scales are aligned to `step_scales` (`k / form.block_value_count`): every step's
/// scales lie within a single `u32` word rather than straddling two words.
#[cube]
pub fn assert_block_scaled<T: Numeric>(
    src: &Tile,
    #[comptime] form: BlockScaledOperands,
    #[comptime] ident: MatrixIdent,
    #[comptime] shape: MmaShape,
) {
    match &src.kind() {
        TileKind::PlaneTile(_) => {}
        TileKind::Memory(_)
        | TileKind::TmaGmem(_)
        | TileKind::Procedural(_)
        | TileKind::Lines(_)
        | TileKind::PlanePartition(_) => refuse_unless_block_scaled::<T>(src, form, ident, shape),
    }
}

/// [`assert_block_scaled`] of an operand still in memory.
/// One refusal of a block-scaled load: whether it holds, and the reason it names, each
/// evaluated only once the refusals before it have not held.
type Refusal<'a> = (&'a dyn Fn() -> bool, &'a dyn Fn() -> String);

#[cube]
fn refuse_unless_block_scaled<T: Numeric>(
    src: &Tile,
    #[comptime] form: BlockScaledOperands,
    #[comptime] ident: MatrixIdent,
    #[comptime] shape: MmaShape,
) {
    let packing = src.packing();
    let shared = src.is_shared();
    let levels = src.factor_levels();
    let word_field = src.innermost_factor().word_field();
    let MmaShape { m, n, k } = shape;
    let offered = offers_block_scaled(form, shape);
    let as_stored = served_as_stored::<T>();
    let registers = codes_per_register(form, ident, shape);
    // Packed `e2m1` widens to one byte a code: two registers' codes to a stored word.
    let widens = comptime!(form.widens(
        ident,
        match packing {
            Packing::Packed { field } => field.code(),
            Packing::Plain | Packing::Words { .. } => None,
        }
    ));
    let widening = comptime!(1 + usize::from(widens));
    let scale_field = comptime!(Field::of_float(form.scales));
    let invalid_word_divisor = src.innermost_factor().invalid_word_divisor(
        comptime!(contraction_dims(&src.placement().space, k).unwrap_or_default()),
        scale_field.per_word(),
        form.block_value_count,
    );
    comptime!({
        let held = form.codes(ident);
        let stored = match packing {
            Packing::Packed { field } => field.code().map(|code| (code, field.per_word())),
            Packing::Plain | Packing::Words { .. } => None,
        };
        let step_scales = k / form.block_value_count;
        // Each refusal, in the order they are checked: the first that holds is the one named.
        let refusals: [Refusal<'_>; 11] = [
            (&|| !offered, &|| {
                format!(
                    "the device offers no block-scaled instruction of {m}x{n}x{k} over {form:?}"
                )
            }),
            (&|| ElemType::Float(held).size_bits() != 8, &|| {
                format!(
                    "a register of the instruction holds its {held:?} codes one a byte, which no \
                     packed word stores"
                )
            }),
            (
                &|| {
                    stored.map(|(code, _)| code)
                        != if widens {
                            Some(QuantValue::E2M1)
                        } else {
                            code_of(held)
                        }
                },
                &|| format!("the operand is stored as {packing:?}, not packed {held:?} codes"),
            ),
            (
                &|| stored.map(|(_, per_word)| per_word) != Some(registers * widening),
                &|| {
                    format!(
                        "the operand stores {packing:?} words, and a register of the instruction \
                     holds {registers} {held:?} codes, widened {widening} to a stored word"
                    )
                },
            ),
            (&|| !as_stored, &|| {
                "the operand is served at a 16-bit float, which a fragment decodes the codes into \
                 as it loads; state the instruction's operands `MmaOperands::Plain`"
                    .to_string()
            }),
            (&|| !shared, &|| {
                "the operand is not in shared memory; stage it as stored".to_string()
            }),
            (&|| levels != 1, &|| {
                format!(
                    "the operand carries {levels} levels of scales and the instruction reads \
                     one; take the coarser ones out for the sum (`Tile::factor`)"
                )
            }),
            (&|| !k.is_multiple_of(form.block_value_count), &|| {
                format!(
                    "a depth of {k} is not whole blocks of {}",
                    form.block_value_count
                )
            }),
            (
                &|| word_field.is_some_and(|field| field != scale_field),
                &|| {
                    format!(
                        "the scales are words of {word_field:?}, and the instruction reads {:?}",
                        form.scales
                    )
                },
            ),
            (
                &|| word_field.is_some_and(|field| !field.per_word().is_multiple_of(step_scales)),
                &|| {
                    format!(
                        "a word holds {} scales, which is not a whole multiple of one step's \
                         {step_scales}",
                        scale_field.per_word()
                    )
                },
            ),
            (
                &|| word_field.is_some() && invalid_word_divisor.is_some(),
                &|| {
                    let (pa, divisor) = invalid_word_divisor.unwrap();
                    format!(
                        "the word-packed scales' contraction axis {pa} has divisor {divisor:?}, \
                         expected static {} or {}",
                        scale_field.per_word(),
                        scale_field.per_word() * form.block_value_count,
                    )
                },
            ),
        ];
        let decline = refusals
            .into_iter()
            .find(|(refused, _)| refused())
            .map(|(_, why)| why());
        if let Some(decline) = decline {
            panic!("MmaOperands::BlockScaled: {decline}");
        }
    });
}

/// Codes one register of the block-scaled instruction of `m × n × k` over `form` holds in role
/// `ident`.
#[cube]
fn codes_per_register(
    #[comptime] form: BlockScaledOperands,
    #[comptime] ident: MatrixIdent,
    #[comptime] shape: MmaShape,
) -> comptime_type!(usize) {
    register_scaled_elements(form);
    let def = block_scaled_definition::<f32>(form, shape);
    let elements = def.vector_size(ident);
    comptime!(elements * BlockScaledOperands::values_per_element(form.codes(ident)))
}

/// Whether a fragment of `T` holds the codes as they are stored, which the block-scaled
/// instruction reads: anything but a float of 16 bits or more, which a fragment decoding the
/// codes into a 16-bit instruction's operand holds instead.
// `T` is read by the expansion, which is where a type has its element.
#[allow(clippy::extra_unused_type_parameters)]
#[cube]
fn served_as_stored<T: Numeric>() -> comptime_type!(bool) {
    intrinsic!(|scope| {
        !matches!(
            T::elem_type(scope),
            ElemType::Float(FloatKind::F16 | FloatKind::BF16 | FloatKind::F32 | FloatKind::TF32)
        )
    })
}

/// Whether the device offers the block-scaled instruction of `m × n × k` over `form`, read off
/// its properties at expansion.
#[cube]
fn offers_block_scaled(
    #[comptime] form: BlockScaledOperands,
    #[comptime] shape: MmaShape,
) -> comptime_type!(bool) {
    intrinsic!(|scope| {
        let wanted = form.instruction(shape.m, shape.n, shape.k);
        scope
            .state()
            .device_properties
            .as_ref()
            .is_some_and(|properties| properties.features.matmul.scaled_mma.contains(&wanted))
    })
}

/// Load a block-scaled operand of `form`: each unit's words of `src`'s stored codes where the
/// instruction places its registers, each a run of a word's codes along `k`, and the scales of the
/// row (for `A`) or column (for `B`) its scale register serves, one every `form.block` values of
/// the instruction's `k`. `spec.layout` is the window's: an `A` read along its rows, a `B` along
/// its columns where it lies col-major, the stored words running along `k` either way.
///
/// The words come in one `ldmatrix` for the whole fragment where `spec.io` lets the role load
/// through it and a stage in shared memory holds them ([`load_block_scaled_ldmatrix`]); a word at a time
/// otherwise.
///
/// Scales stored as [words](Packing::Words) covering one or more whole steps, as a checkpoint
/// packs them, are one load each (shifted to byte zero when a step reads fewer than a full word);
/// scales stored one to a value are read and narrowed one at a time.
#[cube]
pub fn load_block_scaled<C: Scalar, NV: Size, NS: Size>(
    src: &Tile,
    values: &mut Array<Vector<C, NV>>,
    scales: &mut Array<Vector<BlockScale, NS>>,
    #[comptime] form: BlockScaledOperands,
    #[comptime] ident: MatrixIdent,
    #[comptime] spec: MmaFragmentSpec,
) {
    let MmaFragmentSpec {
        shape, layout, io, ..
    } = spec;
    let MmaShape { m, n, k } = shape;
    let def = block_scaled_definition::<f32>(form, shape);
    let space = comptime!(src.placement().space.clone());
    // The window's rows are the served dimension, its columns the contraction, however many
    // dimensions make it up: a block-split space states `k` as its blocks and the position inside
    // one.
    let rows = comptime!(match ident {
        MatrixIdent::A => m,
        MatrixIdent::B => n,
        MatrixIdent::Accumulator => {
            panic!("MmaData::load_block_scaled: an accumulator carries no scales")
        }
    });
    let dimensions = comptime!(MatrixDimensions::new(&space, rows, k).unwrap_or_else(|no| {
        panic!("MmaData::load_block_scaled: a block-scaled window is its rows by `k`: {no}")
    }));
    // The window's own `(row, col)` of the matrix's `(row, col)`: a col-major window is the
    // operand's matrix transposed.
    let transposed = comptime!(match layout {
        MatrixLayout::RowMajor => false,
        MatrixLayout::ColMajor => true,
        MatrixLayout::Undefined => {
            panic!("MmaData::load_block_scaled: a block-scaled window is row- or col-major")
        }
    });
    comptime!(assert!(
        (ident == MatrixIdent::A) != transposed,
        "MmaData::load_block_scaled: the instruction reads both operands along `k`, so a \
         block-scaled window holds its words along `k`: an `A` row-major and a `B` col-major"
    ));
    // A register of the instruction is one stored word (`assert_block_scaled`); the window may be
    // read a whole line of words at a time, up to the sixteen bytes one unit reads at once.
    let packing = src.packing();
    let per_word = comptime!(match packing {
        Packing::Packed { field } => field.per_word(),
        Packing::Plain | Packing::Words { .. } => {
            panic!("MmaData::load_block_scaled: a block-scaled operand is packed codes")
        }
    });
    let widens = comptime!(form.widens(
        ident,
        match packing {
            Packing::Packed { field } => field.code(),
            Packing::Plain | Packing::Words { .. } => None,
        }
    ));
    let load = src.vector_tile();
    let line_words = comptime!(load.values() / per_word);
    comptime!(assert!(
        load.values().is_multiple_of(per_word) && LDMATRIX_ROW_WORDS.is_multiple_of(line_words),
        "MmaData::load_block_scaled: a register of the instruction is one stored word, {per_word} \
         codes, read out of lines of whole words up to sixteen bytes; this window is read {} \
         values a load",
        load.values()
    ));
    let size!(WP) = line_words;
    let words = src.nd_words::<WP>(comptime!(Guard::Checked));
    let unit = UNIT_POS_PLANE;
    let shared = src.is_shared();
    let gathered = src.gathered();
    let target = comptime::target_properties().comptime();
    let chosen = fragment_move_engine(
        comptime!(words_source(shared, gathered, line_words)),
        comptime!(MoveDestination {
            memory: MemoryKind::OperandFragment,
            space: space.clone(),
            line_bits: target.mma.register_size_bits as usize,
            element: WORD_CELL,
        }),
    );
    // `ldmatrix` hands a unit eight consecutive codes, where a widened register holds four from
    // each half of the unit's run.
    let engine = comptime!(if widens {
        CopyEngine::Units
    } else {
        engine_under_io(chosen, io, ident)
    });
    let window = comptime!(CodesWindow {
        form,
        ident,
        dimensions,
        transposed,
        line_words,
        per_word,
        widens,
    });
    match engine {
        CopyEngine::LoadMatrix => load_block_scaled_ldmatrix(src, &words, values, &def, window),
        CopyEngine::Units => load_block_scaled_words(src, &words, values, &def, unit, window),
        CopyEngine::AsyncCopy | CopyEngine::Tma => comptime!(panic!(
            "MmaData::load_block_scaled: a fragment should be loaded by the units or by `ldmatrix`"
        )),
    }
    load_block_scales::<NS>(src, scales, &def, unit, form, ident, &space, dimensions, k);
}

/// The window a block-scaled operand's codes load from.
#[derive(Copy, Clone, Debug, Hash, PartialEq, Eq)]
struct CodesWindow {
    /// The instruction's form.
    pub form: BlockScaledOperands,
    /// The operand's role.
    pub ident: MatrixIdent,
    /// Where the window's rows and `k` lie.
    pub dimensions: MatrixDimensions,
    /// Whether the window lies transposed to the matrix.
    pub transposed: bool,
    /// The stored words one of the window's lines holds, in words.
    pub line_words: usize,
    /// The codes one word holds, in codes.
    pub per_word: usize,
    /// Whether the codes widen to `e4m3` bytes as they load.
    pub widens: bool,
}

/// The cell a block-scaled operand's words move through `ldmatrix` as: pairs of 16-bit cells.
const WORD_CELL: ElemType = ElemType::Float(FloatKind::F16);

/// A block-scaled operand's words, out of a window `shared` or not, `gathered` or not, read
/// `line_words` words a line, as a fragment load reads them: as they are stored.
fn words_source(shared: bool, gathered: bool, line_words: usize) -> MoveSource {
    MoveSource {
        memory: memory_of_window(shared),
        fill: MoveFill::AsStored,
        line_bits: line_words * u32::BITS as usize,
        edge: None,
        lies_in_order: !gathered,
        tensor_map: None,
    }
}

/// [`load_block_scaled`]'s scales of the row of `A` or the column of `B` this unit's scale
/// register serves, its scales along `k` one a block: a word's load where they are stored as
/// words, one scale at a time otherwise.
#[cube]
fn load_block_scales<NS: Size>(
    src: &Tile,
    scales: &mut Array<Vector<BlockScale, NS>>,
    def: &MmaDefinition<LhsCodes, RhsCodes, f32>,
    unit: u32,
    #[comptime] form: BlockScaledOperands,
    #[comptime] ident: MatrixIdent,
    #[comptime] space: &Space,
    #[comptime] dimensions: MatrixDimensions,
    #[comptime] k: usize,
) {
    let served = def.scales_index(unit, ident);
    let factor = src.innermost_factor();
    let packed_scales = factor.holds_words();
    scales[0] = if comptime!(packed_scales) {
        scale_word::<NS>(&factor, served, form, space, dimensions, k)
    } else {
        block_scales::<NS>(
            &factor,
            served,
            space,
            dimensions,
            k / form.block_value_count,
            form.block_value_count,
        )
    };
}

/// [`load_block_scaled`]'s codes a word at a time, each register's word picked out of the line
/// of words that holds it.
#[cube]
fn load_block_scaled_words<C: Scalar, WP: Size, NV: Size>(
    src: &Tile,
    words: &Masked<'_, Vector<u32, WP>, CoordsDyn>,
    values: &mut Array<Vector<C, NV>>,
    def: &MmaDefinition<LhsCodes, RhsCodes, f32>,
    unit: u32,
    #[comptime] window: CodesWindow,
) {
    let CodesWindow {
        form,
        ident,
        dimensions,
        transposed,
        line_words,
        per_word,
        widens,
    } = window;
    let space = comptime!(src.placement().space.clone());
    let load = src.vector_tile();
    // An element of the register holds `per_element` codes: an `e2m1x2` two.
    let per_register = def.vector_size(ident);
    let per_element = comptime!(BlockScaledOperands::values_per_element(form.codes(ident)));
    let registers = def.vectors_per_lane(ident);
    #[unroll]
    for i in 0..registers {
        let (row, col) = def.position_of_nth(
            unit,
            comptime!((i * per_register * per_element) as u32),
            ident,
        );
        let (window_row, window_col) = window_cell(row, col, transposed);
        let at =
            TileMatrix::value_coords(window_row, window_col, 0usize, &space, dimensions, 1usize);
        // The window's columns run along `k` whichever its layout.
        let line = words.read(load.index(&at, &space));
        let word = window_col / comptime!(per_word as u32) % comptime!(line_words as u32);
        let stored = line.extract_dynamic(word.cast::<usize>());
        // A widened register's four codes are the low or high 16 bits of its word.
        let register = if comptime!(widens) {
            e2m1_codes_to_e4m3(stored >> (window_col % comptime!(per_word as u32) / 4u32 * 16u32))
        } else {
            stored
        };
        values[i] = Vector::<C, NV>::reinterpret(register);
    }
}

/// The four `e2m1` codes in the low 16 bits of `word`, one `e4m3` byte each, in order. Every `e2m1`
/// value is an `e4m3` one: a code's exponent and mantissa bits are `e4m3`'s two exponent and top
/// mantissa bits under a bias of six more, and only the subnormal pair (`0`, `0.5`) is set apart.
#[cube(harness)]
pub fn e2m1_codes_to_e4m3(word: u32) -> u32 {
    // Spread the four low nibbles to the low nibble of each byte; the upper half is another
    // register's codes.
    let half = word & 0xFFFFu32;
    let pairs = (half | (half << 8u32)) & 0x00FF00FFu32;
    let bytes = (pairs | (pairs << 4u32)) & 0x0F0F0F0Fu32;
    let magnitude = bytes & 0x07070707u32;
    let sign = (bytes & 0x08080808u32) << 4u32;
    // Exponent bits 1 or 2 set: a normal code, `0x30 + magnitude * 4`; no carry leaves a byte.
    let normal = ((magnitude >> 1u32) | (magnitude >> 2u32)) & 0x01010101u32;
    let kept = normal * 0xFFu32;
    let shifted = ((magnitude << 2u32) + 0x30303030u32) & kept;
    // Magnitude one is `0.5`, `0x30`.
    let half_value = (magnitude & (normal ^ 0x01010101u32)) * 0x30u32;
    shifted | half_value | sign
}

/// The trailing dimensions of `space` forming the contraction of extent `k`, including any
/// unit-extent block dimension immediately outside the inner block dimension (e.g. `KB = 1` in
/// MXFP8 `16×8×32`), or `None` when no trailing group has product `k`.
fn contraction_dims(space: &Space, k: usize) -> Option<Vec<Dimension>> {
    let rank = space.rank();
    let mut start = rank;
    let mut trailing = 1;
    while start > 0 && trailing < k {
        start -= 1;
        trailing *= space.extent_at(start);
    }
    if trailing != k {
        return None;
    }
    while start > 0 && space.extent_at(start - 1) == 1 {
        start -= 1;
    }
    Some((start..rank).map(|p| space.dimension_at(p)).collect())
}

/// The step's scales for row `served`, read straight as stored and shifted right to byte zero when
/// a step reads fewer scales than a word (`assert_block_scaled` holds a word to a whole multiple
/// of a step's scales).
///
/// # Assumptions
///
/// The step's starting scale position is aligned to `step_scales` (`k / form.block_value_count`),
/// so all `step_scales` scales of this step lie within the single `u32` word read at `served`.
#[cube]
fn scale_word<NS: Size>(
    factor: &Factor,
    served: u32,
    #[comptime] form: BlockScaledOperands,
    #[comptime] space: &Space,
    #[comptime] dimensions: MatrixDimensions,
    #[comptime] k: usize,
) -> Vector<BlockScale, NS> {
    let at = TileMatrix::value_coords(served, 0u32.runtime(), 0usize, space, dimensions, 1usize);
    let raw = factor.word_at(&at, space.clone());
    let scale_bits = comptime!(ElemType::Float(form.scales).size_bits());
    let per_word = comptime!(u32::BITS as usize / scale_bits);
    let step_scales = k / form.block_value_count;
    let word = if step_scales == per_word {
        raw
    } else {
        let along = comptime!(contraction_dims(space, k).unwrap_or_default());
        raw >> (factor.word_residue_modulo(along, per_word, form.block_value_count)
            * comptime!(scale_bits as u32))
    };
    Vector::<BlockScale, NS>::reinterpret(word)
}

/// The step's `blocks` scales of row `served`, one a block of `block` along `k`, each read and
/// narrowed on its own.
#[cube]
fn block_scales<NS: Size>(
    factor: &Factor,
    served: u32,
    #[comptime] space: &Space,
    #[comptime] dimensions: MatrixDimensions,
    #[comptime] blocks: usize,
    #[comptime] block: usize,
) -> Vector<BlockScale, NS> {
    let mut register = Vector::<BlockScale, NS>::empty();
    #[unroll]
    for b in 0..blocks {
        // The window's rows are the served dimension whichever its layout: an `A`'s rows, a
        // `B`'s columns lying col-major.
        let along_k = comptime!((b * block) as u32);
        let at =
            TileMatrix::value_coords(served, along_k.runtime(), 0usize, space, dimensions, 1usize);
        let scale = factor.at_coords(&at, space.clone(), comptime!(Guard::Checked));
        register.insert(b, BlockScale::cast_from(scale));
    }
    register
}

/// The extent of a run of `values` along one dimension of an `ldmatrix` row, counted in lines of
/// `line_values` values along the `innermost` dimension and in values along the others.
fn run_extent(values: usize, innermost: bool, line_values: usize) -> u32 {
    if innermost {
        (values / line_values) as u32
    } else {
        values as u32
    }
}

/// The words of a block-scaled fragment in one `ldmatrix`: the instruction's registers lie as a
/// 16-bit instruction's do, a register one 8×8 matrix of 16-bit cells, eight rows of four words
/// along `k`, so unit `l` addresses row `l % 8` of matrix `l / 8` and the instruction hands each
/// unit its register's word. The matrices lie where the registers do
/// ([`MmaDefinition::position_of_nth`] of unit 0), so the rows a unit addresses are the rows the
/// word-at-a-time load reads, sixteen bytes at a time, and no matrix is transposed: both
/// operands' windows hold their words along `k`, as the registers run.
///
/// The address is the window's own arrangement of the row ([`Masked::line_slice`]), so a swizzled
/// stage is read where its fill wrote it.
#[cube]
fn load_block_scaled_ldmatrix<C: Scalar, WP: Size, NV: Size>(
    src: &Tile,
    words: &Masked<'_, Vector<u32, WP>, CoordsDyn>,
    values: &mut Array<Vector<C, NV>>,
    def: &MmaDefinition<LhsCodes, RhsCodes, f32>,
    #[comptime] window: CodesWindow,
) {
    let CodesWindow {
        form,
        ident,
        dimensions,
        transposed,
        line_words,
        per_word,
        ..
    } = window;
    let space = comptime!(src.placement().space.clone());
    let load = src.vector_tile();
    let rank = space.rank();
    // An element of the register holds `per_element` codes, an `e2m1x2` two; a register is one
    // word.
    let per_register = def.vector_size(ident);
    let per_element = comptime!(BlockScaledOperands::values_per_element(form.codes(ident)));
    let registers = def.vectors_per_lane(ident);
    let lane = ldmatrix_lane(UNIT_POS_PLANE, comptime!(registers as u32));
    let (row, col) = def.position_of_nth(
        0,
        lane.matrix * comptime!((per_register * per_element) as u32),
        ident,
    );
    // The window's rows are the served dimension whichever its layout, its words along `k`.
    let (window_row, window_col) = window_cell(row, col, transposed);
    let window_row = window_row + lane.row;
    let at = TileMatrix::value_coords(window_row, window_col, 0usize, &space, dimensions, 1usize);
    let mut run = CoordsDyn::new();
    #[unroll]
    for p in 0..rank {
        // One row of a matrix: sixteen bytes of words along `k`, the innermost dimension in its
        // lines.
        let extent = comptime!(run_extent(
            dimensions.col_run(&space, LDMATRIX_ROW_WORDS * per_word)[p],
            p == rank - 1,
            line_words * per_word,
        ));
        run.push(extent.runtime());
    }
    let row_slice = words.line_slice(load.index(&at, &space), run);
    let regs = def.load_matrix::<Vector<u32, WP>, Const<1>>(row_slice, ident, registers, false);
    #[unroll]
    for i in 0..registers {
        values[i] = Vector::<C, NV>::reinterpret(regs[i].extract(0usize));
    }
}

/// `acc += lhs · rhs` over two block-scaled operand fragments via
/// `MmaDefinition::execute_scaled`, each fragment's registers named at the elements it holds
/// ([`MmaFragment::LhsBlockScaled`]).
#[cube]
pub fn mma_execute_block_scaled<A: Numeric>(
    lhs: &Raw<Registers<NLB>>,
    lhs_scales: &Raw<Registers<NSB>>,
    rhs: &Raw<Registers<NRB>>,
    rhs_scales: &Raw<Registers<NSB>>,
    acc: &mut Array<Vector<A, NA>>,
    #[comptime] form: BlockScaledOperands,
    #[comptime] shape: MmaShape,
) {
    register_scaled_elements(form);
    let def = block_scaled_definition::<A>(form, shape);
    let out = def.execute_scaled(
        lhs.at::<LhsCodes>(),
        rhs.at::<RhsCodes>(),
        &*acc,
        lhs_scales.at::<BlockScale>()[0],
        rhs_scales.at::<BlockScale>()[0],
    );
    let num = def.vectors_per_lane(MatrixIdent::Accumulator);
    #[unroll]
    for i in 0..num {
        acc[i] = out[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    /// The `e4m3` byte of an `e2m1` code, from the values the two formats name.
    fn e4m3_of(code: u32) -> u32 {
        let sign = (code & 8) << 4;
        let magnitude = match code & 7 {
            0 => 0x00,
            1 => 0x30, // 0.5
            2 => 0x38, // 1
            3 => 0x3C, // 1.5
            4 => 0x40, // 2
            5 => 0x44, // 3
            6 => 0x48, // 4
            _ => 0x4C, // 6
        };
        sign | magnitude
    }

    /// Each code in each position, and a stride across the rest of the half-words, widen to the
    /// four `e4m3` bytes of their codes, in order.
    #[test]
    fn e2m1_codes_widen_to_the_e4m3_of_their_value() {
        let single = (0..16u32).flat_map(|code| (0..4).map(move |j| code << (4 * j)));
        for half in single.chain((0..=u16::MAX as u32).step_by(251)) {
            // The other half of the word holds the neighbouring register's codes.
            let half = half | 0xA5C3u32 << 16;
            let expected = (0..4).fold(0u32, |word, j| {
                word | e4m3_of(half >> (4 * j) & 0xF) << (8 * j)
            });
            assert_eq!(
                e2m1_codes_to_e4m3::harness::<TestRuntime>(half),
                expected,
                "half {half:#06x}"
            );
        }
    }
}
