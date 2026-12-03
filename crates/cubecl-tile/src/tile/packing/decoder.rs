//! The one place a stored value's decode is decided ([`DecodePlan`]) and run ([`Decoder`]): how
//! its codes become numbers, which of its scales it multiplies in, in which element, and what it
//! leaves to the sum. A reader states only where its values land and what a sum takes of them
//! ([`DecodeSite`]).

use cubecl::e2m1;
use cubecl::ir::{ElemType, FloatKind, Scope, TargetProperties};
use cubecl::prelude::*;
use cubecl::quant::scheme::QuantValue;

use crate::tile::scales;
use crate::*;

/// What the sum a reader's values are contracted into takes of their scales.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SumShare {
    /// A sum opened over the values by [`Tile::with_operand_scales`] takes the split, every level
    /// at hand: a stage fill or register store for a sum, a leaf's read, a fragment's landing.
    Opened,
    /// The reader holds only the innermost level of the values' scales, as lane runs and steps
    /// load them: the sum takes every level outside it and the lift the decode leaves, and
    /// nothing folds into the decode.
    OpenedInnermost,
    /// No sum takes anything: the decode keeps every level.
    Nothing,
}

impl SumShare {
    /// The share a sum opened over an operand of `source` takes, contracted against an operand
    /// of `other`, as the reader of that source asks its decoder for: every level a fill or a
    /// leaf decodes; the levels outside the innermost, and the lift, from codes a lane run or a
    /// step decodes as each fragment loads. `None` where nothing of the operand is decoded for the
    /// sum to take from: codes a block-scaled instruction reads as stored, against codes, and a
    /// product held in fragments.
    pub fn of_source(source: FragmentSource, other: FragmentSource) -> Option<SumShare> {
        match (source, other) {
            (
                FragmentSource::Values(_) | FragmentSource::Landed(_) | FragmentSource::Decoded,
                _,
            ) => Some(SumShare::Opened),
            (FragmentSource::Codes { .. }, FragmentSource::Codes { .. })
            | (FragmentSource::Fragments { .. }, _) => None,
            (FragmentSource::Codes { .. } | FragmentSource::StoredCodes(_), _) => {
                Some(SumShare::OpenedInnermost)
            }
        }
    }
}

/// Where a reader's decoded values land, and what a sum takes of their scales: all a reader
/// states of its decode.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DecodeSite {
    /// The element the values land in, where the reader names one.
    pub into: Option<ElemType>,
    pub share: SumShare,
}

impl DecodeSite {
    /// Where a leaf reads its values, the sum contracting them at `contracted_at`: the sum takes
    /// its split there, and nothing where it contracts them at none, as a sum in memory does.
    pub fn of_leaf(contracted_at: Option<ElemType>) -> Self {
        DecodeSite {
            into: contracted_at,
            share: match contracted_at {
                Some(_) => SumShare::Opened,
                None => SumShare::Nothing,
            },
        }
    }
}

/// What a [`DecodePlan`] reads of the values it decodes: how they are stored, the device's
/// instructions, their scales, and the reader's [`DecodeSite`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DecodeRequest {
    pub packing: Packing,
    /// The element the values are served as.
    pub element: ElemType,
    pub instructions: DecodeInstructions,
    /// Each level of the values' scales, innermost first.
    pub levels: Vec<ScaleLevel>,
    /// Whether the values index a table.
    pub codebook: bool,
    /// Whether a load of the values holds whole words of `e2m1` codes.
    pub whole_load_words: bool,
    pub site: DecodeSite,
}

/// Every decision of one decode: how its codes become numbers, the split of its scales between
/// the decode and the sum, and whether its codes are looked up among their products with a
/// scale.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DecodePlan {
    pub codes: CodeDecode,
    pub split: ScaleSplit,
    /// Whether `e2m1` codes decoded into an 8-bit float are looked up among the products of
    /// their magnitudes with the scale, where a line holds whole words of them.
    pub products: bool,
    /// The element the values are served as, which a value served as stored is read as.
    pub element: ElemType,
}

impl DecodePlan {
    /// The plan of the decode `request` asks for, on `target`.
    ///
    /// - The split keeps every level where no sum takes any; it is [`ScaleSplit::of`]'s where an
    ///   opened sum does, as the sum's opening computes it, folding nothing where the reader holds
    ///   the innermost level alone; under a table, which is looked up whole, it names no landing
    ///   element, so it is never narrow.
    /// - The products are read where `e2m1` codes decoded from their bits land in an 8-bit float
    ///   under no table, a load holding whole words of them.
    /// - The codes are placed, their lift left to the decode's multiply, wherever it multiplies;
    ///   lifted where it does not.
    ///
    /// # Assumptions
    ///
    /// - `request.instructions` are those of the device the kernel compiles for.
    /// - Every level that varies along the contracted dimension lies inside every level that
    ///   does not.
    ///
    /// # Guarantees
    ///
    /// - A reader and the sum opened over the same values with the same site get the same split;
    ///   the products never change it.
    /// - Under [`ScaleMultiply::Narrow`] at an opened share, every value is its exact product in
    ///   the landing element.
    pub fn of(request: &DecodeRequest, target: &TargetProperties) -> Self {
        let served = CodeDecode::of(request.packing, request.instructions);
        let into = request.site.into.filter(|_| !request.codebook);
        let products = request.packing
            == (Packing::Packed {
                field: Field::Quant(QuantValue::E2M1),
            })
            && !matches!(served, CodeDecode::Cast(_))
            && into.is_some_and(is_fp8)
            && request.whole_load_words
            && !request.codebook;
        let read = match products {
            true => ProductsRead::Table,
            false => ProductsRead::Decoded,
        };
        let levels = &request.levels;
        let split = match request.site.share {
            SumShare::Nothing => ScaleSplit::whole(levels.len(), read),
            share @ (SumShare::Opened | SumShare::OpenedInnermost) => ScaleSplit::of(
                levels,
                served,
                into,
                request.instructions.exact_arithmetic,
                read,
                target,
                share,
            ),
        };
        let lifted = split.multiply == ScaleMultiply::Unscaled && split.sum_lift_log2 == 0;
        DecodePlan {
            codes: match lifted {
                true => served,
                false => served.placed(),
            },
            split,
            products,
            element: request.element,
        }
    }

    /// The plan of a read of values whose codes read back as `codes`, served as `element`,
    /// under none of their scales.
    pub fn of_field(codes: CodeDecode, element: ElemType) -> Self {
        DecodePlan {
            codes,
            split: ScaleSplit::whole(0, ProductsRead::Decoded),
            products: false,
            element,
        }
    }
}

/// Whether `element` is an 8-bit float.
fn is_fp8(element: ElemType) -> bool {
    matches!(element, ElemType::Float(FloatKind::E4M3 | FloatKind::E5M2))
}

/// Runs one [`DecodePlan`]: every decode of stored bits into numbers in this crate.
///
/// # Assumptions
///
/// - Its plan was made by [`Decoder::of`] for the values whose words or lines it is handed.
///
/// # Guarantees
///
/// - The only scale its methods multiply in is the one they are handed, times the lift the
///   plan leaves the decode.
/// - A decoded line holds its values in stored order, whatever their placement and whether
///   they were looked up or multiplied.
#[derive(CubeType, Clone)]
pub struct Decoder {
    #[cube(comptime)]
    plan: DecodePlan,
}

impl Decoder {
    /// The decoder of `tile`'s values where `site` reads them, as the kernel expands: the one
    /// place a plan is built from a tile. A reader that lands `line_values` values a line out
    /// of each load names them, so whole words of codes can be looked up among their products.
    pub(crate) fn of(
        tile: &TileExpand,
        scope: &Scope,
        site: DecodeSite,
        line_values: Option<usize>,
    ) -> DecoderExpand {
        let whole_load_words = line_values.is_some_and(|line| {
            let loaded = tile.clone().__expand_vector_tile_method(scope).values();
            loaded.is_multiple_of(E2M1_CODES_PER_WORD) && line.is_multiple_of(E2M1_CODES_PER_WORD)
        });
        let request = DecodeRequest {
            packing: tile.clone().__expand_packing_method(scope),
            element: tile.element(),
            instructions: tile.__expand_decode_instructions_method(scope),
            levels: tile.carried_scales().scale_levels(scope),
            codebook: scales::looks_up(tile),
            whole_load_words,
            site,
        };
        DecoderExpand {
            plan: DecodePlan::of(&request, &scope.state().target_properties),
        }
    }

    /// The decoder of `tile`'s own fields, under none of its scales: what a read of a scale, or
    /// of values held as stored, decodes with.
    pub(crate) fn of_field(tile: &TileExpand, scope: &Scope) -> DecoderExpand {
        DecoderExpand {
            plan: DecodePlan::of_field(tile.clone().__expand_codes_method(scope), tile.element()),
        }
    }
}

impl DecoderExpand {
    /// The plan this decoder runs, readable as the kernel expands.
    pub(crate) fn plan(&self) -> DecodePlan {
        self.plan
    }
}

#[cube]
impl Decoder {
    /// A decoder running `plan`, which a value carried it in.
    pub fn new(#[comptime] plan: DecodePlan) -> Decoder {
        Decoder { plan }
    }

    /// The plan this decoder runs.
    pub fn plan(&self) -> comptime_type!(DecodePlan) {
        comptime!(self.plan)
    }

    /// `scale` as this decoder multiplies it in, landing in `O`: with the products of every
    /// `e2m1` magnitude with it where the plan looks codes up among them.
    pub fn under<O: Numeric>(&self, scale: f32) -> ScaledDecode {
        let (products_low, products_high) =
            if comptime!(self.plan.split.multiply == ScaleMultiply::Products) {
                e2m1_products_scaled_by::<O>(scale)
            } else {
                (0u32.runtime(), 0u32.runtime())
            };
        ScaledDecode {
            scale,
            products_low,
            products_high,
        }
    }

    /// The `VW` values of the stored line `held` from `offset` on, decoded into `S`, looked up in
    /// the table of `mem` where it has one, and multiplied by `under`'s scale into `O`; looked up
    /// among their products with it where the plan says so and the line is whole words.
    pub fn decode_values<S: Numeric, O: Numeric, I: Numeric, WP: Size, VW: Size>(
        &self,
        held: Vector<I, WP>,
        #[comptime] offset: usize,
        under: &ScaledDecode,
        mem: &Memory,
    ) -> Vector<O, VW> {
        let width = VW::value();
        let looks_up = comptime!(
            self.plan.split.multiply == ScaleMultiply::Products
                && width.is_multiple_of(E2M1_CODES_PER_WORD)
                && offset.is_multiple_of(E2M1_CODES_PER_WORD)
        );
        if looks_up {
            looked_up::<O, I, WP, VW>(held, offset, under)
        } else {
            let values = values_at::<S, I, WP, VW>(held, offset, comptime!(self.plan.codes));
            self.scaled_into::<S, O, VW>(mem.codebook().entries(values), under.scale)
        }
    }

    /// The `NF` values of `NQ` stored words, decoded as the plan's codes say, unscaled.
    pub fn decode_words<F: Numeric, NQ: Size, NF: Size>(
        &self,
        words: Vector<u32, NQ>,
    ) -> Vector<F, NF> {
        unpack_line::<F, NQ, NF>(words, comptime!(self.plan.codes))
    }

    /// The field at `place` of the stored `word`, decoded as `B`: its bits as they lie where `B`
    /// is the byte-wide float it is stored as. A value served as stored is the word's low byte,
    /// an element of one byte.
    pub fn decode_field<B: Numeric>(&self, word: u32, place: u32) -> B {
        let codes = comptime!(self.plan.codes);
        let into = elem_type_of::<B>();
        match codes {
            CodeDecode::Plain => {
                let element = comptime!(self.plan.element);
                let define!(Served) = element;
                B::cast_from(Served::reinterpret(u8::cast_from(word)))
            }
            _ => {
                let bits = comptime!(codes.size_bits() as u32);
                let shifted = if comptime!(bits < u32::BITS) {
                    word >> (place * bits)
                } else {
                    word
                };
                if comptime!(codes.stored_byte() == Some(into)) {
                    B::reinterpret(u8::cast_from(shifted))
                } else {
                    unpack_line::<B, Const<1>, Const<1>>(Vector::new(shifted), codes)
                        .extract(0usize)
                }
            }
        }
    }

    /// `values`, decoded as the plan's codes say, under `scale` as the plan multiplies it in,
    /// landing in `O`.
    pub fn scaled<S: Numeric, O: Numeric, V: Size>(
        &self,
        values: Vector<S, V>,
        scale: f32,
    ) -> Vector<O, V> {
        self.scaled_into::<S, O, V>(values, scale)
    }
}

#[cube]
impl Decoder {
    /// `values` under `scale` into `O`: multiplied in `O` by the scale times `2^p` under
    /// [`ScaleMultiply::Narrow`], every product exact; in `f32` by the scale and the lift the
    /// codes are short of elsewhere, rounded to `O` once.
    fn scaled_into<S: Numeric, O: Numeric, V: Size>(
        &self,
        values: Vector<S, V>,
        scale: f32,
    ) -> Vector<O, V> {
        match comptime!(self.plan.split.multiply) {
            ScaleMultiply::Narrow { scale_lift_log2 } => {
                let lift = comptime!(2f32.powi(scale_lift_log2));
                Vector::<O, V>::cast_from(values) * Vector::<O, V>::cast_from(scale * lift)
            }
            ScaleMultiply::Unscaled | ScaleMultiply::Wide | ScaleMultiply::Products => {
                let lift = comptime!(2f32.powi(self.plan.codes.lift_log2()));
                rounded_product::<S, O, V>(values, Vector::new(scale * lift))
            }
        }
    }
}

/// [`Tile::decoder`].
#[cube]
pub fn decoder_of(tile: &Tile, #[comptime] site: DecodeSite) -> Decoder {
    intrinsic!(|scope| Decoder::of(tile, scope, site, None))
}

/// [`Tile::load_decoder`].
#[cube]
pub fn load_decoder_of(
    tile: &Tile,
    #[comptime] site: DecodeSite,
    #[comptime] line_values: usize,
) -> Decoder {
    intrinsic!(|scope| Decoder::of(tile, scope, site, Some(line_values)))
}

/// [`Tile::planned`].
#[cube]
pub fn planned(tile: &Tile, #[comptime] site: DecodeSite) -> Tile {
    let decoder = tile.decoder(site);
    let plan = decoder.plan();
    tile.read_as(comptime!(plan.codes))
}

/// [`Tile::field_decoder`].
#[cube]
pub fn field_decoder_of(tile: &Tile) -> Decoder {
    intrinsic!(|scope| Decoder::of_field(tile, scope))
}

/// One scale as a [`Decoder`] multiplies it in: the scale, and the products of the magnitudes
/// of `e2m1` codes with it where the decoder looks codes up, a byte each; zero elsewhere.
#[derive(CubeType, Clone)]
pub struct ScaledDecode {
    pub scale: f32,
    /// The products of the magnitudes of codes 0 to 3, a byte each.
    pub products_low: u32,
    /// Those of codes 4 to 7.
    pub products_high: u32,
}

/// `values` times `scales`, lane by lane, multiplied in `f32` and rounded to `O` once: the
/// arithmetic of every decode that is not exact in its landing element, and of a sum's share of
/// its operands' scales ([`CellScales::applied`](crate::CellScales)).
///
/// # Guarantees
///
/// - Each lane is rounded to `O` once, from its `f32` product: where that product is exact, as
///   it is for every stored value under its scales, the lane is the exact product rounded once.
#[cube(harness)]
pub fn rounded_product<S: Numeric, O: Numeric, V: Size>(
    values: Vector<S, V>,
    scales: Vector<f32, V>,
) -> Vector<O, V> {
    Vector::<O, V>::cast_from(Vector::<f32, V>::cast_from(values) * scales)
}

/// `e2m1` codes a packed word holds.
const E2M1_CODES_PER_WORD: usize = 8;
/// Values of an 8-bit float a word holds.
const FP8_PER_WORD: usize = 4;
/// The magnitude of each `e2m1` code of a word, its sign, and the codes a byte apart they lie in.
const CODE_MAGNITUDES: u32 = 0x0707_0707;
const CODE_SIGNS: u32 = 0x0808_0808;
const CODE_BITS: u32 = 4;
/// Which of two words' bytes make the first and the second half of them interleaved.
const INTERLEAVED_LOW: u32 = 0x0501_0400;
const INTERLEAVED_HIGH: u32 = 0x0703_0602;

/// The `VW` values of `e2m1` codes of `held` from `offset` on, eight a word, each looked up among
/// the products `under` holds.
#[cube]
fn looked_up<O: Numeric, I: Numeric, WP: Size, VW: Size>(
    held: Vector<I, WP>,
    #[comptime] offset: usize,
    under: &ScaledDecode,
) -> Vector<O, VW> {
    let width = VW::value();
    let size!(VB) = comptime!(width / FP8_PER_WORD);
    let mut bytes = Vector::<u32, VB>::empty();
    #[unroll]
    for w in 0..comptime!(width / E2M1_CODES_PER_WORD) {
        let word = u32::cast_from(held.extract(comptime!(offset / E2M1_CODES_PER_WORD + w)));
        let (low, high) = e2m1_word_looked_up(word, under.products_low, under.products_high);
        bytes.insert(2 * w, low);
        bytes.insert(2 * w + 1, high);
    }
    Vector::<O, VW>::reinterpret(bytes)
}

/// The products of the eight magnitudes of an `e2m1` code with `scale`, as `O`, 8 bits each: those
/// of codes 0 to 3 in the first word, 4 to 7 in the second.
#[cube(harness)]
fn e2m1_products_scaled_by<O: Numeric>(scale: f32) -> (u32, u32) {
    (
        e2m1_products_from::<O>(scale, 0usize),
        e2m1_products_from::<O>(scale, FP8_PER_WORD),
    )
}

/// [`e2m1_products_scaled_by`] of the four codes from `first` on.
#[cube]
fn e2m1_products_from<O: Numeric>(scale: f32, #[comptime] first: usize) -> u32 {
    let size!(W) = FP8_PER_WORD;
    let mut magnitudes = Vector::<f32, W>::empty();
    #[unroll]
    for code in 0..FP8_PER_WORD {
        let magnitude = comptime!(e2m1::from_bits((first + code) as u8).to_f32());
        magnitudes.insert(code, magnitude.runtime());
    }
    let products = Vector::<O, W>::cast_from(magnitudes * Vector::cast_from(scale));
    Vector::<u32, Const<1>>::reinterpret(products).extract(0usize)
}

/// The eight `e2m1` codes of `word`, the low nibble first, each as the byte that its magnitude's
/// product is, `products_low`'s for 0 to 3 and `products_high`'s for 4 to 7, under the code's sign:
/// codes 0 to 3 in the first word and 4 to 7 in the second.
#[cube(harness)]
fn e2m1_word_looked_up(word: u32, products_low: u32, products_high: u32) -> (u32, u32) {
    let (low, high) = (products_low, products_high);
    let odd = word >> CODE_BITS;
    // The even codes' bytes and the odd ones', each with its sign at the byte's top.
    let even_bytes =
        byte_permute(low, high, word & CODE_MAGNITUDES) | (word & CODE_SIGNS) << CODE_BITS;
    let odd_bytes =
        byte_permute(low, high, odd & CODE_MAGNITUDES) | (odd & CODE_SIGNS) << CODE_BITS;
    (
        byte_permute(even_bytes, odd_bytes, INTERLEAVED_LOW.runtime()),
        byte_permute(even_bytes, odd_bytes, INTERLEAVED_HIGH.runtime()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tile::packing::decode::{Conversion, Conversions, ExactArithmetic};
    use cubecl::ir::FragmentPositions;
    use cubecl::quant::scheme::ScaleDtype;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const E4M3: ElemType = ElemType::Float(FloatKind::E4M3);

    fn hidden() -> TargetProperties {
        TargetProperties::default()
    }

    fn stated() -> TargetProperties {
        let mut target = TargetProperties::default();
        target.mma.fragment_positions = FragmentPositions::AsElementPositions;
        target
    }

    /// A device that would emulate converting `e2m1`, with native `f16` arithmetic.
    fn emulating() -> DecodeInstructions {
        DecodeInstructions {
            conversions: Conversions {
                e2m1x2: Conversion::Emulated,
                ..Conversions::default()
            },
            exact_arithmetic: ExactArithmetic {
                f16: true,
                bf16: true,
            },
            ..DecodeInstructions::default()
        }
    }

    fn block(dtype: ScaleDtype) -> ScaleLevel {
        ScaleLevel {
            whole: false,
            words: false,
            dtype: Some(dtype),
        }
    }

    fn global() -> ScaleLevel {
        ScaleLevel {
            whole: true,
            words: false,
            dtype: Some(ScaleDtype::F32),
        }
    }

    fn request(levels: Vec<ScaleLevel>, into: ElemType, share: SumShare) -> DecodeRequest {
        DecodeRequest {
            packing: Packing::Packed {
                field: Field::Quant(QuantValue::E2M1),
            },
            element: ElemType::Float(FloatKind::F32),
            instructions: emulating(),
            levels,
            codebook: false,
            whole_load_words: true,
            site: DecodeSite {
                into: Some(into),
                share,
            },
        }
    }

    fn pairs(lifted: bool) -> CodeDecode {
        CodeDecode::HalfPairs {
            format: Minifloat::E2M1,
            placement: CodePlacement::Paired,
            lifted,
        }
    }

    /// NVFP4 into `f16` for an opened sum: placed codes, the scale multiplied in `f16` times
    /// `2^7`, the global and `2^7` of the lift left to the sum.
    #[test]
    fn plan_nvfp4_placed_into_f16_is_narrow_7() {
        let levels = vec![block(ScaleDtype::UE4M3), global()];
        let plan = DecodePlan::of(&request(levels.clone(), F16, SumShare::Opened), &hidden());
        assert_eq!(plan.codes, pairs(false));
        assert_eq!(
            plan.split,
            ScaleSplit {
                kept_level_count: 1,
                folds_whole_levels: false,
                multiply: ScaleMultiply::Narrow { scale_lift_log2: 7 },
                sum_lift_log2: 7,
            }
        );
        assert!(!plan.split.keeps(1, &levels[1]));
    }

    /// NVFP4 into `bf16` with native `bf16` arithmetic: the scale times the whole lift is a
    /// `bf16`, so the decode carries it all and the sum takes only the global.
    #[test]
    fn plan_nvfp4_placed_into_bf16_is_narrow_14() {
        let levels = vec![block(ScaleDtype::UE4M3), global()];
        let bf16 = ElemType::Float(FloatKind::BF16);
        let plan = DecodePlan::of(&request(levels.clone(), bf16, SumShare::Opened), &hidden());
        assert_eq!(plan.codes, pairs(false));
        assert_eq!(
            plan.split.multiply,
            ScaleMultiply::Narrow {
                scale_lift_log2: 14
            }
        );
        assert_eq!(plan.split.sum_lift_log2, 0);
        assert!(plan.split.sends_to_sum(&levels));
    }

    /// MXFP4's power-of-two scale fits no power of two in `f16`: placed, multiplied in `f32` by
    /// the scale and the whole lift, the sum carrying none of it.
    #[test]
    fn plan_mxfp4_is_wide_placed() {
        let levels = vec![block(ScaleDtype::UE8M0)];
        let plan = DecodePlan::of(&request(levels, F16, SumShare::Opened), &stated());
        assert_eq!(plan.codes, pairs(false));
        assert_eq!(plan.split.multiply, ScaleMultiply::Wide);
        assert_eq!(plan.split.sum_lift_log2, 0);
    }

    /// Values under no scale are read lifted: nothing multiplies them.
    #[test]
    fn plan_unscaled_is_lifted() {
        let plan = DecodePlan::of(&request(Vec::new(), F16, SumShare::Opened), &stated());
        assert_eq!(plan.split.multiply, ScaleMultiply::Unscaled);
        assert_eq!(plan.codes, pairs(true));
    }

    /// With no sum to take a level, the decode keeps them all and multiplies in `f32`.
    #[test]
    fn plan_nothing_keeps_every_level() {
        let levels = vec![block(ScaleDtype::UE4M3), global()];
        let plan = DecodePlan::of(&request(levels.clone(), F16, SumShare::Nothing), &stated());
        assert!(plan.split.keeps(0, &levels[0]) && plan.split.keeps(1, &levels[1]));
        assert_eq!(plan.split.multiply, ScaleMultiply::Wide);
        assert_eq!(plan.codes, pairs(false));
    }

    /// Codes a lane run reads under their innermost scales alone: NVFP4 into `f16` is placed and
    /// multiplied in `f16` times `2^7`, the global and `2^7` of the lift left to the sum; on a
    /// target that hides fragment positions, where an opened fill would fold the global into a
    /// wide decode, the lane run folds nothing.
    #[test]
    fn plan_opened_innermost_never_folds() {
        let levels = vec![block(ScaleDtype::UE4M3), global()];
        let plan = DecodePlan::of(
            &request(levels.clone(), F16, SumShare::OpenedInnermost),
            &hidden(),
        );
        assert_eq!(plan.codes, pairs(false));
        assert_eq!(
            plan.split,
            ScaleSplit {
                kept_level_count: 1,
                folds_whole_levels: false,
                multiply: ScaleMultiply::Narrow { scale_lift_log2: 7 },
                sum_lift_log2: 7,
            }
        );
        let mxfp4 = vec![block(ScaleDtype::UE8M0), global()];
        let opened = DecodePlan::of(&request(mxfp4.clone(), F16, SumShare::Opened), &hidden());
        let innermost = DecodePlan::of(&request(mxfp4, F16, SumShare::OpenedInnermost), &hidden());
        assert!(opened.split.folds_whole_levels);
        assert!(!innermost.split.folds_whole_levels);
        assert_eq!(innermost.split.multiply, ScaleMultiply::Wide);
    }

    /// Codes the device converts are cast, already their values: NVFP4 into `f16` is multiplied
    /// in `f16` by the scale alone, the sum taking nothing of a lift.
    #[test]
    fn plan_nvfp4_converted_into_f16_is_narrow_0() {
        let mut cast = request(vec![block(ScaleDtype::UE4M3)], F16, SumShare::Opened);
        cast.instructions.conversions.e2m1x2 = Conversion::Native;
        let plan = DecodePlan::of(&cast, &hidden());
        assert_eq!(plan.codes, CodeDecode::Cast(Minifloat::E2M1));
        assert_eq!(
            plan.split.multiply,
            ScaleMultiply::Narrow { scale_lift_log2: 0 }
        );
        assert_eq!(plan.split.sum_lift_log2, 0);
    }

    /// A lane run's stage owes the sum its global and part of the lift, so a sum taking none
    /// refuses it rather than leave its values `2^7` short.
    #[test]
    #[should_panic(expected = "the sum should take every scale")]
    fn lane_run_stage_into_a_sum_taking_none_is_refused() {
        let levels = vec![block(ScaleDtype::UE4M3), global()];
        let plan = DecodePlan::of(
            &request(levels.clone(), F16, SumShare::OpenedInnermost),
            &stated(),
        );
        assert!(plan.split.sends_to_sum(&levels));
        crate::tile::scales::check_sum_takes_owed_scales(false, plan.split.sends_to_sum(&levels));
    }

    /// A stage of codes under words of block scales and a per-tensor scale, as its staging plans
    /// it knowing no landing element: the words are the one level its decode keeps, beside the
    /// codes, and the per-tensor scale is the sum's, so the stage owes it.
    #[test]
    fn codes_stage_keeps_its_block_words_and_owes_the_global() {
        let words = ScaleLevel {
            words: true,
            ..block(ScaleDtype::UE4M3)
        };
        let levels = vec![words, global()];
        let mut staged = request(levels.clone(), F16, SumShare::OpenedInnermost);
        staged.site.into = None;
        let plan = DecodePlan::of(&staged, &hidden());
        assert_eq!(plan.split.kept_level_count, 1);
        assert!(!plan.split.folds_whole_levels);
        assert!(!plan.split.keeps(1, &levels[1]));
        assert!(plan.split.sends_to_sum(&levels));
    }

    /// Values a fill or a leaf decodes give the sum every level; codes a lane run or a step
    /// decodes give it the levels outside the innermost; codes a block-scaled instruction reads
    /// as stored, and a product held in fragments, give it nothing.
    #[test]
    fn share_of_every_source() {
        let codes = FragmentSource::Codes {
            code: QuantValue::E2M1,
            scales: None,
        };
        let values = FragmentSource::Values(F16);
        assert_eq!(SumShare::of_source(values, codes), Some(SumShare::Opened));
        assert_eq!(
            SumShare::of_source(FragmentSource::Decoded, values),
            Some(SumShare::Opened)
        );
        assert_eq!(
            SumShare::of_source(codes, values),
            Some(SumShare::OpenedInnermost)
        );
        assert_eq!(
            SumShare::of_source(FragmentSource::StoredCodes(QuantValue::E2M1), values),
            Some(SumShare::OpenedInnermost)
        );
        assert_eq!(SumShare::of_source(codes, codes), None);
    }

    /// Into an 8-bit float, a load of whole words looks its codes up; the split is the one it
    /// would multiply under.
    #[test]
    fn plan_products_split_equals_wide() {
        let levels = vec![block(ScaleDtype::UE4M3), global()];
        let looked_up = DecodePlan::of(&request(levels.clone(), E4M3, SumShare::Opened), &hidden());
        assert!(looked_up.products);
        assert_eq!(looked_up.split.multiply, ScaleMultiply::Products);
        let mut partial = request(levels, E4M3, SumShare::Opened);
        partial.whole_load_words = false;
        let multiplied = DecodePlan::of(&partial, &hidden());
        assert!(!multiplied.products);
        assert_eq!(multiplied.split.multiply, ScaleMultiply::Wide);
        assert_eq!(
            (
                looked_up.split.kept_level_count,
                looked_up.split.folds_whole_levels
            ),
            (
                multiplied.split.kept_level_count,
                multiplied.split.folds_whole_levels
            )
        );
    }

    /// A table is looked up whole, so its values are never multiplied narrow.
    #[test]
    fn plan_codebook_is_never_narrow() {
        let mut indexed = request(vec![block(ScaleDtype::UE4M3)], F16, SumShare::Opened);
        indexed.codebook = true;
        let plan = DecodePlan::of(&indexed, &hidden());
        assert_eq!(plan.split.multiply, ScaleMultiply::Wide);
        assert!(!plan.products);
    }

    /// Values a device converts are cast and never looked up.
    #[test]
    fn plan_cast_codes_read_no_products() {
        let mut cast = request(vec![block(ScaleDtype::UE4M3)], E4M3, SumShare::Opened);
        cast.instructions.conversions.e2m1x2 = Conversion::Native;
        let plan = DecodePlan::of(&cast, &hidden());
        assert_eq!(plan.codes, CodeDecode::Cast(Minifloat::E2M1));
        assert!(!plan.products);
    }

    /// An `f16` value times an `f32` scale off `f16`'s grid, rounded to `f16` once from the
    /// exact product: `3 * (1 + 0.4 * 2^-10)` lies past half of `f16`'s step of `2^-9` above 3,
    /// so it rounds up, where the scale rounded to `f16` first, to one, would leave 3.
    #[test]
    fn rounded_product_rounds_once() {
        let scale = 1.0 + 0.4 * 2f32.powi(-10);
        let got = rounded_product::harness::<TestRuntime, half::f16, half::f16, Const<1>>(
            &[half::f16::from_f32(3.0)],
            &[scale],
        );
        assert_eq!(got, [half::f16::from_f32(3.0 + 2f32.powi(-9))]);
    }

    /// Two scales applied to an `f16` cell as their `f32` product, rounded once: `2049 / 2048`
    /// times itself, scale by scale in `f16`, rounds each factor away; as one product, the cell
    /// moves by the step it reaches.
    #[test]
    fn rounded_product_of_two_scales_rounds_once() {
        let scale = 1.0 + 2f32.powi(-11);
        let product = scale * scale;
        let cell = half::f16::from_f32(1024.0);
        let got = rounded_product::harness::<TestRuntime, half::f16, half::f16, Const<1>>(
            &[cell],
            &[product],
        );
        let per_scale = (cell * half::f16::from_f32(scale)) * half::f16::from_f32(scale);
        assert_eq!(got, [half::f16::from_f32(1024.0 * product)]);
        assert_ne!(got, [per_scale]);
    }

    /// The sixteen `e2m1` codes of two words, each looked up in bytes that name its magnitude.
    #[test]
    fn every_e2m1_code_is_its_magnitudes_byte_under_its_sign() {
        for (w, word) in [0x76543210u32, 0xFEDCBA98u32].into_iter().enumerate() {
            let (low, high) =
                e2m1_word_looked_up::harness::<TestRuntime>(word, 0x13121110, 0x17161514);
            let got: Vec<u8> = [low, high].iter().flat_map(|b| b.to_le_bytes()).collect();
            let sign = (w as u8) << 7;
            let want: Vec<u8> = (0..8).map(|code| (0x10 + code) | sign).collect();
            assert_eq!(got, want, "word {word:#010x}");
        }
    }
}
