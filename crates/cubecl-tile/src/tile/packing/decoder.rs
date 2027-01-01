//! Stored values and their scales turned into values in registers ([`Decoder`]), and what of
//! their scales a decode leaves to the sum it feeds ([`ScaleSplit`]).

use cubecl::ir::features::{EmulatedInstruction, Features, TypeUsage};
use cubecl::ir::types::Fp8Format;
use cubecl::ir::{ElemType, FloatKind, Scope};
use cubecl::post_processing::fp4::{E2M1_F16_LIFT, e2m1_words_to_f16_consecutive};
use cubecl::post_processing::minifloat::fp8_f16_lift;
use cubecl::prelude::*;
use cubecl::quant::scheme::{QuantValue, ScaleDtype};
use half::f16;

use crate::operand::packing::E2M1_PER_WORD;
use crate::operand::packing::{Field, Packing};
use crate::tile::packing::view::values_at_decoded;

/// How a stored field reads back on a device ([`DecodeFacts::decode`]).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FieldDecode {
    /// An integer slot: the top bit is its sign, so the value sign-extends out of its bits.
    SignExtended,
    /// An index slot: its bits, unsigned.
    Unsigned,
    /// A 4-bit float code, decoded in software from the nibbles of its bytes.
    Reinterpreted,
    /// A 4-bit float code the device converts: a word cast as four `e2m1x2`.
    Converted,
    /// A 4-bit float code decoded from its bits as `f16` pairs, lifted to its value or placed
    /// [`E2M1_F16_LIFT`] short of it.
    Placed { lifted: bool },
    /// An 8-bit float code decoded from its bits as `f16` pairs, lifted to its value or placed
    /// [`fp8_f16_lift`] short of it. Assumes `e4m3` inputs contain no NaN codes (`0x7F`/`0xFF`),
    /// which place as `±480.0`.
    PlacedByte { format: Fp8Format, lifted: bool },
    /// An 8-bit float code, read back through the format's own decoder.
    Byte(Fp8Format),
    /// An 8-bit float code converted through an fp8 vector cast (hardware conversion when native,
    /// or the compiler's software codec when emulated with native `f16`).
    ConvertedByte(Fp8Format),
    /// A whole float, read back by reinterpreting the bits of its slot.
    Bits(FloatKind),
}

impl FieldDecode {
    /// What a value read this way is short of: [`E2M1_F16_LIFT`] for an `e2m1` code placed, the
    /// format's [`fp8_f16_lift`] for an `e4m3` or `e5m2` one, one for every value read as itself.
    pub fn lift(self) -> f64 {
        match self {
            FieldDecode::Placed { lifted: false } => E2M1_F16_LIFT,
            FieldDecode::PlacedByte {
                format,
                lifted: false,
            } => fp8_f16_lift(format),
            _ => 1.0,
        }
    }
}

/// How an operand's storage packing reads back on a device ([`DecodeFacts::decode_packing`]).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum PackingDecode {
    /// Served as stored: plain values or whole words.
    AsStored,
    /// Packed into words of `field` decoded via `decode`.
    Packed { field: Field, decode: FieldDecode },
}

impl PackingDecode {
    /// What a value read this way is short of: [`FieldDecode::lift`] for packed values, `1.0` for
    /// values served as stored.
    pub fn lift(self) -> f64 {
        match self {
            PackingDecode::AsStored => 1.0,
            PackingDecode::Packed { decode, .. } => decode.lift(),
        }
    }
}

/// How the device supports converting a small float format.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum ConversionSupport {
    /// No compiler conversion support: decode in software from bit patterns.
    #[default]
    None,
    /// The compiler emulates converting the type in software, so placed bit-level decoding pays
    /// no more and lets a reader's factor carry the lift.
    Emulated,
    /// The device converts the type natively.
    Native,
}

impl ConversionSupport {
    fn of_features(features: &Features, kind: FloatKind) -> Self {
        let elem = ElemType::Float(kind);
        if features.conversion_is_emulated(elem) {
            return Self::Emulated;
        }
        if features.type_usage(elem).contains(TypeUsage::Conversion) {
            return Self::Native;
        }
        Self::None
    }
}

/// Where decoded values land, which decides how a [`Decoder`] reads and scales them.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum DecodeSite {
    /// A stage a decoding copy fills: a float code read placed, its lift carried by its scale,
    /// each value multiplied in `f32` and rounded once.
    ///
    /// # Assumptions
    ///
    /// - For un-lifted placed codes (`e2m1` lift `2^14`, `e4m3` lift `2^8`), every block scale
    ///   times the decode lift remains finite in `f32` (for `e4m3` with `UE8M0`, scales `< 2^120`).
    Stage,
    /// Registers a reader holds at their own element: values read as the tile serves them,
    /// multiplied in `f32` and rounded once.
    Registers,
    /// An instruction's fragment: a float code read lifted to its value, or placed where the
    /// split is narrow, multiplied in the fragment's element.
    ///
    /// # Assumptions
    ///
    /// - Every scale a value landing here is multiplied by, and every product, lies within the
    ///   fragment's element's range: for UE8M0 scales into `f16`, about `2^-24..2^15`. Outside it
    ///   the product overflows or underflows in the element.
    Fragment,
    /// An accumulator: values read placed where `placed` is set, multiplied in the accumulator's
    /// element.
    ///
    /// # Assumptions
    ///
    /// - When `placed` is set, every scale times the decode lift remains finite in the
    ///   accumulator's element (narrow `f16` accumulators pass `placed = false`).
    Accumulator { placed: bool },
}

impl DecodeSite {
    /// Whether values landing here under `split` read float codes placed (un-lifted) so their
    /// factor carries the lift.
    fn is_placed_under(self, split: ScaleSplit) -> bool {
        match self {
            DecodeSite::Stage => true,
            DecodeSite::Fragment => split.is_narrow(),
            DecodeSite::Registers => false,
            DecodeSite::Accumulator { placed } => placed,
        }
    }

    /// Whether values landing here are multiplied in their own element rather than in `f32`.
    fn multiplies_in_element(self) -> bool {
        matches!(self, DecodeSite::Fragment | DecodeSite::Accumulator { .. })
    }
}

/// One level of a tile's scales, as a [`ScaleSplit`] reads it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ScaleLevel {
    /// Whether the level is one value over the whole operand, so a sum may take it.
    pub whole: bool,
    /// The block scale dtype it is stored as, `None` for any other.
    pub dtype: Option<ScaleDtype>,
}

/// The device facts a decode reads, off the device the kernel expands for.
///
/// # Assumptions
///
/// - The device keeps `f16` subnormals: a narrow `e2m1` decode lands codes as small as `2^-15`,
///   and [`FieldDecode::PlacedByte`] and emulated [`FieldDecode::ConvertedByte`] land `e4m3` and
///   `e5m2` subnormals as small as `2^-17` and `2^-16` at every [`DecodeSite`]. No device property
///   reports whether `f16` subnormals are flushed.
/// - Quantized `e4m3` operands ([`Field::Quant(QuantValue::E4M3)`]) contain no `e4m3` NaN codes
///   (`0x7F`/`0xFF`), which [`FieldDecode::PlacedByte`] decodes as `±480.0`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct DecodeFacts {
    /// Whether `f16` arithmetic runs on the device without emulation.
    pub native_f16: bool,
    /// Whether the compiler emits `byte_permute` as the device's own instruction.
    pub native_byte_permute: bool,
    /// How the device converts `e2m1x2` values.
    pub e2m1_conversion: ConversionSupport,
    /// How the device converts `e4m3` values.
    pub e4m3_conversion: ConversionSupport,
    /// How the device converts `e5m2` values.
    pub e5m2_conversion: ConversionSupport,
}

impl DecodeFacts {
    /// The facts of the device the kernel expands for; none where it names no device.
    pub fn of_scope(scope: &Scope) -> Self {
        let f16 = ElemType::Float(FloatKind::F16);
        scope
            .state()
            .device_properties
            .as_ref()
            .map_or_else(Self::default, |device| DecodeFacts {
                native_f16: device
                    .features
                    .type_usage(f16)
                    .contains(TypeUsage::Arithmetic)
                    && !device.features.arithmetic_is_emulated(f16),
                native_byte_permute: !device
                    .features
                    .instruction_is_emulated(EmulatedInstruction::BytePermute),
                e2m1_conversion: ConversionSupport::of_features(
                    &device.features,
                    FloatKind::E2M1x2,
                ),
                e4m3_conversion: ConversionSupport::of_features(&device.features, FloatKind::E4M3),
                e5m2_conversion: ConversionSupport::of_features(&device.features, FloatKind::E5M2),
            })
    }

    /// How `field` reads back on a device with these facts, un-lifted (`placed = true`) when a
    /// reader's factor carries the decode's lift.
    pub fn decode(self, field: Field, placed: bool) -> FieldDecode {
        match field {
            Field::Quant(
                QuantValue::Q8F
                | QuantValue::Q8S
                | QuantValue::Q4F
                | QuantValue::Q4S
                | QuantValue::Q2F
                | QuantValue::Q2S,
            ) => FieldDecode::SignExtended,
            Field::Quant(QuantValue::E2M1) => match self.e2m1_conversion {
                ConversionSupport::Emulated => FieldDecode::Placed { lifted: !placed },
                ConversionSupport::Native => FieldDecode::Converted,
                ConversionSupport::None => FieldDecode::Reinterpreted,
            },
            Field::Quant(QuantValue::E4M3) => {
                self.decode_quant_fp8(Fp8Format::E4M3, self.e4m3_conversion, placed)
            }
            Field::Quant(QuantValue::E5M2) => {
                self.decode_quant_fp8(Fp8Format::E5M2, self.e5m2_conversion, placed)
            }
            Field::Quant(
                value @ (QuantValue::F32
                | QuantValue::F16
                | QuantValue::BF16
                | QuantValue::Index8
                | QuantValue::Index4
                | QuantValue::Index2),
            ) => self.decode(Field::from(value), placed),
            Field::Fp8(Fp8Format::E4M3) => self.decode_fp8(Fp8Format::E4M3, self.e4m3_conversion),
            Field::Fp8(Fp8Format::E5M2) => self.decode_fp8(Fp8Format::E5M2, self.e5m2_conversion),
            Field::Fp8(Fp8Format::UE8M0) => FieldDecode::Byte(Fp8Format::UE8M0),
            Field::Float(kind) => FieldDecode::Bits(kind),
            Field::Index { .. } => FieldDecode::Unsigned,
        }
    }

    /// How `packing` reads back on this device, un-lifted (`placed = true`) when a reader's factor
    /// carries the decode's lift.
    pub fn decode_packing(self, packing: Packing, placed: bool) -> PackingDecode {
        match packing {
            Packing::Plain | Packing::Words { .. } => PackingDecode::AsStored,
            Packing::Packed { field } => PackingDecode::Packed {
                field,
                decode: self.decode(field, placed),
            },
        }
    }

    /// What values stored as `packing` and read with `placed` are short of on this device.
    pub fn packing_lift(self, packing: Packing, placed: bool) -> f64 {
        self.decode_packing(packing, placed).lift()
    }
}

impl DecodeFacts {
    /// How a quantized fp8 field reads back on `self`.
    ///
    /// Assumes `format` is `E4M3` or `E5M2` and `support` is its [`ConversionSupport`] from `self`.
    fn decode_quant_fp8(
        self,
        format: Fp8Format,
        support: ConversionSupport,
        placed: bool,
    ) -> FieldDecode {
        match (support, self.native_f16) {
            (ConversionSupport::Emulated, true) => FieldDecode::PlacedByte {
                format,
                lifted: !placed,
            },
            (ConversionSupport::Native, _) => FieldDecode::ConvertedByte(format),
            _ => FieldDecode::Byte(format),
        }
    }

    /// How an unscaled fp8 field reads back on `self`.
    ///
    /// Assumes `format` is `E4M3` or `E5M2` and `support` is its [`ConversionSupport`] from `self`.
    fn decode_fp8(self, format: Fp8Format, support: ConversionSupport) -> FieldDecode {
        match (support, self.native_f16) {
            (ConversionSupport::Native, _) | (ConversionSupport::Emulated, true) => {
                FieldDecode::ConvertedByte(format)
            }
            _ => FieldDecode::Byte(format),
        }
    }
}

/// [`DecodeFacts::of_scope`] read off the device the kernel expands for.
#[cube]
pub fn decode_facts() -> comptime_type!(DecodeFacts) {
    intrinsic!(|scope| DecodeFacts::of_scope(scope))
}

/// [`DecodeFacts::decode`] read off the device the kernel expands for.
#[cube]
pub fn field_decode(
    #[comptime] field: Field,
    #[comptime] placed: bool,
) -> comptime_type!(FieldDecode) {
    intrinsic!(|scope| DecodeFacts::of_scope(scope).decode(field, placed))
}

/// [`DecodeFacts::decode_packing`] read off the device the kernel expands for.
#[cube]
pub fn packing_decode(
    #[comptime] packing: Packing,
    #[comptime] placed: bool,
) -> comptime_type!(PackingDecode) {
    intrinsic!(|scope| DecodeFacts::of_scope(scope).decode_packing(packing, placed))
}

/// What a sum takes of one operand's scales, or of several together: levels outside the
/// innermost, and a power of two of the codes' lift.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct SumPart {
    pub outer_level_count: usize,
    pub lift_log2: i32,
}

impl SumPart {
    /// Both parts, levels counted and powers of two multiplied together.
    pub fn and(self, other: SumPart) -> SumPart {
        SumPart {
            outer_level_count: self.outer_level_count + other.outer_level_count,
            lift_log2: self.lift_log2 + other.lift_log2,
        }
    }
}

/// How a decode splits its values' scales with the sum they are contracted into: what it
/// multiplies them by, and what it leaves.
///
/// # Guarantees
///
/// - What the decode multiplies in and what [`sum`](Self::sum) takes multiply to every level
///   and the whole lift.
/// - Under a narrow split, every decoded value is its exact product in `f16`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct ScaleSplit {
    /// `Some(p)`: the innermost scale times `2^p` multiplied into placed codes in `f16`.
    pub narrow_lift_log2: Option<i32>,
    pub sum: SumPart,
}

impl ScaleSplit {
    /// The split of values stored as `packing` under `levels`, innermost first, landing in
    /// `into`, contracted into a sum of element `sum` that takes what the decode leaves, on a
    /// device of `facts`. `sum` is `None` where no sum takes any of their scales.
    ///
    /// The sum takes every level outside the innermost where each is whole and `into` holds
    /// every code times every innermost scale ([`Packing::holds_scaled_in`]). Narrow where it
    /// does, the values land in `f16` on a device whose `f16` arithmetic is native, and the sum
    /// is `f32` ([`Field::f16_scale_lift_log2`]); multiplied as the site does everywhere else.
    pub fn of(
        packing: Packing,
        levels: &[ScaleLevel],
        into: Option<ElemType>,
        sum: Option<ElemType>,
        facts: DecodeFacts,
    ) -> Self {
        let inner = levels.first().and_then(|level| level.dtype);
        let takes_outer = sum.is_some()
            && levels.iter().skip(1).all(|level| level.whole)
            && packing.holds_scaled_in(inner, into);
        let narrow_device = facts.native_f16
            && into == Some(ElemType::Float(FloatKind::F16))
            && sum == Some(ElemType::Float(FloatKind::F32));
        let narrow = inner
            .and_then(|dtype| packing.f16_scale_lift_log2(dtype))
            .filter(|_| {
                takes_outer && narrow_device && facts.e2m1_conversion == ConversionSupport::Emulated
            });
        let lift_log2 = facts.packing_lift(packing, true).log2() as i32;
        ScaleSplit {
            narrow_lift_log2: narrow,
            sum: SumPart {
                outer_level_count: levels.len().saturating_sub(1) * usize::from(takes_outer),
                lift_log2: narrow.map_or(0, |p| lift_log2 - p),
            },
        }
    }

    /// Whether the decode multiplies in `f16` with every product exact.
    pub fn is_narrow(self) -> bool {
        self.narrow_lift_log2.is_some()
    }

    /// Whether values landing at `site` are multiplied in their own element rather than in
    /// `f32`: where the site does, or the split is narrow.
    pub fn multiplies_in_element(self, site: DecodeSite) -> bool {
        site.multiplies_in_element() || self.is_narrow()
    }

    /// What a value read under `decode` is multiplied by besides its scale: the lift it is short
    /// of, but for the part of it the sum takes.
    pub fn decode_lift(self, decode: PackingDecode) -> f32 {
        (decode.lift() * 2f64.powi(-self.sum.lift_log2)) as f32
    }
}

/// Turns stored values, words of fields or plain values, into values in registers, and
/// multiplies them by their scales, as the place they land and their [`ScaleSplit`] decide.
#[derive(CubeType, Clone, Copy)]
pub struct Decoder {
    /// How the stored values read back on the device where they land.
    #[cube(comptime)]
    decode: PackingDecode,
    #[cube(comptime)]
    site: DecodeSite,
    #[cube(comptime)]
    split: ScaleSplit,
    /// Whether placed `e2m1` words are placed consecutively, by byte permutes.
    #[cube(comptime)]
    consecutive: bool,
}

#[cube]
impl Decoder {
    /// A decoder of values stored as `packing`, landing at `site`, keeping every scale, on the
    /// device the kernel expands for.
    pub fn new(#[comptime] packing: Packing, #[comptime] site: DecodeSite) -> Decoder {
        intrinsic!(|scope| Decoder::of(scope, packing, site, ScaleSplit::default()))
    }

    /// The `NF` values of the stored `line` from `offset` on, as `F`.
    pub fn decode<F: Numeric, I: Numeric, WP: Size, NF: Size>(
        &self,
        line: Vector<I, WP>,
        #[comptime] offset: usize,
    ) -> Vector<F, NF> {
        let values = NF::value();
        let run =
            comptime!(e2m1_words_lifted(self.decode, offset, values).filter(|_| self.consecutive));
        if run.is_some() {
            consecutive_at::<F, I, WP, NF>(line, offset, comptime!(run == Some(true)))
        } else {
            values_at_decoded::<F, I, WP, NF>(line, offset, comptime!(self.decode))
        }
    }

    /// The field in the low bits of `word`, as `F`.
    pub fn decode_field<F: Numeric>(&self, word: u32) -> F {
        self.decode::<F, u32, Const<1>, Const<1>>(Vector::new(word), 0usize)
            .extract(0usize)
    }

    /// `values` under `scale`, as `O`: multiplied in `O`, or in `f32` and rounded to `O` once,
    /// as where they land and the split decide.
    pub fn scaled<E: Numeric, O: Numeric, V: Size>(
        &self,
        values: Vector<E, V>,
        scale: f32,
    ) -> Vector<O, V> {
        if comptime!(self.split.multiplies_in_element(self.site)) {
            Vector::<O, V>::cast_from(values) * Vector::<O, V>::new(self.scale::<O>(scale))
        } else {
            Vector::<O, V>::cast_from(
                Vector::<f32, V>::cast_from(values)
                    * Vector::<f32, V>::new(self.scale::<f32>(scale)),
            )
        }
    }

    /// What a value is multiplied by under `scale`, as `E`: `scale` times the lift a value read
    /// placed is short of, but for the part of it the sum takes.
    pub fn scale<E: Numeric>(&self, scale: f32) -> E {
        let lift = comptime!(self.split.decode_lift(self.decode));
        if lift == 1.0 {
            E::cast_from(scale)
        } else {
            E::cast_from(scale * lift)
        }
    }

    /// The lift multiplier still applied alongside a scale (`1.0` when decoded at value).
    pub fn decode_lift(&self) -> comptime_type!(f32) {
        comptime!(self.split.decode_lift(self.decode))
    }
}

/// Whether `values` values from `offset` on are whole words of placed `e2m1` codes, which byte
/// permutes place in order: `Some(lifted)` where they are, `None` otherwise.
fn e2m1_words_lifted(decode: PackingDecode, offset: usize, values: usize) -> Option<bool> {
    let whole = offset.is_multiple_of(E2M1_PER_WORD) && values.is_multiple_of(E2M1_PER_WORD);
    match decode {
        PackingDecode::Packed {
            decode: FieldDecode::Placed { lifted },
            ..
        } => whole.then_some(lifted),
        _ => None,
    }
}

impl Decoder {
    /// The decoder of values stored as `packing` at `site` under `split`, which the sum they feed
    /// decided, on the device the kernel expands for.
    pub fn of(
        scope: &Scope,
        packing: Packing,
        site: DecodeSite,
        split: ScaleSplit,
    ) -> DecoderExpand {
        let facts = DecodeFacts::of_scope(scope);
        let placed = site.is_placed_under(split);
        DecoderExpand {
            decode: facts.decode_packing(packing, placed),
            site,
            split,
            consecutive: facts.native_byte_permute,
        }
    }
}

/// The `NF` `e2m1` codes of `line`'s words from `offset` on, whole words, placed consecutively by
/// byte permutes, and lifted to their values where `lifted`.
#[cube(harness)]
fn consecutive_at<F: Numeric, I: Numeric, WP: Size, NF: Size>(
    line: Vector<I, WP>,
    #[comptime] offset: usize,
    #[comptime] lifted: bool,
) -> Vector<F, NF> {
    let lanes = NF::value();
    let words_read = comptime!(lanes / E2M1_PER_WORD);
    let size!(NQ) = words_read;
    let mut words = Vector::<u32, NQ>::empty();
    #[unroll]
    for w in 0..words_read {
        words.insert(
            w,
            u32::cast_from(line.extract(comptime!(offset / E2M1_PER_WORD + w))),
        );
    }
    let placed = e2m1_words_to_f16_consecutive::<NQ, NF>(words);
    if lifted {
        Vector::<F, NF>::cast_from(placed * Vector::new(f16::new(E2M1_F16_LIFT)))
    } else {
        Vector::<F, NF>::cast_from(placed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::quant::scheme::QuantValue;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn e2m1_packing() -> Packing {
        Packing::Packed {
            field: Field::Quant(QuantValue::E2M1),
        }
    }

    fn native() -> DecodeFacts {
        DecodeFacts {
            native_f16: true,
            native_byte_permute: true,
            e2m1_conversion: ConversionSupport::Emulated,
            e4m3_conversion: ConversionSupport::Native,
            e5m2_conversion: ConversionSupport::Native,
        }
    }

    fn block(dtype: ScaleDtype) -> ScaleLevel {
        ScaleLevel {
            whole: false,
            dtype: Some(dtype),
        }
    }

    fn global() -> ScaleLevel {
        ScaleLevel {
            whole: true,
            dtype: None,
        }
    }

    /// NVFP4, a per-tensor scale above its `ue4m3` block scales, landing in `into` and summed in
    /// `sum`.
    fn nvfp4_split(into: ElemType, sum: Option<ElemType>, facts: DecodeFacts) -> ScaleSplit {
        let levels = [block(ScaleDtype::UE4M3), global()];
        ScaleSplit::of(e2m1_packing(), &levels, Some(into), sum, facts)
    }

    /// Multiplied in `f32`, none of the lift left, the sum taking the per-tensor scale.
    fn wide_leaving_global() -> ScaleSplit {
        ScaleSplit {
            narrow_lift_log2: None,
            sum: SumPart {
                outer_level_count: 1,
                lift_log2: 0,
            },
        }
    }

    #[test]
    fn a_stage_reads_a_code_placed() {
        assert_eq!(
            native().decode(
                Field::Quant(QuantValue::E2M1),
                DecodeSite::Stage.is_placed_under(ScaleSplit::default())
            ),
            FieldDecode::Placed { lifted: false }
        );
    }

    #[test]
    fn emulated_unscaled_fp8_converts_when_f16_is_native() {
        let emulated_f16 = DecodeFacts {
            native_f16: true,
            e4m3_conversion: ConversionSupport::Emulated,
            e5m2_conversion: ConversionSupport::Emulated,
            ..native()
        };
        for format in [Fp8Format::E4M3, Fp8Format::E5M2] {
            assert_eq!(
                emulated_f16.decode(Field::Fp8(format), false),
                FieldDecode::ConvertedByte(format)
            );
        }
    }

    #[test]
    fn emulated_unscaled_fp8_stays_byte_without_native_f16() {
        let emulated_no_f16 = DecodeFacts {
            native_f16: false,
            e4m3_conversion: ConversionSupport::Emulated,
            e5m2_conversion: ConversionSupport::Emulated,
            ..native()
        };
        for format in [Fp8Format::E4M3, Fp8Format::E5M2] {
            assert_eq!(
                emulated_no_f16.decode(Field::Fp8(format), false),
                FieldDecode::Byte(format)
            );
        }
    }

    #[test]
    fn a_fragment_multiplies_in_its_element_under_a_wide_split() {
        let wide = nvfp4_split(F16, Some(F16), native());
        assert!(wide.multiplies_in_element(DecodeSite::Fragment));
    }

    #[test]
    fn registers_multiply_in_f32_under_a_wide_split() {
        let wide = nvfp4_split(F16, Some(F16), native());
        assert!(!wide.multiplies_in_element(DecodeSite::Registers));
    }

    #[test]
    fn a_fragment_reads_a_code_lifted_unless_narrow() {
        let fragment = DecodeSite::Fragment;
        let field = Field::Quant(QuantValue::E2M1);
        let narrow = nvfp4_split(F16, Some(F32), native());
        assert_eq!(
            native().decode(field, fragment.is_placed_under(ScaleSplit::default())),
            FieldDecode::Placed { lifted: true }
        );
        assert_eq!(
            native().decode(field, fragment.is_placed_under(narrow)),
            FieldDecode::Placed { lifted: false }
        );
    }

    #[test]
    fn registers_read_a_code_as_served() {
        assert_eq!(
            native().decode(
                Field::Quant(QuantValue::E2M1),
                DecodeSite::Registers.is_placed_under(ScaleSplit::default())
            ),
            FieldDecode::Placed { lifted: true }
        );
    }

    #[test]
    fn an_accumulator_reads_placed_only_when_marked_and_multiplies_in_element() {
        let placed = DecodeSite::Accumulator { placed: true };
        let lifted = DecodeSite::Accumulator { placed: false };
        assert!(placed.is_placed_under(ScaleSplit::default()));
        assert!(!lifted.is_placed_under(ScaleSplit::default()));
        assert!(placed.multiplies_in_element());
        assert!(lifted.multiplies_in_element());
    }

    #[test]
    fn conversion_support_distinguishes_emulated_native_and_absent() {
        let mut features = Features::default();
        assert_eq!(
            ConversionSupport::of_features(&features, FloatKind::E2M1x2),
            ConversionSupport::None
        );
        features.types.elem.insert(
            ElemType::Float(FloatKind::E2M1x2),
            TypeUsage::Conversion.into(),
        );
        assert_eq!(
            ConversionSupport::of_features(&features, FloatKind::E2M1x2),
            ConversionSupport::Native
        );
        features
            .types
            .emulated_conversion
            .insert(ElemType::Float(FloatKind::E2M1x2));
        assert_eq!(
            ConversionSupport::of_features(&features, FloatKind::E2M1x2),
            ConversionSupport::Emulated
        );
    }

    #[test]
    fn e2m1_decodes_according_to_conversion_support() {
        let hardware = DecodeFacts {
            e2m1_conversion: ConversionSupport::Native,
            ..DecodeFacts::default()
        };
        assert_eq!(
            hardware.decode(Field::Quant(QuantValue::E2M1), true),
            FieldDecode::Converted
        );
        assert_eq!(
            DecodeFacts::default().decode(Field::Quant(QuantValue::E2M1), true),
            FieldDecode::Reinterpreted
        );
    }

    #[test]
    fn quant_fp8_decodes_placed_when_emulated_with_f16_converted_when_native_and_byte_otherwise() {
        for (quant, format) in [
            (QuantValue::E4M3, Fp8Format::E4M3),
            (QuantValue::E5M2, Fp8Format::E5M2),
        ] {
            let facts_with = |support, native_f16| match format {
                Fp8Format::E4M3 => DecodeFacts {
                    native_f16,
                    e4m3_conversion: support,
                    ..DecodeFacts::default()
                },
                Fp8Format::E5M2 => DecodeFacts {
                    native_f16,
                    e5m2_conversion: support,
                    ..DecodeFacts::default()
                },
                Fp8Format::UE8M0 => unreachable!(),
            };
            let emulated = facts_with(ConversionSupport::Emulated, true);
            assert_eq!(
                emulated.decode(Field::Quant(quant), true),
                FieldDecode::PlacedByte {
                    format,
                    lifted: false,
                }
            );
            assert_eq!(
                emulated.decode(Field::Quant(quant), false),
                FieldDecode::PlacedByte {
                    format,
                    lifted: true,
                }
            );
            assert_eq!(
                facts_with(ConversionSupport::Emulated, false).decode(Field::Quant(quant), true),
                FieldDecode::Byte(format)
            );
            assert_eq!(
                facts_with(ConversionSupport::Native, false).decode(Field::Quant(quant), true),
                FieldDecode::ConvertedByte(format)
            );
            assert_eq!(
                DecodeFacts::default().decode(Field::Quant(quant), true),
                FieldDecode::Byte(format)
            );
        }
    }

    #[test]
    fn unscaled_fp8_converts_when_native() {
        let hardware = DecodeFacts {
            e4m3_conversion: ConversionSupport::Native,
            e5m2_conversion: ConversionSupport::Native,
            ..DecodeFacts::default()
        };
        for format in [Fp8Format::E4M3, Fp8Format::E5M2] {
            assert_eq!(
                hardware.decode(Field::Fp8(format), false),
                FieldDecode::ConvertedByte(format)
            );
        }
    }

    #[test]
    fn unscaled_fp8_stays_byte_when_unsupported() {
        let no_f16 = DecodeFacts::default();
        let with_f16 = DecodeFacts {
            native_f16: true,
            ..DecodeFacts::default()
        };
        for facts in [no_f16, with_f16] {
            for format in [Fp8Format::E4M3, Fp8Format::E5M2] {
                assert_eq!(
                    facts.decode(Field::Fp8(format), false),
                    FieldDecode::Byte(format)
                );
            }
        }
    }

    #[test]
    fn ue8m0_stays_byte_even_when_e4m3_is_native() {
        let hardware = DecodeFacts {
            e4m3_conversion: ConversionSupport::Native,
            ..DecodeFacts::default()
        };
        assert_eq!(
            hardware.decode(Field::Fp8(Fp8Format::UE8M0), false),
            FieldDecode::Byte(Fp8Format::UE8M0)
        );
    }

    #[test]
    fn non_minifloat_fields_decode_independently_of_device_facts() {
        let facts = DecodeFacts::default();
        assert_eq!(
            facts.decode(Field::Quant(QuantValue::Q4S), false),
            FieldDecode::SignExtended
        );
        assert_eq!(
            facts.decode(Field::Index { bits: 4 }, false),
            FieldDecode::Unsigned
        );
        assert_eq!(
            facts.decode(Field::Float(FloatKind::F32), false),
            FieldDecode::Bits(FloatKind::F32)
        );
        assert_eq!(
            facts.decode(Field::Quant(QuantValue::Index4), false),
            FieldDecode::Unsigned
        );
    }

    #[test]
    fn placed_decodes_report_their_un_lifted_factor() {
        assert_eq!(FieldDecode::Placed { lifted: false }.lift(), 16384.0);
        assert_eq!(
            FieldDecode::PlacedByte {
                format: Fp8Format::E4M3,
                lifted: false,
            }
            .lift(),
            256.0
        );
        assert_eq!(
            FieldDecode::PlacedByte {
                format: Fp8Format::E5M2,
                lifted: false,
            }
            .lift(),
            1.0
        );
        assert_eq!(FieldDecode::Converted.lift(), 1.0);
        assert_eq!(native().packing_lift(Packing::Plain, true), 1.0);
        assert_eq!(native().packing_lift(e2m1_packing(), true), 16384.0);
    }

    #[test]
    fn native_e2m1_conversion_uses_wide_split_leaving_global() {
        let hardware_e2m1 = DecodeFacts {
            e2m1_conversion: ConversionSupport::Native,
            ..native()
        };
        assert_eq!(
            nvfp4_split(F16, Some(F32), hardware_e2m1),
            wide_leaving_global()
        );
    }

    /// NVFP4 placed into `f16`, `f16` native, summed in `f32`: the block scale times `2^7`
    /// multiplied in `f16`, the sum taking `2^7` and the per-tensor scale.
    #[test]
    fn nvfp4_into_f16_is_narrow_7_leaving_2_to_the_7_and_the_global() {
        let want = ScaleSplit {
            narrow_lift_log2: Some(7),
            sum: SumPart {
                outer_level_count: 1,
                lift_log2: 7,
            },
        };
        assert_eq!(nvfp4_split(F16, Some(F32), native()), want);
    }

    /// Without native `f16` arithmetic the decode multiplies in `f32`, and the sum still takes
    /// the per-tensor scale.
    #[test]
    fn no_native_f16_stays_f32_leaving_the_global() {
        let emulated = DecodeFacts {
            native_f16: false,
            ..native()
        };
        assert_eq!(nvfp4_split(F16, Some(F32), emulated), wide_leaving_global());
    }

    /// Landing in `f32`, the decode multiplies in `f32`, and the sum takes the per-tensor scale.
    #[test]
    fn landing_in_f32_stays_f32_leaving_the_global() {
        assert_eq!(nvfp4_split(F32, Some(F32), native()), wide_leaving_global());
    }

    /// A sum in `f16` would round the narrow products' lift: the decode multiplies in `f32`.
    #[test]
    fn a_sum_in_f16_stays_f32_leaving_the_global() {
        assert_eq!(nvfp4_split(F16, Some(F16), native()), wide_leaving_global());
    }

    /// `e4m3` holds no code times a block scale up to `6 × 448`: the decode keeps every level.
    #[test]
    fn landing_in_e4m3_keeps_every_level() {
        let e4m3 = ElemType::Float(FloatKind::E4M3);
        assert_eq!(
            nvfp4_split(e4m3, Some(F32), native()),
            ScaleSplit::default()
        );
    }

    /// A sum taking nothing leaves every level to the decode.
    #[test]
    fn a_sum_taking_nothing_keeps_every_level() {
        assert_eq!(nvfp4_split(F16, None, native()), ScaleSplit::default());
    }

    /// A level outside the innermost that varies over the operand is the decode's: nothing is
    /// narrow, and the sum takes nothing.
    #[test]
    fn a_varying_outer_level_keeps_every_level() {
        let levels = [block(ScaleDtype::UE4M3), block(ScaleDtype::UE4M3)];
        let split = ScaleSplit::of(e2m1_packing(), &levels, Some(F16), Some(F32), native());
        assert_eq!(split, ScaleSplit::default());
    }

    /// Codes placed by byte permutes lie in the order they are stored, lifted to their values.
    #[test]
    fn consecutive_codes_lie_in_order_lifted_to_their_values() {
        let decoded = consecutive_at::harness::<TestRuntime, f32, u32, Const<1>, Const<8>>(
            &[0xF654_3210u32],
            0,
            true,
        );
        assert_eq!(decoded, [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, -6.0]);
    }
}
