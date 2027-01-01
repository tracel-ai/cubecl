//! How an operand's values sit in memory.

use cubecl::ir::types::Fp8Format;
use cubecl::ir::{ElemType, FloatKind, IntKind};
use cubecl::post_processing::fp4::E2M1_F16_LIFT;
use cubecl::quant::scheme::QuantValue;
use cubecl::quant::scheme::ScaleDtype;

/// `e2m1` codes packed into one `u32` word (4 bits each).
pub const E2M1_PER_WORD: usize = 8;

/// How an operand's values sit in memory.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Packing {
    /// Served as stored.
    Plain,
    /// Several `field`-wide values per stored `u32`, unpacked at the read.
    Packed {
        /// The slot one value occupies.
        field: Field,
    },
    /// Stored `u32` words of `field`-wide values, served as stored like [`Plain`](Self::Plain):
    /// a reader takes a word whole, its fields in place, as a block-scaled instruction takes a
    /// register of its scales. The field says what the word holds, which a word read whole would
    /// otherwise not.
    Words {
        /// The slot one value of a word occupies.
        field: Field,
    },
}

/// The slot one packed value occupies in memory.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Field {
    Quant(QuantValue),
    Fp8(Fp8Format),
    Float(FloatKind),
    /// An index `bits` wide into a table, its codebook
    /// ([`TileTensorLaunch::codebook`](crate::TileTensorLaunch::codebook)), read as raw bits.
    Index {
        bits: usize,
    },
}

impl From<QuantValue> for Field {
    fn from(value: QuantValue) -> Self {
        match value {
            QuantValue::F32 => Field::Float(FloatKind::F32),
            QuantValue::F16 => Field::Float(FloatKind::F16),
            QuantValue::BF16 => Field::Float(FloatKind::BF16),
            index @ (QuantValue::Index8 | QuantValue::Index4 | QuantValue::Index2) => {
                Field::Index {
                    bits: index.size_bits(),
                }
            }
            number => Field::Quant(number),
        }
    }
}

impl From<Fp8Format> for Field {
    fn from(format: Fp8Format) -> Self {
        Field::Fp8(format)
    }
}

/// An 8-bit float is a [`Fp8`](Field::Fp8) field, a wider one a [`Float`](Field::Float) field.
impl From<FloatKind> for Field {
    fn from(kind: FloatKind) -> Self {
        Field::of_float(kind)
    }
}

impl Field {
    /// The slot's width in bits.
    pub fn size_bits(self) -> usize {
        match self {
            Field::Quant(value) => value.size_bits(),
            Field::Fp8(_) => 8,
            Field::Float(kind) => Field::float_bits(kind),
            Field::Index { bits } => bits,
        }
    }

    /// Values one `u32` holds.
    pub fn per_word(self) -> usize {
        u32::BITS as usize / self.size_bits()
    }

    /// Whether the slot holds a codebook index rather than a numeric value.
    pub fn is_index(self) -> bool {
        matches!(
            self,
            Field::Index { .. }
                | Field::Quant(QuantValue::Index2 | QuantValue::Index4 | QuantValue::Index8)
        )
    }

    /// Whether every value a code of this field stands for is also a value of `element`, so a
    /// decode into `element` under a power of two near one keeps it exactly: an `e2m1` or a
    /// 4-bit integer code into `e4m3` or `e5m2`, an 8-bit float into itself or a wider float. A
    /// format of more mantissa bits or a wider exponent than `element`'s, and an integer past the
    /// ones `element` counts exactly, are not; nor is any into an integer element, or a field
    /// indexing a table.
    pub fn values_exact_in(self, element: ElemType) -> bool {
        let Some(target) = MinifloatRange::of_element(element) else {
            return false;
        };
        let value = match (self.code(), self.fp8()) {
            (Some(value), _) => value,
            (None, Some(Fp8Format::E4M3)) => QuantValue::E4M3,
            (None, Some(Fp8Format::E5M2)) => QuantValue::E5M2,
            (None, _) => return false,
        };
        match MinifloatRange::of_value(value) {
            Some(source) => source.within(target),
            None => target.counts_integers_to(value.range().0.abs().max(value.range().1)),
        }
    }
}

impl Field {
    /// The field a float of `kind` occupies.
    pub fn of_float(kind: FloatKind) -> Field {
        match kind {
            FloatKind::E4M3 => Field::Fp8(Fp8Format::E4M3),
            FloatKind::E5M2 => Field::Fp8(Fp8Format::E5M2),
            FloatKind::UE8M0 => Field::Fp8(Fp8Format::UE8M0),
            other => Field::Float(other),
        }
    }

    /// The field a scale of `dtype` occupies in its stored word.
    pub fn of_scale(dtype: ScaleDtype) -> Field {
        match ElemType::from_scale_dtype(dtype) {
            ElemType::Float(kind) => Field::of_float(kind),
            other => panic!("Field: a scale is stored as a float, and {dtype:?} is {other:?}"),
        }
    }
}

impl Field {
    /// The 8-bit float format the slot holds, or `None` for any other slot.
    pub(crate) fn fp8(self) -> Option<Fp8Format> {
        match self {
            Field::Fp8(format) => Some(format),
            _ => None,
        }
    }

    /// Whether the slot holds an `e2m1` code.
    pub(crate) fn holds_e2m1(self) -> bool {
        matches!(self, Field::Quant(QuantValue::E2M1))
    }
}

/// `ue8m0`'s values: every power of two in `2^-127..=2^127`.
const UE8M0_RANGE: MinifloatRange = MinifloatRange::new(0, -127, 127);

/// The values of a small float format: its mantissa bits, and the exponents of its smallest and
/// largest normal values.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct MinifloatRange {
    mantissa_bits: i32,
    lowest_exponent: i32,
    highest_exponent: i32,
}

impl MinifloatRange {
    /// `e2m1`'s, `e4m3`'s or `e5m2`'s; `None` for an integer, a whole float or an index value.
    fn of_value(value: QuantValue) -> Option<Self> {
        match value {
            QuantValue::E2M1 => Some(Self::new(1, 0, 2)),
            QuantValue::E4M3 => Some(Self::new(3, -6, 8)),
            QuantValue::E5M2 => Some(Self::new(2, -14, 15)),
            QuantValue::Q8F
            | QuantValue::Q8S
            | QuantValue::Q4F
            | QuantValue::Q4S
            | QuantValue::Q2F
            | QuantValue::Q2S
            | QuantValue::F32
            | QuantValue::F16
            | QuantValue::BF16
            | QuantValue::Index8
            | QuantValue::Index4
            | QuantValue::Index2 => None,
        }
    }

    /// A float element's; `None` for any other.
    fn of_element(element: ElemType) -> Option<Self> {
        match element {
            ElemType::Float(FloatKind::E4M3) => Self::of_value(QuantValue::E4M3),
            ElemType::Float(FloatKind::E5M2) => Self::of_value(QuantValue::E5M2),
            ElemType::Float(FloatKind::F16) => Some(Self::new(10, -14, 15)),
            ElemType::Float(FloatKind::BF16) => Some(Self::new(7, -126, 127)),
            ElemType::Float(FloatKind::F32) => Some(Self::new(23, -126, 127)),
            _ => None,
        }
    }

    /// A block scale dtype's: `ue4m3` is `e4m3` without its sign, reaching `2^-9` through its
    /// subnormals; `None` for a whole float.
    fn from_scale_dtype(dtype: ScaleDtype) -> Option<Self> {
        match dtype {
            ScaleDtype::UE4M3 => Self::of_value(QuantValue::E4M3),
            ScaleDtype::UE8M0 => Some(UE8M0_RANGE),
            ScaleDtype::F32 | ScaleDtype::F16 | ScaleDtype::BF16 => None,
        }
    }

    /// This format's values times `2^exponent_log2`.
    fn times_power_of_two(self, exponent_log2: i32) -> Self {
        Self::new(
            self.mantissa_bits,
            self.lowest_exponent + exponent_log2,
            self.highest_exponent + exponent_log2,
        )
    }

    /// A format holding every product of one of this format's values with one of `other`'s:
    /// their significands' bits together, from the product of the finest steps up to that of the
    /// largest values.
    fn product(self, other: Self) -> Self {
        let mantissa_bits = self.mantissa_bits + other.mantissa_bits + 1;
        let finest =
            self.lowest_exponent - self.mantissa_bits + other.lowest_exponent - other.mantissa_bits;
        Self::new(
            mantissa_bits,
            finest + mantissa_bits,
            self.highest_exponent + other.highest_exponent + 1,
        )
    }

    const fn new(mantissa_bits: i32, lowest_exponent: i32, highest_exponent: i32) -> Self {
        Self {
            mantissa_bits,
            lowest_exponent,
            highest_exponent,
        }
    }

    /// Whether every value of this format is one of `target`'s: no more mantissa bits, no larger
    /// exponent, and no finer subnormal step.
    fn within(self, target: Self) -> bool {
        self.mantissa_bits <= target.mantissa_bits
            && self.highest_exponent <= target.highest_exponent
            && self.lowest_exponent - self.mantissa_bits
                >= target.lowest_exponent - target.mantissa_bits
    }

    /// Whether every integer of magnitude up to `largest` is one of this format's values: up to
    /// `2^(mantissa bits + 1)`, the last its mantissa counts in steps of one.
    fn counts_integers_to(self, largest: f32) -> bool {
        largest <= f32::from(1u16 << (self.mantissa_bits + 1))
    }
}

impl Field {
    /// The `p` a scale of `dtype` is multiplied into an `e2m1` code placed `2^14` short of its
    /// value by, times `2^p`, in `f16` with every product exact. The largest such `p` up to that
    /// lift, which leaves `2^(14 - p)` to the sum. `None` for any other field, or a scale no `p`
    /// keeps exact.
    ///
    /// # Guarantees
    ///
    /// - Every scale of `dtype`, subnormals included, times `2^p` is an `f16`, and so is its
    ///   product with every placed `e2m1` code.
    pub(crate) fn f16_scale_lift_log2(self, dtype: ScaleDtype) -> Option<i32> {
        let Field::Quant(QuantValue::E2M1) = self else {
            return None;
        };
        let lift_log2 = E2M1_F16_LIFT.log2() as i32;
        let placed = MinifloatRange::of_value(QuantValue::E2M1)?.times_power_of_two(-lift_log2);
        let scale = MinifloatRange::from_scale_dtype(dtype)?;
        let f16 = MinifloatRange::of_element(ElemType::Float(FloatKind::F16))?;
        let products = placed.product(scale);
        (0..=lift_log2).rev().find(|&p| {
            scale.times_power_of_two(p).within(f16) && products.times_power_of_two(p).within(f16)
        })
    }

    /// Whether `into` holds every code of this field times every scale of `dtype`, exactly.
    /// `None` for a field holding no float code, or a format no range describes.
    fn holds_scaled_in(self, dtype: ScaleDtype, into: ElemType) -> Option<bool> {
        let products = MinifloatRange::of_value(self.code()?)?
            .product(MinifloatRange::from_scale_dtype(dtype)?);
        Some(products.within(MinifloatRange::of_element(into)?))
    }

    /// The number format a value of this field is written in: what an encoding copy rounds it to
    /// ([`Tile::quantize_from`](crate::Tile::quantize_from)).
    ///
    /// # Panics
    ///
    /// For a field no value is quantized to: an index, a whole float, an 8-bit float.
    fn quantized_value(self) -> QuantValue {
        match self {
            Field::Quant(value) => value,
            other => panic!("Field: a value is quantized to a number format, not to {other:?}"),
        }
    }

    /// The number format a code of this field is written in: `None` for a field that holds no
    /// code (an index, a whole float, an 8-bit float).
    pub(crate) fn code(self) -> Option<QuantValue> {
        match self {
            Field::Quant(value) => Some(value),
            Field::Fp8(_) | Field::Float(_) | Field::Index { .. } => None,
        }
    }

    /// The scale dtype a scale of this field is stored as: the inverse of
    /// [`of_scale`](Field::of_scale).
    ///
    /// # Panics
    ///
    /// For a field no scale is stored as.
    fn scale_dtype(self) -> ScaleDtype {
        match self {
            Field::Fp8(Fp8Format::E4M3) => ScaleDtype::UE4M3,
            Field::Fp8(Fp8Format::UE8M0) => ScaleDtype::UE8M0,
            Field::Float(FloatKind::F32) => ScaleDtype::F32,
            Field::Float(FloatKind::F16) => ScaleDtype::F16,
            Field::Float(FloatKind::BF16) => ScaleDtype::BF16,
            other => panic!("Field: a scale is stored as a float, not as {other:?}"),
        }
    }

    /// The bits a whole float occupies.
    pub(crate) fn float_bits(kind: FloatKind) -> usize {
        match kind {
            FloatKind::F32 => 32,
            FloatKind::F16 | FloatKind::BF16 => 16,
            other => panic!(
                "Field::Float: a stored float is 16 or 32 bits wide, got {other:?}; an 8-bit \
                 code is Field::Fp8"
            ),
        }
    }
}

impl Packing {
    /// The number format a value stored this way, as `element`, is written in: what an encoding
    /// copy rounds it to ([`Tile::quantize_from`](crate::Tile::quantize_from)). A packed field's
    /// ([`Field::quantized_value`]), or a plain `i8`'s, `e4m3`'s or `e5m2`'s.
    ///
    /// # Panics
    ///
    /// For a store no value is quantized to.
    pub fn quantized_value(self, element: ElemType) -> QuantValue {
        match (self, element) {
            (Packing::Packed { field }, _) => field.quantized_value(),
            (Packing::Plain, ElemType::Int(IntKind::I8)) => QuantValue::Q8S,
            (Packing::Plain, ElemType::Float(FloatKind::E4M3)) => QuantValue::E4M3,
            (Packing::Plain, ElemType::Float(FloatKind::E5M2)) => QuantValue::E5M2,
            (Packing::Plain, other) => {
                panic!("Packing: no value is quantized to a plain {other:?}")
            }
            (Packing::Words { field }, _) => {
                panic!("Packing: words of {field:?} are read whole, never encoded into")
            }
        }
    }

    /// The dtype a scale stored this way, as `element`, is rounded to: a packed field's
    /// ([`Field::scale_dtype`]), or a plain float's.
    ///
    /// # Panics
    ///
    /// For a store no scale is held in.
    pub fn scale_dtype(self, element: ElemType) -> ScaleDtype {
        match (self, element) {
            (Packing::Packed { field } | Packing::Words { field }, _) => field.scale_dtype(),
            (Packing::Plain, ElemType::Float(kind)) => Field::of_float(kind).scale_dtype(),
            (Packing::Plain, other) => panic!("Packing: a scale is a float, not {other:?}"),
        }
    }

    /// Whether `into` holds every code of these values times every scale of `scale` exactly
    /// ([`Field::holds_scaled_in`]); `false` for unpacked values, or a scale or element unknown.
    pub fn holds_scaled_in(self, scale: Option<ScaleDtype>, into: Option<ElemType>) -> bool {
        self.field()
            .zip(scale.zip(into))
            .and_then(|(field, (scale, into))| field.holds_scaled_in(scale, into))
            .unwrap_or(false)
    }

    /// [`Field::f16_scale_lift_log2`] of the packed field; `None` for unpacked values.
    pub fn f16_scale_lift_log2(self, scale: ScaleDtype) -> Option<i32> {
        self.field()?.f16_scale_lift_log2(scale)
    }

    /// The field of packed values; `None` for unpacked ones.
    pub fn field(self) -> Option<Field> {
        match self {
            Packing::Packed { field } => Some(field),
            Packing::Plain | Packing::Words { .. } => None,
        }
    }

    /// Whether the values are served as they are stored, one a stored element: plain, or words
    /// read whole.
    pub fn as_stored(self) -> bool {
        matches!(self, Packing::Plain | Packing::Words { .. })
    }

    /// Whether these values are stored as packed non-index fields that a transposed fill can
    /// unpack in registers into a stage laid along a run.
    pub fn is_transposable_packed(self) -> bool {
        matches!(self, Packing::Packed { field } if !field.is_index())
    }
}

impl Packing {
    /// The physical line a `served`-wide logical line occupies.
    pub fn physical(&self, served: usize) -> usize {
        served / self.factor()
    }

    /// The width a binding `bound` wide serves.
    pub fn served(&self, bound: usize) -> usize {
        bound * self.factor()
    }
}

impl Packing {
    /// Values per stored element: one, unless a `u32` holds several fields.
    fn factor(&self) -> usize {
        match self {
            Packing::Plain | Packing::Words { .. } => 1,
            Packing::Packed { field } => field.per_word(),
        }
    }
}

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::quant::scheme::QuantValue;

    const E4M3: ElemType = ElemType::Float(FloatKind::E4M3);
    const E5M2: ElemType = ElemType::Float(FloatKind::E5M2);

    /// `e2m1`'s values are `e4m3` and `e5m2` ones.
    #[test]
    fn e2m1_values_are_exact_in_either_8_bit_float() {
        let e2m1 = super::Field::from(QuantValue::E2M1);
        assert!(e2m1.values_exact_in(E4M3) && e2m1.values_exact_in(E5M2));
    }

    /// A 4-bit integer's values are `e4m3` ones: `e4m3` counts integers to 16.
    #[test]
    fn a_4_bit_integers_values_are_exact_in_e4m3() {
        assert!(super::Field::from(QuantValue::Q4S).values_exact_in(E4M3));
    }

    /// An 8-bit integer's are not: `e4m3` holds no 17.
    #[test]
    fn an_8_bit_integers_values_are_not_exact_in_e4m3() {
        assert!(!super::Field::from(QuantValue::Q8S).values_exact_in(E4M3));
    }

    /// `e4m3`'s values are its own, and not `e5m2`'s, which has fewer mantissa bits.
    #[test]
    fn e4m3_values_are_exact_in_e4m3_alone() {
        let e4m3 = super::Field::from(QuantValue::E4M3);
        assert!(e4m3.values_exact_in(E4M3) && !e4m3.values_exact_in(E5M2));
    }

    /// `e5m2`'s values are `f16` ones, whose exponent it shares.
    #[test]
    fn e5m2_values_are_exact_in_f16() {
        let f16 = ElemType::Float(FloatKind::F16);
        assert!(super::Field::from(QuantValue::E5M2).values_exact_in(f16));
    }

    use super::*;

    #[test]
    fn a_packing_narrows_the_line_it_stores() {
        assert_eq!(Packing::Plain.physical(16), 16);
        assert_eq!(
            Packing::Packed {
                field: QuantValue::Q4S.into()
            }
            .physical(16),
            2
        );
    }

    #[test]
    fn a_field_states_how_many_fit_in_a_word() {
        assert_eq!(
            Packing::Packed {
                field: QuantValue::Q4S.into()
            }
            .factor(),
            8
        );
        assert_eq!(
            Packing::Packed {
                field: QuantValue::Q8S.into()
            }
            .factor(),
            4
        );
        assert_eq!(
            Packing::Packed {
                field: QuantValue::Q2S.into()
            }
            .factor(),
            16
        );
        assert_eq!(
            Packing::Packed {
                field: Fp8Format::UE8M0.into()
            }
            .factor(),
            4
        );
    }

    #[test]
    fn a_float_element_names_its_own_field() {
        assert_eq!(
            Field::of_float(FloatKind::UE8M0),
            Field::Fp8(Fp8Format::UE8M0)
        );
        assert_eq!(
            Field::of_float(FloatKind::E4M3),
            Field::Fp8(Fp8Format::E4M3)
        );
        assert_eq!(
            Field::of_float(FloatKind::F16),
            Field::Float(FloatKind::F16)
        );
    }

    #[test]
    fn a_stored_float_is_a_field_of_its_own_width() {
        assert_eq!(Field::Float(FloatKind::F32).per_word(), 1);
        assert_eq!(Field::Float(FloatKind::F16).per_word(), 2);
        assert_eq!(Field::Float(FloatKind::BF16).size_bits(), 16);
    }

    #[test]
    fn holds_e2m1_identifies_only_e2m1_codes() {
        assert!(Field::from(QuantValue::E2M1).holds_e2m1());
        for field in [
            Field::from(QuantValue::E4M3),
            Field::from(QuantValue::Q4S),
            Field::from(Fp8Format::E4M3),
        ] {
            assert!(!field.holds_e2m1(), "{field:?}");
        }
    }

    /// NVFP4's `ue4m3` scale is multiplied into a placed `e2m1` code in `f16` times `2^7`.
    #[test]
    fn a_ue4m3_scale_is_multiplied_into_placed_e2m1_times_2_to_the_7() {
        assert_eq!(
            Field::from(QuantValue::E2M1).f16_scale_lift_log2(ScaleDtype::UE4M3),
            Some(7)
        );
    }

    /// `ue8m0` spans more powers of two than `f16` does: no power of two keeps it exact.
    #[test]
    fn a_ue8m0_scale_is_multiplied_into_no_placed_code_in_f16() {
        assert_eq!(
            Field::from(QuantValue::E2M1).f16_scale_lift_log2(ScaleDtype::UE8M0),
            None
        );
    }

    /// Non-`e2m1` codes take no `f16` scale lift.
    #[test]
    fn a_non_e2m1_field_takes_no_f16_scale_lift() {
        assert_eq!(
            Field::from(QuantValue::E4M3).f16_scale_lift_log2(ScaleDtype::UE4M3),
            None
        );
    }

    /// `f16` holds every `e2m1` code times every `ue4m3` scale, and `e4m3` holds none past 448.
    #[test]
    fn f16_holds_e2m1_times_ue4m3_and_e4m3_does_not() {
        let f16 = ElemType::Float(FloatKind::F16);
        let e4m3 = ElemType::Float(FloatKind::E4M3);
        let e2m1 = Field::from(QuantValue::E2M1);
        assert_eq!(e2m1.holds_scaled_in(ScaleDtype::UE4M3, f16), Some(true));
        assert_eq!(e2m1.holds_scaled_in(ScaleDtype::UE4M3, e4m3), Some(false));
    }

    /// Every placed `e2m1` code times every `ue4m3` scale, its subnormals and 448 included,
    /// times `2^7`, is exact in `f16`, and so is the scale times `2^7`; at `2^8` the largest
    /// scale is past `f16`'s range.
    #[test]
    fn every_placed_e2m1_times_every_ue4m3_scale_is_exact_in_f16() {
        use cubecl::e4m3;
        use half::f16;
        let lift = E2M1_F16_LIFT as f32;
        let exact = |value: f32| f16::from_f32(value).to_f32() == value;
        for scale in (0u8..=0x7E).map(|bits| e4m3::from_bits(bits).to_f32()) {
            assert!(exact(scale * 128.0), "scale {scale}");
            for code in (0u8..16).map(|bits| cubecl::e2m1::from_bits(bits).to_f32()) {
                let product = (code / lift) * (scale * 128.0);
                assert!(exact(code / lift) && exact(product), "{code} x {scale}");
            }
        }
        assert!(!exact(448.0 * 256.0));
    }

    #[test]
    fn transposable_packed_accepts_non_index_packed_fields() {
        for field in [
            Field::Fp8(Fp8Format::E4M3),
            Field::Fp8(Fp8Format::E5M2),
            Field::Float(FloatKind::F16),
            Field::Quant(QuantValue::Q4S),
            Field::Quant(QuantValue::E2M1),
        ] {
            assert!(
                Packing::Packed { field }.is_transposable_packed(),
                "{field:?}"
            );
        }
    }

    #[test]
    fn transposable_packed_rejects_plain_words_and_index_fields() {
        for packing in [
            Packing::Plain,
            Packing::Words {
                field: Field::Fp8(Fp8Format::E4M3),
            },
            Packing::Packed {
                field: Field::Index { bits: 4 },
            },
            Packing::Packed {
                field: Field::Quant(QuantValue::Index2),
            },
            Packing::Packed {
                field: Field::Quant(QuantValue::Index4),
            },
            Packing::Packed {
                field: Field::Quant(QuantValue::Index8),
            },
        ] {
            assert!(!packing.is_transposable_packed(), "{packing:?}");
        }
    }
}
