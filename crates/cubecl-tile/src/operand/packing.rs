//! How an operand's values sit in memory.

use cubecl::client::Client;
use cubecl::e2m1x2;
use cubecl::ir::features::TypeUsage;
use cubecl::ir::types::Fp8Format;
use cubecl::ir::{ElemType, FloatKind, IntKind};
use cubecl::post_processing::fp4::E2M1_F16_LIFT;
use cubecl::post_processing::minifloat::fp8_f16_lift;
use cubecl::prelude::Scalar;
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

/// The slot one packed value occupies.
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
    /// An `e2m1` code on a device that converts `e2m1x2` itself: a word is read as four of them
    /// and cast, the decode left to the compiler. What [`read_on`](Field::read_on) makes of
    /// `Quant(E2M1)` there.
    ConvertedE2M1,
    /// An `e4m3` or `e5m2` value on a device that converts it itself: a word is read as four of
    /// them and cast, the decode left to the compiler, rather than decoded from its bits. What
    /// [`read_on`](Field::read_on) makes of `Fp8(E4M3)` or `Fp8(E5M2)` there.
    ConvertedFp8(Fp8Format),
    /// A float code (`e2m1`, `e4m3` or `e5m2`) on a device that emulates converting it: a word is
    /// decoded as `f16` pairs from its bits, lifted to its values, or, where `lifted` is false,
    /// each placed `lift` short of its value for a reader whose factor carries the
    /// lift (a tile read placed). What [`read_on`](Field::read_on) makes of `Quant(value)` there,
    /// lifted.
    Placed {
        value: QuantValue,
        lifted: bool,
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
            Field::ConvertedE2M1 => QuantValue::E2M1.size_bits(),
            Field::ConvertedFp8(_) => 8,
            Field::Placed { value, .. } => value.size_bits(),
        }
    }

    /// Values one `u32` holds.
    pub fn per_word(self) -> usize {
        u32::BITS as usize / self.size_bits()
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
    /// This field as the device `client` reads it: a float code (`e2m1`, `e4m3`, `e5m2`) decoded
    /// from its bits where the device emulates converting it anyway, so a reader's factor can
    /// carry the decode's lift; an `e2m1` code converted by the device where it converts
    /// `e2m1x2` itself, and an 8-bit float ([`Field::Fp8`]) where it converts its format itself;
    /// every other field as it is.
    pub fn read_on(self, client: &Client) -> Field {
        let converted_as = match self {
            Field::Quant(QuantValue::E2M1) => Some(FloatKind::E2M1x2),
            Field::Quant(QuantValue::E4M3) => Some(FloatKind::E4M3),
            Field::Quant(QuantValue::E5M2) => Some(FloatKind::E5M2),
            Field::Fp8(Fp8Format::E4M3) => Some(FloatKind::E4M3),
            Field::Fp8(Fp8Format::E5M2) => Some(FloatKind::E5M2),
            _ => None,
        };
        let emulated = converted_as.is_some_and(|kind| {
            client
                .features()
                .conversion_is_emulated(ElemType::Float(kind))
        });
        let converts = e2m1x2::supported_uses(client).contains(TypeUsage::Conversion);
        match self {
            Field::Quant(value) if emulated => Field::Placed {
                value,
                lifted: true,
            },
            Field::Quant(QuantValue::E2M1) if converts => Field::ConvertedE2M1,
            Field::Fp8(format) if converted_as.is_some() && !emulated => {
                Field::ConvertedFp8(format)
            }
            other => other,
        }
    }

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
    /// The 8-bit float format the slot holds, however the device reads it
    /// ([`read_on`](Field::read_on)): decoded from its bits or cast. None for any other slot.
    pub(crate) fn fp8(self) -> Option<Fp8Format> {
        match self {
            Field::Fp8(format) | Field::ConvertedFp8(format) => Some(format),
            _ => None,
        }
    }

    /// Whether the slot holds an `e2m1` code, however the device reads it
    /// ([`read_on`](Field::read_on)): what a reader that takes the codes' values whole asks.
    pub(crate) fn holds_e2m1(self) -> bool {
        matches!(
            self,
            Field::Quant(QuantValue::E2M1)
                | Field::ConvertedE2M1
                | Field::Placed {
                    value: QuantValue::E2M1,
                    ..
                }
        )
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
    /// The `p` a scale of `dtype` is multiplied into this field's codes by, times `2^p`, in `f16`
    /// with every product exact: an `e2m1` code placed, `2^14` short of its value. The largest
    /// such `p` up to that lift, which leaves `2^(14 - p)` to the sum. `None` for any other field,
    /// or a scale no `p` keeps exact.
    ///
    /// # Guarantees
    ///
    /// - Every scale of `dtype`, subnormals included, times `2^p` is an `f16`, and so is its
    ///   product with every placed code.
    pub(crate) fn f16_scale_lift_log2(self, dtype: ScaleDtype) -> Option<i32> {
        let Field::Placed {
            value: QuantValue::E2M1,
            ..
        } = self
        else {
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

    /// This field read placed ([`Tile::placed`](crate::Tile::placed)): a float code decoded
    /// from its bits, its lift left to the reader's factor; every other field as it is.
    fn placed(self) -> Field {
        match self {
            Field::Placed { value, .. } => Field::Placed {
                value,
                lifted: false,
            },
            other => other,
        }
    }

    /// What a value read this way is short of: [`E2M1_F16_LIFT`] for an `e2m1` code placed, the
    /// format's [`fp8_f16_lift`] for an `e4m3` or `e5m2` one, one for every value read as itself.
    fn lift(self) -> f64 {
        match self.decode() {
            FieldDecode::Placed { lifted: false } => E2M1_F16_LIFT,
            FieldDecode::PlacedByte {
                format,
                lifted: false,
            } => fp8_f16_lift(format),
            _ => 1.0,
        }
    }

    /// The number format a value of this field is written in: what an encoding copy rounds it to
    /// ([`Tile::quantize_from`](crate::Tile::quantize_from)). A float code reads back from its
    /// bits or through the device's conversion, but is written the same way either way.
    ///
    /// # Panics
    ///
    /// For a field no value is quantized to: an index, a whole float, an 8-bit float.
    fn quantized_value(self) -> QuantValue {
        match self {
            Field::Quant(value) | Field::Placed { value, .. } => value,
            Field::ConvertedE2M1 => QuantValue::E2M1,
            other => panic!("Field: a value is quantized to a number format, not to {other:?}"),
        }
    }

    /// The number format a code of this field is written in, however the device reads it: `None`
    /// for a field that holds no code (an index, a whole float, an 8-bit float).
    pub(crate) fn code(self) -> Option<QuantValue> {
        match self {
            Field::Quant(value) | Field::Placed { value, .. } => Some(value),
            Field::ConvertedE2M1 => Some(QuantValue::E2M1),
            Field::Fp8(_) | Field::ConvertedFp8(_) | Field::Float(_) | Field::Index { .. } => None,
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
            Field::Fp8(Fp8Format::E4M3) | Field::ConvertedFp8(Fp8Format::E4M3) => ScaleDtype::UE4M3,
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

    /// How this field reads back.
    pub(crate) fn decode(self) -> FieldDecode {
        match self {
            Field::Quant(
                QuantValue::Q8F
                | QuantValue::Q8S
                | QuantValue::Q4F
                | QuantValue::Q4S
                | QuantValue::Q2F
                | QuantValue::Q2S,
            ) => FieldDecode::SignExtended,
            Field::Quant(QuantValue::E2M1) => FieldDecode::Reinterpreted,
            Field::Quant(QuantValue::E4M3) => FieldDecode::Byte(Fp8Format::E4M3),
            Field::Quant(QuantValue::E5M2) => FieldDecode::Byte(Fp8Format::E5M2),
            Field::Quant(
                value @ (QuantValue::F32
                | QuantValue::F16
                | QuantValue::BF16
                | QuantValue::Index8
                | QuantValue::Index4
                | QuantValue::Index2),
            ) => Field::from(value).decode(),
            Field::Fp8(format) => FieldDecode::Byte(format),
            Field::ConvertedFp8(format) => FieldDecode::ConvertedByte(format),
            Field::Float(kind) => FieldDecode::Bits(kind),
            Field::Index { .. } => FieldDecode::Unsigned,
            Field::ConvertedE2M1 => FieldDecode::Converted,
            // A placed code is the field it was, decoded from its bits instead.
            Field::Placed { value, lifted } => match Field::Quant(value).decode() {
                FieldDecode::Reinterpreted => FieldDecode::Placed { lifted },
                FieldDecode::Byte(format) => FieldDecode::PlacedByte { format, lifted },
                other => {
                    panic!("Field::Placed: {value:?} reads back as {other:?}, not a float code")
                }
            },
        }
    }
}

/// How a stored field reads back ([`Field::decode`]).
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
    /// [`fp8_f16_lift`] short of it.
    PlacedByte { format: Fp8Format, lifted: bool },
    /// An 8-bit float code, read back through the format's own decoder.
    Byte(Fp8Format),
    /// An 8-bit float code the device converts: a word cast as four of them.
    ConvertedByte(Fp8Format),
    /// A whole float, read back by reinterpreting the bits of its slot.
    Bits(FloatKind),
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

    /// This packing read placed ([`Field::placed`]).
    pub fn placed(self) -> Packing {
        match self {
            Packing::Packed { field } => Packing::Packed {
                field: field.placed(),
            },
            Packing::Plain | Packing::Words { .. } => self,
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

    /// Whether `values` values from `offset` on are whole words of placed `e2m1` codes, which
    /// byte permutes place in order: `Some(lifted)` where they are, `None` otherwise.
    pub fn e2m1_words_lifted(self, offset: usize, values: usize) -> Option<bool> {
        let whole = offset.is_multiple_of(E2M1_PER_WORD) && values.is_multiple_of(E2M1_PER_WORD);
        match self.field()? {
            Field::Placed {
                value: QuantValue::E2M1,
                lifted,
            } => whole.then_some(lifted),
            _ => None,
        }
    }

    /// The field of packed values; `None` for unpacked ones.
    fn field(self) -> Option<Field> {
        match self {
            Packing::Packed { field } => Some(field),
            Packing::Plain | Packing::Words { .. } => None,
        }
    }

    /// What its values are short of ([`Field::lift`]).
    pub fn lift(self) -> f64 {
        match self {
            Packing::Packed { field } => field.lift(),
            Packing::Plain | Packing::Words { .. } => 1.0,
        }
    }

    /// This packing as the device `client` reads it ([`Field::read_on`]).
    pub fn read_on(self, client: &Client) -> Packing {
        match self {
            Packing::Packed { field } => Packing::Packed {
                field: field.read_on(client),
            },
            Packing::Plain | Packing::Words { .. } => self,
        }
    }

    /// Whether the values are served as they are stored, one a stored element: plain, or words
    /// read whole.
    pub fn as_stored(self) -> bool {
        matches!(self, Packing::Plain | Packing::Words { .. })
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
        assert_eq!(
            Field::from(FloatKind::F32).decode(),
            FieldDecode::Bits(FloatKind::F32)
        );
    }

    #[test]
    fn a_byte_field_decodes_through_its_format() {
        assert_eq!(
            Field::from(QuantValue::E4M3).decode(),
            FieldDecode::Byte(Fp8Format::E4M3)
        );
        assert_eq!(
            Field::from(Fp8Format::UE8M0).decode(),
            FieldDecode::Byte(Fp8Format::UE8M0)
        );
        assert_eq!(
            Field::from(QuantValue::E2M1).decode(),
            FieldDecode::Reinterpreted
        );
        assert_eq!(Field::ConvertedE2M1.decode(), FieldDecode::Converted);
        assert_eq!(Field::ConvertedE2M1.per_word(), 8);
        assert_eq!(
            Field::ConvertedFp8(Fp8Format::E4M3).decode(),
            FieldDecode::ConvertedByte(Fp8Format::E4M3)
        );
        assert_eq!(Field::ConvertedFp8(Fp8Format::E4M3).per_word(), 4);
        assert_eq!(
            Field::ConvertedFp8(Fp8Format::E4M3).fp8(),
            Field::Fp8(Fp8Format::E4M3).fp8()
        );
    }

    /// An `e2m1` code is one however a device reads it: converted, placed, or from its bits.
    #[test]
    fn every_read_of_an_e2m1_code_holds_e2m1() {
        let placed = |value, lifted| Field::Placed { value, lifted };
        for field in [
            Field::from(QuantValue::E2M1),
            Field::ConvertedE2M1,
            placed(QuantValue::E2M1, true),
            placed(QuantValue::E2M1, false),
        ] {
            assert!(field.holds_e2m1(), "{field:?}");
        }
        for field in [
            Field::from(QuantValue::E4M3),
            placed(QuantValue::E4M3, true),
            Field::from(Fp8Format::E4M3),
        ] {
            assert!(!field.holds_e2m1(), "{field:?}");
        }
    }

    fn e2m1_placed() -> Field {
        Field::Placed {
            value: QuantValue::E2M1,
            lifted: true,
        }
    }

    /// NVFP4's `ue4m3` scale is multiplied into a placed `e2m1` code in `f16` times `2^7`.
    #[test]
    fn a_ue4m3_scale_is_multiplied_into_placed_e2m1_times_2_to_the_7() {
        assert_eq!(
            e2m1_placed().f16_scale_lift_log2(ScaleDtype::UE4M3),
            Some(7)
        );
    }

    /// `ue8m0` spans more powers of two than `f16` does: no power of two keeps it exact.
    #[test]
    fn a_ue8m0_scale_is_multiplied_into_no_placed_code_in_f16() {
        assert_eq!(e2m1_placed().f16_scale_lift_log2(ScaleDtype::UE8M0), None);
    }

    /// A code read from its bits is no placed one.
    #[test]
    fn a_code_read_from_its_bits_takes_no_f16_scale_lift() {
        assert_eq!(
            Field::from(QuantValue::E2M1).f16_scale_lift_log2(ScaleDtype::UE4M3),
            None
        );
    }

    /// `f16` holds every `e2m1` code times every `ue4m3` scale, and `e4m3` holds none past 448.
    #[test]
    fn f16_holds_e2m1_times_ue4m3_and_e4m3_does_not() {
        let f16 = ElemType::Float(FloatKind::F16);
        let e4m3 = ElemType::Float(FloatKind::E4M3);
        assert_eq!(
            e2m1_placed().holds_scaled_in(ScaleDtype::UE4M3, f16),
            Some(true)
        );
        assert_eq!(
            e2m1_placed().holds_scaled_in(ScaleDtype::UE4M3, e4m3),
            Some(false)
        );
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

    /// A float code placed is the field it was, decoded from its bits, and read placed it is
    /// short of its value by the gap between its exponent bias and an `f16`'s: `2^14` for
    /// `e2m1`, `2^8` for `e4m3`, nothing for `e5m2`, which is an `f16`'s top byte. Lifted, it
    /// is short of nothing.
    #[test]
    fn a_placed_code_leaves_its_lift_to_the_reader() {
        let placed = |value| Field::Placed {
            value,
            lifted: true,
        };
        for (value, lift) in [
            (QuantValue::E2M1, 16384.0),
            (QuantValue::E4M3, 256.0),
            (QuantValue::E5M2, 1.0),
        ] {
            assert_eq!(placed(value).size_bits(), Field::from(value).size_bits());
            assert_eq!(placed(value).lift(), 1.0, "{value:?}");
            assert_eq!(placed(value).placed().lift(), lift, "{value:?}");
        }
        assert_eq!(
            placed(QuantValue::E4M3).placed().decode(),
            FieldDecode::PlacedByte {
                format: Fp8Format::E4M3,
                lifted: false
            }
        );
        assert_eq!(
            placed(QuantValue::E2M1).decode(),
            FieldDecode::Placed { lifted: true }
        );
    }
}
