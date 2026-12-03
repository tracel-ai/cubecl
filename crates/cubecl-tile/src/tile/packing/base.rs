//! How an operand's values sit in memory.

use cubecl::ir::types::Fp8Format;
use cubecl::ir::{ElemType, FloatKind, IntKind};
use cubecl::quant::scheme::QuantValue;
use cubecl::quant::scheme::ScaleDtype;

use crate::tile::packing::range::MinifloatRange;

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

/// The slot one packed value occupies: the format its bits are stored in, however a device
/// decodes them ([`CodeDecode`](crate::CodeDecode)).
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
    /// The 8-bit float format the slot holds. None for any other slot.
    pub(crate) fn fp8(self) -> Option<Fp8Format> {
        match self {
            Field::Fp8(format) => Some(format),
            _ => None,
        }
    }

    /// Whether the slot holds an `e2m1` code: what a reader that takes the codes' values whole
    /// asks.
    pub(crate) fn holds_e2m1(self) -> bool {
        self == Field::Quant(QuantValue::E2M1)
    }
}

impl Field {
    /// The number format a value of this field is written in: what an encoding copy rounds it to
    /// ([`Tile::quantize_from`](crate::Tile::quantize_from)). A float code reads back from its
    /// bits or through the device's conversion, but is written the same way either way.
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
    }

    /// An `e2m1` field holds `e2m1` codes; an `e4m3` one, packed or an 8-bit float, does not.
    #[test]
    fn only_an_e2m1_field_holds_e2m1() {
        assert!(Field::from(QuantValue::E2M1).holds_e2m1());
        assert!(!Field::from(QuantValue::E4M3).holds_e2m1());
        assert!(!Field::from(Fp8Format::E4M3).holds_e2m1());
    }
}
