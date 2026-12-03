//! How one stored code becomes a number on a device ([`CodeDecode`]), chosen from its format and
//! the device's [`DecodeInstructions`].

use cubecl::ir::types::Fp8Format;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::post_processing::fp4::E2M1_F16_LIFT;
use cubecl::post_processing::minifloat::fp8_f16_lift;
use cubecl::quant::scheme::{QuantValue, ScaleDtype};

use crate::tile::packing::decode::{
    CodePlacement, Conversion, DecodeInstructions, ExactArithmetic,
};
use crate::tile::packing::range::MinifloatRange;
use crate::{Field, Packing};

/// A small float format a code is stored in, whether it is a packed number format or an 8-bit
/// float.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Minifloat {
    E2M1,
    E4M3,
    E5M2,
    UE8M0,
}

impl Minifloat {
    /// The 8-bit float format this is; `None` for `e2m1`.
    pub fn fp8(self) -> Option<Fp8Format> {
        match self {
            Minifloat::E2M1 => None,
            Minifloat::E4M3 => Some(Fp8Format::E4M3),
            Minifloat::E5M2 => Some(Fp8Format::E5M2),
            Minifloat::UE8M0 => Some(Fp8Format::UE8M0),
        }
    }

    /// The bits a code of this format occupies.
    pub fn size_bits(self) -> usize {
        match self {
            Minifloat::E2M1 => 4,
            Minifloat::E4M3 | Minifloat::E5M2 | Minifloat::UE8M0 => 8,
        }
    }

    /// The byte-wide float this format is, whose bits a code of it is as stored; `None` for
    /// `e2m1`, a nibble.
    pub fn byte_kind(self) -> Option<FloatKind> {
        match self {
            Minifloat::E2M1 => None,
            Minifloat::E4M3 => Some(FloatKind::E4M3),
            Minifloat::E5M2 => Some(FloatKind::E5M2),
            Minifloat::UE8M0 => Some(FloatKind::UE8M0),
        }
    }

    fn of_fp8(format: Fp8Format) -> Self {
        match format {
            Fp8Format::E4M3 => Minifloat::E4M3,
            Fp8Format::E5M2 => Minifloat::E5M2,
            Fp8Format::UE8M0 => Minifloat::UE8M0,
        }
    }
}

/// How one stored code becomes a number: cast as stored, sign-extended, an index, decoded from
/// its bits in `f32` or as `f16` pairs, converted by the device, or a whole float's bits.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CodeDecode {
    /// A value served as stored, one a stored element, cast to the element read.
    Plain,
    /// An integer `bits` wide: the top bit is its sign, so it sign-extends out of its bits.
    SignExtended { bits: usize },
    /// An index `bits` wide into a table: its bits, unsigned.
    Indexed { bits: usize },
    /// A small float decoded from its bits in `f32` arithmetic.
    FromBits(Minifloat),
    /// A small float the device converts with an instruction of its own: a word cast as several.
    Cast(Minifloat),
    /// A small float decoded from its bits as `f16` pairs, lifted to its value or placed
    /// [`lift_log2`](CodeDecode::lift_log2) short of it, its codes landing in lanes as
    /// `placement` says.
    HalfPairs {
        format: Minifloat,
        placement: CodePlacement,
        lifted: bool,
    },
    /// A whole float, read back by reinterpreting the bits of its slot.
    FloatBits(FloatKind),
}

impl CodeDecode {
    /// How a value stored as `packing` reads back on a device of `instructions`, lifted to its
    /// value: a code the device converts is cast, one whose conversion it would emulate is
    /// decoded from its bits as `f16` pairs, one it cannot convert from its bits in `f32`.
    ///
    /// # Guarantees
    ///
    /// - [`Cast`](CodeDecode::Cast) only where `instructions` say the device converts that code
    ///   itself, so tile code emits no cast for a compiler to emulate.
    pub fn of(packing: Packing, instructions: DecodeInstructions) -> Self {
        match packing {
            Packing::Plain | Packing::Words { .. } => CodeDecode::Plain,
            Packing::Packed { field } => CodeDecode::of_field(field, instructions),
        }
    }

    /// [`of`](CodeDecode::of) a packed `field`.
    fn of_field(field: Field, instructions: DecodeInstructions) -> Self {
        let conversions = instructions.conversions;
        let pairs = |format| CodeDecode::HalfPairs {
            format,
            placement: instructions.placement,
            lifted: true,
        };
        match field {
            Field::Quant(
                value @ (QuantValue::Q8F
                | QuantValue::Q8S
                | QuantValue::Q4F
                | QuantValue::Q4S
                | QuantValue::Q2F
                | QuantValue::Q2S),
            ) => CodeDecode::SignExtended {
                bits: value.size_bits(),
            },
            Field::Quant(QuantValue::E2M1) => match conversions.e2m1x2 {
                Conversion::Native => CodeDecode::Cast(Minifloat::E2M1),
                Conversion::Emulated => pairs(Minifloat::E2M1),
                Conversion::Absent => CodeDecode::FromBits(Minifloat::E2M1),
            },
            Field::Quant(QuantValue::E4M3) => {
                CodeDecode::of_packed_fp8(Minifloat::E4M3, conversions.e4m3, pairs)
            }
            Field::Quant(QuantValue::E5M2) => {
                CodeDecode::of_packed_fp8(Minifloat::E5M2, conversions.e5m2, pairs)
            }
            Field::Quant(
                value @ (QuantValue::F32
                | QuantValue::F16
                | QuantValue::BF16
                | QuantValue::Index8
                | QuantValue::Index4
                | QuantValue::Index2),
            ) => CodeDecode::of_field(Field::from(value), instructions),
            Field::Fp8(Fp8Format::E4M3) => CodeDecode::of_fp8(Minifloat::E4M3, conversions.e4m3),
            Field::Fp8(Fp8Format::E5M2) => CodeDecode::of_fp8(Minifloat::E5M2, conversions.e5m2),
            Field::Fp8(format) => CodeDecode::FromBits(Minifloat::of_fp8(format)),
            Field::Float(kind) => CodeDecode::FloatBits(kind),
            Field::Index { bits } => CodeDecode::Indexed { bits },
        }
    }

    /// A packed `e4m3` or `e5m2` code converted as `conversion` says: cast where the device
    /// converts it, decoded from its bits as `pairs` places them where it would emulate the
    /// conversion, in `f32` elsewhere.
    fn of_packed_fp8(
        format: Minifloat,
        conversion: Conversion,
        pairs: impl Fn(Minifloat) -> CodeDecode,
    ) -> Self {
        match conversion {
            Conversion::Native => CodeDecode::Cast(format),
            Conversion::Emulated => pairs(format),
            Conversion::Absent => CodeDecode::FromBits(format),
        }
    }

    /// An 8-bit float field converted as `conversion` says: cast where the device converts it,
    /// from its bits elsewhere.
    fn of_fp8(format: Minifloat, conversion: Conversion) -> Self {
        match conversion {
            Conversion::Native => CodeDecode::Cast(format),
            Conversion::Emulated | Conversion::Absent => CodeDecode::FromBits(format),
        }
    }

    /// This decode with its codes placed: `f16` pairs left their lift short of their value, which
    /// the reader's scale carries; every other decode as it is.
    pub fn placed(self) -> Self {
        match self {
            CodeDecode::HalfPairs {
                format, placement, ..
            } => CodeDecode::HalfPairs {
                format,
                placement,
                lifted: false,
            },
            other => other,
        }
    }

    /// The power of two a value read this way is short of: `2^14` for an `e2m1` code placed,
    /// the format's [`fp8_f16_lift`] for an `e4m3` or `e5m2` one, one for every value read as
    /// itself.
    pub fn lift_log2(self) -> i32 {
        match self {
            CodeDecode::HalfPairs {
                format: Minifloat::E2M1,
                lifted: false,
                ..
            } => E2M1_F16_LIFT.log2() as i32,
            CodeDecode::HalfPairs {
                format,
                lifted: false,
                ..
            } => {
                fp8_f16_lift(format.fp8().expect("an f16 pair holds an 8-bit float")).log2() as i32
            }
            _ => 0,
        }
    }

    /// The byte-wide float a code decoded this way is stored as, which a read into that same
    /// float hands on as its bits; `None` for every other decode.
    pub fn stored_byte(self) -> Option<ElemType> {
        let format = match self {
            CodeDecode::FromBits(format)
            | CodeDecode::Cast(format)
            | CodeDecode::HalfPairs { format, .. } => format,
            _ => return None,
        };
        format.byte_kind().map(ElemType::Float)
    }

    /// The bits one code occupies in its word.
    ///
    /// # Panics
    ///
    /// For a value served as stored, which no word packs.
    pub fn size_bits(self) -> usize {
        match self {
            CodeDecode::SignExtended { bits } | CodeDecode::Indexed { bits } => bits,
            CodeDecode::FromBits(format)
            | CodeDecode::Cast(format)
            | CodeDecode::HalfPairs { format, .. } => format.size_bits(),
            CodeDecode::FloatBits(kind) => Field::float_bits(kind),
            CodeDecode::Plain => panic!("CodeDecode: a plain value is no field of a word"),
        }
    }

    /// The `p` a scale of `scale` is multiplied into these codes by, times `2^p`, in `into` with
    /// every product exact ([`ScaleMultiply::Narrow`](crate::ScaleMultiply::Narrow)): `e2m1`
    /// codes decoded as `f16` pairs or cast by the device, into `f16` or `bf16` on a device whose
    /// arithmetic in it is native. The exact `p` nearest the codes' lift as placed, none for a
    /// cast code: the whole lift into `bf16`, whose exponent reaches every product. `None` for
    /// every other decode, scale or element, or where no `p` is exact.
    ///
    /// # Guarantees
    ///
    /// - Every scale `g`, subnormals included, times `2^p` is a value of `into`, and so is every
    ///   placed value times it: the product is the exact value under the scale, short of
    ///   `2^(lift - p)`.
    pub fn narrow_scale_lift(
        self,
        scale: ScaleDtype,
        into: ElemType,
        arithmetic: ExactArithmetic,
    ) -> Option<i32> {
        let (CodeDecode::HalfPairs {
            format: Minifloat::E2M1,
            ..
        }
        | CodeDecode::Cast(Minifloat::E2M1)) = self
        else {
            return None;
        };
        let exact = match into {
            ElemType::Float(FloatKind::F16) => arithmetic.f16,
            ElemType::Float(FloatKind::BF16) => arithmetic.bf16,
            _ => false,
        };
        if !exact {
            return None;
        }
        let lift_log2 = self.placed().lift_log2();
        let placed = MinifloatRange::of_value(QuantValue::E2M1)?.shifted(-lift_log2);
        placed
            .exact_lifts(
                MinifloatRange::of_scale(scale)?,
                MinifloatRange::of_element(into)?,
            )
            .nearest(lift_log2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tile::packing::decode::Conversions;

    fn instructions(conversion: Conversion) -> DecodeInstructions {
        DecodeInstructions {
            conversions: Conversions {
                e2m1x2: conversion,
                e4m3: conversion,
                e5m2: conversion,
            },
            ..DecodeInstructions::default()
        }
    }

    fn packed(field: Field, conversion: Conversion) -> CodeDecode {
        CodeDecode::of(Packing::Packed { field }, instructions(conversion))
    }

    fn pairs(format: Minifloat) -> CodeDecode {
        CodeDecode::HalfPairs {
            format,
            placement: CodePlacement::Paired,
            lifted: true,
        }
    }

    /// A code is cast only where the device converts it, decoded as `f16` pairs where it would
    /// emulate the conversion, and from its bits where it has none.
    #[test]
    fn code_decode_of_e2m1() {
        let e2m1 = Field::Quant(QuantValue::E2M1);
        assert_eq!(
            packed(e2m1, Conversion::Native),
            CodeDecode::Cast(Minifloat::E2M1)
        );
        assert_eq!(packed(e2m1, Conversion::Emulated), pairs(Minifloat::E2M1));
        assert_eq!(
            packed(e2m1, Conversion::Absent),
            CodeDecode::FromBits(Minifloat::E2M1)
        );
    }

    /// A packed `e4m3` code is cast where the device converts it, decoded as `f16` pairs where it
    /// would emulate the conversion, from its bits where it has none; so is an 8-bit float field,
    /// but as itself where the device would emulate the conversion.
    #[test]
    fn code_decode_of_8_bit_floats() {
        let packed_e4m3 = Field::Quant(QuantValue::E4M3);
        assert_eq!(
            packed(packed_e4m3, Conversion::Emulated),
            pairs(Minifloat::E4M3)
        );
        assert_eq!(
            packed(packed_e4m3, Conversion::Native),
            CodeDecode::Cast(Minifloat::E4M3)
        );
        assert_eq!(
            packed(packed_e4m3, Conversion::Absent),
            CodeDecode::FromBits(Minifloat::E4M3)
        );
        let fp8 = Field::Fp8(Fp8Format::E4M3);
        assert_eq!(
            packed(fp8, Conversion::Native),
            CodeDecode::Cast(Minifloat::E4M3)
        );
        assert_eq!(
            packed(fp8, Conversion::Emulated),
            CodeDecode::FromBits(Minifloat::E4M3)
        );
        assert_eq!(
            packed(Field::Fp8(Fp8Format::UE8M0), Conversion::Native),
            CodeDecode::FromBits(Minifloat::UE8M0)
        );
    }

    #[test]
    fn code_decode_of_integers_indices_floats_and_plain_values() {
        assert_eq!(
            packed(Field::Quant(QuantValue::Q4S), Conversion::Native),
            CodeDecode::SignExtended { bits: 4 }
        );
        assert_eq!(
            packed(Field::Index { bits: 2 }, Conversion::Native),
            CodeDecode::Indexed { bits: 2 }
        );
        assert_eq!(
            packed(Field::Float(FloatKind::BF16), Conversion::Native),
            CodeDecode::FloatBits(FloatKind::BF16)
        );
        assert_eq!(
            CodeDecode::of(Packing::Plain, instructions(Conversion::Native)),
            CodeDecode::Plain
        );
    }

    /// A byte-wide code, however it decodes, is stored as its format's own bits, which a read into
    /// that format hands on as they lie; a nibble or an integer is no such byte.
    #[test]
    fn stored_byte_of_every_decode() {
        let e4m3 = Some(ElemType::Float(FloatKind::E4M3));
        assert_eq!(CodeDecode::Cast(Minifloat::E4M3).stored_byte(), e4m3);
        assert_eq!(CodeDecode::FromBits(Minifloat::E4M3).stored_byte(), e4m3);
        assert_eq!(pairs(Minifloat::E4M3).stored_byte(), e4m3);
        assert_eq!(
            CodeDecode::FromBits(Minifloat::UE8M0).stored_byte(),
            Some(ElemType::Float(FloatKind::UE8M0))
        );
        assert_eq!(CodeDecode::Cast(Minifloat::E2M1).stored_byte(), None);
        assert_eq!(CodeDecode::SignExtended { bits: 8 }.stored_byte(), None);
    }

    /// Placed, a code is short of its value by the gap between its exponent bias and an `f16`'s:
    /// `2^14` for `e2m1`, `2^8` for `e4m3`, nothing for `e5m2`, which is an `f16`'s top byte.
    /// Lifted, it is short of nothing.
    #[test]
    fn a_placed_code_leaves_its_lift_to_the_reader() {
        for (format, lift_log2) in [
            (Minifloat::E2M1, 14),
            (Minifloat::E4M3, 8),
            (Minifloat::E5M2, 0),
        ] {
            assert_eq!(pairs(format).lift_log2(), 0, "{format:?}");
            assert_eq!(pairs(format).placed().lift_log2(), lift_log2, "{format:?}");
        }
        assert_eq!(CodeDecode::Cast(Minifloat::E2M1).placed().lift_log2(), 0);
    }

    /// NVFP4's `ue4m3` scale is multiplied into placed `e2m1` codes in `f16` times `2^7`, only
    /// where `f16` arithmetic is native; in `bf16` times the whole `2^14`, only where `bf16`
    /// arithmetic is; a `ue8m0` scale never into `f16`.
    #[test]
    fn narrow_scale_lift_of_e2m1_pairs() {
        let f16 = ElemType::Float(FloatKind::F16);
        let native = ExactArithmetic {
            f16: true,
            bf16: true,
        };
        let codes = pairs(Minifloat::E2M1);
        assert_eq!(
            codes.narrow_scale_lift(ScaleDtype::UE4M3, f16, native),
            Some(7)
        );
        assert_eq!(
            codes.narrow_scale_lift(ScaleDtype::UE8M0, f16, native),
            None
        );
        assert_eq!(
            codes.narrow_scale_lift(ScaleDtype::UE4M3, f16, ExactArithmetic::default()),
            None
        );
        assert_eq!(
            CodeDecode::FromBits(Minifloat::E2M1).narrow_scale_lift(ScaleDtype::UE4M3, f16, native),
            None
        );
        assert_eq!(
            CodeDecode::Cast(Minifloat::E2M1).narrow_scale_lift(ScaleDtype::UE4M3, f16, native),
            Some(0)
        );
        let bf16 = ElemType::Float(FloatKind::BF16);
        assert_eq!(
            codes.narrow_scale_lift(ScaleDtype::UE4M3, bf16, native),
            Some(14)
        );
        let f16_only = ExactArithmetic {
            f16: true,
            bf16: false,
        };
        assert_eq!(
            codes.narrow_scale_lift(ScaleDtype::UE4M3, bf16, f16_only),
            None
        );
    }
}
