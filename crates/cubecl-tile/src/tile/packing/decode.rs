//! What a device decodes stored codes with ([`DecodeInstructions`]), read once from its features
//! as data, and the element a decoded value's scale is multiplied in ([`ScaleMultiply`]).

use cubecl::ir::features::{EmulatedInstruction, Features, TypeUsage};
use cubecl::ir::{ElemType, FloatKind};

/// The lanes the `e2m1` codes of a word are placed in, as `f16` each a lift short of its value.
/// Held by [`DecodeInstructions`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum CodePlacement {
    /// Codes `j` and `j + 4` of a word placed as one pair by a mask and a shift, then each moved
    /// to its own lane by an insert of half a word
    /// ([`e2m1_words_to_f16_placed`](cubecl::post_processing::fp4::e2m1_words_to_f16_placed)).
    #[default]
    Paired,
    /// Consecutive codes placed as one pair by byte permutes, so two consecutive lanes are one
    /// word ([`e2m1_words_to_f16_consecutive`](cubecl::post_processing::fp4::e2m1_words_to_f16_consecutive)).
    Consecutive,
}

/// How a device converts one small float format: itself, through a polyfill its compiler lowers
/// the conversion to, or not at all.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Conversion {
    /// The device converts the format with an instruction of its own.
    Native,
    /// The compiler lowers a conversion of the format to other instructions.
    Emulated,
    /// The device registers no conversion of the format.
    #[default]
    Absent,
}

impl Conversion {
    /// How a device of `features` converts `kind`.
    pub fn of(features: &Features, kind: FloatKind) -> Self {
        let ty = ElemType::Float(kind);
        match (
            features.conversion_is_emulated(ty),
            features.type_usage(ty).contains(TypeUsage::Conversion),
        ) {
            (true, _) => Conversion::Emulated,
            (false, true) => Conversion::Native,
            (false, false) => Conversion::Absent,
        }
    }
}

/// How a device converts each small float format a packed code is stored in. Held by
/// [`DecodeInstructions`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Conversions {
    pub e2m1x2: Conversion,
    pub e4m3: Conversion,
    pub e5m2: Conversion,
}

/// The 16-bit float elements whose arithmetic a device runs natively, so a product exact in one
/// is multiplied in it. `f32` arithmetic is native everywhere. Held by [`DecodeInstructions`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct ExactArithmetic {
    pub f16: bool,
    pub bf16: bool,
}

/// The facts a device decodes stored codes with, read once from its features when an operand is
/// bound and held by the memory its values lie in: how it converts each small float format,
/// where a decode from the bits places `e2m1` codes, and which 16-bit arithmetic is native. The
/// default is a device that converts nothing and emulates every 16-bit arithmetic: every code is
/// decoded from its bits in `f32`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct DecodeInstructions {
    pub conversions: Conversions,
    pub placement: CodePlacement,
    pub exact_arithmetic: ExactArithmetic,
}

impl DecodeInstructions {
    /// The instructions a device of `features` decodes with.
    ///
    /// # Guarantees
    ///
    /// - [`CodePlacement::Consecutive`] only where the compiler runs `byte_permute` itself.
    /// - An [`ExactArithmetic`] flag only where that arithmetic is native.
    /// - A format's [`Conversion::Native`] only where its conversion is registered and not
    ///   emulated.
    pub fn of(features: &Features) -> Self {
        let placement = match features.instruction_is_emulated(EmulatedInstruction::BytePermute) {
            true => CodePlacement::Paired,
            false => CodePlacement::Consecutive,
        };
        let native = |kind: FloatKind| {
            let ty = ElemType::Float(kind);
            features.type_usage(ty).contains(TypeUsage::Arithmetic)
                && !features.arithmetic_is_emulated(ty)
        };
        DecodeInstructions {
            conversions: Conversions {
                e2m1x2: Conversion::of(features, FloatKind::E2M1x2),
                e4m3: Conversion::of(features, FloatKind::E4M3),
                e5m2: Conversion::of(features, FloatKind::E5M2),
            },
            placement,
            exact_arithmetic: ExactArithmetic {
                f16: native(FloatKind::F16),
                bf16: native(FloatKind::BF16),
            },
        }
    }
}

/// The element a decoded value's scale is multiplied in, and so how. Held by
/// [`ScaleSplit`](crate::tile::scale_split::ScaleSplit).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ScaleMultiply {
    /// No scale: the values decoded as they are placed, times their lift alone.
    Unscaled,
    /// Looked up among the products of an `e2m1` code's magnitudes with the scale, an 8-bit float
    /// a byte, rather than multiplied.
    Products,
    /// Multiplied in the landing element by the scale times `2^scale_lift_log2`, every product
    /// exact; the rest of the values' lift rides the sum.
    Narrow { scale_lift_log2: i32 },
    /// Multiplied in `f32` by the scale and the whole lift, rounded to the landing element once.
    Wide,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn features(emulated: bool) -> Features {
        let mut features = Features::default();
        for kind in [FloatKind::F16, FloatKind::BF16] {
            features.types.elem.insert(
                ElemType::Float(kind),
                TypeUsage::Conversion | TypeUsage::Arithmetic,
            );
        }
        for kind in [FloatKind::E2M1x2, FloatKind::E4M3] {
            features
                .types
                .elem
                .insert(ElemType::Float(kind), TypeUsage::Conversion.into());
        }
        if emulated {
            features
                .types
                .emulated_arithmetic
                .insert(ElemType::Float(FloatKind::F16));
            features
                .types
                .emulated_arithmetic
                .insert(ElemType::Float(FloatKind::BF16));
            features
                .types
                .emulated_conversion
                .insert(ElemType::Float(FloatKind::E2M1x2));
            features
                .types
                .emulated_conversion
                .insert(ElemType::Float(FloatKind::E4M3));
            features
                .emulated_instructions
                .insert(EmulatedInstruction::BytePermute);
        }
        features
    }

    #[test]
    fn instructions_of_emulated_features() {
        assert_eq!(
            DecodeInstructions::of(&features(true)),
            DecodeInstructions {
                conversions: Conversions {
                    e2m1x2: Conversion::Emulated,
                    e4m3: Conversion::Emulated,
                    e5m2: Conversion::Absent,
                },
                placement: CodePlacement::Paired,
                exact_arithmetic: ExactArithmetic {
                    f16: false,
                    bf16: false
                },
            }
        );
    }

    #[test]
    fn instructions_of_native_features() {
        assert_eq!(
            DecodeInstructions::of(&features(false)),
            DecodeInstructions {
                conversions: Conversions {
                    e2m1x2: Conversion::Native,
                    e4m3: Conversion::Native,
                    e5m2: Conversion::Absent,
                },
                placement: CodePlacement::Consecutive,
                exact_arithmetic: ExactArithmetic {
                    f16: true,
                    bf16: true
                },
            }
        );
    }
}
