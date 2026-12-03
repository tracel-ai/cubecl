//! How a device decodes a packed field and multiplies its scales in: the lanes its codes are
//! placed in ([`CodePlacement`]), the element its scale is multiplied in ([`ScaleMultiply`]), and
//! the instructions that decide both ([`DecodeInstructions`]).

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

/// The instructions a device decodes a placed field with: where its codes land, and whether a
/// scale may be multiplied into them in `f16`. Held by [`Field::Placed`](crate::Field::Placed).
/// The default is what every device runs, emulated or not.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct DecodeInstructions {
    pub placement: CodePlacement,
    /// Whether the device computes in `f16` natively, so a scale exact in it is multiplied into
    /// two placed values at once.
    pub narrow_multiply: bool,
}

impl DecodeInstructions {
    /// The instructions a device of `features` decodes with.
    ///
    /// # Guarantees
    ///
    /// - [`CodePlacement::Consecutive`] only where the compiler runs `byte_permute` itself.
    /// - `narrow_multiply` only where `f16` arithmetic is native.
    pub fn of(features: &Features) -> Self {
        let f16 = ElemType::Float(FloatKind::F16);
        let placement = match features.instruction_is_emulated(EmulatedInstruction::BytePermute) {
            true => CodePlacement::Paired,
            false => CodePlacement::Consecutive,
        };
        DecodeInstructions {
            placement,
            narrow_multiply: features.type_usage(f16).contains(TypeUsage::Arithmetic)
                && !features.arithmetic_is_emulated(f16),
        }
    }
}

/// The element a decoded value's scale is multiplied in, and so how. Held by
/// [`ScaleSplit`](crate::tile::scale_split::ScaleSplit) and by the decode of one scale.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ScaleMultiply {
    /// No scale: the values decoded as they are placed, times their lift alone.
    Unscaled,
    /// Looked up among the products of an `e2m1` code's magnitudes with the scale, an 8-bit float
    /// a byte, rather than multiplied.
    Products,
    /// Multiplied in the stage element, `f16`, by the scale times `2^scale_lift_log2`, every
    /// product exact; the rest of the values' lift rides the sum.
    Narrow { scale_lift_log2: i32 },
    /// Multiplied in `f32` by the scale and the whole lift, rounded to the stage element once.
    Wide,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn features_with_f16(emulated: bool) -> Features {
        let mut features = Features::default();
        let f16 = ElemType::Float(FloatKind::F16);
        features
            .types
            .elem
            .insert(f16, TypeUsage::Conversion | TypeUsage::Arithmetic);
        if emulated {
            features.types.emulated_arithmetic.insert(f16);
            features
                .emulated_instructions
                .insert(EmulatedInstruction::BytePermute);
        }
        features
    }

    #[test]
    fn decode_instructions_of_emulated_features() {
        assert_eq!(
            DecodeInstructions::of(&features_with_f16(true)),
            DecodeInstructions {
                placement: CodePlacement::Paired,
                narrow_multiply: false,
            }
        );
    }

    #[test]
    fn decode_instructions_of_native_features() {
        assert_eq!(
            DecodeInstructions::of(&features_with_f16(false)),
            DecodeInstructions {
                placement: CodePlacement::Consecutive,
                narrow_multiply: true,
            }
        );
    }
}
