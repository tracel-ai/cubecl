//! The values of a small float format ([`MinifloatRange`]), and the powers of two a code's
//! product with a scale stays exact under in an element ([`ExactLifts`]).

use cubecl::ir::{ElemType, FloatKind};
use cubecl::quant::scheme::{QuantValue, ScaleDtype};

/// The values of a small float format: its mantissa bits, and the exponents of its smallest and
/// largest normal values. Its subnormals step by `2^(lowest_exponent - mantissa_bits)`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct MinifloatRange {
    pub mantissa_bits: i32,
    pub lowest_exponent: i32,
    pub highest_exponent: i32,
}

impl MinifloatRange {
    /// `e2m1`'s, `e4m3`'s or `e5m2`'s; `None` for an integer, a whole float or an index value.
    pub fn of_value(value: QuantValue) -> Option<Self> {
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
    pub fn of_element(element: ElemType) -> Option<Self> {
        match element {
            ElemType::Float(FloatKind::E4M3) => Self::of_value(QuantValue::E4M3),
            ElemType::Float(FloatKind::E5M2) => Self::of_value(QuantValue::E5M2),
            ElemType::Float(FloatKind::F16) => Some(Self::new(10, -14, 15)),
            ElemType::Float(FloatKind::BF16) => Some(Self::new(7, -126, 127)),
            ElemType::Float(FloatKind::F32) => Some(Self::new(23, -126, 127)),
            _ => None,
        }
    }

    /// A scale dtype's: `ue4m3` reaches `2^-9` through its subnormals, `ue8m0` holds every power
    /// of two in `2^-127..=2^127`; `None` for a whole float.
    pub fn of_scale(dtype: ScaleDtype) -> Option<Self> {
        match dtype {
            ScaleDtype::UE4M3 => Some(Self::new(3, -6, 8)),
            ScaleDtype::UE8M0 => Some(Self::new(0, -127, 127)),
            ScaleDtype::F32 | ScaleDtype::F16 | ScaleDtype::BF16 => None,
        }
    }

    /// This format's values times `2^by`.
    pub fn shifted(self, by: i32) -> Self {
        Self::new(
            self.mantissa_bits,
            self.lowest_exponent + by,
            self.highest_exponent + by,
        )
    }

    /// The powers of two `p` such that every value `g` of `scale`, its subnormals included, times
    /// `2^p` is a value of `into`, and so is every product of one of this format's values with
    /// it: what a value of this format is multiplied by in `into` with no rounding.
    pub fn exact_lifts(self, scale: Self, into: Self) -> ExactLifts {
        let products = self.product(scale);
        let exact = |p: &i32| scale.shifted(*p).within(into) && products.shifted(*p).within(into);
        let lowest = (EXPONENT_SEARCH_LOW..=EXPONENT_SEARCH_HIGH).find(exact);
        let highest = (EXPONENT_SEARCH_LOW..=EXPONENT_SEARCH_HIGH)
            .rev()
            .find(exact);
        match (lowest, highest) {
            (Some(lowest_log2), Some(highest_log2)) => ExactLifts::Between {
                lowest_log2,
                highest_log2,
            },
            _ => ExactLifts::None,
        }
    }

    /// Whether every value of this format is one of `target`'s: no more mantissa bits, no larger
    /// exponent, and no finer subnormal step.
    pub fn within(self, target: Self) -> bool {
        self.mantissa_bits <= target.mantissa_bits
            && self.highest_exponent <= target.highest_exponent
            && self.lowest_exponent - self.mantissa_bits
                >= target.lowest_exponent - target.mantissa_bits
    }

    /// Whether every integer of magnitude up to `largest` is one of this format's values: up to
    /// `2^(mantissa bits + 1)`, the last its mantissa counts in steps of one.
    pub fn counts_integers_to(self, largest: f32) -> bool {
        largest <= f32::from(1u16 << (self.mantissa_bits + 1))
    }

    /// A format holding every product of a value of this one with one of `other`: their
    /// significands' bits together, from the product of the finest steps to that of the largest
    /// values.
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
}

/// The powers of two [`MinifloatRange::exact_lifts`] looks among, past every exponent a format of
/// the tree reaches.
const EXPONENT_SEARCH_LOW: i32 = -256;
const EXPONENT_SEARCH_HIGH: i32 = 256;

/// The powers of two `2^p` a scale is multiplied by, with a code, in an element with every
/// product exact ([`MinifloatRange::exact_lifts`]): the exact ones form one run.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ExactLifts {
    /// No power of two keeps every product exact.
    None,
    /// Every `p` from `lowest_log2` to `highest_log2` does.
    Between { lowest_log2: i32, highest_log2: i32 },
}

impl ExactLifts {
    /// The exact `p` nearest `lift_log2`, the power of two the values are short of: `lift_log2`
    /// itself where it is exact, so the sum carries nothing of the lift.
    pub fn nearest(self, lift_log2: i32) -> Option<i32> {
        match self {
            ExactLifts::None => None,
            ExactLifts::Between {
                lowest_log2,
                highest_log2,
            } => Some(lift_log2.clamp(lowest_log2, highest_log2)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const E2M1_LIFT_LOG2: i32 = 14;

    fn placed_e2m1() -> MinifloatRange {
        MinifloatRange::of_value(QuantValue::E2M1)
            .unwrap()
            .shifted(-E2M1_LIFT_LOG2)
    }

    fn lifts(scale: ScaleDtype, into: FloatKind) -> ExactLifts {
        placed_e2m1().exact_lifts(
            MinifloatRange::of_scale(scale).unwrap(),
            MinifloatRange::of_element(ElemType::Float(into)).unwrap(),
        )
    }

    /// A `ue4m3` scale times `2^7` reaches `448 * 128 = 57344`, an `f16`, and its finest
    /// subnormal `2^-2`; the finest placed product, `2^-15 * 2^-9 * 2^7`, is `2^-17`, above
    /// `f16`'s `2^-24`. At `p = 8` the largest scale overflows `f16`. In `bf16` the whole lift
    /// is exact, and a `ue8m0` scale fits no power of two in `f16`.
    #[test]
    fn exact_lifts_nearest() {
        assert_eq!(
            lifts(ScaleDtype::UE4M3, FloatKind::F16).nearest(E2M1_LIFT_LOG2),
            Some(7)
        );
        assert_eq!(lifts(ScaleDtype::UE8M0, FloatKind::F16), ExactLifts::None);
        assert_eq!(
            lifts(ScaleDtype::UE4M3, FloatKind::BF16).nearest(E2M1_LIFT_LOG2),
            Some(E2M1_LIFT_LOG2)
        );
    }
}
