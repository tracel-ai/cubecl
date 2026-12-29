use bytemuck::{Pod, Zeroable};

/// A 6-bit floating point type with 2 exponent bits and 3 mantissa bits.
///
/// [`Minifloat`]: https://en.wikipedia.org/wiki/Minifloat
#[allow(non_camel_case_types)]
#[repr(transparent)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, Default, Zeroable, Pod, PartialEq, PartialOrd)]
pub struct e2m3(u8);

/// A 6-bit floating point type with 3 exponent bits and 2 mantissa bits.
///
/// [`Minifloat`]: https://en.wikipedia.org/wiki/Minifloat
#[allow(non_camel_case_types)]
#[repr(transparent)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, Default, Zeroable, Pod, PartialEq, PartialOrd)]
pub struct e3m2(u8);

impl e2m3 {
    /// Maximum representable value
    pub const MAX: f64 = 7.5;
    /// Minimum representable value
    pub const MIN: f64 = -7.5;
}

impl e3m2 {
    /// Maximum representable value
    pub const MAX: f64 = 28.0;
    /// Minimum representable value
    pub const MIN: f64 = -28.0;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Neither OCP FP6 format reserves a code for infinity or NaN, so its
    /// largest value is the all-ones exponent over the all-ones mantissa.
    fn largest(exponent_bits: i32, mantissa_bits: i32) -> f64 {
        let bias = (1 << (exponent_bits - 1)) - 1;
        let top_exponent = (1 << exponent_bits) - 1 - bias;
        // Integers, because miri gives `powi` a small random error.
        let all_ones = (1u32 << (mantissa_bits + 1)) - 1;
        f64::from(all_ones << top_exponent) / f64::from(1u32 << mantissa_bits)
    }

    #[test]
    fn the_range_reaches_the_top_exponent() {
        assert_eq!((e2m3::MIN, e2m3::MAX), (-largest(2, 3), largest(2, 3)));
        assert_eq!((e3m2::MIN, e3m2::MAX), (-largest(3, 2), largest(3, 2)));
    }
}
