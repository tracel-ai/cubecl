use super::base::{leading_part, trailing_part};
use super::logarithm::ln;
use cubecl_core as cubecl;
use cubecl_core::prelude::*;

const LOG2_E: f32 = core::f32::consts::LOG2_E;

// Split ln(2) for accurate range reduction.
const LN2_HI: f32 = leading_part(core::f64::consts::LN_2);
const LN2_LO: f32 = trailing_part(core::f64::consts::LN_2);

// Degree-six Remez fit of exp(r) over the reduced interval.
const EXP_0: f32 = 1.0;
const EXP_1: f32 = 1.0;
const EXP_2: f32 = 0.4999999;
const EXP_3: f32 = 0.1666642;
const EXP_4: f32 = 0.041668225;
const EXP_5: f32 = 0.008374816;
const EXP_6: f32 = 0.0013836846;

// Input bounds for overflow and underflow.
const EXP_MAX: f32 = 88.72284;
const EXP_MIN: f32 = -104.66522;

/// The same bounds for `2^x`, which is `e^(x ln 2)`.
const EXP2_MAX: f32 = 128.0;
const EXP2_MIN: f32 = -150.0;

/// The degree-six fit of `e^r` over `[-ln2/2, ln2/2]`.
#[cube]
fn exp_series<N: Size>(r: Vector<f32, N>) -> Vector<f32, N> {
    let square = r * r;
    let quartic = square * square;

    let terms_01 = fma(Vector::new(EXP_1), r, Vector::new(EXP_0));
    let terms_23 = fma(Vector::new(EXP_3), r, Vector::new(EXP_2));
    let terms_45 = fma(Vector::new(EXP_5), r, Vector::new(EXP_4));
    let low = fma(terms_23, square, terms_01);
    let high = fma(Vector::new(EXP_6), square, terms_45);
    fma(high, quartic, low)
}

#[cube]
pub fn exp<F: Float, N: Size>(x: Vector<F, N>) -> Vector<F, N> {
    let input = Vector::<f32, N>::cast_from(x);
    // The clamp ignores a NaN, like every float min and max, so a NaN is put back at the end.
    let x = input.clamp(Vector::new(EXP_MIN), Vector::new(EXP_MAX));

    let k = (x * Vector::new(LOG2_E)).round();

    let r = fma(-k, Vector::new(LN2_HI), x);
    let r = fma(-k, Vector::new(LN2_LO), r);

    let series = exp_series(r);

    let exponent = Vector::<i32, N>::cast_from(k);
    let half = exponent >> Vector::new(1i32);

    let result = series * power_of_two(half) * power_of_two(exponent - half);
    Vector::<F, N>::cast_from(select_many(input.equal(&input), result, input))
}

/// `2^x`, with the integer part taken whole and the same fit over the fraction:
/// `2^r` is `e^(r ln2)`, and `|r ln2| <= ln2/2`.
#[cube]
pub fn exp2<F: Float, N: Size>(x: Vector<F, N>) -> Vector<F, N> {
    let input = Vector::<f32, N>::cast_from(x);
    // The clamp ignores a NaN, like every float min and max, so a NaN is put back at the end.
    let x = input.clamp(Vector::new(EXP2_MIN), Vector::new(EXP2_MAX));

    let k = x.round();
    // `x - k` is exact, and the split keeps the product with ln(2) accurate.
    let r = x - k;
    let r = fma(r, Vector::new(LN2_HI), r * Vector::new(LN2_LO));

    let series = exp_series(r);

    let exponent = Vector::<i32, N>::cast_from(k);
    let half = exponent >> Vector::new(1i32);

    let result = series * power_of_two(half) * power_of_two(exponent - half);
    Vector::<F, N>::cast_from(select_many(input.equal(&input), result, input))
}

#[cube]
fn power_of_two<N: Size>(exponent: Vector<i32, N>) -> Vector<f32, N> {
    Vector::<f32, N>::reinterpret(
        Vector::<u32, N>::cast_from(exponent + Vector::new(127i32)) << Vector::new(23u32),
    )
}

/// `x^y`, with the special cases of IEEE 754 `pow`.
#[cube]
pub fn powf<F: Float, N: Size>(x: Vector<F, N>, y: Vector<F, N>) -> Vector<F, N> {
    let base = Vector::<f32, N>::cast_from(x);
    let exponent = Vector::<f32, N>::cast_from(y);
    let zero = Vector::new(0.0f32);
    let one = Vector::new(1.0f32);

    // An integer exponent keeps a negative base real, and its parity keeps the sign. Every
    // float past 2^24 is an even integer, and truncating it would lose that.
    let truncated = Vector::<i32, N>::cast_from(exponent);
    let truncated_float = Vector::<f32, N>::cast_from(truncated);
    let huge = exponent.abs().greater_equal(&Vector::new(16_777_216.0f32));
    let integer = huge.or(truncated_float.equal(&exponent));
    let odd = (truncated & Vector::new(1i32))
        .equal(&Vector::new(1i32))
        .vec_and(integer)
        .vec_and(!huge);

    let sign = Vector::new(0x8000_0000u32);
    let negative = (Vector::<u32, N>::reinterpret(base) & sign).not_equal(&Vector::new(0u32));

    let magnitude = exp(exponent * ln(base.abs()));
    let signed = select_many(odd, -magnitude, magnitude);
    let mut result = select_many(negative.vec_and(integer), signed, magnitude);
    // A zero or infinite base only takes the sign of an odd integer exponent; a finite
    // negative one has no real power otherwise.
    let magnitude_base = base.abs();
    let at_limits = magnitude_base
        .equal(&zero)
        .or(magnitude_base.equal(&Vector::new(f32::INFINITY)));
    result = select_many(
        negative.vec_and(!integer).vec_and(!at_limits),
        Vector::new(f32::NAN),
        result,
    );
    // `|base| == 1` with an infinite exponent is one, as are the unit and zero exponents.
    let unit_base = base
        .abs()
        .equal(&one)
        .vec_and(exponent.abs().equal(&Vector::new(f32::INFINITY)));
    result = select_many(unit_base, one, result);
    result = select_many(base.equal(&one), one, result);
    result = select_many(exponent.equal(&zero), one, result);

    Vector::<F, N>::cast_from(result)
}

#[cfg(test)]
mod tests {
    use super::super::base::{evaluate, worst_relative_error};
    use super::*;

    #[test]
    fn the_series_fits_the_exponential_over_the_reduced_interval() {
        let half = core::f64::consts::LN_2 / 2.0;
        let worst = worst_relative_error(-half, half, f64::exp, |r| {
            evaluate(&[EXP_0, EXP_1, EXP_2, EXP_3, EXP_4, EXP_5, EXP_6], r)
        });

        assert!(worst < 2e-8, "worst relative error {worst}");
    }

    #[test]
    fn the_series_fits_two_to_the_fraction() {
        let worst = worst_relative_error(-0.5, 0.5, f64::exp2, |r| {
            evaluate(
                &[EXP_0, EXP_1, EXP_2, EXP_3, EXP_4, EXP_5, EXP_6],
                r * core::f64::consts::LN_2,
            )
        });

        assert!(worst < 2e-8, "worst relative error {worst}");
    }
}
