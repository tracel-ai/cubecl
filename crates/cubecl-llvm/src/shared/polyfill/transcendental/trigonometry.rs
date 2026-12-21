use super::base::{horner, leading_part, trailing_part};
use cubecl_core as cubecl;
use cubecl_core::prelude::*;

// Split pi/2 for accurate range reduction.
const PI_2: f64 = core::f64::consts::FRAC_PI_2;
const PI_2_A: f32 = leading_part(PI_2);
const PI_2_B: f32 = leading_part(PI_2 - PI_2_A as f64);
const PI_2_C: f32 = trailing_part(PI_2 - PI_2_A as f64);

const FRAC_2_PI: f32 = core::f32::consts::FRAC_2_PI;

/// Maximum input magnitude supported by the range reduction.
const REDUCTION_LIMIT: f32 = (1u32 << 20) as f32;

// Degree-three Remez fit of sin(x)/x in x² over [-pi/4, pi/4].
const SIN_0: f32 = 1.0;
const SIN_1: f32 = -0.16666651;
const SIN_2: f32 = 0.008332017;
const SIN_3: f32 = -1.9501822e-04;

// Degree-four Remez fit of cos(x) in x² over [-pi/4, pi/4].
const COS_0: f32 = 1.0;
const COS_1: f32 = -0.5;
const COS_2: f32 = 0.041666612;
const COS_3: f32 = -0.001388653;
const COS_4: f32 = 2.4372679e-05;

#[cube]
pub fn sin<F: Float, N: Size>(x: Vector<F, N>) -> Vector<F, N> {
    let (_, sine) = cos_sin_radians(Vector::<f32, N>::cast_from(x));
    Vector::<F, N>::cast_from(sine)
}

#[cube]
pub fn cos<F: Float, N: Size>(x: Vector<F, N>) -> Vector<F, N> {
    let (cosine, _) = cos_sin_radians(Vector::<f32, N>::cast_from(x));
    Vector::<F, N>::cast_from(cosine)
}

#[cube]
fn cos_sin_radians<N: Size>(x: Vector<f32, N>) -> (Vector<f32, N>, Vector<f32, N>) {
    let reducible = x.abs().less_equal(&Vector::new(REDUCTION_LIMIT));

    let quadrant = (x * Vector::new(FRAC_2_PI)).round();
    let quadrant = select_many(reducible, quadrant, Vector::new(0.0f32));

    let offset = fma(-quadrant, Vector::new(PI_2_A), x);
    let offset = fma(-quadrant, Vector::new(PI_2_B), offset);
    let offset = fma(-quadrant, Vector::new(PI_2_C), offset);

    let (cosine, sine) = cos_sin_quadrant(offset, Vector::<i32, N>::cast_from(quadrant));

    let sine = select_many(x.equal(&Vector::new(0.0f32)), x, sine);

    let unknown = Vector::<f32, N>::new(f32::NAN);

    (
        select_many(reducible, cosine, unknown),
        select_many(reducible, sine, unknown),
    )
}

#[cube]
fn cos_sin_quadrant<N: Size>(
    offset: Vector<f32, N>,
    quadrant: Vector<i32, N>,
) -> (Vector<f32, N>, Vector<f32, N>) {
    let square = offset * offset;

    let sine = offset * horner(square, comptime![[SIN_0, SIN_1, SIN_2, SIN_3]]);
    let cosine = horner(square, comptime![[COS_0, COS_1, COS_2, COS_3, COS_4]]);

    let quadrant = quadrant & Vector::new(3i32);
    let swapped = (quadrant & Vector::new(1i32)).equal(&Vector::new(1i32));
    let cosine_magnitude = select_many(swapped, sine, cosine);
    let sine_magnitude = select_many(swapped, cosine, sine);

    let cosine_negative =
        ((quadrant + Vector::new(1i32)) & Vector::new(2i32)).equal(&Vector::new(2i32));
    let sine_negative = (quadrant & Vector::new(2i32)).equal(&Vector::new(2i32));

    (
        select_many(cosine_negative, -cosine_magnitude, cosine_magnitude),
        select_many(sine_negative, -sine_magnitude, sine_magnitude),
    )
}

/// Where `atan` switches from its series to the `pi/4` identity.
const TAN_PI_8: f32 = 0.414_213_57;

// Degree-six fit of atan(u)/u in u² over [0, tan(pi/8)].
const ATAN_0: f32 = 1.0;
const ATAN_1: f32 = -0.333_333_3;
const ATAN_2: f32 = 0.199_998_99;
const ATAN_3: f32 = -0.142_820_02;
const ATAN_4: f32 = 0.110_456_55;
const ATAN_5: f32 = -0.084_855_3;
const ATAN_6: f32 = 0.047_691_512;

#[cube]
pub fn atan<F: Float, N: Size>(x: Vector<F, N>) -> Vector<F, N> {
    let input = Vector::<f32, N>::cast_from(x);
    let magnitude = input.abs();

    // Fold the argument into [0, 1], then add pi/2 back for the folded half.
    let reciprocal = magnitude.greater_than(&Vector::new(1.0f32));
    let ratio = select_many(reciprocal, Vector::new(1.0f32) / magnitude, magnitude);

    let angle = atan_unit(ratio);
    let angle = select_many(
        reciprocal,
        Vector::new(core::f32::consts::FRAC_PI_2) - angle,
        angle,
    );
    Vector::<F, N>::cast_from(copy_sign(angle, input))
}

/// `atan(t)` for `t` in `[0, 1]`.
#[cube]
fn atan_unit<N: Size>(t: Vector<f32, N>) -> Vector<f32, N> {
    // `atan(t) = pi/4 + atan((t - 1) / (t + 1))`, and the remainder is within
    // `tan(pi/8)` of zero for `t` past that point.
    let steep = t.greater_than(&Vector::new(TAN_PI_8));
    let one = Vector::new(1.0f32);
    let folded = (t - one) / (t + one);
    let u = select_many(steep, folded, t);

    let series = u * horner(
        u * u,
        comptime![[ATAN_0, ATAN_1, ATAN_2, ATAN_3, ATAN_4, ATAN_5, ATAN_6]],
    );
    select_many(
        steep,
        Vector::new(core::f32::consts::FRAC_PI_4) + series,
        series,
    )
}

#[cube]
pub fn atan2<F: Float, N: Size>(y: Vector<F, N>, x: Vector<F, N>) -> Vector<F, N> {
    let y = Vector::<f32, N>::cast_from(y);
    let x = Vector::<f32, N>::cast_from(x);
    let (ay, ax) = (y.abs(), x.abs());
    let (high, low) = (ay.max(ax), ay.min(ax));

    // atan of the smaller over the larger, in [0, pi/4], with the axis cases taken out.
    let zero = Vector::new(0.0f32);
    let ratio = select_many(high.equal(&zero), zero, low / high);
    let infinite = Vector::new(f32::INFINITY);
    let both_infinite = ay.equal(&infinite).vec_and(ax.equal(&infinite));
    let ratio = select_many(both_infinite, Vector::new(1.0f32), ratio);
    // min and max ignore a NaN, so the ratio above would too.
    let ratio = select_many(ay.is_nan().or(ax.is_nan()), Vector::new(f32::NAN), ratio);

    let angle = atan_unit(ratio);
    let angle = select_many(
        ay.greater_than(&ax),
        Vector::new(core::f32::consts::FRAC_PI_2) - angle,
        angle,
    );

    // The quadrants come from the signs, zeros included.
    let sign = Vector::new(0x8000_0000u32);
    let negative_x = (Vector::<u32, N>::reinterpret(x) & sign).not_equal(&Vector::new(0u32));
    let angle = select_many(
        negative_x,
        Vector::new(core::f32::consts::PI) - angle,
        angle,
    );
    Vector::<F, N>::cast_from(copy_sign(angle, y))
}

/// `magnitude` with the sign bit of `sign`, which keeps a signed zero.
#[cube]
fn copy_sign<N: Size>(magnitude: Vector<f32, N>, sign: Vector<f32, N>) -> Vector<f32, N> {
    let mask = Vector::new(0x8000_0000u32);
    let sign = Vector::<u32, N>::reinterpret(sign) & mask;
    Vector::<f32, N>::reinterpret(Vector::<u32, N>::reinterpret(magnitude) | sign)
}

#[cfg(test)]
mod tests {
    use super::super::base::{evaluate, worst_relative_error};
    use super::*;

    #[test]
    fn the_series_fit_over_an_eighth_of_a_turn() {
        let limit = core::f64::consts::FRAC_PI_4;

        let sine = worst_relative_error(-limit, limit, f64::sin, |x| {
            x * evaluate(&[SIN_0, SIN_1, SIN_2, SIN_3], x * x)
        });
        let cosine = worst_relative_error(-limit, limit, f64::cos, |x| {
            evaluate(&[COS_0, COS_1, COS_2, COS_3, COS_4], x * x)
        });

        assert!(sine < 8e-9, "sine worst relative error {sine}");
        assert!(cosine < 6e-9, "cosine worst relative error {cosine}");
    }

    #[test]
    fn the_series_fits_the_arctangent_over_the_reduced_interval() {
        let limit = f64::from(TAN_PI_8);
        let worst = worst_relative_error(0.0, limit, f64::atan, |u| {
            u * evaluate(
                &[ATAN_0, ATAN_1, ATAN_2, ATAN_3, ATAN_4, ATAN_5, ATAN_6],
                u * u,
            )
        });

        assert!(worst < 2e-7, "worst relative error {worst}");
    }
}
