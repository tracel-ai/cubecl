use alloc::vec;
use core::f64::consts::PI;

use cubecl_ir::{FloatKind, Type, cube_op, interfaces::TypedExt, prelude::*};
use num_traits::One;

use crate::prelude::*;
use crate::{self as cubecl, unexpanded};

define_scalar!(ElemA);
define_size!(SizeA);

/// Change the meaning of the given cube primitive type during compilation.
///
/// # Warning
///
/// To be used for very custom kernels, it would likely lead to a JIT compiler error otherwise.
pub fn set_polyfill<E: Scalar, N: Size>(_elem: Type) {
    unexpanded!()
}

/// Expand module of [`set_polyfill()`].
pub mod set_polyfill {
    use super::*;

    /// Expand function of [`set_polyfill()`].
    pub fn expand<E: Scalar, N: Size>(scope: &Scope, ty: Type) {
        scope.register_type::<E>(ty.elem_type());
        scope.register_size::<N>(ty.vector_size());
    }
}

/// Floor modulo using integer arithmetic, preserving precision for supported inputs.
/// Division by zero and signed `MIN % -1` have no portable result or error guarantee.
pub fn expand_signed_mod_floor(scope: &Scope, lhs: Value, rhs: Value) -> Value {
    define_scalar!(I);
    define_size!(N);
    scope.register_value_type::<I, N>(lhs);
    signed_mod_floor::expand::<I, N>(scope, lhs.into(), rhs.into()).read_value(scope)
}

#[cube]
fn signed_mod_floor<I: Int, N: Size>(lhs: Vector<I, N>, rhs: Vector<I, N>) -> Vector<I, N> {
    let remainder = lhs % rhs;
    let zero = Vector::new(I::from_int(0));
    let different_signs = (remainder ^ rhs).less_than(&zero);
    let adjust = remainder.not_equal(&zero).vec_and(different_signs);
    remainder + select_many(adjust, rhs, zero)
}

const F32_FRACTION_BITS: u32 = f32::MANTISSA_DIGITS - 1;
const F32_HEADROOM: u32 = u32::BITS - f32::MANTISSA_DIGITS;

/// Truncating `f32` remainder using integer significand reduction.
///
/// Avoids rounding errors in `x - trunc(x / y) * y` when the quotient
/// is large or close to an integer. See [LLVM libc's fmod algorithm].
///
/// [LLVM libc's fmod algorithm]: https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/libc/src/__support/FPUtil/generic/FMod.h#L60-L78
///
/// # Assumptions
///
/// Both operands have IEEE binary32 lanes.
///
/// # Guarantees
///
/// Returns NaN if either operand is NaN, the dividend is infinite, or the divisor is zero.
/// Otherwise, the remainder is exact and has the dividend's sign, even when it is zero.
#[cube]
pub fn f32_remainder<F: Float, N: Size>(lhs: Vector<F, N>, rhs: Vector<F, N>) -> Vector<F, N> {
    let sign = Vector::new(0x8000_0000u32);
    let lhs_bits = Vector::<u32, N>::reinterpret(lhs);
    let x = lhs_bits & !sign;
    let y = Vector::<u32, N>::reinterpret(rhs) & !sign;

    let (x_sig, x_scale) = f32_parts(x);
    let (y_sig, y_scale) = f32_parts(y);
    let gap = x_scale.max(y_scale) - y_scale;
    // Even lanes discarded below must have a nonzero divisor.
    let residue = reduce_significand(x_sig, y_sig.max(Vector::one()), gap);
    let result = f32_magnitude(residue, y_scale) | (lhs_bits & sign);
    let result = select_many(x.less_than(&y), lhs_bits, result);

    let inf = Vector::new(comptime!(f32::INFINITY.to_bits()));
    let nan = Vector::new(comptime!(f32::NAN.to_bits()));
    let invalid = x
        .greater_equal(&inf)
        .or(y.greater_than(&inf))
        .or(y.equal(&Vector::zero()));
    Vector::reinterpret(select_many(invalid, nan, result))
}

/// For a finite magnitude, `value = significand * 2^(scale - 149)`.
/// Leaving one exponent unit in the significand supplies the implicit bit for
/// normals. Subnormals already contain their significand and have scale zero.
#[cube]
fn f32_parts<N: Size>(bits: Vector<u32, N>) -> (Vector<u32, N>, Vector<u32, N>) {
    let shift = Vector::new(F32_FRACTION_BITS);
    let scale = (bits >> shift).max(Vector::one()) - Vector::one();
    (bits - (scale << shift), scale)
}

/// Undo `f32_parts`, normalizing the residue as far as its scale allows.
#[cube]
fn f32_magnitude<N: Size>(residue: Vector<u32, N>, scale: Vector<u32, N>) -> Vector<u32, N> {
    let shift = (residue.leading_zeros() - Vector::new(F32_HEADROOM)).min(scale);
    let bits = (residue << shift) + ((scale - shift) << Vector::new(F32_FRACTION_BITS));
    select_many(residue.equal(&Vector::zero()), Vector::zero(), bits)
}

/// Reduce (value * 2^gap) modulo a nonzero divisor. Each residue fits in
/// 24 bits, leaving room to shift by eight without overflowing u32.
#[cube]
fn reduce_significand<N: Size>(
    mut value: Vector<u32, N>,
    divisor: Vector<u32, N>,
    mut gap: Vector<u32, N>,
) -> Vector<u32, N> {
    // All lanes run for the largest gap. Even equal exponents need one reduction.
    let mut max_gap = 1u32;
    #[unroll]
    for lane in 0..gap.vector_size() {
        max_gap = max_gap.max(gap.extract(lane));
    }
    // A finished lane shifts by zero, so repeating `value % divisor` leaves it unchanged.
    for _ in range_stepped(0u32, max_gap, F32_HEADROOM) {
        let step = gap.min(Vector::new(F32_HEADROOM));
        value = (value << step) % divisor;
        gap -= step;
    }
    value
}

/// Floor modulo using the target's truncating remainder for `f32`.
///
/// # Guarantees
///
/// For `f32`, add the divisor only when a nonzero remainder has the opposite sign.
/// This addition follows the target's subnormal handling. Other types use a floored quotient.
#[cube]
pub fn float_mod_floor<F: Float, N: Size>(lhs: Vector<F, N>, rhs: Vector<F, N>) -> Vector<F, N> {
    let dtype = elem_type_of::<F>().comptime();
    if comptime!(dtype == ElemType::Float(FloatKind::F32)) {
        let r = lhs % rhs;
        // Float comparisons can flush a subnormal remainder to zero on GPUs.
        let bits = Vector::<u32, N>::reinterpret(r);
        let sign = Vector::new(0x8000_0000u32);
        let nonzero = (bits & !sign).not_equal(&Vector::zero());
        let signs_differ = (bits ^ Vector::<u32, N>::reinterpret(rhs)).greater_equal(&sign);
        select_many(nonzero.vec_and(signs_differ), r + rhs, r)
    } else {
        lhs - rhs * (lhs / rhs).floor()
    }
}

/// Lower NaN-preserving clamp to the corresponding binary operations.
pub fn expand_clamp_nan(scope: &Scope, input: Value, min: Value, max: Value) -> Value {
    use cubecl_ir::dialect::cmp::{FMaxNanOp, FMinNanOp};
    let upper = FMinNanOp::new(scope.ctx_mut(), input, max);
    let upper = scope.register_with_result(&upper);
    let lower = FMaxNanOp::new(scope.ctx_mut(), upper, min);
    scope.register_with_result(&lower)
}

/// Portable lowering for NaN-preserving minimum.
pub fn expand_min_nan(scope: &Scope, lhs: Value, rhs: Value) -> Value {
    define_scalar!(F);
    define_size!(N);
    scope.register_value_type::<F, N>(lhs);
    min_nan_fallback::expand::<F, N>(scope, lhs.into(), rhs.into()).read_value(scope)
}

#[cube]
fn min_nan_fallback<F: Float, N: Size>(lhs: Vector<F, N>, rhs: Vector<F, N>) -> Vector<F, N> {
    let value = lhs.min(rhs);
    let value = select_many(rhs.is_nan(), rhs, value);
    select_many(lhs.is_nan(), lhs, value)
}

/// Portable lowering for NaN-preserving maximum.
pub fn expand_max_nan(scope: &Scope, lhs: Value, rhs: Value) -> Value {
    define_scalar!(F);
    define_size!(N);
    scope.register_value_type::<F, N>(lhs);
    max_nan_fallback::expand::<F, N>(scope, lhs.into(), rhs.into()).read_value(scope)
}

#[cube]
fn max_nan_fallback<F: Float, N: Size>(lhs: Vector<F, N>, rhs: Vector<F, N>) -> Vector<F, N> {
    let value = lhs.max(rhs);
    let value = select_many(rhs.is_nan(), rhs, value);
    select_many(lhs.is_nan(), lhs, value)
}

/// The error function: a polynomial below `|x| = 0.84375`, where `1 - erfc(x)` would cancel, and
/// Abramowitz and Stegun's 7.1.26 above.
///
/// # Guarantees
///
/// - `erf(±inf) = ±1` and `erf(NaN)` is NaN.
/// - `erf(-0) = -0` wherever the target keeps the sign of a zero.
/// - Below `0.84375`, a result that isn't subnormal is within 1 ulp of the exact value in f32, and
///   within `2e-10` of it relative to its size in f64.
/// - Above, it is within `3e-7` of the exact value in f32 and `1.5e-7` in f64, given an accurate
///   `exp`. The two forms differ by less than that where they meet, so the result can decrease by
///   a few ulp there.
#[cube]
pub fn erf<F: Float, N: Size>(x: Vector<F, N>) -> Vector<F, N> {
    let z = x * x;
    // Fit of `erf(x) / x - 1` in `z = x²` on `[0, 0.84375²]`, to 1.3e-10. Adding `x` back last,
    // rather than having `2/√π` as the constant term, keeps the rounding within 1 ulp with or
    // without fused multiply-adds.
    let mut poly = Vector::new(F::new(8.889_625_671_492_797e-5));
    poly = poly * z + Vector::new(F::new(-8.255_120_935_085_116e-4));
    poly = poly * z + Vector::new(F::new(5.210_120_412_519_779e-3));
    poly = poly * z + Vector::new(F::new(-2.686_276_842_168_637_5e-2));
    poly = poly * z + Vector::new(F::new(1.128_375_163_966_491_7e-1));
    poly = poly * z + Vector::new(F::new(-3.761_263_712_948_759_7e-1));
    poly = poly * z + Vector::new(F::new(1.283_791_669_667_695e-1));

    let abs = x.abs();
    let erf = erf_positive(abs);
    let signed = select_many(x.less_than(&Vector::new(F::new(0.0))), -erf, erf);
    select_many(
        abs.less_than(&Vector::new(F::new(0.84375))),
        x * poly + x,
        signed,
    )
}

/// An approximation of the error function: <https://en.wikipedia.org/wiki/Error_function#Numerical_approximations>
///
/// > (maximum error: 1.5×10−7)
/// > All of these approximations are valid for x ≥ 0. To use these approximations for negative x, use the fact that erf x is an odd function, so erf x = −erf(−x).
#[cube]
fn erf_positive<F: Float, N: Size>(x: Vector<F, N>) -> Vector<F, N> {
    let p = Vector::new(F::new(0.3275911));
    let a1 = Vector::new(F::new(0.2548296));
    let a2 = Vector::new(F::new(-0.28449674));
    let a3 = Vector::new(F::new(1.4214137));
    let a4 = Vector::new(F::new(-1.453152));
    let a5 = Vector::new(F::new(1.0614054));
    let one = Vector::new(F::new(1.0));

    let t = one / (one + p * x);
    let tmp = ((((a5 * t + a4) * t) + a3) * t + a2) * t + a1;

    one - (tmp * t * (-x * x).exp())
}

#[cube]
fn himul_i64<I: Int, N: Size>(lhs: Vector<I, N>, rhs: Vector<I, N>) -> Vector<I, N> {
    let shift = Vector::new(32);
    let mul = (Vector::<i64, N>::cast_from(lhs) * Vector::<i64, N>::cast_from(rhs)) >> shift;
    Vector::cast_from(mul)
}

#[cube]
fn himul_u64<I: Int, N: Size>(lhs: Vector<I, N>, rhs: Vector<I, N>) -> Vector<I, N> {
    let shift = Vector::new(32);
    let mul = (Vector::<u64, N>::cast_from(lhs) * Vector::<u64, N>::cast_from(rhs)) >> shift;
    Vector::cast_from(mul)
}

#[allow(missing_docs)]
pub fn expand_s_himul_64(scope: &Scope, lhs: Value, rhs: Value) -> Value {
    scope.register_value_type::<ElemA, SizeA>(lhs);
    himul_i64::expand::<ElemA, SizeA>(scope, lhs.into(), rhs.into()).value(scope)
}

#[allow(missing_docs)]
pub fn expand_u_himul_64(scope: &Scope, lhs: Value, rhs: Value) -> Value {
    scope.register_value_type::<ElemA, SizeA>(lhs);
    himul_u64::expand::<ElemA, SizeA>(scope, lhs.into(), rhs.into()).value(scope)
}

#[cube]
fn himul_sim<T: Int, N: Size>(lhs: Vector<T, N>, rhs: Vector<T, N>) -> Vector<T, N> {
    let half_bits = T::size_bits().comptime() / 2;
    let low_mask = Vector::new(T::new((1i64 << half_bits) - 1));
    let shift = Vector::new(T::new(half_bits as i64));

    let lhs_low = lhs & low_mask;
    let lhs_hi = (lhs >> shift) & low_mask;
    let rhs_low = rhs & low_mask;
    let rhs_hi = (rhs >> shift) & low_mask;

    let low_low = lhs_low * rhs_low;
    let high_low = lhs_hi * rhs_low;
    let low_high = lhs_low * rhs_hi;
    let high_high = lhs_hi * rhs_hi;

    let mid = ((low_low >> shift) & low_mask) + (high_low & low_mask) + (low_high & low_mask);
    high_high
        + ((high_low >> shift) & low_mask)
        + ((low_high >> shift) & low_mask)
        + ((mid >> shift) & low_mask)
}

#[allow(missing_docs)]
pub fn expand_himul_sim(scope: &Scope, lhs: Value, rhs: Value) -> Value {
    scope.register_value_type::<ElemA, SizeA>(lhs);
    himul_sim::expand::<ElemA, SizeA>(scope, lhs.into(), rhs.into()).value(scope)
}

/// Portable implementation of a four-byte signed dot product with accumulation.
#[cube]
pub fn dp4a_polyfill<N: Size>(
    a: Vector<i32, N>,
    b: Vector<i32, N>,
    c: Vector<i32, N>,
) -> Vector<i32, N> {
    let a = Vector::<u32, N>::reinterpret(a);
    let b = Vector::<u32, N>::reinterpret(b);
    let shift_8 = Vector::new(8);
    let shift_16 = Vector::new(16);
    let shift_24 = Vector::new(24);
    let byte_mask = Vector::new(0xff);
    let sign_mask = Vector::new(0x80);
    let sign_offset = Vector::<i32, N>::new(0x80);

    let a0 = Vector::<i32, N>::cast_from((a & byte_mask) ^ sign_mask) - sign_offset;
    let a1 = Vector::<i32, N>::cast_from(((a >> shift_8) & byte_mask) ^ sign_mask) - sign_offset;
    let a2 = Vector::<i32, N>::cast_from(((a >> shift_16) & byte_mask) ^ sign_mask) - sign_offset;
    let a3 = Vector::<i32, N>::cast_from((a >> shift_24) ^ sign_mask) - sign_offset;

    let b0 = Vector::<i32, N>::cast_from((b & byte_mask) ^ sign_mask) - sign_offset;
    let b1 = Vector::<i32, N>::cast_from(((b >> shift_8) & byte_mask) ^ sign_mask) - sign_offset;
    let b2 = Vector::<i32, N>::cast_from(((b >> shift_16) & byte_mask) ^ sign_mask) - sign_offset;
    let b3 = Vector::<i32, N>::cast_from((b >> shift_24) ^ sign_mask) - sign_offset;

    c + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3
}

#[allow(missing_docs)]
pub fn expand_dp4a_polyfill(scope: &Scope, a: Value, b: Value, c: Value) -> Value {
    scope.register_size::<SizeA>(a.vector_size(scope.ctx()));
    dp4a_polyfill::expand::<SizeA>(scope, a.into(), b.into(), c.into()).value(scope)
}

/// [`byte_permute()`] with shifts, of selectors below 8.
#[cube]
pub fn byte_permute_polyfill<N: Size>(
    low: Vector<u32, N>,
    high: Vector<u32, N>,
    selectors: Vector<u32, N>,
) -> Vector<u32, N> {
    let byte_mask = Vector::new(0xff);
    let mut permuted = Vector::new(0);
    #[unroll]
    for byte in 0..4u32 {
        let shift = Vector::new(8 * byte);
        let selector = (selectors >> shift) & byte_mask;
        let word = select_many(selector.less_than(&Vector::new(4)), low, high);
        let picked = (word >> ((selector & Vector::new(3)) * Vector::new(8))) & byte_mask;
        permuted |= picked << shift;
    }
    permuted
}

/// `op` lowered to [`byte_permute_polyfill`], for a target with no byte permute of its own.
pub fn expand_byte_permute_polyfill(
    scope: &Scope,
    op: &cubecl_ir::dialect::bitwise::BytePermuteOp,
) -> Value {
    let ctx = scope.ctx();
    let (low, high, selectors) = (op.low(ctx), op.high(ctx), op.selectors(ctx));
    scope.register_size::<SizeA>(low.vector_size(ctx));
    byte_permute_polyfill::expand::<SizeA>(scope, low.into(), high.into(), selectors.into())
        .read_value(scope)
}

/// `ln(1 + x)` that stays accurate for small `|x|`.
///
/// `1 + x` rounds away the low bits of `x`, so `(1 + x).ln()` alone is 0 for tiny `x` and
/// loses relative precision below about `1e-3`. Recovering those bits with `(1 + x) - 1` does
/// not survive compilers that fold it back to `x` (the Vulkan drivers do), so near zero this
/// uses `ln(1 + x) = 2 atanh(s)` with `s = x / (2 + x)` instead, which has no cancellation.
/// For `|s| < 1/3` (`-0.5 < x < 1`) eight terms of the odd atanh series keep f32 within a few
/// ulp; outside that range `1 + x` is exact or its rounding is already small relative to the
/// result, so the plain log is used. `s` is NaN for infinite `x`, which also picks the plain log.
#[cube]
pub fn log1p<T: Float, N: Size>(x: Vector<T, N>) -> Vector<T, N> {
    let two = Vector::new(T::new(2.0));
    let s = x / (x + two);
    let s2 = s * s;
    let mut p = Vector::new(T::new(1.0 / 15.0));
    p = p * s2 + Vector::new(T::new(1.0 / 13.0));
    p = p * s2 + Vector::new(T::new(1.0 / 11.0));
    p = p * s2 + Vector::new(T::new(1.0 / 9.0));
    p = p * s2 + Vector::new(T::new(1.0 / 7.0));
    p = p * s2 + Vector::new(T::new(1.0 / 5.0));
    p = p * s2 + Vector::new(T::new(1.0 / 3.0));
    p = p * s2 + Vector::one();
    let series = two * s * p;
    let near_zero = s.abs().less_than(&Vector::new(T::new(1.0 / 3.0)));
    select_many(near_zero, series, (x + Vector::one()).ln())
}

/// `exp(x) - 1` without losing precision for small `|x|`.
///
/// For `|x| < 0.5` this uses the Taylor series `x + x^2/2! + ... + x^n/n!` in Horner form, whose
/// truncation error there is below `0.5^n / (n + 1)!` relative to the result. `n` follows the
/// precision of `T`: `9` (about `5e-10`) is enough for f32 and narrower types, while f64 takes
/// `n = 15` (about `1.5e-18`, under its epsilon of `2.2e-16`). Outside that range `exp(x)` is far
/// enough from one that `exp(x) - 1` keeps full precision. The series doesn't rely on the rounding
/// of `exp(x) - 1`, so compilers that fold `(a + 1) - 1` can't change the result. `0`, `-0`, `inf`
/// (`inf`), `-inf` (`-1`) and `NaN` (`NaN`) are kept.
#[cube]
pub fn expm1<T: Float, N: Size>(x: Vector<T, N>) -> Vector<T, N> {
    let mut p = Vector::new(T::new(1.0 / 362_880.0));
    if T::size_bits().comptime() > 32 {
        // Six more terms, from x^15/15! down to x^9/9!, keep f64 within a few ulp.
        p = Vector::new(T::new(1.0 / 1_307_674_368_000.0));
        p = p * x + Vector::new(T::new(1.0 / 87_178_291_200.0));
        p = p * x + Vector::new(T::new(1.0 / 6_227_020_800.0));
        p = p * x + Vector::new(T::new(1.0 / 479_001_600.0));
        p = p * x + Vector::new(T::new(1.0 / 39_916_800.0));
        p = p * x + Vector::new(T::new(1.0 / 3_628_800.0));
        p = p * x + Vector::new(T::new(1.0 / 362_880.0));
    }
    p = p * x + Vector::new(T::new(1.0 / 40_320.0));
    p = p * x + Vector::new(T::new(1.0 / 5_040.0));
    p = p * x + Vector::new(T::new(1.0 / 720.0));
    p = p * x + Vector::new(T::new(1.0 / 120.0));
    p = p * x + Vector::new(T::new(1.0 / 24.0));
    p = p * x + Vector::new(T::new(1.0 / 6.0));
    p = p * x + Vector::new(T::new(0.5));
    p = p * x + Vector::one();
    let taylor = x * p;
    let is_small = x.abs().less_than(&Vector::new(T::new(0.5)));
    select_many(is_small, taylor, x.exp() - Vector::one())
}

/// `powf` without any edge case handling. Useful as a common mapping for the backend version that
/// doesn't handle edge cases normally.
#[cube_op(name = "polyfill.simple_pow")]
#[result_ty(same_as = base)]
pub struct SimplePowOp {
    pub base: Value,
    pub exp: Value,
}

/// use the simple version because otherwise we'd get an infinite lowering loop
#[cube]
fn simple_pow<T: Float, N: Size>(base: Vector<T, N>, exp: Vector<T, N>) -> Vector<T, N> {
    intrinsic!(|scope| {
        let base = base.read_value(scope);
        let exp = exp.read_value(scope);
        let powf = SimplePowOp::new(scope.ctx_mut(), base, exp);
        scope.register_with_result(&powf).into()
    })
}

/// `powf` with the special cases of C99 Annex F.9.4.4 (IEEE 754 `pow`, and Rust's `powf`).
///
/// The native pow this falls back to (`GLSL.std.450 Pow`, WGSL `pow`) is only defined for a
/// positive base; drivers commonly compute `exp2(exp * log2(base))`, which turns most of the cases
/// below into NaN. So the native pow only ever sees `|base|`, and every other case is selected:
///
/// | base                   | exp                       | result                         |
/// |------------------------|---------------------------|--------------------------------|
/// | any, NaN included      | ±0                        | 1                              |
/// | 1                      | any, NaN included         | 1                              |
/// | NaN                    | any other                 | NaN                            |
/// | any other              | NaN                       | NaN                            |
/// | -1                     | ±inf                      | 1                              |
/// | `0 < abs(base) < 1`    | +inf / -inf               | +0 / +inf                      |
/// | `abs(base) > 1`        | +inf / -inf               | +inf / +0                      |
/// | ±0                     | `< 0` / `> 0`             | +inf / +0                      |
/// | ±inf                   | `< 0` / `> 0`             | +0 / +inf                      |
/// | finite `< 0`           | finite non-integer        | NaN                            |
/// | `< 0`, -0 included     | odd integer               | the negated result for `abs(base)` |
/// | otherwise              |                           | `abs(base)^exp`                |
#[cube]
pub fn powf<T: Float, N: Size>(base: Vector<T, N>, exp: Vector<T, N>) -> Vector<T, N> {
    let zero = Vector::<T, N>::zero();
    let one = Vector::<T, N>::one();
    let inf = Vector::new(T::new(f64::INFINITY));
    let abs_base = base.abs();
    // ±inf when the base is ±0, keeping its sign; finite otherwise.
    let recip = one / base;

    // The native pow only sees `abs(base)`, where it's defined.
    let magnitude = simple_pow(abs_base, exp);
    // ±0 and ±inf bases: `abs(base)` to a positive power, its reciprocal to a negative one.
    let zero_or_inf = abs_base.equal(&zero).or(abs_base.equal(&inf));
    let special = select_many(exp.less_than(&zero), recip.abs(), abs_base);
    let magnitude = select_many(zero_or_inf, special, magnitude);
    // ±1 to any power, ±inf included, has magnitude 1, where `log2(1) * inf` would be NaN.
    let magnitude = select_many(abs_base.equal(&one), one, magnitude);

    // A negative base, -0 and -inf included, to an odd integer power is negative.
    // Halving and doubling are exact for integer exponents, which avoids a general remainder.
    // An infinite exponent gives NaN here, so that's never odd.
    let modulo = exp - (exp * Vector::new(T::new(0.5))).floor() * Vector::new(T::new(2.0));
    let is_odd = modulo.equal(&one);
    let is_negative = base.less_than(&zero).or(recip.less_than(&zero));
    let result = select_many(is_odd.vec_and(is_negative), -magnitude, magnitude);

    // A finite negative base to a finite non-integer power has no real result.
    let finite_negative = base.less_than(&zero).vec_and(abs_base.less_than(&inf));
    let non_integer = exp
        .floor()
        .not_equal(&exp)
        .vec_and(exp.abs().less_than(&inf));
    let nan = Vector::new(T::new(f64::NAN));
    let result = select_many(finite_negative.vec_and(non_integer), nan, result);
    let result = select_many(base.is_nan().or(exp.is_nan()), nan, result);

    // Except that `x^±0` and `1^y` are 1, NaN included.
    select_many(exp.equal(&zero).or(base.equal(&one)), one, result)
}

/// Integer powers by squaring, without converting the exponent to a float.
/// Constant exponents, including vector splats, expand to multiplication chains.
#[cube]
pub fn powi<T: Float, N: Size>(base: Vector<T, N>, exp: Vector<i32, N>) -> Vector<T, N> {
    intrinsic!(|scope| {
        let value = exp.read_value(scope);
        if let Some(exponent) = powi_constant_exponent(scope.ctx(), value) {
            powi_constant::expand::<T, N>(scope, base, exponent)
        } else {
            powi_runtime::expand::<T, N>(scope, base, exp)
        }
    })
}

// Vector literals are broadcasts of scalar constants at this point in lowering.
fn powi_constant_exponent(ctx: &Context, mut value: Value) -> Option<i32> {
    use cubecl_ir::{attributes::IntAttrExt, dialect::vector::VectorBroadcastOp};
    use pliron::builtin::{attributes::IntegerAttr, ops::ConstantOp};

    loop {
        let op = value.defining_op()?;
        if let Some(broadcast) = op.as_op::<VectorBroadcastOp>(ctx) {
            value = broadcast.input(ctx);
        } else {
            let attr = op
                .as_op::<ConstantOp>(ctx)?
                .get_attr_builtin_constant_value(ctx)?;
            return attr.downcast_ref::<IntegerAttr>()?.as_value::<i32>(ctx);
        }
    }
}

// Emit the squaring chain for a known exponent. In particular, a square
// is one multiply for both scalar constants and vector splats, with no loop.
#[cube]
fn powi_constant<T: Float, N: Size>(base: Vector<T, N>, #[comptime] exp: i32) -> Vector<T, N> {
    // For negative exponents, form base^(|exp| / 2), then square its reciprocal.
    // This postpones reciprocal rounding without overflowing the full positive
    // power when the negative power is a representable subnormal.
    let magnitude = comptime!(exp.unsigned_abs() >> u32::from(exp < 0));
    let mut factor = base;
    let mut result = Vector::one();
    #[unroll]
    for bit in 0..(32 - magnitude.leading_zeros()) {
        if magnitude & (1 << bit) != 0 {
            if bit == magnitude.trailing_zeros() {
                result = factor;
            } else {
                result *= factor;
            }
        }
        if bit + 1 < 32 - magnitude.leading_zeros() {
            factor *= factor;
        }
    }
    if exp < 0 {
        let reciprocal = Vector::one() / result;
        result = reciprocal * reciprocal;
        if exp & 1 != 0 {
            result /= base;
        }
    }
    result
}

#[cube]
fn powi_runtime<T: Float, N: Size>(base: Vector<T, N>, exp: Vector<i32, N>) -> Vector<T, N> {
    let zero = Vector::<u32, N>::zero();
    let one = Vector::<T, N>::one();
    let one_u = Vector::<u32, N>::one();
    let negative = exp.less_than(&Vector::zero());

    // Unsigned subtraction also represents abs(i32::MIN), without signed overflow.
    let unsigned = Vector::<u32, N>::cast_from(exp);
    let magnitude = select_many(negative, zero - unsigned, unsigned);
    // As in the constant path, negative powers use half the magnitude so the
    // reciprocal can be taken after exponentiation without losing subnormals.
    let mut remaining = select_many(negative, magnitude >> one_u, magnitude);
    let mut factor = base;
    // Consume the first bit without multiplying by one. Square only when another
    // exponent bit remains, so a runtime square needs just one loop iteration.
    let mut result = select_many((remaining & one_u).equal(&one_u), base, one);
    remaining >>= one_u;

    // The highest bit across all lanes bounds the loop, without a reduction on
    // every iteration. OR the signed exponents too: a negative result means at
    // least one lane needs a reciprocal.
    let mut bits = 0u32;
    let mut signs = 0i32;
    #[unroll]
    for lane in 0..remaining.vector_size() {
        bits |= remaining.extract(lane);
        signs |= exp.extract(lane);
    }
    while bits != 0 {
        factor *= factor;
        // Select after multiplying so finished lanes retain their result even
        // if their unused factor overflows while other lanes continue.
        result = select_many((remaining & one_u).equal(&one_u), result * factor, result);
        remaining >>= one_u;
        bits >>= 1;
    }

    if signs < 0 {
        let reciprocal = one / result;
        let divisor = select_many((magnitude & one_u).equal(&one_u), base, one);
        result = select_many(negative, (reciprocal * reciprocal) / divisor, result);
    }
    result
}

/// Integer power with a signed exponent.
///
/// A non-negative exponent gives the wrapping power, like [`powi_unsigned`]. A negative exponent
/// gives `1 / base^|exp|` truncated toward zero: 1 for a base of 1, 1 or -1 by the exponent's
/// parity for a base of -1, and 0 for any other base, including 0.
#[cube]
pub fn powi_int<T: Int, N: Size>(base: Vector<T, N>, exp: Vector<i32, N>) -> Vector<T, N> {
    let one = Vector::<T, N>::one();
    // Read as `u32`, a negative exponent keeps its parity, so the wrapping power is already the
    // truncated one for a base of 1 or -1.
    let power = powi_unsigned(base, Vector::<u32, N>::cast_from(exp));

    // Only a signed base can be -1. For an unsigned one, `T::new(-1)` would be its maximum value.
    let dtype = elem_type_of::<T>().comptime();
    let unit_base = if dtype.is_signed_int() {
        base.equal(&one).or(base.equal(&Vector::new(T::new(-1))))
    } else {
        base.equal(&one)
    };
    let truncated = select_many(unit_base, power, Vector::zero());

    select_many(exp.less_than(&Vector::zero()), truncated, power)
}

/// Wrapping integer power with an unsigned exponent, like the primitive `wrapping_pow`.
#[cube]
pub fn powi_unsigned<T: Int, N: Size>(base: Vector<T, N>, exp: Vector<u32, N>) -> Vector<T, N> {
    // Use unsigned arithmetic so intermediate squares wrap on C++ backends too.
    // Narrow integers can use u32: truncating the final result preserves their low bits
    // and avoids C++ integer promotion turning multiplication into signed arithmetic.
    if T::size_bits().comptime() <= 32 {
        Vector::cast_from(powi_unsigned_wide::<u32, N>(Vector::cast_from(base), exp))
    } else {
        Vector::cast_from(powi_unsigned_wide::<u64, N>(Vector::cast_from(base), exp))
    }
}

// Only instantiate with u32 or u64 to keep multiplication unsigned on every backend.
#[cube]
fn powi_unsigned_wide<T: Int, N: Size>(base: Vector<T, N>, exp: Vector<u32, N>) -> Vector<T, N> {
    let one_u = Vector::<u32, N>::new(1);
    let one_t = Vector::<T, N>::new(T::from_int(1));

    let mut exp = exp;
    let mut result = one_t;
    let mut factor = base;

    #[unroll]
    for _ in 0..32 {
        // TODO: implement peephole optimization for masked multiplication
        result *= select_many((exp & one_u).equal(&one_u), factor, one_t);
        factor *= factor;
        exp >>= one_u;
    }

    result
}

#[cube]
pub fn recip<T: Float, N: Size>(input: Vector<T, N>) -> Vector<T, N> {
    Vector::one() / input
}

/// Cube root of the magnitude with the input's sign put back, since `powf` is NaN for a negative
/// base. A backend `pow` can be a few ulp off (WGSL's is `exp2(y * log2(x))`), so one Newton step
/// refines it. The step is written as `mag / y²` rather than `y³` so it can't overflow, and is
/// skipped for zero and infinity, where it would divide by zero.
#[cube]
pub fn cbrt<T: Float, N: Size>(input: Vector<T, N>) -> Vector<T, N> {
    let zero = Vector::<T, N>::zero();
    let mag = input.abs();
    let approx = mag.powf(Vector::new(T::new(1.0 / 3.0)));
    let refined = (approx + approx + mag / (approx * approx)) / Vector::new(T::new(3.0));
    let root = select_many(mag.equal(&zero).or(mag.is_inf()), approx, refined);
    select_many(input.less_than(&zero), -root, root)
}

#[cube]
pub fn inverse_cbrt<T: Float, N: Size>(input: Vector<T, N>) -> Vector<T, N> {
    Vector::one() / cbrt(input)
}

#[cube]
pub fn to_degrees<T: Float, N: Size>(input: Vector<T, N>) -> Vector<T, N> {
    input * Vector::new(T::new(comptime!(180.0 / PI)))
}

#[cube]
pub fn to_radians<T: Float, N: Size>(input: Vector<T, N>) -> Vector<T, N> {
    input * Vector::new(T::new(comptime!(PI / 180.0)))
}

pub mod bitwise {
    use super::*;

    #[cube]
    pub fn u64_leading_zeros<I: Int, N: Size>(x: Vector<I, N>) -> Vector<u32, N> {
        let shift = Vector::new(I::new(32));

        let low = Vector::<u32, N>::cast_from(x);
        let high = Vector::<u32, N>::cast_from(x >> shift);
        let low_zeros = Vector::leading_zeros(low);
        let high_zeros = Vector::leading_zeros(high);

        select_many(
            high_zeros.equal(&Vector::new(32)),
            low_zeros + high_zeros,
            high_zeros,
        )
    }

    #[cube]
    pub fn u64_trailing_zeros<I: Int, N: Size>(x: Vector<I, N>) -> Vector<u32, N> {
        let shift = Vector::new(I::new(32));

        let low = Vector::<u32, N>::cast_from(x);
        let high = Vector::<u32, N>::cast_from(x >> shift);
        let low_tz = Vector::trailing_zeros(low);
        let high_tz = Vector::trailing_zeros(high);

        let high_tz = select_many(
            high_tz.equal(&Vector::new(32)),
            Vector::new(64),
            high_tz + Vector::new(32),
        );
        select_many(low_tz.equal(&Vector::new(32)), high_tz, low_tz)
    }

    #[cube]
    pub fn u64_ffs<I: Int, N: Size>(x: Vector<I, N>) -> Vector<u32, N> {
        let shift = Vector::new(I::new(32));

        let low = Vector::<u32, N>::cast_from(x);
        let high = Vector::<u32, N>::cast_from(x >> shift);
        let low_ffs = Vector::find_first_set(low);
        let high_ffs = Vector::find_first_set(high);

        let high_ffs = select_many(
            high_ffs.equal(&Vector::new(0)),
            high_ffs,
            high_ffs + Vector::new(32),
        );
        select_many(low_ffs.equal(&Vector::new(0)), high_ffs, low_ffs)
    }
}

/// The plane reductions and scans, as folds over the shuffles.
///
/// A backend that has cross-lane shuffles but no reduction of its own gets them from here; the
/// C++ backends and the LLVM one share these.
pub mod plane {
    use super::*;
    use crate::prelude::{
        CUBE_DIM, CubeAdd, CubeMul, CubePartialOrd, PLANE_DIM, UNIT_POS_PLANE, max, min,
        plane_shuffle_up, plane_shuffle_xor, select,
    };

    #[cube]
    pub trait PlaneOp<T: Scalar, N: Size> {
        fn apply(lhs: Vector<T, N>, rhs: Vector<T, N>) -> Vector<T, N>;
    }

    pub struct OpAdd;
    pub struct OpMul;
    pub struct OpMin;
    pub struct OpMax;

    #[cube]
    impl<T: Scalar + CubeAdd, N: Size> PlaneOp<T, N> for OpAdd {
        fn apply(lhs: Vector<T, N>, rhs: Vector<T, N>) -> Vector<T, N> {
            lhs + rhs
        }
    }
    #[cube]
    impl<T: Scalar + CubeMul, N: Size> PlaneOp<T, N> for OpMul {
        fn apply(lhs: Vector<T, N>, rhs: Vector<T, N>) -> Vector<T, N> {
            lhs * rhs
        }
    }
    #[cube]
    impl<T: Scalar + CubePartialOrd, N: Size> PlaneOp<T, N> for OpMin {
        fn apply(lhs: Vector<T, N>, rhs: Vector<T, N>) -> Vector<T, N> {
            min(lhs, rhs)
        }
    }
    #[cube]
    impl<T: Scalar + CubePartialOrd, N: Size> PlaneOp<T, N> for OpMax {
        fn apply(lhs: Vector<T, N>, rhs: Vector<T, N>) -> Vector<T, N> {
            max(lhs, rhs)
        }
    }

    #[cube]
    fn plane_dim_checked() -> u32 {
        min(PLANE_DIM, CUBE_DIM)
    }

    #[cube]
    pub fn plane_reduce<T: Scalar, N: Size, Op: PlaneOp<T, N>>(val: Vector<T, N>) -> Vector<T, N> {
        let plane_dim = plane_dim_checked();
        let mut acc = val;
        let mut offset = 1;
        while offset < plane_dim {
            acc = Op::apply(acc, plane_shuffle_xor(acc, offset));
            offset *= 2;
        }
        acc
    }

    #[cube]
    pub fn plane_reduce_inclusive<T: Scalar, N: Size, Op: PlaneOp<T, N>>(
        val: Vector<T, N>,
    ) -> Vector<T, N> {
        let plane_dim = plane_dim_checked();
        let mut acc = val;
        let mut offset = 1;
        while offset < plane_dim {
            let tmp = Op::apply(acc, plane_shuffle_up(acc, offset));
            if UNIT_POS_PLANE >= offset {
                acc = tmp;
            }
            offset *= 2;
        }
        acc
    }

    #[cube]
    pub fn plane_reduce_exclusive<T: Numeric, N: Size, Op: PlaneOp<T, N>>(
        val: Vector<T, N>,
        #[comptime] default: i64,
    ) -> Vector<T, N> {
        let inclusive = plane_reduce_inclusive::<T, N, Op>(val);
        let shfl = plane_shuffle_up(inclusive, 1);
        select(UNIT_POS_PLANE == 0, Vector::new(T::from_int(default)), shfl)
    }
}
