//! Software fp8 conversion, on `u32` bit patterns only so that a backend with no 8- or 16-bit types
//! can still call it on the bits in a word.

use cubecl_ir::EnumSet;
use cubecl_ir::{
    NamedRewrite, Scope,
    dialect::{
        base::OperationPtrExt,
        cmp::{FEqualOp, FNotEqualOp},
        general::CastOp,
    },
    interfaces::TypedExt,
    prelude::*,
    types::Fp8Format,
};
use half::{bf16, f16};
use pliron::r#type::TypeHandle;

use crate::{self as cubecl, prelude::*};

define_size!(N);

const F32_MANTISSA_BITS: u32 = f32::MANTISSA_DIGITS - 1;
const F32_MANTISSA_MASK: u32 = (1 << F32_MANTISSA_BITS) - 1;
const F32_MAGNITUDE_MASK: u32 = u32::MAX >> 1;
const F32_EXPONENT_BIAS: u32 = (f32::MAX_EXP - 1) as u32;
const F32_INFINITY_BITS: u32 = f32::INFINITY.to_bits();
const F32_NAN_BITS: u32 = f32::NAN.to_bits();
const FP8_SIGN_BIT: u32 = 1 << (u8::BITS - 1);
const FP8_MAGNITUDE_MASK: u32 = FP8_SIGN_BIT - 1;
const SIGN_SHIFT: u32 = u32::BITS - u8::BITS;
const F16_MANTISSA_BITS: u32 = f16::MANTISSA_DIGITS - 1;
const F16_EXPONENT_BIAS: u32 = (f16::MAX_EXP - 1) as u32;
const F16_NAN_BITS: u16 = 0x7E00;
/// Two codes sixteen bits apart, the halves of an `f16` pair: their magnitudes, and their signs.
const FP8_PAIR_MAGNITUDE_MASK: u32 = FP8_MAGNITUDE_MASK | (FP8_MAGNITUDE_MASK << u16::BITS);
const FP8_PAIR_SIGN_MASK: u32 = FP8_SIGN_BIT | (FP8_SIGN_BIT << u16::BITS);

/// Bits above the low byte are ignored.
///
/// A code's magnitude, its exponent and mantissa together, is already an `f32`'s exponent and
/// mantissa in order, so a normal code is one shift and one add of the bias difference on the
/// exponent field, rather than the two fields taken apart and put back. A zero exponent leaves
/// the magnitude as the mantissa alone, a whole number of the format's smallest step, which is
/// the one place the layouts disagree and the one select the values owe. The sign rides as its
/// bit. Every code decodes exactly, and only through `u32` and `f32`.
#[cube]
pub fn fp8_bits_to_f32<N: Size>(
    bits: Vector<u32, N>,
    #[comptime] format: Fp8Format,
) -> Vector<f32, N> {
    let mantissa_bits = format.mantissa_bits();
    let exponent_mask = (1u32 << format.exponent_bits()) - 1;
    let rebias = comptime![(F32_EXPONENT_BIAS - format.bias()) << F32_MANTISSA_BITS];
    let mantissa_shift = comptime![F32_MANTISSA_BITS - mantissa_bits];
    let subnormal_step = format.subnormal_step();
    // The first magnitude with a non-zero exponent, and the first with an all-ones one.
    let smallest_normal = 1u32 << mantissa_bits;
    let special = exponent_mask << mantissa_bits;

    let sign = (bits & Vector::new(FP8_SIGN_BIT)) << Vector::new(SIGN_SHIFT);
    let magnitude = bits & Vector::new(FP8_MAGNITUDE_MASK);

    // The add cannot carry out of the exponent field: the largest exponent, rebiased, still
    // fits it.
    let normal = (magnitude << Vector::new(mantissa_shift)) + Vector::new(rebias);
    let subnormal = Vector::<u32, N>::reinterpret(
        Vector::<f32, N>::cast_from(magnitude) * Vector::new(subnormal_step),
    );
    let value = select_many(
        magnitude.less_than(&Vector::new(smallest_normal)),
        subnormal,
        normal,
    );

    let result = if format.has_infinity() {
        let specials = select_many(
            magnitude.equal(&Vector::new(special)),
            Vector::new(F32_INFINITY_BITS),
            Vector::new(F32_NAN_BITS),
        );
        select_many(
            magnitude.greater_equal(&Vector::new(special)),
            specials,
            value,
        )
    } else {
        select_many(
            magnitude.equal(&Vector::new(FP8_MAGNITUDE_MASK)),
            Vector::new(F32_NAN_BITS),
            value,
        )
    };

    Vector::<f32, N>::reinterpret(result | sign)
}

/// Whether a `format` code lands on an `f16` by moving its bits ([`fp8_words_to_f16_placed`]): a
/// signed code whose exponent and mantissa fit an `f16`'s. `e4m3` and `e5m2` do; `ue8m0`, eight
/// exponent bits and no sign, does not.
///
/// [`fp8_words_to_f16_placed`]: fn@fp8_words_to_f16_placed
pub const fn fp8_places_on_f16(format: Fp8Format) -> bool {
    matches!(format, Fp8Format::E4M3 | Fp8Format::E5M2)
}

/// What a `format` code placed as an `f16` ([`fp8_words_to_f16_placed`]) is short of its value
/// by: `2^(15 - bias)`, the gap between an `f16`'s exponent bias and the format's. `2^8` for
/// `e4m3`; one for `e5m2`, whose codes are an `f16`'s top byte.
///
/// # Panics
///
/// For a format that does not place on an `f16` ([`fp8_places_on_f16`]).
///
/// [`fp8_words_to_f16_placed`]: fn@fp8_words_to_f16_placed
pub fn fp8_f16_lift(format: Fp8Format) -> f64 {
    assert!(
        fp8_places_on_f16(format),
        "fp8_f16_lift: a {format:?} code does not place on an f16"
    );
    2f64.powi(F16_EXPONENT_BIAS as i32 - format.bias() as i32)
}

/// The four `format` codes of each word of `words`, lowest byte first, decoded to `f16`.
///
/// One multiply for every lane lifts the placed values
/// ([`fp8_words_to_f16_placed`]) to their values, exactly, the
/// factor being a power of two (omitted when the lift is `1.0`).
///
/// # Assumptions
///
/// - `fp8_places_on_f16(format)` holds (`E4M3` or `E5M2`).
/// - `V::value() == 4 * W::value()`.
/// - Target `f16` arithmetic preserves `f16` subnormals (no `f16` FTZ/DAZ).
///
/// [`fp8_words_to_f16_placed`]: fn@fp8_words_to_f16_placed
#[cube]
pub fn fp8_words_to_f16<W: Size, V: Size>(
    words: Vector<u32, W>,
    #[comptime] format: Fp8Format,
) -> Vector<f16, V> {
    let placed = fp8_words_to_f16_placed::<W, V>(words, format);
    let lift = comptime![fp8_f16_lift(format)];
    if lift == 1.0 {
        placed
    } else {
        placed * Vector::new(f16::new(lift))
    }
}

/// The four `format` codes of each word of `words`, lowest byte first, decoded to `f16`,
/// preserving `e4m3`'s NaN codes (`0x7F` and `0xFF`, whose placed values are the only codes past
/// `e4m3`'s largest finite magnitude).
///
/// Assumes `fp8_places_on_f16(format)`, `V::value() == 4 * W::value()`, and that target `f16`
/// arithmetic preserves `f16` subnormals.
#[cube]
fn fp8_words_to_f16_exact<W: Size, V: Size>(
    words: Vector<u32, W>,
    #[comptime] format: Fp8Format,
) -> Vector<f16, V> {
    let values = fp8_words_to_f16::<W, V>(words, format);
    fix_placed_nan::<V>(values, format)
}

/// `N` `format` codes in the low byte of each lane of `bits`, decoded to `f16` by placement and
/// one lift multiply, preserving `e4m3`'s NaN codes.
///
/// Assumes `fp8_places_on_f16(format)` and that target `f16` arithmetic preserves `f16`
/// subnormals.
#[cube]
fn fp8_bytes_to_f16_exact<N: Size>(
    bits: Vector<u32, N>,
    #[comptime] format: Fp8Format,
) -> Vector<f16, N> {
    comptime!(assert!(
        fp8_places_on_f16(format),
        "fp8_bytes_to_f16_exact: a {format:?} code does not place on an f16"
    ));
    let magnitude_shift = comptime![F16_MANTISSA_BITS - format.mantissa_bits()];
    let sign_shift = comptime![u16::BITS - u8::BITS];
    let lift = comptime![fp8_f16_lift(format)];
    let placed_u32 = ((bits & Vector::new(FP8_MAGNITUDE_MASK)) << Vector::new(magnitude_shift))
        | ((bits & Vector::new(FP8_SIGN_BIT)) << Vector::new(sign_shift));
    let placed_u16 = Vector::<u16, N>::cast_from(placed_u32);
    let placed = Vector::<f16, N>::reinterpret(placed_u16);
    let values = if lift == 1.0 {
        placed
    } else {
        placed * Vector::new(f16::new(lift))
    };
    fix_placed_nan::<N>(values, format)
}

/// Replaces `e4m3`'s placed NaN values (`±480.0`) with canonical `f16` NaN (`0x7E00`).
///
/// Assumes `values` is the lifted `f16` placement output for `format`, where for `E4M3` only
/// codes `0x7F` and `0xFF` exceed `E4M3::max_value()`.
#[cube]
fn fix_placed_nan<V: Size>(
    values: Vector<f16, V>,
    #[comptime] format: Fp8Format,
) -> Vector<f16, V> {
    if comptime!(matches!(format, Fp8Format::E4M3)) {
        fix_e4m3_nan::<V>(values)
    } else {
        values
    }
}

/// Narrows `f32` values whose low 16 bits are zero to `bf16` by keeping the high 16 bits of each
/// lane, avoiding software round-to-nearest-even and NaN-quietening sequences on targets without
/// native `f32 -> bf16` conversion.
///
/// Assumes every lane of `values` is already exact in `bf16` (low 16 bits zero, and any NaN
/// already quieted) and the target supports `f32`↔`u32` and `u16`↔`bf16` bitcasts.
#[cube]
fn f32_exact_to_bf16<N: Size>(values: Vector<f32, N>) -> Vector<bf16, N> {
    let bits = Vector::<u32, N>::reinterpret(values);
    let high = Vector::<u16, N>::cast_from(bits >> Vector::new(u16::BITS));
    Vector::<bf16, N>::reinterpret(high)
}

#[cube]
fn fix_e4m3_nan<V: Size>(values: Vector<f16, V>) -> Vector<f16, V> {
    let max_finite = Vector::new(f16::new(comptime!(Fp8Format::E4M3.max_value() as f64)));
    let nan = Vector::<f16, V>::new(f16::reinterpret(u16::new(F16_NAN_BITS as i64)));
    select_many(values.abs().greater_than(&max_finite), nan, values)
}

/// The four `format` codes of each word of `words`, lowest byte first, placed as `f16` each
/// [`fp8_f16_lift`] short of its value, exactly: what a caller that multiplies the values by a
/// factor anyway, a block scale, takes, multiplying the lift into that factor once rather than
/// paying a multiply a value.
///
/// A code's magnitude, its exponent and mantissa together, is already an `f16`'s in order, so it
/// lands by one mask and one shift onto the `f16`'s exponent and mantissa, and its sign by
/// another onto the sign bit. The exponent field is the code's own, so what it lands on is the
/// value short by the bias gap and exactly that, and a code of exponent zero is an `f16`
/// subnormal, which is the format's own subnormal arm with no select. A word's codes `j` and
/// `j + 2` sit sixteen bits apart, so a word is two pairs, each pair costing what one code does.
///
/// An `e4m3` NaN code (magnitude all ones) has no counterpart at this placement and reads as a
/// finite value; a quantizer writes one only for a NaN input. `e5m2`'s infinities and NaNs land
/// on the `f16`'s own.
///
/// # Assumptions
///
/// - `fp8_places_on_f16(format)` holds (`E4M3` or `E5M2`).
/// - `V::value() == 4 * W::value()`.
/// - Target `f16` arithmetic preserves `f16` subnormals (down to `2^-17` for `e4m3`, `2^-16` for
///   `e5m2`).
#[cube]
pub fn fp8_words_to_f16_placed<W: Size, V: Size>(
    words: Vector<u32, W>,
    #[comptime] format: Fp8Format,
) -> Vector<f16, V> {
    comptime!(assert!(
        fp8_places_on_f16(format),
        "fp8_words_to_f16_placed: a {format:?} code does not place on an f16"
    ));
    let lanes = V::value();
    let word_count = W::value();
    comptime!(assert_eq!(
        lanes,
        LANES_PER_WORD * word_count,
        "fp8_words_to_f16_placed: expected {} lanes for {} words, got {}",
        LANES_PER_WORD * word_count,
        word_count,
        lanes
    ));
    let magnitude_shift = comptime![F16_MANTISSA_BITS - format.mantissa_bits()];
    let sign_shift = comptime![u16::BITS - u8::BITS];
    let mut values = Vector::<f16, V>::empty();
    #[unroll]
    for w in 0..W::value() {
        let word = words.extract(w);
        #[unroll]
        for j in 0..2usize {
            let codes = word >> comptime![8 * j as u32];
            let bits = ((codes & FP8_PAIR_MAGNITUDE_MASK) << magnitude_shift)
                | ((codes & FP8_PAIR_SIGN_MASK) << sign_shift);
            let pair = Vector::<f16, Const<2>>::reinterpret(bits);
            values.insert(4 * w + j, pair.extract(0usize));
            values.insert(4 * w + j + 2, pair.extract(1usize));
        }
    }
    values
}

/// Round to nearest even; overflow and infinities saturate to the largest finite value, as the host
/// codecs do.
#[cube]
pub fn f32_to_fp8_bits<N: Size>(
    value: Vector<f32, N>,
    #[comptime] format: Fp8Format,
) -> Vector<u32, N> {
    let mantissa_bits = format.mantissa_bits();
    let mantissa_shift = comptime![F32_MANTISSA_BITS - mantissa_bits];
    let rebias = comptime![format.bias().wrapping_sub(F32_EXPONENT_BIAS)];
    let half_ulp = 1u32 << (mantissa_shift - 1);
    let subnormal_scale = 1.0 / format.subnormal_step();
    let min_normal = format.min_normal();
    let max_value = format.max_value();
    let max_code = format.max_code();
    let nan_code = format.nan_code();

    let bits = Vector::<u32, N>::reinterpret(value);
    let sign = (bits >> Vector::new(SIGN_SHIFT)) & Vector::new(FP8_SIGN_BIT);
    let magnitude_bits = bits & Vector::new(F32_MAGNITUDE_MASK);
    let magnitude = Vector::<f32, N>::reinterpret(magnitude_bits);

    // Rounding by hand: the usual magic-number trick does not survive fast-math reassociation.
    // `steps` overflows for normal magnitudes, which only feeds the lane the select below
    // discards; no backend traps on a float-to-int overflow.
    let steps = magnitude * Vector::new(subnormal_scale);
    let truncated = Vector::<u32, N>::cast_from(steps);
    let fraction = steps - Vector::<f32, N>::cast_from(truncated);
    let above_half = fraction.greater_than(&Vector::new(0.5f32));
    let tie_to_odd = fraction
        .equal(&Vector::new(0.5f32))
        .vec_and((truncated & Vector::new(1u32)).equal(&Vector::new(1u32)));
    let round_up = Vector::<u32, N>::cast_from(above_half.or(tie_to_odd));
    let subnormal = truncated + round_up;

    let exponent = (magnitude_bits >> Vector::new(F32_MANTISSA_BITS)) + Vector::new(rebias);
    let mantissa = magnitude_bits & Vector::new(F32_MANTISSA_MASK);
    let lsb = (mantissa >> Vector::new(mantissa_shift)) & Vector::new(1u32);
    let rounded =
        ((exponent << Vector::new(F32_MANTISSA_BITS)) | mantissa) + Vector::new(half_ulp - 1) + lsb;
    let normal = rounded >> Vector::new(mantissa_shift);

    let code = select_many(
        magnitude.less_than(&Vector::new(min_normal)),
        subnormal,
        normal,
    );
    let code = select_many(
        magnitude.greater_than(&Vector::new(max_value)),
        Vector::new(max_code),
        code,
    );
    let code = select_many(
        magnitude_bits.greater_than(&Vector::new(F32_INFINITY_BITS)),
        Vector::new(nan_code),
        code,
    );

    code | sign
}

/// Decode `ue8m0` codes: a bare exponent, so the code *is* the f32 exponent field.
///
/// Kept apart from [`fp8_bits_to_f32()`] rather than folded into it. That one splits a byte into
/// sign, exponent and mantissa; `ue8m0` has only the exponent, spends the top bit on it, and puts
/// its bottom code where the other formats put zero. Threading those three differences through the
/// generic body would put a branch on every line of a function two working formats depend on.
///
/// Bits above the low byte are ignored.
#[cube]
pub fn ue8m0_bits_to_f32<N: Size>(bits: Vector<u32, N>) -> Vector<f32, N> {
    let code = bits & Vector::new(0xFFu32);

    // Codes 1..=254 are exactly f32's own exponent field, so shifting into place is the decode.
    let shifted = code << Vector::new(F32_MANTISSA_BITS);

    // The all-ones code is the format's NaN, and shifting it lands one mantissa bit short, on
    // f32's infinity. Corrected here on the bit pattern rather than by selecting an `f32::NAN`
    // afterwards: WGSL has no NaN literal to lower that constant to, so a float-domain select
    // produces a shader that does not compile. `fp8_bits_to_f32` reaches its NaN the same way.
    let quiet_bit = Vector::new(1u32 << (F32_MANTISSA_BITS - 1));
    let is_nan = code.equal(&Vector::new(comptime![Fp8Format::UE8M0.nan_code()]));
    let word = select_many(is_nan, shifted | quiet_bit, shifted);

    // Code 0 is 2^-127, which is subnormal in f32 — the shift would land on zero instead.
    let min = comptime![Fp8Format::UE8M0.min_normal()];
    select_many(
        code.equal(&Vector::new(0u32)),
        Vector::new(min),
        Vector::<f32, N>::reinterpret(word),
    )
}

/// Encode to `ue8m0`, rounding **up** to the next power of two and saturating at both ends.
///
/// Up, not to nearest, and that is the host codec's rule rather than a choice made here: a value
/// between two powers of two takes the one above. It suits what the format is for — a `ue8m0` is a
/// quantization scale, and a scale rounded down puts every value at the block maximum outside the
/// quantization range — but the reason to match it is that a tensor quantized on one backend has
/// to reconstruct the same on another.
#[cube]
pub fn f32_to_ue8m0_bits<N: Size>(value: Vector<f32, N>) -> Vector<u32, N> {
    let min = comptime![Fp8Format::UE8M0.min_normal()];
    let max = comptime![Fp8Format::UE8M0.max_value()];
    let max_code = comptime![Fp8Format::UE8M0.max_code()];

    // Rounding up on the bit pattern: biasing by one ulp-below then clearing the mantissa carries
    // into the exponent exactly when the mantissa was non-zero.
    let bits = Vector::<u32, N>::reinterpret(value);
    let carried = (bits + Vector::new(F32_MANTISSA_MASK)) & Vector::new(!F32_MANTISSA_MASK);
    let code = carried >> Vector::new(F32_MANTISSA_BITS);

    // Both ends saturate. The bottom catches zero too, which has no `ue8m0` code and which a
    // fully-zero block calibrates to; the reconstruction is zero at any scale, so the clamp costs
    // nothing. A NaN clears neither comparison and falls through to the NaN code.
    let code = select_many(value.less_equal(&Vector::new(min)), Vector::new(0u32), code);
    let code = select_many(
        value.greater_equal(&Vector::new(max)),
        Vector::new(max_code),
        code,
    );
    select_many(
        value.not_equal(&value),
        Vector::new(comptime![Fp8Format::UE8M0.nan_code()]),
        code,
    )
}

/// How a backend without a native fp8 type holds the bytes of an fp8 vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Fp8Container {
    /// One 8-bit integer per lane.
    #[default]
    Bytes,
    /// Four lanes per `u32`, lane 0 in the low byte, for backends with no 8-bit type at all.
    /// fp8 vectors must then be a multiple of four lanes wide.
    Words,
}

pub type LowerMinifloatCastPass = MatchRewritePass<LowerMinifloatCast>;

/// Lowers every cast from or to an fp8 format the backend does not convert natively onto the
/// software polyfill: through `f16` placement when `half` is set and the format places on `f16`,
/// and through `f32` otherwise.
///
/// # Assumptions
///
/// - When `half` is `true`, the target supports native `f16` arithmetic, comparisons, selects, and
///   `u16`/`u32`↔`f16`, `u32`↔`f32`, and `u16`↔`bf16` bitcasts, preserves `f16` subnormals across
///   arithmetic and widening to wider floats (`f32`, `f64`, `tf32`) (no `f16` FTZ/DAZ; `e4m3`
///   subnormals place as `f16` subnormals down to `2^-17` before the lift multiply, and `e5m2`
///   subnormals widen directly), and quiets `f16` signaling NaNs on `f16 -> f32` widening when
///   quiet `bf16` NaNs are required.
/// - When `container` is [`Fp8Container::Words`], fp8 vectors have a lane count divisible by 4.
///
/// # Guarantees
///
/// - Every emulated `e4m3` and `e5m2` code decodes bit-exact to IEEE `f16` / `bf16` / `f32`,
///   preserving `±0.0`, subnormals, `±Inf` (`e5m2`), and NaN.
#[derive(new, Clone, Copy, Debug, Default, NamedRewrite)]
pub struct LowerMinifloatCast {
    native: EnumSet<Fp8Format>,
    half: bool,
    container: Fp8Container,
}

impl LowerMinifloatCast {
    fn emulated(&self, ctx: &Context, value: impl Typed) -> Option<Fp8Format> {
        Fp8Format::of_type(ctx, value.scalar_ty(ctx))
            .filter(|format| !self.native.contains(*format))
    }
}

impl MatchRewrite for LowerMinifloatCast {
    fn r#match(&mut self, ctx: &Context, op: Ptr<Operation>) -> bool {
        if !op.is_op::<CastOp>(ctx) {
            return false;
        }
        self.emulated(ctx, op.operand(ctx, 0)).is_some()
            || self.emulated(ctx, op.result(ctx)).is_some()
    }

    fn rewrite(
        &mut self,
        ctx: &mut Context,
        rewriter: &mut MatchRewriter,
        op: Ptr<Operation>,
    ) -> Result<()> {
        let scope = Scope::from_context_and_inserter(ctx, rewriter);
        let input = op.operand(ctx, 0);
        let result_ty = op.result(ctx).get_type(ctx);
        let lanes = input.vector_size(ctx);
        debug_assert_eq!(
            lanes,
            result_ty.vector_size(ctx),
            "A cast keeps its vectorization, so one `N` describes both sides"
        );
        scope.register_size::<N>(lanes);

        // Bool sources and targets go through the `f32` cast the backends already lower.
        let mut value = input;
        if let Some(format) = self.emulated(ctx, input) {
            value = self.decode(&scope, value, format, result_ty);
        }
        let value = match self.emulated(ctx, result_ty) {
            Some(format) => self.encode(&scope, value, format, result_ty),
            None => cast_value(&scope, value, result_ty),
        };
        rewriter.replace_operation_with_values(ctx, op, vec![value]);
        Ok(())
    }
}

impl LowerMinifloatCast {
    /// Decodes an emulated `format` input `value` to `f16` or `bf16` (when `half` is set, `format`
    /// places on `f16`, and `result_ty` is a float) or `f32`. Assumes size `N` is registered on
    /// `scope` to `value`'s lane count.
    fn decode(
        &self,
        scope: &Scope,
        value: Value,
        format: Fp8Format,
        result_ty: TypeHandle,
    ) -> Value {
        let result_scalar = result_ty.scalar_ty(scope.ctx());
        if self.half && fp8_places_on_f16(format) && result_scalar.is_float(scope.ctx()) {
            return self.decode_via_f16(scope, value, format, result_scalar);
        }
        let bits = self.byte_lanes(scope, value);
        match format {
            Fp8Format::UE8M0 => ue8m0_bits_to_f32::expand::<N>(scope, bits.into()),
            _ => fp8_bits_to_f32::expand::<N>(scope, bits.into(), format),
        }
        .read_value(scope)
    }

    /// Decodes an emulated `format` input `value` through `f16` placement, narrowing directly to
    /// `bf16` when `result_scalar` is `bf16` and returning `f16` otherwise.
    ///
    /// Assumes [`LowerMinifloatCast`]'s `half == true` assumptions, `fp8_places_on_f16(format)`,
    /// and that size `N` is registered on `scope` to `value`'s lane count.
    fn decode_via_f16(
        &self,
        scope: &Scope,
        value: Value,
        format: Fp8Format,
        result_scalar: TypeHandle,
    ) -> Value {
        let f16_value = self.decode_to_f16(scope, value, format);
        if !result_scalar.is_bfloat16(scope.ctx()) {
            return f16_value;
        }
        let f32_value = cast_value(scope, f16_value, Vector::<f32, N>::__expand_as_type(scope));
        f32_exact_to_bf16::expand::<N>(scope, f32_value.into()).read_value(scope)
    }

    /// Decodes an emulated `format` input `value` into `Vector<f16, N>`, operating four codes per
    /// word when `N` is word-aligned and lane by lane otherwise.
    ///
    /// Assumes [`LowerMinifloatCast`]'s `half == true` assumptions, `fp8_places_on_f16(format)`,
    /// and that size `N` is registered on `scope` to `value`'s lane count.
    fn decode_to_f16(&self, scope: &Scope, value: Value, format: Fp8Format) -> Value {
        if N::__expand_value(scope).is_multiple_of(LANES_PER_WORD) {
            let words = reinterpret_value(scope, value, words_type(scope));
            return fp8_words_to_f16_exact::expand::<W, N>(scope, words.into(), format)
                .read_value(scope);
        }
        let bits = self.byte_lanes(scope, value);
        fp8_bytes_to_f16_exact::expand::<N>(scope, bits.into(), format).read_value(scope)
    }

    /// Reinterprets or unpacks `value` into `N` `u32` lanes, each holding one fp8 code in its low
    /// byte. Assumes size `N` is registered on `scope`.
    fn byte_lanes(&self, scope: &Scope, value: Value) -> Value {
        match self.container {
            Fp8Container::Bytes => cast_value(
                scope,
                reinterpret_value(scope, value, Vector::<u8, N>::__expand_as_type(scope)),
                Vector::<u32, N>::__expand_as_type(scope),
            ),
            Fp8Container::Words => unpack_words::expand::<N, W>(
                scope,
                reinterpret_value(scope, value, words_type(scope)).into(),
            )
            .read_value(scope),
        }
    }

    fn encode(
        &self,
        scope: &Scope,
        value: Value,
        format: Fp8Format,
        result_ty: TypeHandle,
    ) -> Value {
        let value = cast_value(scope, value, Vector::<f32, N>::__expand_as_type(scope));
        let bits = match format {
            Fp8Format::UE8M0 => f32_to_ue8m0_bits::expand::<N>(scope, value.into()),
            _ => f32_to_fp8_bits::expand::<N>(scope, value.into(), format),
        }
        .read_value(scope);
        let container = match self.container {
            Fp8Container::Bytes => {
                cast_value(scope, bits, Vector::<u8, N>::__expand_as_type(scope))
            }
            Fp8Container::Words => {
                register_words_size(scope);
                pack_words::expand::<N, W>(scope, bits.into()).read_value(scope)
            }
        };
        reinterpret_value(scope, container, result_ty)
    }
}

pub type LowerMinifloatComparePass = MatchRewritePass<LowerMinifloatCompare>;

/// Lowers fp8 equality onto the lanes' bit patterns.
///
/// No backend compares fp8 as a float. `VK_EXT_shader_float8` allows conversion, cooperative
/// matrix multiply, and the operations that only move bits around, so a float comparison is out
/// even where fp8 is native; without it fp8 is an integer, which a float comparison cannot read
/// either. Comparing the bits is what a CUDA kernel already gets, where fp8 is the raw
/// `__nv_fp8_storage_t` byte and `__nv_fp8_e4m3` declares no comparison operators at all.
///
/// Bit equality parts from float equality in exactly two places: `0.0` and `-0.0` are equal as
/// floats and different as bits, and a NaN equals itself here where a float NaN does not. Scale
/// factors, where fp8 sees most of its use, are non-negative and never NaN, so neither case
/// reaches them.
#[derive(new, Clone, Copy, Debug, Default, NamedRewrite)]
pub struct LowerMinifloatCompare {
    container: Fp8Container,
}

impl MatchRewrite for LowerMinifloatCompare {
    fn r#match(&mut self, ctx: &Context, op: Ptr<Operation>) -> bool {
        if !op.is_op::<FEqualOp>(ctx) && !op.is_op::<FNotEqualOp>(ctx) {
            return false;
        }
        Fp8Format::of_type(ctx, op.operand(ctx, 0).scalar_ty(ctx)).is_some()
    }

    fn rewrite(
        &mut self,
        ctx: &mut Context,
        rewriter: &mut MatchRewriter,
        op: Ptr<Operation>,
    ) -> Result<()> {
        let equal = op.is_op::<FEqualOp>(ctx);
        let scope = Scope::from_context_and_inserter(ctx, rewriter);
        let lhs = op.operand(scope.ctx(), 0);
        let rhs = op.operand(scope.ctx(), 1);
        scope.register_size::<N>(lhs.vector_size(scope.ctx()));

        let lhs = self.lanes(&scope, lhs);
        let rhs = self.lanes(&scope, rhs);
        let value = match self.container {
            Fp8Container::Bytes => compare_lanes::<u8>(&scope, equal, lhs, rhs),
            Fp8Container::Words => compare_lanes::<u32>(&scope, equal, lhs, rhs),
        };
        rewriter.replace_operation_with_values(ctx, op, vec![value]);
        Ok(())
    }
}

impl LowerMinifloatCompare {
    /// One lane per lane, in whichever integer the container leaves them addressable in. Packed
    /// lanes have to come apart first: comparing the words would answer once for four lanes.
    fn lanes(&self, scope: &Scope, value: Value) -> Value {
        match self.container {
            Fp8Container::Bytes => {
                reinterpret_value(scope, value, Vector::<u8, N>::__expand_as_type(scope))
            }
            Fp8Container::Words => {
                let words = reinterpret_value(scope, value, words_type(scope));
                unpack_words::expand::<N, W>(scope, words.into()).read_value(scope)
            }
        }
    }
}

fn compare_lanes<T: Int>(scope: &Scope, equal: bool, lhs: Value, rhs: Value) -> Value {
    match equal {
        true => bits_equal::expand::<T>(scope, lhs.into(), rhs.into()).read_value(scope),
        false => bits_not_equal::expand::<T>(scope, lhs.into(), rhs.into()).read_value(scope),
    }
}

#[cube]
fn bits_equal<T: Int>(lhs: Vector<T, N>, rhs: Vector<T, N>) -> Vector<bool, N> {
    lhs.equal(&rhs)
}

#[cube]
fn bits_not_equal<T: Int>(lhs: Vector<T, N>, rhs: Vector<T, N>) -> Vector<bool, N> {
    lhs.not_equal(&rhs)
}

define_size!(W);

const LANES_PER_WORD: usize = (u32::BITS / u8::BITS) as usize;

/// Registers `W`, the word count of an `N`-lane fp8 vector, so that `Vector<u32, W>` names the
/// words those lanes are packed into.
fn register_words_size(scope: &Scope) {
    let lanes = N::__expand_value(scope);
    assert!(
        lanes.is_multiple_of(LANES_PER_WORD),
        "fp8 is packed four lanes to a u32 on this backend: vectors of {lanes} lanes are not \
         supported, use a vector size that is a multiple of {LANES_PER_WORD}"
    );
    scope.register_size::<W>(lanes / LANES_PER_WORD);
}

/// [`register_words_size`], then the word type itself.
fn words_type(scope: &Scope) -> TypeHandle {
    register_words_size(scope);
    Vector::<u32, W>::__expand_as_type(scope)
}

#[cube]
fn unpack_words<N: Size, W: Size>(words: Vector<u32, W>) -> Vector<u32, N> {
    let mut lanes = Vector::<u32, N>::empty();
    #[unroll]
    for lane in 0..N::value() {
        let word = words.extract(lane / LANES_PER_WORD);
        let shift = comptime![(lane % LANES_PER_WORD) as u32 * u8::BITS];
        lanes.insert(lane, (word >> shift) & 0xFF);
    }
    lanes
}

#[cube]
fn pack_words<N: Size, W: Size>(lanes: Vector<u32, N>) -> Vector<u32, W> {
    let mut words = Vector::<u32, W>::empty();
    #[unroll]
    for index in 0..W::value() {
        let mut word = 0u32;
        #[unroll]
        for offset in 0..LANES_PER_WORD {
            let shift = comptime![offset as u32 * u8::BITS];
            word |= (lanes.extract(index * LANES_PER_WORD + offset) & 0xFF) << shift;
        }
        words.insert(index, word);
    }
    words
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;
    use cubecl_ir::{
        AddressType,
        dialect::{
            bitwise::ShiftRightOp,
            general::{PoisonOp, ReinterpretCastOp},
            vector::VectorBroadcastOp,
        },
        interfaces::ConstantAttr,
        settings::{Dim3, ExecutionMode, KernelSettings},
        types::{
            VectorType,
            scalar::{BFloat16Type, Float8E4M3Type, Float8E5M2Type, Float16Type},
        },
    };
    use pliron::{
        attribute::attr_cast,
        builtin::{op_interfaces::OneResultInterface, ops::ConstantOp},
        linked_list::ContainsLinkedList,
        pass::{AnalysisManager, Pass},
    };

    #[derive(Clone, Copy)]
    enum TargetFloat {
        F16,
        Bf16,
    }

    fn lower_fp8_cast(
        half: bool,
        format: Fp8Format,
        target: TargetFloat,
        lanes: usize,
    ) -> (Scope, Vec<Ptr<Operation>>) {
        let scope = Scope::root(KernelSettings::new(
            Dim3::new_single(),
            ExecutionMode::Checked,
            AddressType::U32,
        ));
        let entry_func = scope.state().entry_func;
        let block = entry_func.get_entry_block(scope.ctx());
        let src_scalar: TypeHandle = match format {
            Fp8Format::E4M3 => Float8E4M3Type::get(scope.ctx()).into(),
            Fp8Format::E5M2 => Float8E5M2Type::get(scope.ctx()).into(),
            Fp8Format::UE8M0 => unreachable!("test uses only E4M3 or E5M2"),
        };
        let dst_scalar: TypeHandle = match target {
            TargetFloat::F16 => Float16Type::get(scope.ctx()).into(),
            TargetFloat::Bf16 => BFloat16Type::get(scope.ctx()).into(),
        };
        let src_ty: TypeHandle = VectorType::get(scope.ctx(), src_scalar, lanes).into();
        let dst_ty: TypeHandle = VectorType::get(scope.ctx(), dst_scalar, lanes).into();

        {
            let ctx = scope.ctx_mut();
            let input = PoisonOp::new(ctx, src_ty);
            input.get_operation().insert_at_back(block, ctx);
            let cast = CastOp::new(ctx, dst_ty, input.get_result(ctx));
            cast.get_operation().insert_at_back(block, ctx);

            let mut pass = LowerMinifloatCastPass::new(LowerMinifloatCast::new(
                EnumSet::empty(),
                half,
                Fp8Container::Bytes,
            ));
            let mut analyses = AnalysisManager::default();
            pass.run(entry_func.get_operation(), ctx, &mut analyses)
                .unwrap();
        }

        let ops = block.deref(scope.ctx()).iter(scope.ctx()).collect();
        (scope, ops)
    }

    fn has_cast(
        ctx: &Context,
        ops: &[Ptr<Operation>],
        src_matches: impl Fn(TypeHandle) -> bool,
        dst_matches: impl Fn(TypeHandle) -> bool,
    ) -> bool {
        ops.iter().any(|&op| {
            op.is_op::<CastOp>(ctx)
                && src_matches(op.operand(ctx, 0).scalar_ty(ctx))
                && dst_matches(op.result(ctx).scalar_ty(ctx))
        })
    }

    fn is_uint_of_bits(ctx: &Context, ty: TypeHandle, bits: usize) -> bool {
        ty.is_unsigned_int(ctx) && ty.size_bits(ctx) == bits
    }

    fn has_fp8_reinterpret_to_uint(ctx: &Context, ops: &[Ptr<Operation>], bits: usize) -> bool {
        ops.iter().any(|&op| {
            op.is_op::<ReinterpretCastOp>(ctx)
                && Fp8Format::of_type(ctx, op.operand(ctx, 0).scalar_ty(ctx)).is_some()
                && is_uint_of_bits(ctx, op.result(ctx).scalar_ty(ctx), bits)
        })
    }

    fn shift_const_is(ctx: &Context, value: Value, expected: u64) -> bool {
        let value = match value
            .defining_op()
            .and_then(|def| def.as_op::<VectorBroadcastOp>(ctx))
        {
            Some(broadcast) => broadcast.input(ctx),
            None => value,
        };
        let Some(const_op) = value
            .defining_op()
            .and_then(|def| def.as_op::<ConstantOp>(ctx))
        else {
            return false;
        };
        let Some(attr) = const_op.get_attr_builtin_constant_value(ctx) else {
            return false;
        };
        attr_cast::<dyn ConstantAttr>(&**attr)
            .and_then(|c| c.as_int(ctx))
            .is_some_and(|int| int.to_u64() == expected)
    }

    fn has_bf16_bitcast_narrow(ctx: &Context, ops: &[Ptr<Operation>]) -> bool {
        ops.iter().any(|&op| {
            if !op.is_op::<ReinterpretCastOp>(ctx)
                || !op.result(ctx).scalar_ty(ctx).is_bfloat16(ctx)
                || !is_uint_of_bits(ctx, op.operand(ctx, 0).scalar_ty(ctx), 16)
            {
                return false;
            }
            let Some(narrow_cast) = op.operand(ctx, 0).defining_op() else {
                return false;
            };
            if !narrow_cast.is_op::<CastOp>(ctx)
                || !is_uint_of_bits(ctx, narrow_cast.operand(ctx, 0).scalar_ty(ctx), 32)
                || !is_uint_of_bits(ctx, narrow_cast.result(ctx).scalar_ty(ctx), 16)
            {
                return false;
            }
            let Some(shift) = narrow_cast.operand(ctx, 0).defining_op() else {
                return false;
            };
            if !shift.is_op::<ShiftRightOp>(ctx)
                || !shift_const_is(ctx, shift.operand(ctx, 1), u64::from(u16::BITS))
            {
                return false;
            }
            let Some(f32_bits) = shift.operand(ctx, 0).defining_op() else {
                return false;
            };
            f32_bits.is_op::<ReinterpretCastOp>(ctx)
                && f32_bits.operand(ctx, 0).scalar_ty(ctx).is_float32(ctx)
                && is_uint_of_bits(ctx, f32_bits.result(ctx).scalar_ty(ctx), 32)
        })
    }

    #[test]
    fn half_word_aligned_e4m3_to_bf16_lowers_via_f16_and_exact_bitcast() {
        let (scope, ops) = lower_fp8_cast(true, Fp8Format::E4M3, TargetFloat::Bf16, 4);
        let ctx = scope.ctx();

        assert!(has_fp8_reinterpret_to_uint(ctx, &ops, 32));
        assert!(!has_fp8_reinterpret_to_uint(ctx, &ops, 8));
        assert!(has_cast(
            ctx,
            &ops,
            |ty| ty.is_float16(ctx),
            |ty| ty.is_float32(ctx),
        ));
        assert!(has_bf16_bitcast_narrow(ctx, &ops));
        assert!(!has_cast(
            ctx,
            &ops,
            |ty| ty.is_float32(ctx),
            |ty| ty.is_bfloat16(ctx),
        ));
    }

    #[test]
    fn half_non_word_aligned_e5m2_to_bf16_lowers_via_f16_and_exact_bitcast() {
        let (scope, ops) = lower_fp8_cast(true, Fp8Format::E5M2, TargetFloat::Bf16, 2);
        let ctx = scope.ctx();

        assert!(has_fp8_reinterpret_to_uint(ctx, &ops, 8));
        assert!(!has_fp8_reinterpret_to_uint(ctx, &ops, 32));
        assert!(has_cast(
            ctx,
            &ops,
            |ty| ty.is_float16(ctx),
            |ty| ty.is_float32(ctx),
        ));
        assert!(has_bf16_bitcast_narrow(ctx, &ops));
        assert!(!has_cast(
            ctx,
            &ops,
            |ty| ty.is_float32(ctx),
            |ty| ty.is_bfloat16(ctx),
        ));
    }

    #[test]
    fn half_e4m3_to_f16_returns_f16_without_widening_to_f32() {
        let (scope, ops) = lower_fp8_cast(true, Fp8Format::E4M3, TargetFloat::F16, 4);
        let ctx = scope.ctx();

        let produces_f16 = ops.iter().any(|&op| {
            op.deref(ctx)
                .results()
                .any(|res| res.scalar_ty(ctx).is_float16(ctx))
        });
        let produces_f32 = ops.iter().any(|&op| {
            op.deref(ctx)
                .results()
                .any(|res| res.scalar_ty(ctx).is_float32(ctx))
        });
        let remains_e4m3_cast = ops.iter().any(|&op| {
            op.is_op::<CastOp>(ctx)
                && Fp8Format::of_type(ctx, op.operand(ctx, 0).scalar_ty(ctx)).is_some()
        });

        assert!(produces_f16);
        assert!(!produces_f32);
        assert!(!remains_e4m3_cast);
    }

    #[test]
    fn non_half_e4m3_to_bf16_falls_back_to_f32_decode_and_cast() {
        let (scope, ops) = lower_fp8_cast(false, Fp8Format::E4M3, TargetFloat::Bf16, 4);
        let ctx = scope.ctx();

        assert!(has_cast(
            ctx,
            &ops,
            |ty| ty.is_float32(ctx),
            |ty| ty.is_bfloat16(ctx),
        ));
        assert!(!has_cast(
            ctx,
            &ops,
            |ty| ty.is_float16(ctx),
            |ty| ty.is_float32(ctx),
        ));
        assert!(!has_bf16_bitcast_narrow(ctx, &ops));
    }
}
