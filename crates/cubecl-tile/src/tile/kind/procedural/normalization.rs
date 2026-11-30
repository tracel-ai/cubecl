//! The divisor of a normalized separable factor run: which taps it sums, and its zero guard.

use cubecl::prelude::*;

use crate::Space;

/// What a normalized factor run sums and divides by, over the complete runs of `over`.
#[derive(Clone, PartialEq, Debug)]
pub struct Normalization {
    pub taps: TapSupport,
    pub guard: DivGuard,
    pub over: Space,
}

impl Normalization {
    pub fn new(taps: TapSupport, guard: DivGuard, over: Space) -> Self {
        Normalization { taps, guard, over }
    }
}

/// How division handles a denominator too small to divide by. The default maps it to zero.
///
/// Two guards are equal where their thresholds have the same bits, so a guard is a comptime value
/// a kernel is keyed by: `0.0` and `-0.0` are distinct guards.
#[derive(Clone, Copy, Debug, Default)]
pub struct DivGuard {
    pub epsilon: f32,
    pub fallback: f32,
}

impl DivGuard {
    /// Falls back to `fallback` where the denominator's magnitude is at most `epsilon`.
    pub fn new(epsilon: f32, fallback: f32) -> Self {
        assert!(
            epsilon.is_finite() && epsilon >= 0.0,
            "DivGuard: epsilon must be finite and non-negative"
        );
        assert!(fallback.is_finite(), "DivGuard: fallback must be finite");
        DivGuard { epsilon, fallback }
    }
}

impl PartialEq for DivGuard {
    fn eq(&self, other: &Self) -> bool {
        self.bits() == other.bits()
    }
}

impl Eq for DivGuard {}

impl core::hash::Hash for DivGuard {
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        self.bits().hash(state);
    }
}

impl DivGuard {
    /// The bits of the epsilon and the fallback, which equality and hashing compare.
    fn bits(&self) -> (u32, u32) {
        (self.epsilon.to_bits(), self.fallback.to_bits())
    }
}

/// Which taps contribute to the sum of a normalized separable filter factor.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum TapSupport {
    /// Sum only taps whose projected input sample is in bounds.
    /// The contraction must read the source window in place; a shared-memory stage is rejected.
    #[default]
    InBounds,
    /// Sum the filter's whole support, preserving the fade of zero padding at an edge.
    Whole,
}

/// The reciprocal of `d` where its magnitude exceeds the guard's epsilon, keeping its sign; the
/// guard's fallback otherwise, a NaN `d` among them.
#[cube(harness)]
pub fn guarded_recip<E: Numeric>(d: E, #[comptime] guard: DivGuard) -> E {
    let epsilon = E::cast_from(guard.epsilon);
    let fallback = E::cast_from(guard.fallback);
    let valid = d.abs() > epsilon;
    let safe = select(valid, d, E::from_int(1));
    select(valid, E::from_int(1) / safe, fallback)
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    const EPSILON: f32 = 1.0e-3;
    const GUARD: DivGuard = DivGuard {
        epsilon: EPSILON,
        fallback: 7.0,
    };

    #[test]
    fn a_denominator_beyond_epsilon_takes_its_reciprocal() {
        assert_eq!(guarded_recip::harness::<TestRuntime, f32>(4.0, GUARD), 0.25);
    }

    #[test]
    fn a_negative_denominator_keeps_its_sign() {
        assert_eq!(
            guarded_recip::harness::<TestRuntime, f32>(-4.0, GUARD),
            -0.25
        );
    }

    #[test]
    fn a_denominator_within_epsilon_takes_the_fallback() {
        assert_eq!(guarded_recip::harness::<TestRuntime, f32>(0.0, GUARD), 7.0);
        assert_eq!(
            guarded_recip::harness::<TestRuntime, f32>(-1.0e-4, GUARD),
            7.0
        );
    }

    #[test]
    fn a_denominator_at_epsilon_takes_the_fallback() {
        assert_eq!(
            guarded_recip::harness::<TestRuntime, f32>(EPSILON, GUARD),
            7.0
        );
    }

    #[test]
    fn a_nan_denominator_takes_the_fallback() {
        assert_eq!(
            guarded_recip::harness::<TestRuntime, f32>(f32::NAN, GUARD),
            7.0
        );
    }

    #[test]
    fn division_guard_accepts_finite_non_negative_thresholds() {
        DivGuard::new(0.0, 0.0);
        DivGuard::new(1.0e-7, -1.0);
    }

    #[test]
    fn division_guard_rejects_invalid_thresholds() {
        for epsilon in [-1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(
                std::panic::catch_unwind(|| DivGuard::new(epsilon, 0.0)).is_err(),
                "epsilon {epsilon:?} should be rejected"
            );
        }
        for fallback in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(
                std::panic::catch_unwind(|| DivGuard::new(1.0e-7, fallback)).is_err(),
                "fallback {fallback:?} should be rejected"
            );
        }
    }
}
