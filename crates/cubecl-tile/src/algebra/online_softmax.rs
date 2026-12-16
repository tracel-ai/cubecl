//! Online softmax `(max, sum)` carrier ([`OnlineSoftmaxCarrier`]) under `Monoid::Sum`.

use cubecl::prelude::*;

use super::carrier::{Carrier, max_keeping_nan};
use super::monoid::Monoid;
use super::unit_share::UnitShare;

/// Running `(max, sum)` state for single-pass online softmax and log-sum-exp reductions, where
/// `sum = Σ exp(x_i - max)`.
///
/// # Assumptions
///
/// Combined only under `Monoid::Sum`; other monoids are refused at expansion.
///
/// # Guarantees
///
/// Combining two states rescales both sums to `max(lhs.max, rhs.max)` associatively, with
/// `(-inf, 0)` as the identity.
#[derive(CubeType, CubeTypeMut, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct OnlineSoftmaxCarrier<E: Float> {
    pub max: E,
    pub sum: E,
}

#[cube]
impl<E: Float> OnlineSoftmaxCarrier<E> {
    /// A single score `value` lifted into a one-element online softmax state.
    pub fn single(value: E) -> OnlineSoftmaxCarrier<E> {
        OnlineSoftmaxCarrier::<E> {
            max: value,
            sum: E::new(1.0),
        }
    }

    /// Log-sum-exp `max + ln(sum)` for this state.
    pub fn logsumexp(self) -> E {
        self.max + self.sum.ln()
    }
}

#[cube]
impl<E: Float> Carrier for OnlineSoftmaxCarrier<E> {
    fn combine(lhs: Self, rhs: Self, #[comptime] monoid: Monoid) -> Self {
        sum_only(monoid);
        combine_softmax::<E>(lhs, rhs)
    }

    fn identity(#[comptime] monoid: Monoid) -> Self {
        sum_only(monoid);
        OnlineSoftmaxCarrier::<E> {
            max: E::cast_from(f32::NEG_INFINITY),
            sum: E::new(0.0),
        }
    }

    fn across(value: Self, #[comptime] share: UnitShare, #[comptime] monoid: Monoid) -> Self {
        sum_only(monoid);
        match share {
            UnitShare::Repeated | UnitShare::Whole => value,
            UnitShare::Plane => across_plane_softmax::<E>(value),
            UnitShare::Group { unit_bits } => across_group_softmax::<E>(value, unit_bits),
        }
    }
}

#[cube]
fn sum_only(#[comptime] monoid: Monoid) {
    comptime!(assert!(
        monoid == Monoid::Sum,
        "OnlineSoftmaxCarrier: {monoid:?} has no meaning; combine under Monoid::Sum"
    ));
}

#[cube]
fn combine_softmax<E: Float>(
    lhs: OnlineSoftmaxCarrier<E>,
    rhs: OnlineSoftmaxCarrier<E>,
) -> OnlineSoftmaxCarrier<E> {
    let m = max_keeping_nan::<E>(lhs.max, rhs.max);
    let lhs_scale = select(
        lhs.sum > E::new(0.0),
        (lhs.max - m).exp(),
        E::new(0.0),
    );
    let rhs_scale = select(
        rhs.sum > E::new(0.0),
        (rhs.max - m).exp(),
        E::new(0.0),
    );
    OnlineSoftmaxCarrier::<E> {
        max: m,
        sum: lhs.sum * lhs_scale + rhs.sum * rhs_scale,
    }
}

#[cube]
fn across_plane_softmax<E: Float>(value: OnlineSoftmaxCarrier<E>) -> OnlineSoftmaxCarrier<E> {
    let mut total = value;
    let mut offset = 1u32;
    while offset < PLANE_DIM {
        let other = OnlineSoftmaxCarrier::<E> {
            max: plane_shuffle_xor(total.max, offset),
            sum: plane_shuffle_xor(total.sum, offset),
        };
        total = combine_softmax::<E>(total, other);
        offset *= 2;
    }
    total
}

#[cube]
fn across_group_softmax<E: Float>(
    value: OnlineSoftmaxCarrier<E>,
    #[comptime] unit_bits: usize,
) -> OnlineSoftmaxCarrier<E> {
    let mut total = value;
    #[unroll]
    for bit in 0..comptime!(usize::BITS - unit_bits.leading_zeros()) {
        if unit_bits & (1 << bit) != 0 {
            let mask = 1u32 << bit;
            let other = OnlineSoftmaxCarrier::<E> {
                max: plane_shuffle_xor(total.max, mask),
                sum: plane_shuffle_xor(total.sum, mask),
            };
            total = combine_softmax::<E>(total, other);
        }
    }
    total
}

#[cube(harness)]
fn combine_softmax_harness<E: Float>(
    lhs_max: E,
    lhs_sum: E,
    rhs_max: E,
    rhs_sum: E,
) -> (E, E) {
    let merged = combine_softmax::<E>(
        OnlineSoftmaxCarrier::<E> {
            max: lhs_max,
            sum: lhs_sum,
        },
        OnlineSoftmaxCarrier::<E> {
            max: rhs_max,
            sum: rhs_sum,
        },
    );
    (merged.max, merged.sum)
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    #[test]
    fn combine_softmax_rescales_lower_max() {
        let (max, sum) = combine_softmax_harness::harness::<TestRuntime, f32>(1.0, 2.0, 3.0, 1.0);
        let expected_sum = 2.0 * (-2.0f32).exp() + 1.0;
        assert!((max - 3.0).abs() < 1e-6);
        assert!((sum - expected_sum).abs() < 1e-5);
    }

    #[test]
    fn combine_softmax_with_identity_is_noop() {
        let (max, sum) =
            combine_softmax_harness::harness::<TestRuntime, f32>(f32::NEG_INFINITY, 0.0, 2.5, 1.5);
        assert!((max - 2.5).abs() < 1e-6);
        assert!((sum - 1.5).abs() < 1e-6);
    }
}
