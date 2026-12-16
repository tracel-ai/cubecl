//! Online parallel mean and variance carrier ([`Welford`]) using Chan's associative merge.

use cubecl::prelude::*;

use super::carrier::Carrier;
use super::monoid::Monoid;
use super::unit_share::UnitShare;

/// Running `(count, mean, m2)` state for single-pass mean and variance reductions under
/// `Monoid::Sum`, where `m2 = Σ (x_i - mean)^2`.
///
/// # Assumptions
///
/// Combined only under `Monoid::Sum`; other monoids are refused at expansion.
///
/// # Guarantees
///
/// Combining two valid states produces the exact `(count, mean, m2)` of their concatenation to
/// floating-point rounding, with `(0, 0, 0)` as the identity.
#[derive(CubeType, CubeTypeMut, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct Welford<E: Float> {
    pub count: E,
    pub mean: E,
    pub m2: E,
}

#[cube]
impl<E: Float> Welford<E> {
    /// A single sample `value` lifted into a one-element Welford state.
    pub fn single(value: E) -> Welford<E> {
        Welford::<E> {
            count: E::new(1.0),
            mean: value,
            m2: E::new(0.0),
        }
    }

    /// Population variance `m2 / count`, or `0` when `count == 0`.
    pub fn variance(self) -> E {
        select(
            self.count > E::new(0.0),
            self.m2 / self.count,
            E::new(0.0),
        )
    }
}

#[cube]
impl<E: Float> Carrier for Welford<E> {
    fn combine(lhs: Self, rhs: Self, #[comptime] monoid: Monoid) -> Self {
        sum_only(monoid);
        combine_welford::<E>(lhs, rhs)
    }

    fn identity(#[comptime] monoid: Monoid) -> Self {
        sum_only(monoid);
        Welford::<E> {
            count: E::new(0.0),
            mean: E::new(0.0),
            m2: E::new(0.0),
        }
    }

    fn across(value: Self, #[comptime] share: UnitShare, #[comptime] monoid: Monoid) -> Self {
        sum_only(monoid);
        match share {
            UnitShare::Repeated | UnitShare::Whole => value,
            UnitShare::Plane => across_plane_welford::<E>(value),
            UnitShare::Group { unit_bits } => across_group_welford::<E>(value, unit_bits),
        }
    }
}

/// Refuses non-`Sum` monoids, which have no meaning on a Welford carrier.
#[cube]
fn sum_only(#[comptime] monoid: Monoid) {
    comptime!(assert!(
        monoid == Monoid::Sum,
        "Welford: {monoid:?} has no meaning on Welford; combine under Monoid::Sum"
    ));
}

/// Chan's parallel associative merge of two Welford states.
#[cube]
fn combine_welford<E: Float>(lhs: Welford<E>, rhs: Welford<E>) -> Welford<E> {
    let total = lhs.count + rhs.count;
    let delta = rhs.mean - lhs.mean;
    let has_both = total > E::new(0.0);
    let inv_total = select(has_both, E::new(1.0) / total, E::new(0.0));
    let mean = lhs.mean + delta * (rhs.count * inv_total);
    let m2 = lhs.m2 + rhs.m2 + delta * delta * (lhs.count * rhs.count * inv_total);
    Welford::<E> {
        count: total,
        mean: select(has_both, mean, E::new(0.0)),
        m2: select(has_both, m2, E::new(0.0)),
    }
}

#[cube]
fn across_plane_welford<E: Float>(value: Welford<E>) -> Welford<E> {
    let mut total = value;
    let mut offset = 1u32;
    while offset < PLANE_DIM {
        let other = Welford::<E> {
            count: plane_shuffle_xor(total.count, offset),
            mean: plane_shuffle_xor(total.mean, offset),
            m2: plane_shuffle_xor(total.m2, offset),
        };
        total = combine_welford::<E>(total, other);
        offset *= 2;
    }
    total
}

#[cube]
fn across_group_welford<E: Float>(value: Welford<E>, #[comptime] unit_bits: usize) -> Welford<E> {
    let mut total = value;
    #[unroll]
    for bit in 0..comptime!(usize::BITS - unit_bits.leading_zeros()) {
        if unit_bits & (1 << bit) != 0 {
            let mask = 1u32 << bit;
            let other = Welford::<E> {
                count: plane_shuffle_xor(total.count, mask),
                mean: plane_shuffle_xor(total.mean, mask),
                m2: plane_shuffle_xor(total.m2, mask),
            };
            total = combine_welford::<E>(total, other);
        }
    }
    total
}

#[cube(harness)]
fn combine_welford_harness<E: Float>(
    lhs_count: E,
    lhs_mean: E,
    lhs_m2: E,
    rhs_count: E,
    rhs_mean: E,
    rhs_m2: E,
) -> (E, E, E) {
    let merged = combine_welford::<E>(
        Welford::<E> {
            count: lhs_count,
            mean: lhs_mean,
            m2: lhs_m2,
        },
        Welford::<E> {
            count: rhs_count,
            mean: rhs_mean,
            m2: rhs_m2,
        },
    );
    (merged.count, merged.mean, merged.m2)
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    #[test]
    fn combine_welford_merges_two_partitions() {
        // Partition A = [1, 2, 3] -> count=3, mean=2, m2=2
        // Partition B = [4, 5]    -> count=2, mean=4.5, m2=0.5
        // Combined   = [1..=5]    -> count=5, mean=3, m2=10
        let (count, mean, m2) =
            combine_welford_harness::harness::<TestRuntime, f32>(3.0, 2.0, 2.0, 2.0, 4.5, 0.5);
        assert!((count - 5.0).abs() < 1e-5);
        assert!((mean - 3.0).abs() < 1e-5);
        assert!((m2 - 10.0).abs() < 1e-5);
    }

    #[test]
    fn combine_welford_with_identity_is_noop() {
        let (count, mean, m2) =
            combine_welford_harness::harness::<TestRuntime, f32>(0.0, 0.0, 0.0, 2.0, 4.5, 0.5);
        assert!((count - 2.0).abs() < 1e-5);
        assert!((mean - 4.5).abs() < 1e-5);
        assert!((m2 - 0.5).abs() < 1e-5);
    }
}
