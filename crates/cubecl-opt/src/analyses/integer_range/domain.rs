/// Closed interval of integers.
///
/// # Assumptions
/// `min <= max`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntRange {
    pub min: i128,
    pub max: i128,
}

/// The set of integers `x` with `x = remainder (mod modulus)`.
///
/// A modulus of `0` is the exact constant `remainder`, and a modulus of `1` is every integer.
///
/// # Assumptions
/// `modulus == 0` or `0 <= remainder < modulus`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Congruence {
    pub modulus: u128,
    pub remainder: i128,
}

/// Range and congruence of an integer value of a given type.
///
/// Transfer functions model wrapping arithmetic: whenever the exact result could leave the
/// type's range, the answer is the full range of the type.
///
/// # Assumptions
/// `bit_width` is in `1..=64`, `range` lies inside the type's range, and both operands of a
/// binary function share `bit_width` and `signed`.
///
/// # Guarantees
/// Every result contains all values the operation produces under wrapping two's-complement
/// arithmetic. `shr` is arithmetic when `signed` and logical otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntDomain {
    pub range: IntRange,
    pub congruence: Congruence,
    pub bit_width: u8,
    pub signed: bool,
}

/// Lattice element of an integer value: not yet computed, a known domain, or unknown.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IntDomainState {
    #[default]
    Uninitialized,
    Bounded(IntDomain),
    Top,
}

impl IntRange {
    /// # Panics
    /// When `min > max`, violating the type's assumption.
    pub fn new(min: i128, max: i128) -> Self {
        assert!(min <= max, "min should not exceed max");
        Self { min, max }
    }

    pub fn singleton(value: i128) -> Self {
        Self {
            min: value,
            max: value,
        }
    }

    pub fn join(&self, other: &Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    pub fn intersect(&self, other: &Self) -> Option<Self> {
        let min = self.min.max(other.min);
        let max = self.max.min(other.max);
        (min <= max).then_some(Self { min, max })
    }

    pub fn contains(&self, value: i128) -> bool {
        self.min <= value && value <= self.max
    }

    pub fn contains_zero(&self) -> bool {
        self.contains(0)
    }

    /// The range without `value` when it is one of the ends, else unchanged.
    pub fn excluding(&self, value: i128) -> Self {
        match (self.min == value, self.max == value) {
            (true, false) => Self {
                min: value + 1,
                max: self.max,
            },
            (false, true) => Self {
                min: self.min,
                max: value - 1,
            },
            _ => *self,
        }
    }

    pub fn as_constant(&self) -> Option<i128> {
        (self.min == self.max).then_some(self.min)
    }
}

impl IntRange {
    fn hull(values: &[Option<i128>]) -> Option<Self> {
        let mut hull: Option<Self> = None;
        for value in values {
            let value = Self::singleton((*value)?);
            hull = Some(hull.map_or(value, |known| known.join(&value)));
        }
        hull
    }
}

impl Congruence {
    pub fn any() -> Self {
        Self {
            modulus: 1,
            remainder: 0,
        }
    }

    pub fn constant(value: i128) -> Self {
        Self {
            modulus: 0,
            remainder: value,
        }
    }

    pub fn multiple_of(modulus: u128) -> Self {
        Self::reduced(modulus, 0)
    }

    pub fn join(&self, other: &Self) -> Self {
        let distance = self.remainder.abs_diff(other.remainder);
        Self::reduced(
            gcd(gcd(self.modulus, other.modulus), distance),
            self.remainder,
        )
    }

    pub fn add(&self, other: &Self) -> Self {
        self.linear(other, self.remainder.checked_add(other.remainder))
    }

    pub fn sub(&self, other: &Self) -> Self {
        self.linear(other, self.remainder.checked_sub(other.remainder))
    }

    pub fn mul(&self, other: &Self) -> Self {
        self.try_mul(other).unwrap_or_else(Self::any)
    }

    /// Smallest range inside `range` whose bounds satisfy the congruence, or `None` when the
    /// congruence leaves no value in `range`.
    pub fn tighten(&self, range: &IntRange) -> Option<IntRange> {
        let Ok(modulus) = i128::try_from(self.modulus) else {
            return None;
        };
        if modulus == 0 {
            return range
                .contains(self.remainder)
                .then(|| IntRange::singleton(self.remainder));
        }
        let min = range
            .min
            .checked_add(self.remainder.checked_sub(range.min)?.rem_euclid(modulus))?;
        let max = range
            .max
            .checked_sub(range.max.checked_sub(self.remainder)?.rem_euclid(modulus))?;
        (min <= max).then_some(IntRange { min, max })
    }
}

impl Congruence {
    fn reduced(modulus: u128, remainder: i128) -> Self {
        match (modulus, i128::try_from(modulus)) {
            (0, _) => Self::constant(remainder),
            (_, Ok(signed_modulus)) => Self {
                modulus,
                remainder: remainder.rem_euclid(signed_modulus),
            },
            _ => Self::any(),
        }
    }

    fn linear(&self, other: &Self, remainder: Option<i128>) -> Self {
        match remainder {
            Some(remainder) => Self::reduced(gcd(self.modulus, other.modulus), remainder),
            None => Self::any(),
        }
    }

    fn try_mul(&self, other: &Self) -> Option<Self> {
        let both = self.modulus.checked_mul(other.modulus)?;
        let left = self.modulus.checked_mul(other.remainder.unsigned_abs())?;
        let right = other.modulus.checked_mul(self.remainder.unsigned_abs())?;
        let remainder = self.remainder.checked_mul(other.remainder)?;
        Some(Self::reduced(gcd(gcd(both, left), right), remainder))
    }
}

impl IntDomain {
    pub fn top(bit_width: u8, signed: bool) -> Self {
        let mut domain = Self {
            range: IntRange::singleton(0),
            congruence: Congruence::any(),
            bit_width,
            signed,
        };
        domain.range = IntRange {
            min: domain.type_min(),
            max: domain.type_max(),
        };
        domain
    }

    pub fn singleton(value: i128, bit_width: u8, signed: bool) -> Self {
        Self {
            range: IntRange::singleton(value),
            congruence: Congruence::constant(value),
            bit_width,
            signed,
        }
    }

    pub fn with_range(range: IntRange, bit_width: u8, signed: bool) -> Self {
        Self {
            range,
            congruence: Congruence::any(),
            bit_width,
            signed,
        }
        .normalize()
    }

    pub fn type_min(&self) -> i128 {
        match self.signed {
            true => -(1i128 << (self.bit_width - 1)),
            false => 0,
        }
    }

    pub fn type_max(&self) -> i128 {
        match self.signed {
            true => (1i128 << (self.bit_width - 1)) - 1,
            false => (1i128 << self.bit_width) - 1,
        }
    }

    /// Tightens the range to values satisfying the congruence and makes a single value exact.
    pub fn normalize(self) -> Self {
        let range = self.congruence.tighten(&self.range).unwrap_or(self.range);
        let congruence = match range.as_constant() {
            Some(value) => Congruence::constant(value),
            None => self.congruence,
        };
        Self {
            range,
            congruence,
            ..self
        }
    }

    pub fn join(&self, other: &Self) -> Self {
        Self {
            range: self.range.join(&other.range),
            congruence: self.congruence.join(&other.congruence),
            ..*self
        }
        .normalize()
    }

    /// Joins `next` into `self` and sends every bound that moved to the end of its direction,
    /// so a loop-carried value stabilizes in a bounded number of steps.
    pub fn widen(&self, next: &Self) -> Self {
        let joined = self.join(next);
        Self {
            range: IntRange {
                min: self.widened_min(joined.range.min),
                max: self.widened_max(joined.range.max),
            },
            ..joined
        }
        .normalize()
    }

    /// The values `start + k * step` that stay below `end`, for a loop whose `step` is positive.
    pub fn induction(start: &Self, end: &Self, step: &Self) -> Self {
        if step.range.min <= 0 {
            return start.unknown();
        }
        let max = end.range.max.saturating_sub(1).max(start.range.min);
        let congruence = match step.range.as_constant().map(u128::try_from) {
            Some(Ok(stride)) => Congruence::multiple_of(stride).add(&start.congruence),
            _ => Congruence::any(),
        };
        let range = IntRange {
            min: start.range.min,
            max,
        };
        start.exact(Some(range), congruence)
    }

    /// The domain of this value converted to another integer type, the full range of the target
    /// when a value may not fit.
    pub fn to_type(&self, bit_width: u8, signed: bool) -> Self {
        Self::top(bit_width, signed).exact(Some(self.range), self.congruence)
    }

    pub fn add(&self, other: &Self) -> Self {
        let range = IntRange::hull(&[
            self.range.min.checked_add(other.range.min),
            self.range.max.checked_add(other.range.max),
        ]);
        self.exact(range, self.congruence.add(&other.congruence))
    }

    pub fn sub(&self, other: &Self) -> Self {
        let range = IntRange::hull(&[
            self.range.min.checked_sub(other.range.max),
            self.range.max.checked_sub(other.range.min),
        ]);
        self.exact(range, self.congruence.sub(&other.congruence))
    }

    pub fn mul(&self, other: &Self) -> Self {
        let range = IntRange::hull(&self.corners(other, i128::checked_mul));
        self.exact(range, self.congruence.mul(&other.congruence))
    }

    pub fn div(&self, other: &Self) -> Self {
        if other.range.contains_zero() {
            return self.unknown();
        }
        let range = IntRange::hull(&self.corners(other, i128::checked_div));
        self.exact(range, Congruence::any())
    }

    pub fn rem(&self, other: &Self) -> Self {
        if other.range.contains_zero() {
            return self.unknown();
        }
        let divisor_abs_max = other.range.min.abs().max(other.range.max.abs());
        let range = match (self.range.as_constant(), other.range.as_constant()) {
            (Some(dividend), Some(divisor)) => IntRange::singleton(dividend % divisor),
            _ => IntRange {
                min: self.range.min.max(1 - divisor_abs_max).min(0),
                max: self.range.max.min(divisor_abs_max - 1).max(0),
            },
        };
        self.exact(Some(range), Congruence::any())
    }

    pub fn shl(&self, shift: &Self) -> Self {
        if !self.shift_in_bounds(shift) {
            return self.unknown();
        }
        let scale = |shift: i128| 1i128 << shift;
        let (low, high) = (scale(shift.range.min), scale(shift.range.max));
        let range = IntRange::hull(&[
            self.range.min.checked_mul(low),
            self.range.min.checked_mul(high),
            self.range.max.checked_mul(low),
            self.range.max.checked_mul(high),
        ]);
        let congruence = match low == high {
            true => self.congruence.mul(&Congruence::constant(low)),
            false => Congruence::reduced(low as u128, 0),
        };
        self.exact(range, congruence)
    }

    pub fn shr(&self, shift: &Self) -> Self {
        if !self.shift_in_bounds(shift) {
            return self.unknown();
        }
        let range = IntRange::hull(&[
            Some(self.range.min >> shift.range.min),
            Some(self.range.min >> shift.range.max),
            Some(self.range.max >> shift.range.min),
            Some(self.range.max >> shift.range.max),
        ]);
        self.exact(range, Congruence::any())
    }

    pub fn min(&self, other: &Self) -> Self {
        Self {
            range: IntRange {
                min: self.range.min.min(other.range.min),
                max: self.range.max.min(other.range.max),
            },
            congruence: self.congruence.join(&other.congruence),
            ..*self
        }
        .normalize()
    }

    pub fn max(&self, other: &Self) -> Self {
        Self {
            range: IntRange {
                min: self.range.min.max(other.range.min),
                max: self.range.max.max(other.range.max),
            },
            congruence: self.congruence.join(&other.congruence),
            ..*self
        }
        .normalize()
    }
}

impl IntDomain {
    fn unknown(&self) -> Self {
        Self::top(self.bit_width, self.signed)
    }

    /// Builds the result of an operation whose exact range is `range`, or the full type range
    /// when the operation overflowed `i128` or the type.
    fn exact(&self, range: Option<IntRange>, congruence: Congruence) -> Self {
        match range {
            Some(range) if range.min >= self.type_min() && range.max <= self.type_max() => Self {
                range,
                congruence,
                ..*self
            }
            .normalize(),
            _ => self.unknown(),
        }
    }

    fn corners(
        &self,
        other: &Self,
        operation: fn(i128, i128) -> Option<i128>,
    ) -> [Option<i128>; 4] {
        [
            operation(self.range.min, other.range.min),
            operation(self.range.min, other.range.max),
            operation(self.range.max, other.range.min),
            operation(self.range.max, other.range.max),
        ]
    }

    fn shift_in_bounds(&self, shift: &Self) -> bool {
        shift.range.min >= 0 && shift.range.max < i128::from(self.bit_width)
    }

    fn widened_min(&self, next: i128) -> i128 {
        if next >= self.range.min {
            return self.range.min.min(next);
        }
        match next >= 0 {
            true => 0,
            false => self.type_min(),
        }
    }

    fn widened_max(&self, next: i128) -> i128 {
        match next > self.range.max {
            true => self.type_max(),
            false => next,
        }
    }
}

impl IntDomainState {
    pub fn as_domain(&self, bit_width: u8, signed: bool) -> Option<IntDomain> {
        match self {
            Self::Uninitialized => None,
            Self::Bounded(domain) => Some(*domain),
            Self::Top => Some(IntDomain::top(bit_width, signed)),
        }
    }

    pub fn join(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::Uninitialized, state) | (state, Self::Uninitialized) => *state,
            (Self::Top, _) | (_, Self::Top) => Self::Top,
            (Self::Bounded(left), Self::Bounded(right)) => Self::Bounded(left.join(right)),
        }
    }

    pub fn widen(&self, next: &Self) -> Self {
        match (self, next) {
            (Self::Bounded(left), Self::Bounded(right)) => Self::Bounded(left.widen(right)),
            _ => self.join(next),
        }
    }
}

fn gcd(mut left: u128, mut right: u128) -> u128 {
    while right != 0 {
        (left, right) = (right, left % right);
    }
    left
}

#[cfg(test)]
mod tests {
    use super::*;

    fn domain(min: i128, max: i128, bit_width: u8, signed: bool) -> IntDomain {
        IntDomain::with_range(IntRange::new(min, max), bit_width, signed)
    }

    const U32_BITS: u8 = 32;
    const UNSIGNED: bool = false;

    fn u32_domain(min: i128, max: i128) -> IntDomain {
        domain(min, max, U32_BITS, UNSIGNED)
    }

    fn constant(value: i128) -> IntDomain {
        IntDomain::singleton(value, U32_BITS, UNSIGNED)
    }

    #[test]
    fn add_exact_keeps_tight_bounds() {
        let sum = u32_domain(1, 5).add(&u32_domain(10, 20));
        assert_eq!(sum.range, IntRange::new(11, 25));
    }

    #[test]
    fn add_overflow_widens_to_top() {
        let sum = u32_domain(0, u32::MAX as i128).add(&constant(1));
        assert_eq!(sum, IntDomain::top(32, false));
        let signed = domain(0, i32::MAX as i128, 32, true).add(&IntDomain::singleton(1, 32, true));
        assert_eq!(signed, IntDomain::top(32, true));
    }

    #[test]
    fn sub_underflow_widens_to_top() {
        let low = domain(i32::MIN as i128, 0, 32, true);
        let diff = low.sub(&IntDomain::singleton(1, 32, true));
        assert_eq!(diff, IntDomain::top(32, true));
    }

    #[test]
    fn sub_underflow_unsigned_widens_to_top() {
        let diff = u32_domain(0, 5).sub(&constant(1));
        assert_eq!(diff, IntDomain::top(32, false));
    }

    #[test]
    fn mul_exact_propagates_congruence() {
        let multiple_of_four = IntDomain {
            congruence: Congruence {
                modulus: 4,
                remainder: 0,
            },
            ..u32_domain(0, 100)
        };
        let product = multiple_of_four.mul(&constant(3));
        assert_eq!(product.range, IntRange::new(0, 300));
        assert_eq!(
            product.congruence,
            Congruence {
                modulus: 12,
                remainder: 0
            }
        );
    }

    #[test]
    fn mul_u64_overflow_widens_to_top() {
        let max = IntDomain::singleton(u64::MAX as i128, 64, false);
        assert_eq!(max.mul(&max), IntDomain::top(64, false));
    }

    #[test]
    fn div_by_zero_range_widens_to_top() {
        let quotient = u32_domain(10, 20).div(&u32_domain(0, 2));
        assert_eq!(quotient, IntDomain::top(32, false));
    }

    #[test]
    fn div_exact_bounds_result() {
        let quotient = u32_domain(10, 20).div(&u32_domain(2, 5));
        assert_eq!(quotient.range, IntRange::new(2, 10));
    }

    #[test]
    fn rem_positive_bounds_result() {
        let remainder = u32_domain(0, 100).rem(&u32_domain(1, 8));
        assert_eq!(remainder.range, IntRange::new(0, 7));
        let small = u32_domain(0, 3).rem(&constant(10));
        assert_eq!(small.range, IntRange::new(0, 3));
    }

    #[test]
    fn shl_large_shift_widens_to_top() {
        let one = constant(1);
        assert_eq!(one.shl(&constant(32)), IntDomain::top(32, false));
        assert_eq!(one.shl(&u32_domain(0, 40)), IntDomain::top(32, false));
        assert_eq!(
            u32_domain(1, 3).shl(&constant(2)).range,
            IntRange::new(4, 12)
        );
    }

    #[test]
    fn shr_scales_range_down() {
        let shifted = u32_domain(8, 16).shr(&u32_domain(1, 2));
        assert_eq!(shifted.range, IntRange::new(2, 8));
    }

    #[test]
    fn min_max_tightens_bounds() {
        let (low, high) = (u32_domain(0, 10), u32_domain(5, 20));
        assert_eq!(low.min(&high).range, IntRange::new(0, 10));
        assert_eq!(low.max(&high).range, IntRange::new(5, 20));
    }

    #[test]
    fn normalize_tightens_to_congruence() {
        let domain = IntDomain {
            congruence: Congruence {
                modulus: 4,
                remainder: 0,
            },
            ..u32_domain(1, 10)
        }
        .normalize();
        assert_eq!(domain.range, IntRange::new(4, 8));
        let collapsed = IntDomain {
            congruence: Congruence {
                modulus: 3,
                remainder: 0,
            },
            ..u32_domain(1, 4)
        }
        .normalize();
        assert_eq!(collapsed, constant(3));
    }

    #[test]
    fn join_monotonic_and_idempotent() {
        let (two, six) = (constant(2), constant(6));
        let joined = two.join(&six);
        assert_eq!(joined.range, IntRange::new(2, 6));
        assert_eq!(
            joined.congruence,
            Congruence {
                modulus: 4,
                remainder: 2
            }
        );
        assert_eq!(two.join(&two), two);
        assert_eq!(joined, six.join(&two));
        assert_eq!(joined.join(&two), joined);

        let state = IntDomainState::Bounded(two);
        assert_eq!(IntDomainState::Uninitialized.join(&state), state);
        assert_eq!(state.join(&IntDomainState::Top), IntDomainState::Top);
        assert_eq!(state.join(&state), state);
    }

    #[test]
    fn induction_bounded_by_end_and_stride() {
        let counter = IntDomain::induction(&constant(2), &u32_domain(0, 10), &constant(4));
        assert_eq!(counter.range, IntRange::new(2, 6));
        assert_eq!(
            counter.congruence,
            Congruence {
                modulus: 4,
                remainder: 2
            }
        );
    }

    #[test]
    fn induction_non_positive_step_is_top() {
        let counter = IntDomain::induction(&constant(0), &constant(10), &u32_domain(0, 1));
        assert_eq!(counter, IntDomain::top(32, false));
    }

    #[test]
    fn to_type_keeps_fitting_range_and_widens_otherwise() {
        let narrow = u32_domain(0, 200).to_type(8, false);
        assert_eq!(narrow.range, IntRange::new(0, 200));
        assert_eq!(
            u32_domain(0, 300).to_type(8, false),
            IntDomain::top(8, false)
        );
    }

    #[test]
    fn widen_converges_in_bounded_steps() {
        let mut state = constant(0);
        let mut steps = 0;
        loop {
            let widened = state.widen(&state.add(&constant(1)));
            if widened == state {
                break;
            }
            state = widened;
            steps += 1;
            assert!(steps <= 3, "widening should converge");
        }
        assert_eq!(state.range, IntRange::new(0, u32::MAX as i128));
    }
}
