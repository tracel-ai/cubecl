//! Integer division facts: floors toward minus infinity and the greatest common divisor.

use cubecl::prelude::*;

use super::constant::{Integer, IntegerExpand};

/// Greatest common divisor.
pub fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// `n / d` rounded toward minus infinity, for numerators that may be negative.
#[cube(harness)]
fn floor_div(n: i32, d: i32) -> i32 {
    let q = n / d;
    select(n % d < 0, q - 1, q)
}

/// [`floor_div`] with its non-negative remainder `n - d * floor(n/d)`.
#[cube(harness)]
pub fn floor_div_rem(n: i32, d: i32) -> (i32, i32) {
    let q = floor_div(n, d);
    (q, n.minus(q.times(d)))
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    #[test]
    fn floor_div_of_a_non_negative_numerator_truncates() {
        assert_eq!(floor_div::harness::<TestRuntime>(7, 2), 3);
        assert_eq!(floor_div::harness::<TestRuntime>(0, 3), 0);
    }

    /// A negative numerator that the divisor does not divide rounds down, past the truncated
    /// quotient; one it divides gives the exact quotient.
    #[test]
    fn floor_div_of_a_negative_numerator_rounds_down() {
        assert_eq!(floor_div::harness::<TestRuntime>(-7, 2), -4);
        assert_eq!(floor_div::harness::<TestRuntime>(-6, 2), -3);
        assert_eq!(floor_div::harness::<TestRuntime>(-1, 4), -1);
    }

    #[test]
    fn floor_div_rem_leaves_a_non_negative_remainder() {
        assert_eq!(floor_div_rem::harness::<TestRuntime>(7, 3), (2, 1));
        assert_eq!(floor_div_rem::harness::<TestRuntime>(-7, 3), (-3, 2));
        assert_eq!(floor_div_rem::harness::<TestRuntime>(-6, 3), (-2, 0));
    }
}
