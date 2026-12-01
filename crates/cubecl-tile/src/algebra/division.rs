//! Integer division facts: floors toward minus infinity and the greatest common divisor.

use cubecl::prelude::*;

use super::constant::{Integer, IntegerExpand};

/// Greatest common divisor.
pub fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// `n / d` rounded toward minus infinity, for numerators that may be negative.
///
/// # Assumptions
///
/// `d > 0`.
#[cube(harness)]
fn floor_div(n: i32, d: i32) -> i32 {
    let q = n / d;
    select(n % d < 0, q - 1, q)
}

/// [`floor_div`] with its non-negative remainder `n - d * floor(n/d)`.
///
/// # Assumptions
///
/// `d > 0`.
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

    /// Every numerator in `-64..64` over every divisor in `1..16`.
    fn quotients() -> Vec<(i32, i32)> {
        (-64..64)
            .flat_map(|n| (1..16).map(move |d| (n, d)))
            .collect()
    }

    #[test]
    fn floor_div_is_the_euclidean_quotient_of_a_positive_divisor() {
        for ((n, d), q) in floor_div::table::<TestRuntime>(&quotients()) {
            assert_eq!(q, n.div_euclid(d), "floor_div({n}, {d})");
        }
    }

    #[test]
    fn floor_div_rem_is_the_euclidean_quotient_and_remainder() {
        for ((n, d), (q, r)) in floor_div_rem::table::<TestRuntime>(&quotients()) {
            assert_eq!(
                (q, r),
                (n.div_euclid(d), n.rem_euclid(d)),
                "floor_div_rem({n}, {d})"
            );
        }
    }
}
