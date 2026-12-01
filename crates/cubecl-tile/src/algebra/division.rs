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

    check!(name = floor_div_rounds_toward_minus_infinity, floor_div,
        n in (-64..64).chain([i32::MIN, i32::MIN + 1, i32::MAX]),
        d in (1..16).chain([i32::MAX]),
        oracle = n.div_euclid(d));

    check!(name = floor_div_rem_splits_n_into_quotient_and_remainder, floor_div_rem,
        n in (-64..64).chain([i32::MIN, i32::MIN + 1, i32::MAX]),
        d in (1..16).chain([i32::MAX]),
        holds = |(q, r)| q as i64 * d as i64 + r as i64 == n as i64 && (0..d).contains(&r));
}
