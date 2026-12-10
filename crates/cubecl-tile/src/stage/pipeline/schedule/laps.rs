//! How many laps of a ring a walk takes, and the loop that runs them.

use crate::algebra::constant::{Integer, IntegerExpand};
use cubecl::prelude::*;

/// Laps of `depth` regions each that cover a walk of `total`: `ceil(total / depth)`.
#[cube(harness)]
pub fn lap_count(total: usize, #[comptime] depth: usize) -> usize {
    total.plus(depth - 1).divided_by(depth)
}

/// Laps of `depth` regions each, out of a walk of `total`, in which every region has the one
/// `ahead` of it to fill: `(total - ahead) / depth`, none where the walk is shorter than `ahead`.
/// What a schedule runs with no branch around its fills before the laps where the walk runs out.
#[cube(harness)]
pub fn steady_laps(total: usize, #[comptime] ahead: usize, #[comptime] depth: usize) -> usize {
    total.max_with(ahead).minus(ahead).divided_by(depth)
}

/// `body` on every lap in `from..to`, unrolled where `unroll` says: a loop even where the range
/// is known to hold one lap, which a `for` would expand straight.
#[cube]
#[allow(unused_mut)] // `body` is borrowed mutably inside the intrinsic.
pub fn run_laps(from: usize, to: usize, #[comptime] unroll: bool, mut body: impl FnMut(usize)) {
    intrinsic!(|scope| {
        let range = RangeExpand::new(from, to);
        if unroll {
            range.expand_unroll(scope, &mut body);
        } else {
            range.expand(scope, &mut body);
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    #[test]
    fn a_partial_lap_counts_as_a_lap() {
        assert_eq!(lap_count::harness::<TestRuntime>(10, 4), 3);
    }

    #[test]
    fn whole_laps_count_exactly() {
        assert_eq!(lap_count::harness::<TestRuntime>(8, 4), 2);
    }

    #[test]
    fn steady_laps_leave_the_regions_ahead_to_the_last_laps() {
        assert_eq!(steady_laps::harness::<TestRuntime>(10, 1, 4), 2);
    }

    #[test]
    fn a_walk_shorter_than_ahead_has_no_steady_lap() {
        assert_eq!(steady_laps::harness::<TestRuntime>(1, 3, 2), 0);
    }
}
