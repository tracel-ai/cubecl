//! What a race predicts a kernel that spills registers costs over its estimate: the estimate
//! ordered the race as if every value stayed in registers.

use crate::compiler::SpillReport;
use crate::tune::plan::group::PRIORITY_LEVEL_RATIO;

/// The spill store bytes a unit writes up to which a spill is a few values moved around the
/// kernel's start or end, costing [`SMALL_SPILL_SLOWDOWN`].
const SMALL_SPILL_BYTES: f64 = 16.0;
/// The spill store bytes a unit writes at which the spill costs [`MEDIUM_SPILL_SLOWDOWN`], the
/// slowdown growing evenly with each doubling from [`SMALL_SPILL_BYTES`].
const MEDIUM_SPILL_BYTES: f64 = 128.0;
const SMALL_SPILL_SLOWDOWN: f64 = 1.05;
const MEDIUM_SPILL_SLOWDOWN: f64 = 1.15;
/// What each doubling of the spill store bytes past [`MEDIUM_SPILL_BYTES`] adds to the slowdown:
/// a spill that large moves values inside the kernel's loops.
const LARGE_SPILL_SLOWDOWN_PER_DOUBLING: f64 = 0.15;

/// How many times slower than its estimate a kernel whose compiler reported `report` runs: one
/// that spills nothing runs as estimated. A first estimate, meant to place a spilling candidate
/// behind the ones that fit and as fast, not to predict its time.
pub(crate) fn spill_slowdown(report: &SpillReport) -> f64 {
    let bytes = report.spill_store_bytes as f64;
    if bytes <= 0.0 {
        return 1.0;
    }
    if bytes <= SMALL_SPILL_BYTES {
        return SMALL_SPILL_SLOWDOWN;
    }
    let medium_doublings = (MEDIUM_SPILL_BYTES / SMALL_SPILL_BYTES).log2();
    let doublings = (bytes / SMALL_SPILL_BYTES).log2();
    if doublings <= medium_doublings {
        let per_doubling = (MEDIUM_SPILL_SLOWDOWN - SMALL_SPILL_SLOWDOWN) / medium_doublings;
        return SMALL_SPILL_SLOWDOWN + per_doubling * doublings;
    }
    MEDIUM_SPILL_SLOWDOWN + LARGE_SPILL_SLOWDOWN_PER_DOUBLING * (doublings - medium_doublings)
}

/// How many [levels](PRIORITY_LEVEL_RATIO) lower than its estimate placed it a kernel whose
/// compiler reported `report` belongs: its [slowdown](spill_slowdown) on the levels' scale, and at
/// least one, so a spilling candidate goes behind every one its estimate put level with it.
pub(crate) fn spill_levels(report: &SpillReport) -> i32 {
    let levels = spill_slowdown(report).ln() / PRIORITY_LEVEL_RATIO.ln();
    (levels.round() as i32).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spilling(spill_store_bytes: u64) -> SpillReport {
        SpillReport {
            spill_store_bytes,
            scratch_bytes: spill_store_bytes,
        }
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-9,
            "{actual} against {expected}"
        );
    }

    #[test]
    fn a_small_spill_costs_five_percent() {
        assert_close(spill_slowdown(&spilling(8)), 1.05);
        assert_close(spill_slowdown(&spilling(16)), 1.05);
    }

    #[test]
    fn a_medium_spill_costs_fifteen_percent() {
        assert_close(spill_slowdown(&spilling(128)), 1.15);
    }

    #[test]
    fn a_large_spill_costs_more_with_each_doubling() {
        assert_close(spill_slowdown(&spilling(256)), 1.30);
        assert_close(spill_slowdown(&spilling(1024)), 1.60);
    }

    #[test]
    fn the_slowdown_grows_with_the_spill() {
        let slowdowns: alloc::vec::Vec<f64> = [8, 32, 128, 512, 4096]
            .map(|bytes| spill_slowdown(&spilling(bytes)))
            .to_vec();

        assert!(
            slowdowns.windows(2).all(|pair| pair[0] <= pair[1]),
            "{slowdowns:?}"
        );
    }

    #[test]
    fn no_spill_runs_as_estimated() {
        assert_close(spill_slowdown(&spilling(0)), 1.0);
    }

    /// A spill of a few bytes predicts less than half a level, still rounded up to one.
    #[test]
    fn any_spill_costs_a_level() {
        assert_eq!(spill_levels(&spilling(1)), 1);
    }

    #[test]
    fn a_large_spill_costs_levels_by_its_slowdown() {
        assert_eq!(spill_levels(&spilling(256)), 3);
        assert_eq!(spill_levels(&spilling(1024)), 5);
    }
}
