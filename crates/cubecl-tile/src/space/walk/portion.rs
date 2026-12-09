//! This instance's share of a level distributed as one flat index.

use cubecl::prelude::*;

use crate::space::partition::compute_scope::ComputeScope;
use crate::space::partition::coverage::Coverage;
use crate::space::partition::cube_axis::CubeAxis;
use crate::{Level, Region, Walk};

/// The regions this instance touches and how much of the first and last is its own.
/// Counted in the level below's joint steps.
///
/// The steps are laid end to end and cut into one run an instance, every run `ceil(steps /
/// instances)` long but the last that holds any, which holds what is left: the runs holding steps
/// come first, so no run between two that hold steps is empty, and the longest run, which is what
/// the level takes, is as short as an even split's.
#[derive(CubeType)]
pub struct Portion {
    /// The regions the portion touches, in order.
    regions: Walk,
    /// Where the portion's run lies among the level's steps.
    bounds: PortionBounds,
    /// This instance's run, counted from the first.
    run: usize,
}

/// Where one instance's run of a level's steps lies, the steps laid end to end and counted in the
/// level below's joint steps, each region of the level holding `stride` of them.
#[derive(CubeType, CubeLaunch, CubeHarness, Clone, Copy, Debug, PartialEq, Eq)]
#[expand(derive(Clone))]
pub struct PortionBounds {
    /// The first region the run touches, in the level's flat index.
    pub first: usize,
    /// The first step of the run.
    pub start: usize,
    /// The step past the run's last.
    pub end: usize,
    /// Steps of the level below per region, in steps.
    pub stride: usize,
    /// Steps every run holds but the last that holds any, in steps.
    pub run_length: usize,
    /// How many regions the run touches, in regions: none for an empty run.
    pub touched: usize,
}

/// How region `bounds.first + i` of a level is shared among the runs of its steps.
#[derive(CubeType, CubeLaunch, CubeHarness, Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegionShare {
    /// The region's first step, among the level's steps.
    pub region_start: usize,
    /// The run's first step within the region, counted from the region's first.
    pub start: usize,
    /// How many of the region's steps the run holds, in steps.
    pub step_count: usize,
    /// The first run holding steps of the region.
    pub first_holder: usize,
    /// How many runs hold steps of the region, in runs.
    pub holder_count: usize,
}

#[cube]
impl Portion {
    /// How many regions the portion touches.
    pub fn touched(&self) -> usize {
        self.regions.total()
    }

    /// The `i`-th region the portion touches.
    pub fn region(&self, i: usize) -> Region {
        self.regions.region(i)
    }

    /// The regions the portion touches, as a walk: for a kernel that walks them as it would a
    /// level's own tiles, where each instance holds whole regions.
    pub fn regions(self) -> Walk {
        self.regions
    }

    /// The `i`-th region the portion touches, in the level's flat index: one for every region of
    /// the level, whichever instance touches it.
    pub fn nth_index(&self, i: usize) -> usize {
        self.bounds.first + i
    }

    /// Start and length of this portion's steps within the `i`-th region's walk below.
    pub fn nth_steps(&self, i: usize) -> (usize, usize) {
        let share = self.share(i);
        (share.start, share.step_count)
    }

    /// The first run holding steps of the `i`-th region the portion touches, and how many runs
    /// hold them. This run is one of them.
    pub fn nth_holders(&self, i: usize) -> (usize, usize) {
        let share = self.share(i);
        (share.first_holder, share.holder_count)
    }

    /// This instance's run, counted from the first.
    pub fn run(&self) -> usize {
        self.run
    }
}

#[cube]
impl Portion {
    /// Whether `run`, one of the [`nth_holders`](Portion::nth_holders) of the `i`-th region the
    /// portion touches, starts there rather than in a region before it.
    pub(crate) fn starts_in(&self, i: usize, run: usize) -> bool {
        run * self.bounds.run_length >= self.share(i).region_start
    }

    /// How the `i`-th region the portion touches is shared among the runs.
    // The bounds are `Copy`, but their expand is not: the expansion moves a clone.
    #[allow(clippy::clone_on_copy)]
    fn share(&self, i: usize) -> RegionShare {
        region_share(self.bounds.clone(), i)
    }
}

/// How region `bounds.first + i` is shared among the runs, `bounds.first` being the first region
/// a run touches.
#[cube(harness)]
fn region_share(bounds: PortionBounds, i: usize) -> RegionShare {
    let PortionBounds {
        first,
        start,
        end,
        stride,
        run_length,
        ..
    } = bounds;
    let base = (first + i) * stride;
    let from = select(base < start, start - base, 0);
    let to = select(end < base + stride, end - base, stride);
    let first_run = base / run_length;
    let last_run = (base + stride - 1) / run_length;
    RegionShare {
        region_start: base,
        start: from,
        step_count: to - from,
        first_holder: first_run,
        holder_count: last_run + 1 - first_run,
    }
}

/// Where run `run` lies among the steps of `regions` regions of `stride` steps each, cut into one
/// run for each of `instances` instances.
#[cube(harness)]
fn portion_bounds(
    regions: usize,
    stride: usize,
    run: usize,
    #[comptime] instances: usize,
) -> PortionBounds {
    let steps = regions * stride;
    let run_length = steps.div_ceil(instances);
    let start = (run * run_length).min(steps);
    let end = (start + run_length).min(steps);
    // `regions` and `stride` are runtime counts, zero on a dynamic extent of an empty operand.
    // `first` is read unguarded and both operands of `select` evaluate, so the divisor is clamped
    // to one and `end - 1` kept from wrapping; an empty portion still touches nothing.
    let safe_stride = stride.max(1);
    let first = start / safe_stride;
    let last = (end.max(1) - 1) / safe_stride;
    let touched = select(start < end, last + 1 - first, 0);
    PortionBounds {
        first,
        start,
        end,
        stride,
        run_length,
        touched,
    }
}

#[cube]
pub fn portion(this: Walk, #[comptime] below: Level) -> Portion {
    let stride = this.region(0).over(&below).total();
    this.portion_of(stride)
}

#[cube]
pub fn portion_of(this: Walk, steps: usize) -> Portion {
    let instances = comptime!(
        this.level()
            .shared_by()
            .expect("Walk::portion: this level should distribute a grid as one; say `shared_by`")
    );
    let run = match comptime!(this.level().coverage()) {
        Coverage::Distribute(ComputeScope::Cube) => CubeAxis::position(CubeAxis::X),
        Coverage::Distribute(ComputeScope::Plane) => ComputeScope::position(ComputeScope::Plane),
        Coverage::Distribute(ComputeScope::PlaneGroup { planes }) => {
            ComputeScope::position(comptime!(ComputeScope::PlaneGroup { planes }))
        }
        Coverage::Distribute(ComputeScope::Unit) | Coverage::Walk => {
            panic!("Walk::portion: only cubes, plane groups or planes share a grid as one index")
        }
    };
    let bounds = portion_bounds(this.total(), steps, run, instances);
    Portion {
        regions: this.range(bounds.first, bounds.touched),
        bounds,
        run,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate cubecl as cubecl_runtime;
    use cubecl_runtime::TestRuntime;

    /// Three regions of four steps cut into five runs, each three steps long.
    fn bounds_of_run(run: usize) -> PortionBounds {
        portion_bounds::harness::<TestRuntime>(3, 4, run, 5)
    }

    #[test]
    fn a_run_inside_one_region_touches_it_alone() {
        assert_eq!(
            bounds_of_run(0),
            PortionBounds {
                first: 0,
                start: 0,
                end: 3,
                stride: 4,
                run_length: 3,
                touched: 1,
            }
        );
    }

    #[test]
    fn a_run_across_a_region_boundary_touches_both_regions() {
        assert_eq!(
            bounds_of_run(1),
            PortionBounds {
                first: 0,
                start: 3,
                end: 6,
                stride: 4,
                run_length: 3,
                touched: 2,
            }
        );
    }

    #[test]
    fn a_run_past_the_steps_touches_nothing() {
        let bounds = bounds_of_run(4);
        assert_eq!((bounds.start, bounds.end, bounds.touched), (12, 12, 0));
    }

    #[test]
    fn zero_stride_touches_nothing() {
        let bounds = portion_bounds::harness::<TestRuntime>(3, 0, 0, 4);
        assert_eq!(
            (bounds.first, bounds.start, bounds.end, bounds.touched),
            (0, 0, 0, 0)
        );
    }

    #[test]
    fn zero_regions_touches_nothing() {
        let bounds = portion_bounds::harness::<TestRuntime>(0, 4, 0, 4);
        assert_eq!(
            (bounds.first, bounds.start, bounds.end, bounds.touched),
            (0, 0, 0, 0)
        );
    }

    /// Thirteen steps in runs of three: the last run holds the one step left.
    #[test]
    fn the_last_run_holding_steps_holds_what_is_left() {
        let bounds = portion_bounds::harness::<TestRuntime>(13, 1, 4, 5);
        assert_eq!(
            (bounds.first, bounds.start, bounds.end, bounds.touched),
            (12, 12, 13, 1)
        );
    }

    /// The run of steps `3..6` among regions of four steps, runs three steps long.
    const STRADDLING: PortionBounds = PortionBounds {
        first: 0,
        start: 3,
        end: 6,
        stride: 4,
        run_length: 3,
        touched: 2,
    };

    #[test]
    fn a_run_starting_inside_a_region_holds_its_tail() {
        assert_eq!(
            region_share::harness::<TestRuntime>(STRADDLING, 0),
            RegionShare {
                region_start: 0,
                start: 3,
                step_count: 1,
                first_holder: 0,
                holder_count: 2,
            }
        );
    }

    #[test]
    fn a_run_ending_inside_a_region_holds_its_head() {
        assert_eq!(
            region_share::harness::<TestRuntime>(STRADDLING, 1),
            RegionShare {
                region_start: 4,
                start: 0,
                step_count: 2,
                first_holder: 1,
                holder_count: 2,
            }
        );
    }

    #[test]
    fn a_run_covering_a_region_is_its_only_holder() {
        let bounds = PortionBounds {
            first: 0,
            start: 0,
            end: 8,
            stride: 4,
            run_length: 8,
            touched: 1,
        };
        assert_eq!(
            region_share::harness::<TestRuntime>(bounds, 0),
            RegionShare {
                region_start: 0,
                start: 0,
                step_count: 4,
                first_holder: 0,
                holder_count: 1,
            }
        );
    }
}
