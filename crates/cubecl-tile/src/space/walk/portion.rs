//! This instance's share of a level distributed as one flat index.

use cubecl::prelude::*;

use crate::{ComputeScope, Coverage, CubeAxis, Level, Region, Walk};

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
///
/// # Assumptions
///
/// `i` is below `bounds.touched`, so the run holds steps and `bounds.stride` is positive.
#[cube(table)]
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
///
/// # Assumptions
///
/// `stride` is positive.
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
    let first = start / stride;
    // `end` is exclusive; an empty portion touches nothing.
    let touched = select(start < end, (end - 1) / stride + 1 - first, 0);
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

    check!(name = region_share_splits_a_region_among_its_runs, region_share,
        bounds in every_run(),
        i in 0..bounds.touched,
        oracle = shared(bounds, i));

    check!(name = portion_bounds_cuts_the_steps_into_runs, portion_bounds,
        comptime(instances in INSTANCES),
        regions in REGIONS,
        stride in STRIDES,
        run in 0..instances,
        oracle = cut(regions, stride, run, instances));

    // The instances, regions and steps per region the portion is checked over: no region, odd and
    // even counts, more instances than steps, and runs straddling regions.
    const INSTANCES: [usize; 5] = [1, 2, 3, 5, 8];
    const REGIONS: core::ops::Range<usize> = 0..14;
    const STRIDES: core::ops::Range<usize> = 1..6;

    /// Run `run` of `regions` regions of `stride` steps cut into `instances` runs, found by
    /// walking the steps: the shortest length that lets the runs cover them, and the regions
    /// holding a step of the run.
    fn cut(regions: usize, stride: usize, run: usize, instances: usize) -> PortionBounds {
        let steps = regions * stride;
        let run_length = (0..)
            .find(|length| length * instances >= steps)
            .expect("some length should cover the steps");
        let held = (0..steps).filter(|step| step / run_length == run);
        let start = held.clone().next().unwrap_or(steps);
        let end = held.max().map_or(start, |step| step + 1);
        let touched =
            (0..regions).filter(|region| (start..end).any(|step| step / stride == *region));
        PortionBounds {
            first: touched.clone().next().unwrap_or(regions),
            start,
            end,
            stride,
            run_length,
            touched: touched.count(),
        }
    }

    /// Every run [`cut`] makes over the regions and instances `portion_bounds` is checked on.
    fn every_run() -> impl Iterator<Item = PortionBounds> {
        INSTANCES.into_iter().flat_map(|instances| {
            REGIONS.flat_map(move |regions| {
                STRIDES.flat_map(move |stride| {
                    (0..instances).map(move |run| cut(regions, stride, run, instances))
                })
            })
        })
    }

    /// How region `bounds.first + i` is shared, found by walking its steps: those the run holds,
    /// and the runs holding any.
    fn shared(bounds: PortionBounds, i: usize) -> RegionShare {
        let region_start = (bounds.first + i) * bounds.stride;
        let region = region_start..region_start + bounds.stride;
        let held = region
            .clone()
            .filter(|step| (bounds.start..bounds.end).contains(step));
        let mut holders = region
            .map(|step| step / bounds.run_length)
            .collect::<Vec<_>>();
        holders.dedup();
        RegionShare {
            region_start,
            start: held.clone().next().map_or(0, |step| step - region_start),
            step_count: held.count(),
            first_holder: holders[0],
            holder_count: holders.len(),
        }
    }
}
