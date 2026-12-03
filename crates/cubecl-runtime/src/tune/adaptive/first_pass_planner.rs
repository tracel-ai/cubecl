use alloc::vec;
use alloc::vec::Vec;
use core::time::Duration;

use crate::tune::adaptive::patience_tracker::PatienceTracker;
use crate::tune::plan::batch::Batch;

/// The next candidate a batch's first pass measures, and the candidates to compile before it.
#[derive(Debug, PartialEq, Eq)]
pub struct FirstPassStep {
    pub slot: usize,
    /// The slots to compile first, ascending for a binary search (Membership Usage), and empty
    /// when `slot` was compiled with an earlier window.
    pub compile: Vec<usize>,
}

/// How many candidates a first pass compiles together: in its first window, and in each window
/// after it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompileWindows {
    pub first_count: usize,
    pub later_count: usize,
}

/// Plans a batch's first pass: its candidates are measured one at a time in priority order, past
/// the ones their groups' patience skips, and compiled ahead of measuring, a window at a time.
///
/// Which candidates are measured, and so which can win, depends only on their order and their
/// measurements: the windows decide how many compile together, never what is measured. A pass
/// that stops compiles at most one window it never measures.
#[derive(Debug)]
pub struct FirstPassPlanner {
    patience: PatienceTracker,
    /// Whether each slot's kernels were compiled, by slot (Position Usage).
    compiled: Vec<bool>,
    /// The first slot not planned yet.
    next: usize,
    measured_count: usize,
    min_measured_count: usize,
    /// The size of the next window to compile, `later_window` once one was.
    window: usize,
    later_window: usize,
}

impl FirstPassPlanner {
    /// A planner that compiles `windows` candidates together, at least one a window.
    pub fn new(batch: &Batch, windows: CompileWindows) -> Self {
        let patience = PatienceTracker::new(batch);
        Self {
            min_measured_count: batch.min_measured_count(),
            compiled: vec![false; batch.entries.len()],
            patience,
            next: 0,
            measured_count: 0,
            window: windows.first_count.max(1),
            later_window: windows.later_count.max(1),
        }
    }

    /// The next slot to measure, with the window to compile first when that slot is not compiled
    /// yet: the next slots from it that are neither compiled nor skipped, as many as the window
    /// holds. `None` once every remaining slot is skipped.
    pub fn plan_next(&mut self) -> Option<FirstPassStep> {
        let slot =
            (self.next..self.compiled.len()).find(|slot| !self.patience.skips_slot(*slot))?;
        self.next = slot + 1;
        let compiled = self.compiled.get(slot).copied();
        let compile = if compiled.expect("a slot should be one of the batch's candidates") {
            Vec::new()
        } else {
            self.claim_window_from_slot(slot)
        };
        Some(FirstPassStep { slot, compile })
    }

    /// Count the candidate at `slot` as measured, by its best first-pass time.
    pub fn record(&mut self, slot: usize, time: Duration) {
        self.measured_count += 1;
        self.patience.track(slot, time);
    }

    /// Whether the batch measured enough candidates for the bounds' time limit to end it.
    pub fn may_short_circuit(&self) -> bool {
        self.measured_count >= self.min_measured_count
    }
}

impl FirstPassPlanner {
    /// Mark the window starting at `slot` compiled, and return it.
    fn claim_window_from_slot(&mut self, slot: usize) -> Vec<usize> {
        let patience = &self.patience;
        let window: Vec<usize> = self
            .compiled
            .iter()
            .enumerate()
            .skip(slot)
            .filter(|(slot, compiled)| !**compiled && !patience.skips_slot(*slot))
            .map(|(slot, _)| slot)
            .take(self.window)
            .collect();
        for slot in &window {
            *self
                .compiled
                .get_mut(*slot)
                .expect("a window slot should be one of the batch's candidates") = true;
        }
        self.window = self.later_window;
        window
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tune::Patience;
    use crate::tune::plan::batch::BatchEntry;
    use crate::tune::plan::group::GroupId;

    /// A batch of `len` candidates of one ordered group with `patience`.
    fn batch(len: usize, patience: Option<Patience>) -> Batch {
        let group = GroupId(0);
        Batch {
            entries: (0..len)
                .map(|index| BatchEntry {
                    index,
                    groups: vec![group],
                    priority: Some(0),
                })
                .collect(),
            patience: patience
                .map(|patience| (group, patience))
                .into_iter()
                .collect(),
        }
    }

    fn patience(min_measured_count: usize, max_miss_count: usize) -> Patience {
        Patience {
            min_measured_count,
            max_miss_count,
        }
    }

    /// What a pass that measures `times` (microseconds, by slot) plans: the slots it measures and
    /// the windows it compiles, in order.
    fn walk(batch: &Batch, window: usize, times: &[u64]) -> (Vec<usize>, Vec<Vec<usize>>) {
        walk_windows(batch, windows(window, window), times)
    }

    fn walk_windows(
        batch: &Batch,
        windows: CompileWindows,
        times: &[u64],
    ) -> (Vec<usize>, Vec<Vec<usize>>) {
        let mut planner = FirstPassPlanner::new(batch, windows);
        let mut measured = Vec::new();
        let mut windows = Vec::new();
        while let Some(step) = planner.plan_next() {
            if !step.compile.is_empty() {
                windows.push(step.compile);
            }
            planner.record(step.slot, Duration::from_micros(times[step.slot]));
            measured.push(step.slot);
        }
        (measured, windows)
    }

    fn windows(first_count: usize, later_count: usize) -> CompileWindows {
        CompileWindows {
            first_count,
            later_count,
        }
    }

    const TIMES: [u64; 10] = [100, 90, 95, 92, 99, 98, 97, 96, 50, 40];

    #[test]
    fn a_patient_batch_compiles_a_window_at_a_time() {
        let (_, windows) = walk(&batch(10, Some(patience(1, 100))), 4, &TIMES);

        assert_eq!(
            windows,
            vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7], vec![8, 9]]
        );
    }

    #[test]
    fn a_batch_compiles_its_first_window_then_the_rest_at_once() {
        let (measured, compiled) = walk_windows(&batch(10, None), windows(4, 10), &TIMES);

        assert_eq!(measured, (0..10).collect::<Vec<_>>());
        assert_eq!(
            compiled,
            vec![vec![0, 1, 2, 3], (4..10).collect::<Vec<_>>()]
        );
    }

    #[test]
    fn the_measured_candidates_do_not_depend_on_the_window() {
        let batch = batch(10, Some(patience(2, 3)));

        let (one, _) = walk(&batch, 1, &TIMES);
        let (wide, _) = walk(&batch, 64, &TIMES);

        // 90 leads, then 95, 92 and 99 miss in a row.
        assert_eq!(one, vec![0, 1, 2, 3, 4]);
        assert_eq!(wide, one);
    }

    #[test]
    fn a_pass_that_stops_mid_window_leaves_the_rest_compiled_unmeasured() {
        let (measured, windows) = walk(&batch(10, Some(patience(2, 3))), 8, &TIMES);

        assert_eq!(measured, vec![0, 1, 2, 3, 4]);
        assert_eq!(windows, vec![(0..8).collect::<Vec<_>>()]);
    }

    /// A candidate that fails, a kernel refused for spilling its registers say, is never
    /// recorded: it neither leads nor misses, so a run of failures leaves the group's patience
    /// whole, and the members after them are still measured.
    #[test]
    fn a_failed_candidate_is_no_miss() {
        // `None` fails: 100 leads, the four failures say nothing, then 120 and 130 miss.
        let times = [
            Some(100),
            None,
            None,
            None,
            None,
            Some(120),
            Some(130),
            Some(50),
        ];
        let mut planner = FirstPassPlanner::new(
            &batch(times.len(), Some(patience(1, 2))),
            windows(times.len(), times.len()),
        );
        let mut tried = Vec::new();
        while let Some(step) = planner.plan_next() {
            if let Some(time) = times[step.slot] {
                planner.record(step.slot, Duration::from_micros(time));
            }
            tried.push(step.slot);
        }

        assert_eq!(tried, (0..7).collect::<Vec<_>>());
    }

    #[test]
    fn the_short_circuit_waits_for_the_minimum_measured() {
        let mut planner = FirstPassPlanner::new(&batch(10, Some(patience(3, 100))), windows(4, 4));

        for _ in 0..2 {
            let step = planner.plan_next().expect("the group should not stop yet");
            planner.record(step.slot, Duration::from_micros(1));
            assert!(!planner.may_short_circuit());
        }
        let step = planner.plan_next().expect("the group should not stop yet");
        planner.record(step.slot, Duration::from_micros(1));

        assert!(planner.may_short_circuit());
    }

    #[test]
    fn without_patience_the_first_measured_may_short_circuit() {
        let mut planner = FirstPassPlanner::new(&batch(10, None), windows(4, 10));
        assert!(!planner.may_short_circuit());

        let step = planner
            .plan_next()
            .expect("a batch without patience should measure everything");
        planner.record(step.slot, Duration::from_micros(1));

        assert!(planner.may_short_circuit());
    }
}
