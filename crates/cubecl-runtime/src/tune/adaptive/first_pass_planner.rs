use alloc::vec;
use alloc::vec::Vec;
use core::time::Duration;

use crate::compiler::SpillReport;
use crate::tune::adaptive::patience_tracker::PatienceTracker;
use crate::tune::plan::batch::Batch;
use crate::tune::plan::spill_penalty::spill_levels;

/// The next candidate a batch's first pass measures, and the candidates to compile before it.
#[derive(Debug, PartialEq, Eq)]
pub struct FirstPassStep {
    pub slot: usize,
    /// The slots to compile first, ascending for a binary search (Membership Usage), and empty
    /// when `slot` was compiled with an earlier window.
    pub compile: Vec<usize>,
    /// Whether `slot` was [deferred](FirstPassPlanner::defer): its warmup was refused for
    /// spilling registers, and loaded its kernels all the same.
    pub deferred: bool,
}

/// How many candidates a first pass compiles together: in its first window, and in each window
/// after it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompileWindows {
    pub first_count: usize,
    pub later_count: usize,
}

/// Plans a batch's first pass: its candidates are measured one at a time in priority order, past
/// the ones their groups' patience skips, and compiled ahead of measuring, a window at a time. A
/// candidate whose warmup a race refused for spilling registers is [deferred](Self::defer) once:
/// placed again by its priority lowered for the spill, among the slots not planned yet.
///
/// Which candidates are measured, and so which can win, depends only on their order and their
/// measurements: the windows decide how many compile together, never what is measured. A window
/// holds no candidate that the groups' patience skips unless one before it improves, so a pass
/// their patience ends measured every candidate it compiled.
#[derive(Debug)]
pub struct FirstPassPlanner {
    patience: PatienceTracker,
    /// Whether each slot's kernels were compiled, by slot (Position Usage).
    compiled: Vec<bool>,
    /// Every slot once, in the order they are planned (Arrival Usage), a deferred one moved
    /// behind the planned ones (Position Usage).
    order: Vec<usize>,
    /// The position in `order` of the first slot not planned yet.
    next: usize,
    /// Each slot's priority, lowered by its deferral, `None` for an ungrouped slot (Position
    /// Usage).
    priorities: Vec<Option<i32>>,
    /// Whether each slot was deferred (Position Usage).
    deferred: Vec<bool>,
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
        let len = batch.entries.len();
        Self {
            min_measured_count: batch.min_measured_count(),
            compiled: vec![false; len],
            order: (0..len).collect(),
            next: 0,
            priorities: batch
                .entries
                .iter()
                .map(|entry| entry.priority.map(i32::from))
                .collect(),
            deferred: vec![false; len],
            patience,
            measured_count: 0,
            window: windows.first_count.max(1),
            later_window: windows.later_count.max(1),
        }
    }

    /// The next slot to measure, with the window to compile first when that slot is not compiled
    /// yet: the next slots in order from it that are neither compiled nor
    /// [skipped](Self::claim_window_from), as many as the window holds. `None` once every remaining
    /// slot is skipped.
    pub fn plan_next(&mut self) -> Option<FirstPassStep> {
        let position = (self.next..self.order.len()).find(|position| {
            let slot = self.order[*position];
            !self.patience.skips_slot(slot, self.priorities[slot])
        })?;
        self.next = position + 1;
        let slot = self.order[position];
        let compiled = self.compiled.get(slot).copied();
        let compile = if compiled.expect("a slot should be one of the batch's candidates") {
            Vec::new()
        } else {
            self.claim_window_from(position)
        };
        Some(FirstPassStep {
            slot,
            compile,
            deferred: self.deferred[slot],
        })
    }

    /// The slots planned so far, in the order they were planned.
    pub fn planned(&self) -> &[usize] {
        &self.order[..self.next]
    }

    /// Place the slot planned last, its warmup just refused for spilling registers as `report`
    /// says, again among the slots not planned yet: before the first whose priority is at or below
    /// its own lowered by the spill's [levels](spill_levels), or last where it has none. Answers
    /// whether it was placed: a slot already deferred once is not.
    ///
    /// # Panics
    ///
    /// When no slot was planned yet.
    pub fn defer(&mut self, report: &SpillReport) -> bool {
        let planned = self
            .next
            .checked_sub(1)
            .expect("a slot should be planned before it is deferred");
        let slot = self.order[planned];
        if self.deferred[slot] {
            return false;
        }
        self.deferred[slot] = true;
        self.order.remove(planned);
        self.next = planned;
        let priority = self.priorities[slot].map(|priority| priority - spill_levels(report));
        self.priorities[slot] = priority;
        let priorities = &self.priorities;
        let behind = |other: usize| match (priority, priorities[other]) {
            (Some(priority), Some(other)) => other <= priority,
            (Some(_), None) => true,
            (None, _) => false,
        };
        let position = (self.next..self.order.len())
            .find(|position| behind(self.order[*position]))
            .unwrap_or(self.order.len());
        self.order.insert(position, slot);
        true
    }

    /// Count the candidate at `slot` as measured, by its best first-pass time.
    pub fn record(&mut self, slot: usize, time: Duration) {
        self.measured_count += 1;
        self.patience.track(slot, time, self.priorities[slot]);
    }

    /// Whether a member under the time limit at `slot` ends only its groups
    /// ([`BoundReach::Group`](crate::tune::BoundReach::Group)), rather than the batch.
    pub fn ends_alone(&self, slot: usize) -> bool {
        self.patience.ends_alone(slot)
    }

    /// End every group that brought in `slot`, its member confirmed under the time limit: the
    /// pass goes on past the members they alone brought in.
    pub fn end_groups_of(&mut self, slot: usize) {
        self.patience.end_groups_of(slot);
    }

    /// Whether the pass skips the candidate at `slot`, every group that brought it in having
    /// ended.
    pub fn skips_slot(&self, slot: usize) -> bool {
        self.patience.skips_slot(slot, self.priorities[slot])
    }

    /// Whether the batch measured enough candidates for the bounds' time limit to end it.
    pub fn may_short_circuit(&self) -> bool {
        self.measured_count >= self.min_measured_count
    }
}

impl FirstPassPlanner {
    /// Mark the window starting at `position` in the order compiled, and return its slots,
    /// ascending: the ones not compiled yet that the pass would measure from there if none
    /// improved on its groups' leaders.
    fn claim_window_from(&mut self, position: usize) -> Vec<usize> {
        let mut forecast = self.patience.clone();
        let mut window = Vec::new();
        for &slot in &self.order[position..] {
            if window.len() == self.window {
                break;
            }
            let priority = self.priorities[slot];
            if forecast.skips_slot(slot, priority) {
                continue;
            }
            forecast.track_miss(slot, priority);
            let compiled = self
                .compiled
                .get_mut(slot)
                .expect("a window slot should be one of the batch's candidates");
            if !core::mem::replace(compiled, true) {
                window.push(slot);
            }
        }
        window.sort_unstable();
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
            ending_alone: Default::default(),
        }
    }

    fn patience(min_measured_count: usize, max_miss_count: usize) -> Patience {
        Patience {
            min_measured_count,
            max_miss_count,
            wait_for_priority_drop: false,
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

    /// 100 leads and three misses would end the group, so the first window holds four candidates.
    /// 90 leads after it, then 95 and 92 miss: one miss is left, and so is one candidate.
    #[test]
    fn a_window_stops_where_patience_would() {
        let (measured, windows) = walk(&batch(10, Some(patience(2, 3))), 8, &TIMES);

        assert_eq!(measured, vec![0, 1, 2, 3, 4]);
        assert_eq!(windows, vec![vec![0, 1, 2, 3], vec![4]]);
    }

    /// A group that finishes a level of priority before it stops compiles that whole level.
    #[test]
    fn a_window_holds_the_level_that_patience_finishes() {
        let mut batch = batch(
            6,
            Some(Patience {
                wait_for_priority_drop: true,
                ..patience(1, 1)
            }),
        );
        for (entry, priority) in batch.entries.iter_mut().zip([9, 8, 8, 8, 7, 7]) {
            entry.priority = Some(priority);
        }

        let (measured, windows) = walk(&batch, 6, &TIMES[2..8]);

        assert_eq!(measured, vec![0, 1, 2, 3]);
        assert_eq!(windows, vec![vec![0, 1, 2, 3]]);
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

    /// A batch of one ordered group without patience whose slots sit at `priorities`.
    fn prioritized(priorities: &[i8]) -> Batch {
        let group = GroupId(0);
        Batch {
            entries: priorities
                .iter()
                .enumerate()
                .map(|(index, priority)| BatchEntry {
                    index,
                    groups: vec![group],
                    priority: Some(*priority),
                })
                .collect(),
            patience: Default::default(),
            ending_alone: Default::default(),
        }
    }

    fn spilling(spill_store_bytes: u64) -> SpillReport {
        SpillReport {
            spill_store_bytes,
            scratch_bytes: spill_store_bytes,
        }
    }

    /// The slots a pass measures, each slot in `refused` deferred for its spill the first time it
    /// is planned.
    fn walk_refusing(planner: &mut FirstPassPlanner, refused: &[(usize, u64)]) -> Vec<usize> {
        let mut planned = Vec::new();
        let mut deferred = Vec::new();
        while let Some(step) = planner.plan_next() {
            let refusal = refused.iter().find(|(slot, _)| *slot == step.slot);
            if let Some((slot, bytes)) = refusal
                && !deferred.contains(slot)
            {
                deferred.push(*slot);
                assert!(planner.defer(&spilling(*bytes)));
                continue;
            }
            planner.record(step.slot, Duration::from_micros(1));
            planned.push(step.slot);
        }
        planned
    }

    /// A small spill costs one level: the slot goes behind the ones level with it, ahead of the
    /// one a level lower.
    #[test]
    fn a_slot_refused_for_a_small_spill_goes_behind_its_level() {
        let mut planner = FirstPassPlanner::new(&prioritized(&[9, 9, 9, 8, 7]), windows(5, 5));

        let planned = walk_refusing(&mut planner, &[(0, 8)]);

        assert_eq!(planned, vec![1, 2, 0, 3, 4]);
    }

    /// A spill of a kilobyte costs five levels: the slot goes behind every one predicted within
    /// sixty percent of it.
    #[test]
    fn a_slot_refused_for_a_large_spill_goes_further_back() {
        let mut planner =
            FirstPassPlanner::new(&prioritized(&[9, 8, 7, 6, 5, 4, 3]), windows(7, 7));

        let planned = walk_refusing(&mut planner, &[(0, 1024)]);

        assert_eq!(planned, vec![1, 2, 3, 4, 0, 5, 6]);
    }

    /// When every slot spills, each is placed again, and every one is measured.
    #[test]
    fn a_pass_whose_every_slot_spills_measures_every_slot() {
        let mut planner = FirstPassPlanner::new(&prioritized(&[9, 8, 7]), windows(3, 3));

        let planned = walk_refusing(&mut planner, &[(0, 8), (1, 8), (2, 8)]);

        assert_eq!(planned, vec![0, 1, 2]);
    }

    /// An ungrouped slot states no priority: deferred, it goes last.
    #[test]
    fn an_ungrouped_slot_refused_goes_last() {
        let mut planner = FirstPassPlanner::new(&batch_ungrouped(3), windows(3, 3));

        let planned = walk_refusing(&mut planner, &[(0, 8)]);

        assert_eq!(planned, vec![1, 2, 0]);
    }

    /// A batch of `len` ungrouped candidates.
    fn batch_ungrouped(len: usize) -> Batch {
        Batch {
            entries: (0..len)
                .map(|index| BatchEntry {
                    index,
                    groups: vec![],
                    priority: None,
                })
                .collect(),
            patience: Default::default(),
            ending_alone: Default::default(),
        }
    }

    /// A slot is deferred once: refused again, it is not placed again.
    #[test]
    fn a_slot_is_deferred_once() {
        let mut planner = FirstPassPlanner::new(&prioritized(&[9, 8]), windows(2, 2));
        let report = spilling(8);

        planner.plan_next();
        assert!(planner.defer(&report));
        let again = planner
            .plan_next()
            .expect("the deferred slot should come back");
        assert_eq!(
            again.slot, 0,
            "lowered to the next level, it goes ahead of it"
        );
        assert!(!planner.defer(&report));
    }

    /// The step that plans a deferred slot again says so, so its kernels are not warmed up again.
    #[test]
    fn a_deferred_slot_is_planned_again_as_deferred() {
        let mut planner = FirstPassPlanner::new(&prioritized(&[9, 9]), windows(2, 2));
        let first = planner
            .plan_next()
            .expect("the pass should plan its first slot");
        assert!(!first.deferred);
        assert!(planner.defer(&spilling(8)));

        let steps: Vec<(usize, bool)> = core::iter::from_fn(|| planner.plan_next())
            .map(|step| (step.slot, step.deferred))
            .collect();

        assert_eq!(steps, vec![(1, false), (0, true)]);
    }

    /// A grouped slot states a priority, so deferred, it still goes ahead of an ungrouped one.
    #[test]
    fn a_grouped_slot_refused_goes_ahead_of_an_ungrouped_one() {
        let mut batch = prioritized(&[9, 9]);
        batch.entries.push(BatchEntry {
            index: 2,
            groups: vec![],
            priority: None,
        });
        let mut planner = FirstPassPlanner::new(&batch, windows(3, 3));

        let planned = walk_refusing(&mut planner, &[(0, 8)]);

        assert_eq!(planned, vec![1, 0, 2]);
    }

    /// The slots planned so far come in plan order, a deferred one where it was planned again.
    #[test]
    fn the_planned_slots_follow_the_plan_order() {
        let mut planner = FirstPassPlanner::new(&prioritized(&[9, 9, 8]), windows(3, 3));

        walk_refusing(&mut planner, &[(0, 8)]);

        assert_eq!(planner.planned(), &[1, 0, 2]);
    }

    /// A deferred slot was compiled with its window: reaching it again compiles nothing.
    #[test]
    fn a_deferred_slot_compiles_nothing_again() {
        let mut planner = FirstPassPlanner::new(&prioritized(&[9, 9, 8]), windows(3, 3));
        let first = planner
            .plan_next()
            .expect("the pass should plan its first slot");
        assert_eq!(first.compile, vec![0, 1, 2]);
        assert!(planner.defer(&spilling(8)));

        let mut compiled = Vec::new();
        while let Some(step) = planner.plan_next() {
            compiled.extend(step.compile);
        }

        assert!(compiled.is_empty(), "compiled again: {compiled:?}");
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

    #[test]
    fn wait_for_priority_drop_finishes_the_tied_band_before_stopping() {
        let group = GroupId(0);
        let priorities = [64i8, 64, 64, 64, 64, 63, 62];
        let batch = Batch {
            entries: priorities
                .iter()
                .enumerate()
                .map(|(index, &priority)| BatchEntry {
                    index,
                    groups: vec![group],
                    priority: Some(priority),
                })
                .collect(),
            patience: [(
                group,
                Patience {
                    min_measured_count: 1,
                    max_miss_count: 2,
                    wait_for_priority_drop: true,
                },
            )]
            .into_iter()
            .collect(),
            ending_alone: Default::default(),
        };
        let (measured, _) = walk(&batch, 1, &[100, 120, 130, 140, 150, 50, 40]);

        assert_eq!(measured, vec![0, 1, 2, 3, 4]);
    }
}
