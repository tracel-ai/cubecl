use alloc::string::String;
use alloc::vec::Vec;
use core::time::Duration;
use cubecl_common::benchmark::{BenchmarkComputations, BenchmarkDurations};
use cubecl_common::profile::ProfileDuration;

#[cfg(not(target_family = "wasm"))]
use cubecl_common::device::ServiceId;

#[cfg(not(target_family = "wasm"))]
use crate::server::ServerError;

use crate::tune::cache::tracker::TuneAnswer;
use crate::tune::drive::settler::TuneSettler;
use crate::tune::log::tune_logger::TuneLogger;
use crate::tune::measure::outcome::best_scored;
use crate::tune::measure::sample_time::sample_time;
#[cfg(not(target_family = "wasm"))]
use crate::tune::plan::batch::Batch;
use crate::tune::{AutotuneError, AutotuneKey, AutotuneOutcome, AutotuneResult};

/// One candidate of a fixed-count batch, launched.
pub enum LaunchedBench {
    /// Its samples are queued.
    Queued(QueuedBench),
    /// It failed to launch, so its result is known already.
    Failed(ResolvedBench),
}

#[cfg(target_family = "wasm")]
impl LaunchedBench {
    /// Whether its samples are queued.
    pub fn is_queued(&self) -> bool {
        matches!(self, Self::Queued(_))
    }

    /// Its result, where it failed to launch.
    pub fn into_failed(self) -> Option<ResolvedBench> {
        match self {
            Self::Queued(_) => None,
            Self::Failed(resolved) => Some(resolved),
        }
    }
}

/// A candidate whose samples are queued and not resolved yet.
pub struct QueuedBench {
    pub index: usize,
    pub name: String,
    /// The candidate's samples, in the order they were queued (Arrival Usage).
    pub profiles: Vec<ProfileDuration>,
    /// Time spent launching, when steps are being logged. The samples are still unresolved at that
    /// point, so the resolution wait is added before it is reported.
    pub launch: Option<Duration>,
}

/// A candidate's result, and the step it logs.
pub struct ResolvedBench {
    pub index: usize,
    /// The candidate's name and what it cost, when steps are being logged.
    pub step: Option<(String, Duration)>,
    pub result: AutotuneResult,
}

/// Commits a tune: resolves the samples still queued, picks the winner, and hands it to the
/// [`TuneSettler`]. Holds no borrow, so the browser event loop can run it.
pub struct TuneCommitter<K: AutotuneKey> {
    key: K,
    /// Each candidate's result, by tunable index (Position Usage).
    results: Vec<AutotuneResult>,
    /// Every tunable index, in the order the plan releases them (Arrival Usage): the order a tune
    /// that measured nothing falls back in.
    plan_order: Vec<usize>,
    logger: TuneLogger,
    settler: TuneSettler<K>,
}

impl<K: AutotuneKey> TuneCommitter<K> {
    /// A committer of the tune of `key`, every one of `names` skipped until its result is
    /// recorded, which falls back on the candidates in `plan_order` when nothing measured.
    pub fn new<'n>(
        key: K,
        names: impl Iterator<Item = &'n str>,
        plan_order: impl Iterator<Item = usize>,
        logger: TuneLogger,
        settler: TuneSettler<K>,
    ) -> Self {
        Self {
            key,
            results: names
                .map(|name| AutotuneResult::from_error(AutotuneError::Skip { name: name.into() }))
                .collect(),
            plan_order: plan_order.collect(),
            logger,
            settler,
        }
    }

    #[cfg(not(target_family = "wasm"))]
    pub fn results(&self) -> &[AutotuneResult] {
        &self.results
    }

    /// Every candidate's result, for a strategy that writes them in place.
    #[cfg(not(target_family = "wasm"))]
    pub fn results_mut(&mut self) -> &mut [AutotuneResult] {
        &mut self.results
    }

    /// [`record_bench`] into the committer's logger and results.
    pub fn record_bench(&mut self, bench: ResolvedBench) {
        record_bench(&mut self.logger, &mut self.results, bench);
    }

    /// Resolve every bench of `launched` ([`resolve_benches`]), and [record](Self::record_bench)
    /// each in launch order.
    pub async fn record_launched(&mut self, launched: Vec<LaunchedBench>) {
        for bench in resolve_benches(launched).await {
            self.record_bench(bench);
        }
    }

    /// [`TuneLogger::log_step`].
    #[cfg(not(target_family = "wasm"))]
    pub fn log_step(&mut self, name: String, duration: Duration) {
        self.logger.log_step(name, duration);
    }

    /// [`TuneLogger::log_short_circuit`].
    #[cfg(not(target_family = "wasm"))]
    pub fn log_short_circuit(&mut self, name: String) {
        self.logger.log_short_circuit(name);
    }

    /// The batch of the second round of a tune whose races measured no candidate: every candidate
    /// they refused for spilling registers ([`spilling_candidates`]), in plan order, to be raced
    /// again sharing their device so that they load with their spills. `None` when a candidate
    /// measured or none was refused.
    #[cfg(not(target_family = "wasm"))]
    pub fn spilling_round(&self) -> Option<Batch> {
        spilling_candidates(&self.results, &self.plan_order).map(Batch::unconditional)
    }

    /// Warn that every candidate of the tune spilled registers or failed, and that the
    /// `spilling` ones are measured with their spills: once per key, as its one tune runs it.
    #[cfg(not(target_family = "wasm"))]
    pub fn warn_spilling_round(&self, spilling: &Batch) {
        let indices: Vec<usize> = spilling.indices().collect();
        log::warn!(
            "Autotune measured no candidate for key {:?}: every candidate spilled registers, refused by its race, or failed. Measuring the candidates that spill, {indices:?}, with their spills.",
            self.key
        );
    }

    /// [`TuneSettler::stop_on_lost_card`], logging the `lost` device's fault.
    #[cfg(not(target_family = "wasm"))]
    pub fn stop_on_lost_card(self, service: ServiceId, lost: ServerError) -> TuneAnswer {
        log::error!(
            "Autotune of {} stopped, the device is lost: {lost}",
            self.key
        );
        self.settler
            .stop_on_lost_card(service, &self.key, &self.logger)
    }

    /// Commit the tune, `pending` the benches of its last batch still queued and `winner` the
    /// candidate its strategy made win, if it made one: inline natively, on the browser event
    /// loop on wasm, where it answers [`Pending`](TuneAnswer::Pending) until then.
    ///
    /// A tune that measured nothing has a winner that executed unmeasured
    /// ([`unmeasured_winner`]).
    pub fn commit(self, pending: Vec<LaunchedBench>, winner: Option<usize>) -> TuneAnswer {
        #[cfg(target_family = "wasm")]
        {
            wasm_bindgen_futures::spawn_local(async move {
                self.commit_resolved(pending, winner).await;
            });
            TuneAnswer::Pending
        }

        #[cfg(not(target_family = "wasm"))]
        {
            cubecl_environment::future::block_on(self.commit_resolved(pending, winner))
        }
    }
}

impl<K: AutotuneKey> TuneCommitter<K> {
    async fn commit_resolved(
        mut self,
        pending: Vec<LaunchedBench>,
        winner: Option<usize>,
    ) -> TuneAnswer {
        self.record_launched(pending).await;

        let winner_index = winner
            .or_else(|| best_scored(self.results.iter()))
            .unwrap_or_else(|| unmeasured_winner(&self.key, &self.results, &self.plan_order));
        // A winner whose own outcome is an error is one picked with nothing measured:
        // it executed but could not be timed, or a race refused it for spilling.
        let unmeasured = self
            .results
            .get(winner_index)
            .expect("a winner index should be one of the set's candidates")
            .outcome
            .is_err();
        self.settler.settle(
            self.key,
            self.results,
            winner_index,
            unmeasured,
            &self.logger,
        );

        TuneAnswer::Hit { winner_index }
    }
}

/// Resolve every bench of `pending`, together, in launch order.
///
/// Each benchmark is timed on its own rather than timing the loop: the profiles were all queued
/// before any of them was polled, so awaiting them in turn would charge the first benchmark for
/// draining the whole device queue and report the rest as free.
pub async fn resolve_benches(
    pending: impl IntoIterator<Item = LaunchedBench>,
) -> Vec<ResolvedBench> {
    futures_util::future::join_all(pending.into_iter().map(resolve_bench)).await
}

/// What `bench` measured: its samples resolved where they were queued.
pub async fn resolve_bench(bench: LaunchedBench) -> ResolvedBench {
    match bench {
        LaunchedBench::Queued(queued) => resolve_queued(queued).await,
        LaunchedBench::Failed(resolved) => resolved,
    }
}

/// Log the step of `bench`, and keep its result in `results` at its index.
pub fn record_bench(logger: &mut TuneLogger, results: &mut [AutotuneResult], bench: ResolvedBench) {
    if let Some((name, duration)) = bench.step {
        logger.log_step(name, duration);
    }
    *results
        .get_mut(bench.index)
        .expect("a bench should be one of the set's candidates") = bench.result;
}

/// The candidates of `results` a race refused for spilling registers, in `plan_order`, where
/// none of `results` measured and one was refused: those a tune measures again in a race that
/// loads them with their spills, so a tune whose every candidate spills is still decided on its
/// measurements. `None` otherwise: a candidate that measured always wins over one that spills.
#[cfg(not(target_family = "wasm"))]
pub fn spilling_candidates(results: &[AutotuneResult], plan_order: &[usize]) -> Option<Vec<usize>> {
    if results.iter().any(|result| result.outcome.is_ok()) {
        return None;
    }
    let refused: Vec<usize> = plan_order
        .iter()
        .copied()
        .filter(|index| {
            results
                .get(*index)
                .is_some_and(AutotuneResult::refused_for_spilling)
        })
        .collect();
    (!refused.is_empty()).then_some(refused)
}

/// The candidate a tune that measured nothing decides, the first in `plan_order` of: those that
/// executed but could not be measured, then those a race refused for spilling registers.
///
/// A tune measures the candidates its races refused for spilling a second time, in a race that
/// loads them with their spills ([`spilling_candidates`]), before it falls back here: a refused
/// candidate is decided unmeasured only where that second race measured none of them either.
///
/// A timing failure — a profiling hiccup, timestamp query sets on a busy stream — leaves a usable
/// kernel: deciding it unmeasured beats panicking the device thread, since a dead tune poisons
/// every stream sharing it, and the winner's kernel executes for real right after, where it fails
/// exactly as a measured one would if it truly cannot run. So does a spill refusal: only a race
/// refuses a kernel for spilling, and outside it the kernel loads and runs with its spills. A
/// rejection, a panic, any other launch failure, a skip, an unheld device or an unopened profile
/// says the kernel did not run or runs wrong: deciding it would fail the same way.
///
/// # Panics
///
/// When no candidate of `results` executed unmeasured or was refused for spilling: the plan's
/// candidates end as [`LocalTuner::execute`](crate::tune::LocalTuner::execute)'s third
/// Assumption says.
pub fn unmeasured_winner<K: core::fmt::Debug>(
    key: &K,
    results: &[AutotuneResult],
    plan_order: &[usize],
) -> usize {
    let first_in_plan = |falls_back: fn(&AutotuneResult) -> bool| {
        plan_order
            .iter()
            .copied()
            .find(|index| results.get(*index).is_some_and(falls_back))
    };
    if let Some(index) = first_in_plan(AutotuneResult::executed_unmeasured) {
        log::warn!(
            "Autotune measured no candidate for key {key:?}; deciding candidate {index} unmeasured.\n - results: {results:?}"
        );
        return index;
    }
    let index = first_in_plan(AutotuneResult::refused_for_spilling).unwrap_or_else(|| {
        panic!(
            "Can't execute the autotune plan for key: {key:?}: some candidate the plan schedules should be measured, execute with only its timing failed, or be refused for spilling\n - results: {results:?}"
        )
    });
    log::warn!(
        "Autotune measured no candidate for key {key:?}, not even those its race refused for spilling registers; deciding candidate {index} unmeasured, to run with its spills.\n - results: {results:?}"
    );
    index
}

/// Await every sample of a queued benchmark and fold them into one result, its step charged the
/// resolution wait.
///
/// The samples are resolved concurrently: a profile only submits its readback when first polled,
/// so awaiting them one by one would serialize a device round-trip per sample.
async fn resolve_queued(bench: QueuedBench) -> ResolvedBench {
    let started = cubecl_common::profile::Instant::now();
    let QueuedBench {
        index,
        name,
        profiles,
        launch,
    } = bench;
    let result = resolve_samples(index, name.clone(), profiles).await;
    ResolvedBench {
        index,
        step: launch.map(|launch| (name, launch + started.elapsed())),
        result,
    }
}

/// What the samples `profiles` of the candidate `name`, at `index`, measured.
async fn resolve_samples(
    index: usize,
    name: String,
    profiles: Vec<ProfileDuration>,
) -> AutotuneResult {
    let timing_method = profiles
        .first()
        .expect("a queued bench should hold a sample: a benchmark that queued answers at least one")
        .timing_method();

    // One sample that is no time disqualifies the candidate, the way one failed sample does.
    // Dropping it and averaging the rest would let a candidate whose window went untimed be
    // judged on its remaining runs.
    let Some(durations) =
        futures_util::future::join_all(profiles.into_iter().map(ProfileDuration::resolve))
            .await
            .into_iter()
            .map(sample_time)
            .collect::<Option<Vec<Duration>>>()
    else {
        return AutotuneResult::from_error(AutotuneError::NotMeasured { name });
    };

    AutotuneResult::from_outcome(AutotuneOutcome::new(
        name,
        index,
        BenchmarkComputations::new(&BenchmarkDurations::from_durations(
            timing_method,
            durations,
        )),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn failed(error: AutotuneError) -> AutotuneResult {
        AutotuneResult::from_error(error)
    }

    fn unknown() -> AutotuneError {
        AutotuneError::Unknown {
            name: "untimed".into(),
            err: "no timestamp query".into(),
        }
    }

    #[test]
    fn a_candidate_that_panicked_never_wins_unmeasured() {
        let panicked = failed(AutotuneError::Panicked {
            name: "panicked".into(),
            message: "the block divides the vector".into(),
        });

        assert_eq!(
            unmeasured_winner(&"key", &[panicked, failed(unknown())], &[0, 1]),
            1
        );
    }

    #[test]
    #[should_panic(expected = "should be measured")]
    fn a_held_plan_where_nothing_executed_panics() {
        let launch = failed(AutotuneError::Skip {
            name: "skipped".into(),
        });

        unmeasured_winner(&"key", &[launch], &[0]);
    }

    #[test]
    fn a_rejection_never_wins_unmeasured() {
        let rejected = failed(AutotuneError::Rejected {
            name: "rejects".into(),
            reason: "not this shape".into(),
        });

        assert_eq!(
            unmeasured_winner(&"key", &[rejected, failed(unknown())], &[0, 1]),
            1
        );
    }

    #[test]
    #[should_panic(expected = "should be measured")]
    fn a_plan_the_device_could_not_be_held_for_panics() {
        let unheld = failed(AutotuneError::HoldFailed {
            name: "unheld".into(),
            reason: "the device thread is gone".into(),
        });

        unmeasured_winner(&"key", &[unheld], &[0]);
    }

    fn refused() -> AutotuneError {
        AutotuneError::LaunchFailed {
            name: "spills".into(),
            error: crate::server::LaunchError::CompilationError(
                crate::compiler::CompilationError::RegisterSpill {
                    kernel: "spills".into(),
                    report: crate::compiler::SpillReport {
                        spill_store_bytes: 4,
                        scratch_bytes: 64,
                    },
                },
            ),
        }
    }

    #[test]
    fn a_candidate_refused_for_spilling_wins_when_nothing_else_can() {
        let rejected = failed(AutotuneError::Rejected {
            name: "rejects".into(),
            reason: "not this shape".into(),
        });

        assert_eq!(
            unmeasured_winner(&"key", &[rejected, failed(refused())], &[0, 1]),
            1
        );
    }

    #[test]
    fn the_first_refused_candidate_in_plan_order_wins() {
        let results = [failed(refused()), failed(refused()), failed(refused())];

        assert_eq!(unmeasured_winner(&"key", &results, &[2, 0, 1]), 2);
    }

    #[test]
    fn an_executed_candidate_wins_over_a_refused_one() {
        assert_eq!(
            unmeasured_winner(&"key", &[failed(refused()), failed(unknown())], &[0, 1]),
            1
        );
    }

    #[test]
    fn the_first_executed_candidate_in_plan_order_wins() {
        assert_eq!(
            unmeasured_winner(&"key", &[failed(unknown()), failed(unknown())], &[1, 0]),
            1
        );
    }

    /// A result of the candidate at `index` that measured.
    fn measured(index: usize) -> AutotuneResult {
        AutotuneResult::from_outcome(AutotuneOutcome::new(
            alloc::format!("k{index}"),
            index,
            BenchmarkComputations::new(&BenchmarkDurations::from_durations(
                cubecl_common::profile::TimingMethod::System,
                alloc::vec![Duration::from_micros(10)],
            )),
        ))
    }

    #[test]
    fn a_race_that_measured_nothing_measures_its_spilling_candidates_in_plan_order() {
        let rejected = failed(AutotuneError::Rejected {
            name: "rejects".into(),
            reason: "not this shape".into(),
        });
        let results = [failed(refused()), rejected, failed(refused())];

        assert_eq!(
            spilling_candidates(&results, &[2, 1, 0]),
            Some(alloc::vec![2, 0])
        );
    }

    #[test]
    fn a_race_where_a_candidate_measured_runs_no_spilling_round() {
        let results = [failed(refused()), measured(1)];

        assert_eq!(spilling_candidates(&results, &[0, 1]), None);
    }

    #[test]
    fn a_race_that_refused_nothing_for_spilling_runs_no_spilling_round() {
        assert_eq!(spilling_candidates(&[failed(unknown())], &[0]), None);
    }

    /// A sample of `micros` timed by the system clock.
    fn sample(micros: u64) -> ProfileDuration {
        let start = cubecl_common::profile::Instant::now();
        ProfileDuration::new_system_time(start, start + Duration::from_micros(micros))
    }

    fn queued(profiles: Vec<ProfileDuration>) -> LaunchedBench {
        LaunchedBench::Queued(QueuedBench {
            index: 0,
            name: "k0".into(),
            profiles,
            launch: None,
        })
    }

    #[test]
    fn a_queued_bench_resolves_to_what_its_samples_measured() {
        let resolved =
            cubecl_environment::future::block_on(resolve_bench(queued(alloc::vec![sample(3)])));

        assert!(resolved.result.outcome.is_ok());
    }

    #[test]
    fn a_sample_that_is_no_time_leaves_its_bench_unmeasured() {
        let resolved = cubecl_environment::future::block_on(resolve_bench(queued(alloc::vec![
            sample(3),
            sample(0)
        ])));

        assert!(matches!(
            resolved.result.outcome,
            Err(AutotuneError::NotMeasured { .. })
        ));
    }

    #[test]
    fn a_bench_that_failed_to_launch_resolves_to_its_result() {
        let failure = ResolvedBench {
            index: 0,
            step: None,
            result: failed(unknown()),
        };

        let resolved =
            cubecl_environment::future::block_on(resolve_bench(LaunchedBench::Failed(failure)));

        assert!(resolved.result.outcome.is_err());
    }
}

#[cfg(test)]
mod tests_with_logger;
