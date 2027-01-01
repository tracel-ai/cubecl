use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::Display;
use core::time::Duration;

pub use crate::profile::{Instant, TimingMethod};

use crate::work::Work;

#[cfg(feature = "std")]
pub use crate::profile::ProfileDuration;

/// Results of a benchmark run.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(new, Debug, Clone)]
pub struct BenchmarkDurations {
    /// How these durations were measured.
    pub timing_method: TimingMethod,
    /// All durations of the run, in the order they were benchmarked
    pub durations: Vec<Duration>,
}

impl BenchmarkDurations {
    /// Construct from a list of durations.
    pub fn from_durations(timing_method: TimingMethod, durations: Vec<Duration>) -> Self {
        Self {
            timing_method,
            durations,
        }
    }

    /// Returns a tuple of durations: (min, max, median)
    fn min_max_median_durations(&self) -> (Duration, Duration, Duration) {
        let mut sorted = self.durations.clone();
        sorted.sort();
        let min = *sorted.first().unwrap();
        let max = *sorted.last().unwrap();
        let median = *sorted.get(sorted.len() / 2).unwrap();
        (min, max, median)
    }

    /// Returns the median duration among all durations
    pub(crate) fn mean_duration(&self) -> Duration {
        self.durations.iter().sum::<Duration>() / self.durations.len() as u32
    }

    /// Returns the population standard deviation of the durations, in the unit of the mean.
    pub(crate) fn std_dev_duration(&self, mean: Duration) -> Duration {
        let mean = mean.as_secs_f64();
        let variance = self
            .durations
            .iter()
            .map(|duration| {
                let deviation = duration.as_secs_f64() - mean;
                deviation * deviation
            })
            .sum::<f64>()
            / self.durations.len() as f64;
        // A spread near `Duration::MAX` does not survive the round trip through `f64`.
        Duration::try_from_secs_f64(num_traits::Float::sqrt(variance)).unwrap_or(Duration::MAX)
    }
}

impl Display for BenchmarkDurations {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let computed = BenchmarkComputations::new(self);
        let BenchmarkComputations {
            mean,
            median,
            std_dev,
            min,
            max,
        } = computed;
        let num_sample = self.durations.len();
        let timing_method = self.timing_method;

        f.write_str(
            format!(
                "
―――――――― Result ―――――――――
  Timing      {timing_method}
  Samples     {num_sample}
  Mean        {mean:.3?}
  Std dev     {std_dev:.3?}
  Median      {median:.3?}
  Min         {min:.3?}
  Max         {max:.3?}
―――――――――――――――――――――――――"
            )
            .as_str(),
        )
    }
}

/// Computed values from benchmark durations.
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize, PartialEq, Eq)
)]
#[derive(Debug, Default, Clone)]
pub struct BenchmarkComputations {
    /// Mean of all the durations.
    pub mean: Duration,
    /// Median of all the durations.
    pub median: Duration,
    /// Population standard deviation of all the durations.
    pub std_dev: Duration,
    /// Minimum duration amongst all durations.
    pub min: Duration,
    /// Maximum duration amongst all durations.
    pub max: Duration,
}

impl BenchmarkComputations {
    /// Compute duration values and return a `BenchmarkComputations` struct
    pub fn new(durations: &BenchmarkDurations) -> Self {
        let mean = durations.mean_duration();
        let (min, max, median) = durations.min_max_median_durations();
        Self {
            mean,
            median,
            min,
            max,
            std_dev: durations.std_dev_duration(mean),
        }
    }

    /// Returns the score of the current benchmark.
    pub fn score(&self) -> u64 {
        // How much optimism we have regarding the benchmark.
        //
        // The higher the value, the more we prioritize the fastest run regardless of variation.
        const ALPHA: f64 = 0.8;

        let min_ns = self.min.as_nanos() as f64;
        let median_ns = self.median.as_nanos() as f64;
        let std_dev_ns = self.std_dev.as_nanos() as f64;
        let mean_ns = self.mean.as_nanos() as f64;

        // The base score is based on the fastest run and the median duration.
        let base_score = (min_ns * ALPHA) + (median_ns * (1.0 - ALPHA));

        // If the standard deviation is high relative to the mean,
        // we inflate the score (making it less desirable).
        let coefficient_of_variation = 1.0
            + (std_dev_ns
                / (
                    // The `1.0` is only for numerical stability with small numbers.
                    // Since we work with nanos, this is negligible.
                    1.0 + mean_ns
                ));

        // Return score (Lower is better)
        (base_score * coefficient_of_variation) as u64
    }
}

/// Launches the warmup makes however long they take: one to compile the kernel
/// and four to settle the device.
#[cfg(feature = "std")]
const MIN_WARMUP_RUNS: usize = 5;

/// Benchmark trait.
pub trait Benchmark {
    /// Benchmark input arguments.
    type Input: Clone;
    /// The benchmark output.
    type Output;

    /// Prepare the benchmark, run anything that is essential for the benchmark, but shouldn't
    /// count as included in the duration.
    ///
    /// # Notes
    ///
    /// This should not include warmup, the benchmark will be run at least one time without
    /// measuring the execution time.
    fn prepare(&self) -> Self::Input;

    /// Execute the benchmark and returns the logical output of the task executed.
    ///
    /// It is important to return the output since otherwise deadcode optimization might optimize
    /// away code that should be benchmarked.
    fn execute(&self, input: Self::Input) -> Result<Self::Output, String>;

    /// Wall clock the warmup holds the device for before sampling starts.
    ///
    /// A device takes hundreds of milliseconds to reach the clocks it sustains,
    /// and under half a second a GPU still samples a step low. `BENCH_WARMUP_MS`
    /// buys the wall clock back and pays in accuracy.
    fn warmup_budget(&self) -> Duration {
        const DEFAULT_MS: u64 = 500;
        #[cfg(feature = "std")]
        {
            Duration::from_millis(
                std::env::var("BENCH_WARMUP_MS")
                    .map(|val| str::parse::<u64>(&val).unwrap_or(DEFAULT_MS))
                    .unwrap_or(DEFAULT_MS),
            )
        }

        #[cfg(not(feature = "std"))]
        {
            Duration::from_millis(DEFAULT_MS)
        }
    }

    /// Number of samples per run required to have a statistical significance.
    fn num_samples(&self) -> usize {
        const DEFAULT: usize = 15;
        #[cfg(feature = "std")]
        {
            std::env::var("BENCH_NUM_SAMPLES")
                .map(|val| str::parse::<usize>(&val).unwrap_or(DEFAULT))
                .unwrap_or(DEFAULT)
        }

        #[cfg(not(feature = "std"))]
        {
            DEFAULT
        }
    }

    /// Name of the benchmark, should be short and it should match the name
    /// defined in the crate Cargo.toml
    fn name(&self) -> String;

    /// The options passed to the benchmark.
    fn options(&self) -> Option<String> {
        None
    }

    /// Shapes dimensions
    fn shapes(&self) -> Vec<Vec<usize>> {
        vec![]
    }

    /// The work one execution performs, for scoring the run against measured peak
    /// throughput. `None` when the benchmark has no such figure to report.
    ///
    /// One figure rather than per-resource bounds because this crate cannot name a
    /// throughput key. A bound builder that can, such as `roofline_bounds` in
    /// `cubecl-std`, splits it.
    fn work(&self) -> Option<Work> {
        None
    }

    /// Wait for computation to complete.
    ///
    /// # Errors
    ///
    /// When the work it waits on failed on the device: a launch whose kernel
    /// could not compile or run is often only heard of here, and an
    /// implementation returns that failure rather than panicking, so a sweep
    /// loses one benchmark instead of the whole run.
    fn sync(&self) -> Result<(), String>;

    /// Start measuring the computation duration.
    #[cfg(feature = "std")]
    fn profile(&self, args: Self::Input) -> Result<ProfileDuration, String> {
        self.profile_full(args)
    }

    /// Start measuring the computation duration. Use the full duration irregardless of whether
    /// device duration is available or not.
    #[cfg(feature = "std")]
    fn profile_full(&self, args: Self::Input) -> Result<ProfileDuration, String> {
        self.sync()?;
        let start_time = Instant::now();
        let out = self.execute(args)?;
        self.sync()?;
        core::mem::drop(out);
        Ok(ProfileDuration::new_system_time(start_time, Instant::now()))
    }

    /// Run the benchmark a number of times.
    #[allow(unused_variables)]
    fn run(&self, timing_method: TimingMethod) -> Result<BenchmarkDurations, String> {
        #[cfg(not(feature = "std"))]
        panic!("Attempting to run benchmark in a no-std environment");

        #[cfg(feature = "std")]
        {
            let execute = |args: &Self::Input| {
                let profile: Result<ProfileDuration, String> = match timing_method {
                    TimingMethod::System => self.profile_full(args.clone()),
                    TimingMethod::Device => self.profile(args.clone()),
                };
                let profile = match profile {
                    Ok(val) => val,
                    Err(err) => return Err(err),
                };
                // A window that carried no measurement is a failed run here, not
                // a fast one: this harness has an error channel, so it uses it
                // rather than letting an absence become a zero in `durations`.
                crate::future::block_on(profile.resolve()).ok_or_else(|| {
                    alloc::string::String::from("the profiled window carried no measurement")
                })
            };
            let args = self.prepare();

            // Compiles on the first launch, then holds the device until it
            // answers at the clocks a sampled run will see.
            let budget = self.warmup_budget();
            let warmup = Instant::now();
            let (mut warmups, mut failures) = (0, 0);
            while warmups < MIN_WARMUP_RUNS || warmup.elapsed() < budget {
                let warmed: Result<crate::profile::ProfileTicks, String> = execute(&args);

                match warmed {
                    Ok(_) => warmups += 1,
                    // Stopping on one failure would leave the samples reading
                    // cold clocks and report that as the kernel's speed.
                    Err(_) => {
                        failures += 1;

                        if failures >= MIN_WARMUP_RUNS {
                            break;
                        }
                    }
                }
            }

            // Real execution.
            let mut durations = Vec::with_capacity(self.num_samples());
            for _ in 0..self.num_samples() {
                match execute(&args) {
                    Ok(val) => durations.push(val.duration()),
                    Err(err) => {
                        return Err(err);
                    }
                }
            }

            Ok(BenchmarkDurations {
                timing_method,
                durations,
            })
        }
    }
}

/// Result of a benchmark run, with metadata
#[derive(Clone)]
pub struct BenchmarkResult {
    /// Individual raw results of the run
    pub raw: BenchmarkDurations,
    /// Computed values for the run
    pub computed: BenchmarkComputations,
    /// Git commit hash of the commit in which the run occurred
    pub git_hash: String,
    /// Name of the benchmark
    pub name: String,
    /// Options passed to the benchmark
    pub options: Option<String>,
    /// Shape dimensions
    pub shapes: Vec<Vec<usize>>,
    /// Time just before the run
    pub timestamp: u128,
}

impl Display for BenchmarkResult {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(
            format!(
                "
        Timestamp: {}
        Git Hash: {}
        Benchmarking - {}{}
        ",
                self.timestamp, self.git_hash, self.name, self.raw
            )
            .as_str(),
        )
    }
}

#[cfg(feature = "std")]
/// Runs the given benchmark on the device and prints result and information.
pub fn run_benchmark<BM>(benchmark: BM) -> Result<BenchmarkResult, String>
where
    BM: Benchmark,
{
    use std::string::ToString;

    let timestamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis();
    let output = std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .unwrap();
    let git_hash = String::from_utf8(output.stdout).unwrap().trim().to_string();
    let durations = benchmark.run(TimingMethod::System)?;

    Ok(BenchmarkResult {
        raw: durations.clone(),
        computed: BenchmarkComputations::new(&durations),
        git_hash,
        name: benchmark.name(),
        options: benchmark.options(),
        shapes: benchmark.shapes(),
        timestamp,
    })
}

#[cfg(test)]
#[cfg(feature = "std")]
mod tests {
    use super::*;
    use alloc::vec;
    use core::cell::Cell;

    /// A device that answers in whatever time it is given, counting the
    /// launches it was asked for.
    struct TimedBench {
        per_execution: Duration,
        executions: Cell<usize>,
        /// Launches that fail before any of them succeed.
        failures: Cell<usize>,
        /// Syncs that report a device fault before any of them succeed.
        sync_failures: Cell<usize>,
    }

    impl TimedBench {
        fn new(per_execution: Duration) -> Self {
            Self {
                per_execution,
                executions: Cell::new(0),
                failures: Cell::new(0),
                sync_failures: Cell::new(0),
            }
        }

        fn failing(self, launches: usize) -> Self {
            self.failures.set(launches);

            self
        }

        fn faulting(self, syncs: usize) -> Self {
            self.sync_failures.set(syncs);

            self
        }
    }

    impl Benchmark for TimedBench {
        type Input = ();
        type Output = ();

        fn prepare(&self) -> Self::Input {}

        fn execute(&self, _input: Self::Input) -> Result<Self::Output, String> {
            self.executions.set(self.executions.get() + 1);

            if self.failures.get() > 0 {
                self.failures.set(self.failures.get() - 1);

                return Err(String::from("the launch failed"));
            }

            let start = Instant::now();
            while start.elapsed() < self.per_execution {}

            Ok(())
        }

        fn num_samples(&self) -> usize {
            1
        }

        fn name(&self) -> String {
            "timed".into()
        }

        fn sync(&self) -> Result<(), String> {
            if self.sync_failures.get() == 0 {
                return Ok(());
            }
            self.sync_failures.set(self.sync_failures.get() - 1);

            Err(String::from("the device faulted"))
        }
    }

    /// The warmup is there to lift a device off its idle clocks, which takes
    /// hundreds of milliseconds whatever the kernel costs. Counted in launches
    /// it would leave a fast one sampled cold.
    #[test_log::test]
    fn a_kernel_the_launch_count_cannot_warm_is_held_for_the_budget() {
        let bench = TimedBench::new(Duration::ZERO);
        let start = Instant::now();

        bench.run(TimingMethod::System).expect("the bench runs");

        assert!(
            start.elapsed() >= bench.warmup_budget(),
            "warmed {:?}",
            start.elapsed()
        );
        assert!(bench.executions.get() > MIN_WARMUP_RUNS);
    }

    /// One launch failing is not the device saying no, and cutting the warmup
    /// there would leave the samples reading idle clocks and report that as the
    /// kernel's speed.
    #[test_log::test]
    fn one_failed_launch_does_not_end_the_warmup() {
        let bench = TimedBench::new(Duration::ZERO).failing(1);
        let start = Instant::now();

        bench.run(TimingMethod::System).expect("the bench runs");

        assert!(start.elapsed() >= bench.warmup_budget(), "left early");
    }

    /// A kernel that cannot run at all stops after the launches its warmup owed
    /// it, rather than spending the whole budget failing.
    #[test_log::test]
    fn a_launch_that_always_fails_stops_the_warmup() {
        let bench = TimedBench::new(Duration::ZERO).failing(usize::MAX);
        let start = Instant::now();

        assert!(bench.run(TimingMethod::System).is_err());
        assert!(start.elapsed() < bench.warmup_budget(), "kept failing");
    }

    /// A fault the device reports only at a sync is the benchmark's failure,
    /// returned to the sweep rather than ending it.
    #[test_log::test]
    fn a_fault_heard_at_sync_fails_the_run() {
        let bench = TimedBench::new(Duration::ZERO).faulting(usize::MAX);

        assert!(bench.run(TimingMethod::System).is_err());
    }

    /// A budget that added launches to a kernel already filling it would make
    /// every slow row pay a warmup it does not need.
    #[test_log::test]
    fn a_kernel_that_fills_the_budget_pays_no_extra_launch() {
        let mut bench = TimedBench::new(Duration::ZERO);
        bench.per_execution = bench.warmup_budget() / 4;

        let durations = bench.run(TimingMethod::System).expect("the bench runs");

        assert_eq!(
            bench.executions.get(),
            MIN_WARMUP_RUNS + durations.durations.len()
        );
    }

    #[test_log::test]
    fn test_min_max_median_durations_even_number_of_samples() {
        let durations = BenchmarkDurations {
            timing_method: TimingMethod::System,
            durations: vec![
                Duration::new(10, 0),
                Duration::new(20, 0),
                Duration::new(30, 0),
                Duration::new(40, 0),
                Duration::new(50, 0),
            ],
        };
        let (min, max, median) = durations.min_max_median_durations();
        assert_eq!(min, Duration::from_secs(10));
        assert_eq!(max, Duration::from_secs(50));
        assert_eq!(median, Duration::from_secs(30));
    }

    #[test_log::test]
    fn test_min_max_median_durations_odd_number_of_samples() {
        let durations = BenchmarkDurations {
            timing_method: TimingMethod::System,
            durations: vec![
                Duration::new(18, 5),
                Duration::new(20, 0),
                Duration::new(30, 0),
                Duration::new(40, 0),
            ],
        };
        let (min, max, median) = durations.min_max_median_durations();
        assert_eq!(min, Duration::from_nanos(18000000005_u64));
        assert_eq!(max, Duration::from_secs(40));
        assert_eq!(median, Duration::from_secs(30));
    }

    #[test_log::test]
    fn test_mean_duration() {
        let durations = BenchmarkDurations {
            timing_method: TimingMethod::System,
            durations: vec![
                Duration::new(10, 0),
                Duration::new(20, 0),
                Duration::new(30, 0),
                Duration::new(40, 0),
            ],
        };
        let mean = durations.mean_duration();
        assert_eq!(mean, Duration::from_secs(25));
    }

    #[test_log::test]
    fn test_std_dev_duration() {
        let durations = BenchmarkDurations {
            timing_method: TimingMethod::System,
            durations: vec![
                Duration::new(10, 0),
                Duration::new(20, 0),
                Duration::new(30, 0),
                Duration::new(40, 0),
                Duration::new(50, 0),
            ],
        };
        let mean = durations.mean_duration();
        let std_dev = durations.std_dev_duration(mean);
        assert_eq!(std_dev, Duration::from_secs_f64(200f64.sqrt()));
    }

    #[test_log::test]
    fn the_score_penalizes_the_spread_of_microsecond_samples() {
        let computed = |micros: [u64; 2]| {
            BenchmarkComputations::new(&BenchmarkDurations::from_durations(
                TimingMethod::System,
                micros.map(Duration::from_micros).to_vec(),
            ))
        };

        let noisy = computed([10, 30]);
        assert_eq!(noisy.std_dev, Duration::from_micros(10));
        // A base score of 14 000 ns, inflated by a spread of half the mean.
        assert!((20_990..=21_000).contains(&noisy.score()), "{noisy:?}");

        let steady = computed([15, 15]);
        assert_eq!(steady.std_dev, Duration::ZERO);
        assert_eq!(steady.score(), 15_000);
    }
}
