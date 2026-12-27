use super::{LogLevel, LoggerConfig};

/// How autotune benchmarks its candidates, how hard it tries, and where it reports.
#[derive(Default, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct AutotuneConfig {
    /// Where the autotune log goes, and how much it says.
    #[serde(default)]
    pub logger: LoggerConfig<AutotuneLogLevel>,

    /// Where to write one [`LoggedTune`](crate::tune::LoggedTune) per tune, as
    /// JSON, for a tool to read back.
    ///
    /// Independent of [`logger`](Self::logger), because the two answer different questions and both
    /// can be wanted at once: the logger's level says how much to tell a human, `tunes` says
    /// where to put the machine-readable account.
    ///
    /// Also read under its earlier names, `decisions` and `recorder`.
    #[serde(default)]
    #[serde(alias = "decisions", alias = "recorder")]
    pub tunes: LoggerConfig<LoggedTuneLevel>,

    /// How hard autotune tries, `balanced` unless configured.
    #[serde(default)]
    pub level: AutotuneLevel,

    /// Override for the fraction of modeled peak throughput a candidate must reach to
    /// short-circuit a tuning round, independent of [`level`](Self::level)'s key anchoring.
    ///
    /// When `None`, the fraction comes from [`Thresholds::for_level`](crate::tune::Thresholds::for_level).
    /// Ignored at [`AutotuneLevel::Full`], which stays unbounded so every candidate is measured.
    #[serde(default)]
    pub threshold_fraction: Option<f32>,

    /// Whether to disable the persistent cache of autotune results.
    ///
    /// The in-memory cache is unaffected: a key is still tuned only once per process.
    #[serde(default)]
    pub disable_cache: bool,

    /// Whether to disable the short circuit logic during autotuning.
    #[serde(default)]
    pub disable_short_circuit: bool,

    /// Whether to skip racing candidates and elect the first candidate in plan order that accepts
    /// the call without error, suppressing live throughput probes during planning.
    ///
    /// Existing entries in the persistent store still serve their keys; an unmeasured winner is
    /// kept in memory only and never written to the persistent store. No warmup or race runs to
    /// catch asynchronous server compilation or register-spill failures: callers assume the first
    /// planned candidate that returns `Ok` can compile and launch on the target device, as an
    /// asynchronous failure otherwise taints the output, counts as a work compilation failure, and
    /// leaves that candidate cached as the winner.
    #[serde(default)]
    pub disable_races: bool,

    /// Sampling budget and elimination thresholds used while benchmarking candidates.
    #[serde(default)]
    pub bench: BenchConfig,
}

/// Controls how many samples autotune collects per candidate and when candidates are dropped.
///
/// Only [`max_sample_count`](Self::max_sample_count) and [`adaptive`](Self::adaptive) mean anything to the
/// fixed-count pass; the rest describe elimination, which only the adaptive scheduler performs.
/// Each field says so, because a knob that silently does nothing on the strategy actually running
/// is worse than no knob at all — and `adaptive` is native-only, so on wasm that is every run.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct BenchConfig {
    /// Samples every surviving candidate gets before any is eliminated by
    /// [`speed_factor`](Self::speed_factor). One is enough to rule out a candidate many times
    /// slower than the best whose samples are long.
    ///
    /// Adaptive only: the fixed-count pass eliminates nothing, so every candidate gets
    /// [`max_sample_count`](Self::max_sample_count) regardless.
    pub min_sample_count: usize,

    /// Upper bound on samples collected for a single candidate.
    ///
    /// Read by both strategies: the ceiling for the adaptive scheduler, and the flat count for
    /// the fixed pass, which has no elimination to spend a smaller budget on.
    pub max_sample_count: usize,

    /// Samples that must independently land under the time limit to short circuit.
    ///
    /// A short circuit decision is written to the persistent cache and reused on later runs, so
    /// it is confirmed rather than taken from a single possibly-lucky sample.
    ///
    /// Adaptive only: the fixed pass has the whole sample set in hand before it tests the limit,
    /// so it has nothing to confirm.
    pub short_circuit_sample_count: usize,

    /// How many times slower than the current best a candidate may be before elimination.
    ///
    /// Adaptive only. Values below `1.0` are read as `1.0`, which eliminates every candidate
    /// slower than the leader that the survivor floor allows.
    pub speed_factor: f64,

    /// Whether to use the adaptive round robin benchmark instead of a fixed sample count.
    ///
    /// Ignored on wasm, which cannot resolve samples between rounds and so always takes the
    /// fixed-count pass.
    pub adaptive: bool,
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            min_sample_count: 3,
            max_sample_count: 10,
            short_circuit_sample_count: 2,
            speed_factor: 1.5,
            adaptive: true,
        }
    }
}

/// Every knob is read through an accessor that clamps it into its usable range, so a config file
/// can hold a nonsensical value without any single call site having to remember the repair.
impl BenchConfig {
    /// The fewest and the most samples a candidate gets, clamped so the range is always usable.
    pub fn sample_count_range(&self) -> (usize, usize) {
        let min = self.min_sample_count.max(1);
        (min, self.max_sample_count.max(min))
    }

    /// How many samples must land under the limit, clamped so a short circuit always needs one.
    pub fn clamped_short_circuit_sample_count(&self) -> usize {
        self.short_circuit_sample_count.max(1)
    }

    /// The elimination threshold, clamped so it can never sit below the leader's own time.
    pub fn clamped_speed_factor(&self) -> f64 {
        self.speed_factor.max(1.0)
    }
}

/// How much the autotune log says.
#[derive(Default, Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub enum AutotuneLogLevel {
    /// No autotune log is written.
    #[serde(rename = "disabled")]
    Disabled,

    /// Minimal autotune information is logged such as the fastest kernel selected and a few
    /// statistics (default).
    #[default]
    #[serde(rename = "minimal")]
    Minimal,

    /// Full autotune details are logged.
    #[serde(rename = "full")]
    Full,
}

impl LogLevel for AutotuneLogLevel {}

/// The verbosity [`AutotuneConfig::tunes`] lacks.
///
/// A tune is logged in one fixed schema, which is the whole point: a tool reads it back and depends on its
/// shape, so there is no "how much" to choose. Tunes are logged when they have a sink
/// (see [`AutotuneConfig::tunes_logged`]); this type exists only so it can reuse
/// [`LoggerConfig`]'s sinks.
#[derive(Default, Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct LoggedTuneLevel;

impl LogLevel for LoggedTuneLevel {}

impl AutotuneConfig {
    /// Whether tunes have somewhere to be logged.
    pub fn tunes_logged(&self) -> bool {
        #[cfg(std_io)]
        let has_file = self.tunes.file.is_some();
        #[cfg(not(std_io))]
        let has_file = false;

        has_file || self.tunes.stdout || self.tunes.stderr
    }
}

/// How many candidates autotune benchmarks.
#[derive(Default, Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub enum AutotuneLevel {
    /// Minimal autotuning effort.
    #[serde(rename = "minimal")]
    Minimal,

    /// Balanced autotuning effort (default).
    #[default]
    #[serde(rename = "balanced")]
    Balanced,

    /// Increased autotuning effort.
    #[serde(rename = "extensive")]
    Extensive,

    /// Maximum autotuning effort.
    #[serde(rename = "full")]
    Full,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A config naming the sink by an earlier name still logs tunes there.
    #[cfg(feature = "std")]
    #[test]
    fn tunes_are_read_under_recorder_too() {
        let config: AutotuneConfig = toml::from_str("[recorder]\nstdout = true").unwrap();

        assert!(config.tunes.stdout);
    }

    #[cfg(feature = "std")]
    #[test]
    fn tunes_are_read_under_decisions_too() {
        let config: AutotuneConfig = toml::from_str("[decisions]\nstdout = true").unwrap();

        assert!(config.tunes.stdout);
    }

    #[test]
    fn a_sink_logs_tunes() {
        let mut config = AutotuneConfig::default();
        config.tunes.stderr = true;

        assert!(config.tunes_logged());
    }

    #[test]
    fn tunes_without_a_sink_are_not_logged() {
        assert!(!AutotuneConfig::default().tunes_logged());
    }

    #[test]
    fn the_sample_range_needs_one_sample() {
        let config = BenchConfig {
            min_sample_count: 0,
            ..Default::default()
        };

        assert_eq!(config.sample_count_range().0, 1);
    }

    #[test]
    fn the_sample_range_never_inverts() {
        let config = BenchConfig {
            min_sample_count: 5,
            max_sample_count: 2,
            ..Default::default()
        };

        assert_eq!(config.sample_count_range(), (5, 5));
    }

    #[test]
    fn a_short_circuit_needs_one_sample() {
        let config = BenchConfig {
            short_circuit_sample_count: 0,
            ..Default::default()
        };

        assert_eq!(config.clamped_short_circuit_sample_count(), 1);
    }

    #[test]
    fn the_speed_factor_never_sits_below_the_leader() {
        let config = BenchConfig {
            speed_factor: 0.5,
            ..Default::default()
        };

        assert_eq!(config.clamped_speed_factor(), 1.0);
    }

    #[cfg(feature = "std")]
    #[test]
    fn disable_races_is_read_from_toml() {
        let config: AutotuneConfig = toml::from_str("disable_races = true").unwrap();

        assert!(config.disable_races);
    }
}
