//! With register spills refused, an autotune whose first candidate spills drops it as it drops
//! any candidate that fails to compile, and picks the one that fits its registers.
//!
//! The configuration is read once for each process, and the test sets it before the first
//! client: it runs from a test binary of its own
//! ([`testgen_register_spills`](crate::testgen_register_spills)), never beside the other runtime
//! tests, which it would have refuse their spills.

use crate::{self as cubecl};
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use cubecl::prelude::*;
use cubecl_runtime::config::{CubeClRuntimeConfig, RuntimeConfig};
use cubecl_runtime::execution::{ProcessMode, ProcessModeOverride, StatisticsCollector};
use cubecl_runtime::runtime::Runtime;
use cubecl_runtime::server::Handle;
use cubecl_runtime::tune::{LocalTuner, Tunable, TunableSet};

/// The values each unit of [`scale_held`] holds: more than a unit's 256 vector registers on
/// AMD, and its 255 registers on NVIDIA.
const HELD_VALUES: usize = 320;

/// The units of a cube, enough that each holds values of its own in registers.
const UNITS: u32 = 32;

/// Scales [`HELD_VALUES`] values of each unit's own, held in a local array, once per input,
/// every loop over the array unrolled: all of them live in registers across the loop over the
/// inputs, which spills on every AMD and NVIDIA part.
// Cube code indexes: it has no iterators to lower.
#[allow(clippy::needless_range_loop)]
#[cube(launch)]
fn scale_held(input: &[f32], output: &mut [f32], #[comptime] n: usize) {
    let mut held = Array::<f32>::new(n);
    #[unroll]
    for i in 0..n {
        held[i] = input[ABSOLUTE_POS * n + i];
    }
    for r in 0..input.len() {
        let factor = input[r];
        #[unroll]
        for i in 0..n {
            held[i] = held[i] * factor + held[(i + 1) % n];
        }
    }
    #[unroll]
    for i in 0..n {
        output[ABSOLUTE_POS * n + i] = held[i];
    }
}

/// Writes 1 to the first value of `output`.
#[cube(launch)]
fn write_one(output: &mut [f32]) {
    if ABSOLUTE_POS == 0 {
        output[0] = 1.0;
    }
}

/// Writes 1 to the first value of `output` from the value it holds: a kernel that reads the
/// buffer it writes, as one accumulating into its output does.
#[cube(launch)]
fn rewrite_one(output: &mut [f32]) {
    if ABSOLUTE_POS == 0 {
        output[0] = output[0] * 0.0 + 1.0;
    }
}

type Inputs = (Client, Handle, Handle);

/// The autotune of `key` between a candidate that spills, writing 0 from its zero input, and one
/// that writes 1.
fn tune_set(key: String) -> TunableSet<String, Inputs, ()> {
    tune_set_fitting(key, false)
}

/// [`tune_set`], its fitting candidate reading the output it writes where `reads_output`.
fn tune_set_fitting(key: String, reads_output: bool) -> TunableSet<String, Inputs, ()> {
    let values = HELD_VALUES * UNITS as usize;
    let spills = move |(client, input, output): Inputs| -> Result<(), String> {
        // SAFETY: each handle holds `values` values of `f32`.
        let buffer = |handle| unsafe { BufferArg::from_raw_parts(handle, values) };
        scale_held::launch(
            &client,
            CubeCount::new_single(),
            CubeDim::new_1d(UNITS),
            buffer(input),
            buffer(output),
            HELD_VALUES,
        );
        Ok(())
    };
    let fits = move |(client, _input, output): Inputs| -> Result<(), String> {
        // SAFETY: the handle holds `values` values of `f32`.
        let output = unsafe { BufferArg::from_raw_parts(output, values) };
        let (count, dim) = (CubeCount::new_single(), CubeDim::new_1d(UNITS));
        match reads_output {
            true => rewrite_one::launch(&client, count, dim, output),
            false => write_one::launch(&client, count, dim, output),
        }
        Ok(())
    };
    TunableSet::new_cloning_inputs(move |_: &Inputs| key.clone())
        .with(Tunable::new("spills", spills))
        .with(Tunable::new("fits", fits))
}

/// Refuses register spills for the process, then autotunes between a candidate that spills and
/// one that fits: the race refuses the first, and the pick, run for real afterwards, is the one
/// that fits.
pub fn test_autotune_picks_the_candidate_that_fits_its_registers<R: Runtime>() {
    let mut config = CubeClRuntimeConfig::default();
    config.compilation.refuse_register_spills = true;
    CubeClRuntimeConfig::set(config);

    static TUNER: LocalTuner<String, String> = LocalTuner::new("register_spills");
    let key = format!(
        "spilling-candidate-{:?}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
    );
    let client = R::client(&Default::default());
    let values = HELD_VALUES * UNITS as usize;
    let input = client.create_from_slice(f32::as_bytes(&vec![0.0; values]));
    let output = client.create_from_slice(f32::as_bytes(&vec![7.0; values]));
    let set = Arc::new(tune_set(key));
    let id = String::from("device");
    let inputs: Inputs = (client.clone(), input, output.clone());

    let collector = StatisticsCollector::new();
    let pass = ProcessModeOverride::new(ProcessMode::CompileAndAutotune, &collector);
    TUNER.execute(&id, &client, set.clone(), inputs.clone());
    let _ = client.read_one(client.create_from_slice(f32::as_bytes(&[0.0])));
    core::mem::drop(pass);
    let compilation = collector.statistics().compilation;
    assert!(
        compilation.refused_count >= 1,
        "the spilling candidate was refused: {compilation:?}"
    );

    TUNER.execute(&id, &client, set, inputs);
    let actual = client.read_one(output).expect("the pick runs");
    assert_eq!(
        f32::from_bytes(&actual).len(),
        values,
        "the pick's output reads back whole"
    );
    assert_eq!(
        f32::from_bytes(&actual)[0],
        1.0,
        "the pick is the candidate that fits"
    );
}

/// Sets the process's configuration to refuse a spilling kernel to a race's warmups alone, as by
/// default.
fn refuse_spills_to_race_warmups() {
    let mut config = CubeClRuntimeConfig::default();
    config.compilation.refuse_register_spills = false;
    config.compilation.refuse_register_spills_in_races = true;
    CubeClRuntimeConfig::set(config);
}

/// Refuses a spilling kernel to a race's warmups alone, as by default, then autotunes
/// between a candidate that spills, listed first, and one that fits, which reads the output it
/// writes. The refusal leaves the output it would have written as it was, so the candidate after
/// it runs and is measured, rather than skipped as reading a buffer the refused launch failed to
/// write.
pub fn test_a_race_measures_the_candidate_after_a_refused_one<R: Runtime>() {
    refuse_spills_to_race_warmups();

    static TUNER: LocalTuner<String, String> = LocalTuner::new("register_spills_in_races");
    let key = format!(
        "candidate-after-a-refusal-{:?}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
    );
    let client = R::client(&Default::default());
    let values = HELD_VALUES * UNITS as usize;
    let input = client.create_from_slice(f32::as_bytes(&vec![0.0; values]));
    let output = client.create_from_slice(f32::as_bytes(&vec![7.0; values]));
    let set = Arc::new(tune_set_fitting(key, true));
    let id = String::from("device");
    let inputs: Inputs = (client.clone(), input, output.clone());

    let collector = StatisticsCollector::new();
    let pass = ProcessModeOverride::new(ProcessMode::CompileAndAutotune, &collector);
    TUNER.execute(&id, &client, set.clone(), inputs.clone());
    let _ = client.read_one(client.create_from_slice(f32::as_bytes(&[0.0])));
    core::mem::drop(pass);
    let compilation = collector.statistics().compilation;
    assert!(
        compilation.refused_count >= 1,
        "the race should refuse the spilling candidate's warmup: {compilation:?}"
    );

    TUNER.execute(&id, &client, set, inputs);
    let actual = client.read_one(output).expect("the winner should run");
    assert_eq!(
        f32::from_bytes(&actual)[0],
        1.0,
        "the winner should be the candidate that fits, measured after the refusal"
    );
}

/// Refuses a spilling kernel to a race's warmups alone, as by default, then autotunes
/// between two candidates that both spill, each its own kernel: the race refuses each warmup, runs
/// them again with their kernels loaded, and measures one, rather than win with one unmeasured.
pub fn test_a_race_whose_every_candidate_spills_measures_one<R: Runtime>() {
    refuse_spills_to_race_warmups();

    static TUNER: LocalTuner<String, String> = LocalTuner::new("register_spills_every_candidate");
    let key = format!(
        "every-candidate-spills-{:?}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
    );
    let values = HELD_VALUES * UNITS as usize;
    // Each holds its own count of values, so the two compile to two kernels that both spill.
    let spilling = |held: usize| {
        move |(client, input, output): Inputs| -> Result<(), String> {
            // SAFETY: each handle holds `values` values of `f32`, at least `held` a unit.
            let buffer = |handle| unsafe { BufferArg::from_raw_parts(handle, values) };
            scale_held::launch(
                &client,
                CubeCount::new_single(),
                CubeDim::new_1d(UNITS),
                buffer(input),
                buffer(output),
                held,
            );
            Ok(())
        }
    };
    let set: Arc<TunableSet<String, Inputs, ()>> = Arc::new(
        TunableSet::new_cloning_inputs(move |_: &Inputs| key.clone())
            .with(Tunable::new("spills", spilling(HELD_VALUES)))
            .with(Tunable::new("spills less", spilling(HELD_VALUES - 32))),
    );
    let client = R::client(&Default::default());
    let input = client.create_from_slice(f32::as_bytes(&vec![0.0; values]));
    let output = client.create_from_slice(f32::as_bytes(&vec![7.0; values]));
    let id = String::from("device");

    let collector = StatisticsCollector::new();
    let pass = ProcessModeOverride::new(ProcessMode::CompileAndAutotune, &collector);
    TUNER.execute(&id, &client, set, (client.clone(), input, output));
    let _ = client.read_one(client.create_from_slice(f32::as_bytes(&[0.0])));
    core::mem::drop(pass);
    let statistics = collector.statistics();
    assert!(
        statistics.compilation.refused_count >= 2,
        "the race should refuse both candidates' warmups: {:?}",
        statistics.compilation
    );
    assert_eq!(
        (
            statistics.autotune.measured_count,
            statistics.autotune.failed_count
        ),
        (1, 0),
        "the key should be measured, not won unmeasured: {:?}",
        statistics.autotune
    );
}

/// The race of [`test_a_race_measures_the_candidate_after_a_refused_one`], for a test binary of
/// its own: it sets the process's configuration, so nothing else may run in the binary beside it.
#[allow(missing_docs)]
#[macro_export]
macro_rules! testgen_register_spills_in_races {
    () => {
        #[test]
        fn test_a_race_measures_the_candidate_after_a_refused_one() {
            cubecl_core::runtime_tests::register_spills::test_a_race_measures_the_candidate_after_a_refused_one::<
                TestRuntime,
            >();
        }
    };
}

/// The race of [`test_a_race_whose_every_candidate_spills_measures_one`], for a test binary of its
/// own: it sets the process's configuration and opens a process mode, so nothing else may run in
/// the binary beside it.
#[allow(missing_docs)]
#[macro_export]
macro_rules! testgen_register_spills_every_candidate {
    () => {
        #[test]
        fn test_a_race_whose_every_candidate_spills_measures_one() {
            cubecl_core::runtime_tests::register_spills::test_a_race_whose_every_candidate_spills_measures_one::<
                TestRuntime,
            >();
        }
    };
}

/// The test of refused register spills, for a test binary of its own: it sets the process's
/// configuration, so nothing else may run in the binary beside it.
#[allow(missing_docs)]
#[macro_export]
macro_rules! testgen_register_spills {
    () => {
        #[test]
        fn test_autotune_picks_the_candidate_that_fits_its_registers() {
            cubecl_core::runtime_tests::register_spills::test_autotune_picks_the_candidate_that_fits_its_registers::<
                TestRuntime,
            >();
        }
    };
}
