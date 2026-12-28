//! Alone in its binary: the configuration is loaded once per process.

use cubecl_cpu::CpuRuntime;
use cubecl_server::config::{
    CubeClRuntimeConfig, RuntimeConfig, autotune::AutotuneConfig, throughput::ThroughputConfig,
};
use cubecl_server::runtime::Runtime;
use cubecl_server::throughput::{ThroughputKey, ThroughputMode, ThroughputValue};
use cubecl_server::tune::{Bounds, LocalTuner, Tunable, TunableSet, TuneGroup};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Once};
use std::time::Duration;

fn init_races_off_config() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        CubeClRuntimeConfig::set(CubeClRuntimeConfig {
            autotune: AutotuneConfig {
                disable_cache: true,
                disable_races: true,
                ..Default::default()
            },
            throughput: ThroughputConfig {
                disable_cache: true,
                ..Default::default()
            },
            ..Default::default()
        });
    });
}

#[test]
fn with_races_off_the_first_viable_planned_candidate_wins_without_benchmarking_the_rest() {
    init_races_off_config();
    let client = CpuRuntime::client(&Default::default());
    let tuner = LocalTuner::<String, u8>::new("races-off");
    let first_failed = Arc::new(AtomicUsize::new(0));
    let second_won = Arc::new(AtomicUsize::new(0));
    let third_untouched = Arc::new(AtomicUsize::new(0));
    let bounds_called = Arc::new(AtomicBool::new(false));
    let input_gen_called = Arc::new(AtomicBool::new(false));

    let f0 = first_failed.clone();
    let f1 = second_won.clone();
    let f2 = third_untouched.clone();
    let b = bounds_called.clone();
    let ig = input_gen_called.clone();
    let group = TuneGroup::<String>::new("ordered", |_| 1);
    let set = tuner.init(&0, move || {
        let (f0, f1, f2, b, ig) = (f0.clone(), f1.clone(), f2.clone(), b.clone(), ig.clone());
        TunableSet::new(
            |_: &()| "key".to_string(),
            move |_: &String, _: &()| {
                ig.store(true, Ordering::Relaxed);
            },
        )
        .with(
            Tunable::new("planned-third", move |_: ()| {
                f2.fetch_add(1, Ordering::Relaxed);
                Ok::<(), String>(())
            })
            .group(&group, |_| 0),
        )
        .with(
            Tunable::new("planned-first-fails", move |_: ()| {
                f0.fetch_add(1, Ordering::Relaxed);
                Err::<(), String>("not supported".into())
            })
            .group(&group, |_| 2),
        )
        .with(
            Tunable::new("planned-second-wins", move |_: ()| {
                f1.fetch_add(1, Ordering::Relaxed);
                Ok::<(), String>(())
            })
            .group(&group, |_| 1),
        )
        .with_bounds(Arc::new(move |_: &String, _: &()| {
            b.store(true, Ordering::Relaxed);
            Bounds {
                bounds: Vec::new(),
                launch_overhead: Duration::ZERO,
            }
        }))
    });

    tuner.execute(&0, &client, set.clone(), ());
    tuner.execute(&0, &client, set, ());
    // Tried once during direct election, then skipped on the cached second call.
    assert_eq!(first_failed.load(Ordering::Relaxed), 1);
    // Executed directly once per call without a redundant warmup execution.
    assert_eq!(second_won.load(Ordering::Relaxed), 2);
    // Never touched once an earlier planned candidate succeeded.
    assert_eq!(third_untouched.load(Ordering::Relaxed), 0);
    // Roofline bounds are never queried when races are off.
    assert!(!bounds_called.load(Ordering::Relaxed));
    // Synthetic reference inputs are never generated when races are off.
    assert!(!input_gen_called.load(Ordering::Relaxed));
}

#[test]
fn with_races_off_candidate_planning_suppresses_live_throughput_probes() {
    init_races_off_config();
    let client = CpuRuntime::client(&Default::default());
    let tuner = LocalTuner::<String, u8>::new("races-off-no-probes");
    let probed = Arc::new(AtomicBool::new(false));
    let elected = Arc::new(AtomicUsize::new(usize::MAX));
    let probed_in_priority = probed.clone();
    let probe_client = client.clone();
    let elected_fallback = elected.clone();
    let elected_viable = elected.clone();

    let group = TuneGroup::<String>::new("predicted", |_| 1);
    let set = tuner.init(&0, move || {
        let probed_in_priority = probed_in_priority.clone();
        let probe_client = probe_client.clone();
        let elected_fallback = elected_fallback.clone();
        let elected_viable = elected_viable.clone();
        TunableSet::<String, (), ()>::new_cloning_inputs(|_: &()| "probe-key".to_string())
            .with(
                Tunable::new("fallback", move |_: ()| {
                    elected_fallback.store(0, Ordering::Relaxed);
                    Ok::<(), String>(())
                })
                .group(&group, |_| 0),
            )
            .with(
                Tunable::new("viable", move |_: ()| {
                    elected_viable.store(1, Ordering::Relaxed);
                    Ok::<(), String>(())
                })
                .group(&group, move |_| {
                    let key = ThroughputKey {
                        mode: ThroughputMode::SharedRead,
                    };
                    let _ = probe_client.measure_throughput(key, || {
                        probed_in_priority.store(true, Ordering::Relaxed);
                        Ok(ThroughputValue::ZERO)
                    });
                    1
                }),
            )
    });

    tuner.execute(&0, &client, set, ());

    assert_eq!(elected.load(Ordering::Relaxed), 1);
    assert!(!probed.load(Ordering::Relaxed));
}
