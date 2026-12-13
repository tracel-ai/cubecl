//! Alone in its binary: the configuration is loaded once per process.

use cubecl_cpu::CpuRuntime;
use cubecl_server::config::{CubeClRuntimeConfig, RuntimeConfig, autotune::AutotuneConfig};
use cubecl_server::runtime::Runtime;
use cubecl_server::tune::{Bounds, LocalTuner, Tunable, TunableSet, TuneGroup};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

#[test]
fn with_races_off_the_first_viable_planned_candidate_wins_without_benchmarking_the_rest() {
    CubeClRuntimeConfig::set(CubeClRuntimeConfig {
        autotune: AutotuneConfig {
            disable_cache: true,
            disable_races: true,
            ..Default::default()
        },
        ..Default::default()
    });
    let client = CpuRuntime::client(&Default::default());
    let tuner = LocalTuner::<String, u8>::new("races-off");
    let first_failed = Arc::new(AtomicUsize::new(0));
    let second_won = Arc::new(AtomicUsize::new(0));
    let third_untouched = Arc::new(AtomicUsize::new(0));
    let bounds_called = Arc::new(AtomicBool::new(false));

    let f0 = first_failed.clone();
    let f1 = second_won.clone();
    let f2 = third_untouched.clone();
    let b = bounds_called.clone();
    let group = TuneGroup::<String>::new("ordered", |_| 1);
    let set = tuner.init(&0, move || {
        let (f0, f1, f2, b) = (f0.clone(), f1.clone(), f2.clone(), b.clone());
        TunableSet::new(|_: &()| "key".to_string(), |_: &String, _: &()| ())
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
    // Tried once during warmup, then skipped on the cached second call.
    assert_eq!(first_failed.load(Ordering::Relaxed), 1);
    // Warmed up once, then executed for both calls.
    assert_eq!(second_won.load(Ordering::Relaxed), 3);
    // Never warmed up or raced once an earlier planned candidate succeeded.
    assert_eq!(third_untouched.load(Ordering::Relaxed), 0);
    // Roofline bounds (and their throughput probes) are never queried when races are off.
    assert!(!bounds_called.load(Ordering::Relaxed));
}
