use super::{ThroughputCache, ThroughputKey, ThroughputMode, ThroughputValue};
use alloc::vec;
use core::time::Duration;
use cubecl_environment::config::RuntimeConfig;
use cubecl_environment::environment;
use cubecl_environment::persistence::{Namespace, Store, StoreOptions};

const LAUNCH: ThroughputKey = ThroughputKey {
    mode: ThroughputMode::Launch,
};

/// Switching the active environment rebinds a persisted `ThroughputCache` on its very first
/// lookup, so a seeded environment answers from disk instead of missing and re-probing.
#[test]
#[serial_test::serial]
fn a_switched_environment_reloads_on_first_lookup() {
    let root = tempfile::tempdir().expect("a scratch directory should open");
    let _ = crate::config::CubeClRuntimeConfig::get();
    environment::set_root(root.path());

    let namespace = Namespace::scoped("throughput", "probe-v-rebind-test/device");
    let first = ThroughputValue {
        ops_count: 1,
        duration: Duration::from_micros(5),
        samples: None,
    };
    let second = ThroughputValue {
        ops_count: 1,
        duration: Duration::from_micros(9),
        samples: None,
    };

    environment::activate("rebind-first");
    let mut cache =
        ThroughputCache::with_store(Store::new(StoreOptions::new().storage(namespace.clone())));
    cache.insert(LAUNCH, first);
    assert_eq!(cache.get(&LAUNCH), Some(first));

    environment::activate("rebind-second");
    let mut seeded: Store<ThroughputKey, ThroughputValue> =
        Store::new(StoreOptions::new().storage(namespace));
    seeded
        .insert(LAUNCH, second)
        .expect("the seeded value should store");

    // First lookup after the switch must rebind and return `second`, not `None`.
    assert_eq!(cache.get(&LAUNCH), Some(second));
}
