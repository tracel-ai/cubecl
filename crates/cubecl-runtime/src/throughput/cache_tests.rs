use super::{ThroughputCache, device_namespace};
use crate::throughput::{ThroughputKey, ThroughputMode, ThroughputValue};
use alloc::format;
use alloc::sync::Arc;
use alloc::vec;
use core::time::Duration;
use cubecl_common::profile::TimingMethod;
use cubecl_environment::bundle::{BundleFormat, ExportOptions, SqliteBundle, export};
use cubecl_environment::collections::HashMap;
use cubecl_environment::config::RuntimeConfig;
use cubecl_environment::environment;
use cubecl_environment::persistence::{Access, Database, Namespace, Origin, Store, StoreOptions};
use cubecl_ir::{
    DeviceIdentity, DeviceProperties, HardwareProperties, MemoryDeviceProperties, VectorSize,
    features::Features,
};
use std::path::PathBuf;

const LAUNCH: ThroughputKey = ThroughputKey {
    mode: ThroughputMode::Launch,
};
const SHARED_READ: ThroughputKey = ThroughputKey {
    mode: ThroughputMode::SharedRead,
};

/// Restores the process-global environment root and active name on drop, before the
/// scratch directory is removed.
struct EnvironmentGuard {
    previous_root: PathBuf,
    previous_active: Arc<str>,
    _scratch: tempfile::TempDir,
}

impl EnvironmentGuard {
    fn enter() -> Self {
        let scratch = tempfile::tempdir().expect("a scratch directory should open");
        let _ = crate::config::CubeClRuntimeConfig::get();
        let previous_root = environment::root();
        let previous_active = environment::active();
        environment::set_root(scratch.path());
        Self {
            previous_root,
            previous_active,
            _scratch: scratch,
        }
    }

    fn path(&self) -> &std::path::Path {
        self._scratch.path()
    }
}

impl Drop for EnvironmentGuard {
    fn drop(&mut self) {
        environment::set_root(&self.previous_root);
        environment::activate(self.previous_active.as_ref());
    }
}

fn test_properties() -> DeviceProperties {
    DeviceProperties::new(
        Features::default(),
        MemoryDeviceProperties::new(1 << 30, 256),
        HardwareProperties {
            load_width: 128,
            vector_register_count: None,
            max_unit_register_count: None,
            plane_size_min: 32,
            plane_size_max: 32,
            max_bindings: 32,
            max_shared_memory_size: 49152,
            max_cube_count: (u32::MAX, u16::MAX as u32, u16::MAX as u32),
            max_units_per_cube: 1024,
            max_cube_dim: (1024, 1024, 64),
            num_streaming_multiprocessors: Some(16),
            num_tensor_cores: None,
            min_tensor_cores_dim: None,
            num_cpu_cores: None,
            num_cpu_physical_cores: None,
            last_level_cache_size: None,
            max_vector_size: VectorSize::MAX,
            cube_mma_reserved_shared_memory: 0,
        },
        TimingMethod::Device,
        DeviceIdentity {
            name: "Test GPU".into(),
            fingerprint: "test".into(),
            physical: None,
        },
    )
}

fn export_peaks_bundle(
    guard: &EnvironmentGuard,
    env_name: &str,
    runtime: &str,
    properties: &DeviceProperties,
    keys: &[ThroughputKey],
) -> SqliteBundle {
    environment::activate(env_name);
    let namespace = device_namespace(runtime, properties);
    let mut store: Store<ThroughputKey, ThroughputValue> =
        Store::new(StoreOptions::new().storage(namespace));
    for key in keys {
        store
            .insert(*key, ThroughputValue::ZERO)
            .expect("the throughput value should store");
    }
    let db_path = environment::path();
    let bundle_path = guard.path().join(format!("{env_name}.cubecl"));
    let options = ExportOptions {
        name: env_name.into(),
        format: BundleFormat::Sqlite,
        ..Default::default()
    };
    export(&[&db_path], &bundle_path, &options).expect("the peak bundle should export");
    SqliteBundle::open(&bundle_path).expect("the exported bundle should open")
}

/// Switching the active environment rebinds a persisted `ThroughputCache` on its very first
/// lookup, so a seeded environment answers from disk instead of missing.
#[test]
#[serial_test::serial]
fn a_switched_environment_reloads_on_first_lookup() {
    let _guard = EnvironmentGuard::enter();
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
    let mut cache = ThroughputCache {
        values: HashMap::new(),
        stored: Some(Store::new(StoreOptions::new().storage(namespace.clone()))),
    };
    cache.insert(LAUNCH, first);
    assert_eq!(cache.get(&LAUNCH), Some(first));

    environment::activate("rebind-second");
    let mut seeded: Store<ThroughputKey, ThroughputValue> =
        Store::new(StoreOptions::new().storage(namespace));
    seeded
        .insert(LAUNCH, second)
        .expect("the seeded value should store");

    assert_eq!(cache.get(&LAUNCH), Some(second));
}

#[test]
#[serial_test::serial]
fn a_bundle_holds_keys_when_every_key_is_present() {
    let guard = EnvironmentGuard::enter();
    let properties = test_properties();
    let keys = [LAUNCH, SHARED_READ];
    let bundle = export_peaks_bundle(&guard, "complete", "test", &properties, &keys);

    assert!(ThroughputCache::bundle_holds_keys(
        "test",
        &properties,
        &bundle,
        &keys,
    ));
}

#[test]
#[serial_test::serial]
fn a_bundle_missing_a_key_does_not_hold_keys() {
    let guard = EnvironmentGuard::enter();
    let properties = test_properties();
    let bundle = export_peaks_bundle(&guard, "partial", "test", &properties, &[LAUNCH]);

    assert!(!ThroughputCache::bundle_holds_keys(
        "test",
        &properties,
        &bundle,
        &[LAUNCH, SHARED_READ],
    ));
}

#[test]
#[serial_test::serial]
fn a_bundle_holding_keys_under_another_namespace_does_not_hold_keys() {
    let guard = EnvironmentGuard::enter();
    let properties = test_properties();
    let keys = [LAUNCH, SHARED_READ];
    let bundle = export_peaks_bundle(&guard, "other-runtime", "other", &properties, &keys);

    assert!(!ThroughputCache::bundle_holds_keys(
        "test",
        &properties,
        &bundle,
        &keys,
    ));
}

#[test]
#[serial_test::serial]
fn a_bundle_with_corrupted_value_bytes_does_not_hold_keys() {
    let guard = EnvironmentGuard::enter();
    let properties = test_properties();
    let bundle_valid =
        export_peaks_bundle(&guard, "corrupted-seed", "test", &properties, &[LAUNCH]);
    let namespace = device_namespace("test", &properties);

    // Copy the valid encoded key out of the exported bundle, then overwrite its value with
    // unreadable bytes so the test proves `bundle_holds_keys` decodes `ThroughputValue`.
    let mut encoded_key = alloc::vec::Vec::new();
    cubecl_environment::bundle::Bundle::scan(&bundle_valid, namespace.as_str(), &mut |key, _| {
        encoded_key = key.to_vec();
    });
    assert!(
        !encoded_key.is_empty(),
        "the exported bundle should hold the encoded key"
    );

    let db_path = guard.path().join("corrupted.db");
    let database =
        Database::open_at(&db_path, Access::ReadWrite).expect("the scratch database should open");
    database.insert(namespace.as_str(), &encoded_key, &[0xff], Origin::Local);
    database
        .into_standalone()
        .expect("the scratch database should close");
    let bundle_path = guard.path().join("corrupted.cubecl");
    export(
        &[&db_path],
        &bundle_path,
        &ExportOptions {
            name: "corrupted".into(),
            format: BundleFormat::Sqlite,
            ..Default::default()
        },
    )
    .expect("the corrupted bundle should export");
    let bundle = SqliteBundle::open(&bundle_path).expect("the corrupted bundle should open");

    assert!(!ThroughputCache::bundle_holds_keys(
        "test",
        &properties,
        &bundle,
        &[LAUNCH],
    ));
}
