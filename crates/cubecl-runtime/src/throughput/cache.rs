#[cfg(persistence)]
use cubecl_environment::bundle::Bundle;
#[cfg(persistence)]
use cubecl_environment::persistence::{Namespace, Store, StoreError, StoreOptions};

#[cfg(persistence)]
use crate::config::CubeClRuntimeConfig;
use crate::device::HardwareIdentity;
#[cfg(persistence)]
use crate::namespace_version::NamespaceVersion;
use crate::throughput::{LinkKey, ThroughputKey, ThroughputValue};
use alloc::sync::Arc;
use alloc::{format, string::String, vec::Vec};
use cubecl_environment::collections::HashMap;
#[cfg(persistence)]
use cubecl_environment::config::RuntimeConfig;
use cubecl_environment::sync::Mutex;
use cubecl_ir::DeviceProperties;

/// The root of every throughput table's namespace.
pub const ROOT: &str = "throughput";

#[cfg(persistence)]
static PROBES: NamespaceVersion =
    NamespaceVersion::new(ROOT, "probe-v", crate::throughput::PROBE_VERSION);

type Caches<K> = Mutex<Option<HashMap<String, Arc<Mutex<ThroughputCache<K>>>>>>;

static GLOBAL_CACHE: Caches<ThroughputKey> = Mutex::new(None);

static LINK_CACHE: Caches<LinkKey> = Mutex::new(None);

/// A key of a [`ThroughputCache`]: one stored where the cache persists, hashed where it lives in
/// memory.
#[cfg(persistence)]
pub trait ThroughputCacheKey: cubecl_environment::persistence::StoreKey + core::fmt::Debug {}
#[cfg(persistence)]
impl<K: cubecl_environment::persistence::StoreKey + core::fmt::Debug> ThroughputCacheKey for K {}

/// A key of a [`ThroughputCache`]: one hashed, since this build keeps the cache in memory.
#[cfg(not(persistence))]
pub trait ThroughputCacheKey: core::hash::Hash + Eq + core::fmt::Debug {}
#[cfg(not(persistence))]
impl<K: core::hash::Hash + Eq + core::fmt::Debug> ThroughputCacheKey for K {}

/// Caches the [`ThroughputValue`] measured for a key: a [`ThroughputKey`] for one device, a
/// [`LinkKey`] for the devices a link joins.
///
/// # Guarantees
///
/// - A value is kept for the rest of the process, whether the configuration turns the throughput
///   cache off or not, so a key is measured once a process.
/// - With the throughput cache on, and where the build persists, a value is also stored on disk,
///   and a later run reads it back.
/// - An error is never kept, so a device that was full, or a link asked while it skipped
///   communication, is measured the next time it is asked.
pub struct ThroughputCache<K = ThroughputKey> {
    /// Each value measured where no disk store is open, read and written by its key.
    values: HashMap<K, ThroughputValue>,
    /// The values on disk, read and written by their key, where the configuration leaves the
    /// throughput cache on.
    #[cfg(persistence)]
    stored: Option<Store<K, ThroughputValue>>,
}

impl ThroughputCache<LinkKey> {
    /// Gets or creates the global cache for the link between `members`, in order, or `None` where
    /// a member's place cannot be named.
    ///
    /// A link's rate moves with where its cards sit, which their hardware leaves out, so each is
    /// named by its PCI address too. That address is local to the host, and a stored cache can
    /// travel to another, so a stored one is also named for the host.
    pub fn get_for_link(runtime: &str, members: &[&DeviceProperties]) -> Option<Arc<Mutex<Self>>> {
        link_cache(runtime, members)
    }
}

fn link_cache(
    runtime: &str,
    members: &[&DeviceProperties],
) -> Option<Arc<Mutex<ThroughputCache<LinkKey>>>> {
    let places = members
        .iter()
        .map(|properties| HardwareIdentity::name_in_slot(runtime, properties))
        .collect::<Option<Vec<_>>>()?;

    Some(cached(&LINK_CACHE, link_name(&host_id()?, &places)))
}

/// The name of the cache on `host` for the link between cards named `places`, in order.
fn link_name(host: &str, places: &[String]) -> String {
    format!("link_{host}_{}", places.join("__"))
}

impl ThroughputCache {
    /// The process's cache for devices of `runtime` with the hardware `properties` describes.
    pub fn get_for_device(runtime: &str, properties: &DeviceProperties) -> Arc<Mutex<Self>> {
        cached(&GLOBAL_CACHE, device_name(runtime, properties))
    }

    /// The namespace a device of `runtime` reporting `properties` keeps its measured peaks under.
    #[cfg(persistence)]
    pub fn device_namespace(runtime: &str, properties: &DeviceProperties) -> Namespace {
        PROBES.namespace(&device_name(runtime, properties))
    }

    /// Whether `bundle` holds a measured peak for every key in `keys` on a device of `runtime`
    /// reporting `properties`, read without activating an environment or running a probe.
    #[cfg(persistence)]
    pub fn bundle_holds_keys(
        runtime: &str,
        properties: &DeviceProperties,
        bundle: &dyn Bundle,
        keys: &[ThroughputKey],
    ) -> bool {
        bundle_holds_device_keys(&Self::device_namespace(runtime, properties), bundle, keys)
    }
}

/// Whether `bundle` holds an entry for every key in `keys` under `namespace`.
#[cfg(persistence)]
fn bundle_holds_device_keys(
    namespace: &Namespace,
    bundle: &dyn Bundle,
    keys: &[ThroughputKey],
) -> bool {
    keys.iter().all(|key| {
        let encoded = Store::<ThroughputKey, ThroughputValue>::encode_key(key);
        bundle.get(namespace.as_str(), &encoded).is_some()
    })
}

/// The name of the cache of a device of `runtime` reporting `properties`.
fn device_name(runtime: &str, properties: &DeviceProperties) -> String {
    // A memory ceiling moves with the installed capacity, which the identity leaves out.
    HardwareIdentity::new(runtime, properties)
        .name_with_memory_bytes(properties.memory.max_page_size)
}

fn cached<K: ThroughputCacheKey>(
    caches: &Caches<K>,
    name: String,
) -> Arc<Mutex<ThroughputCache<K>>> {
    let mut cache_map = caches.lock();
    let cache_map = cache_map.get_or_insert_with(HashMap::new);

    #[cfg(persistence)]
    PROBES.drop_earlier();

    cache_map
        .entry(name.clone())
        .or_insert_with(|| Arc::new(Mutex::new(ThroughputCache::new(&name))))
        .clone()
}

/// The host a stored cache was measured on, from the machine id systemd writes.
#[cfg(all(persistence, std_io))]
fn host_id() -> Option<String> {
    let id = std::fs::read_to_string("/etc/machine-id").ok()?;
    let id = id.trim();
    (!id.is_empty()).then(|| id.into())
}

/// No host has a stored cache to name.
#[cfg(all(persistence, not(std_io)))]
fn host_id() -> Option<String> {
    None
}

/// A cache that lives in memory never leaves the host.
#[cfg(not(persistence))]
fn host_id() -> Option<String> {
    Some("local".into())
}

impl<K: ThroughputCacheKey> ThroughputCache<K> {
    /// The cache named `name`: empty, or as an earlier run stored it where the configuration
    /// leaves the throughput cache on.
    pub(crate) fn new(#[cfg_attr(not(persistence), allow(unused_variables))] name: &str) -> Self {
        Self {
            values: HashMap::new(),
            #[cfg(persistence)]
            stored: (!CubeClRuntimeConfig::get().throughput.disable_cache)
                .then(|| Store::new(StoreOptions::new().storage(PROBES.namespace(name)))),
        }
    }

    /// Keeps `value` for `key`.
    ///
    /// Throughput measurements are nondeterministic, so a concurrent process (or an
    /// earlier run) may have recorded a different value for the same key; the cache
    /// keeps the existing value in that case rather than failing. A value the storage
    /// refuses to write is still kept for the rest of the run.
    pub(crate) fn insert(&mut self, key: K, value: ThroughputValue) {
        #[cfg(persistence)]
        if let Some(stored) = self.stored.as_mut() {
            return stored.insert(key, value).unwrap_or_else(warn_unstored);
        }

        self.values.insert(key, value);
    }

    /// The value measured for `key`, if the cache holds one.
    ///
    /// Reads through `get_mut` when persisted so a store whose environment switched
    /// rebinds to the active environment instead of missing on its first lookup.
    pub(crate) fn get(&mut self, key: &K) -> Option<ThroughputValue> {
        #[cfg(persistence)]
        if let Some(value) = self.stored.as_mut().and_then(|stored| stored.get_mut(key)) {
            return Some(*value);
        }

        self.values.get(key).copied()
    }

    /// An empty cache that keeps nothing on disk.
    #[cfg(test)]
    pub(crate) fn in_memory() -> Self {
        Self {
            values: HashMap::new(),
            #[cfg(persistence)]
            stored: None,
        }
    }

    /// A cache backed by `stored`, for tests exercising environment switches.
    #[cfg(all(test, persistence))]
    pub(super) fn with_store(stored: Store<K, ThroughputValue>) -> Self {
        Self {
            values: HashMap::new(),
            stored: Some(stored),
        }
    }
}

/// Logs a value the storage refused, which stays in memory for the rest of the run.
#[cfg(persistence)]
fn warn_unstored<K: core::fmt::Debug>(err: StoreError<K, ThroughputValue>) {
    match err {
        StoreError::Backend { key, error } => log::warn!(
            "Throughput measurement for key {key:?} could not be stored, it will be measured again next run: {error}"
        ),
        err => log::warn!("Concurrent throughput measurement, keeping the existing value: {err}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::throughput::ThroughputMode;
    use alloc::string::ToString;

    const LAUNCH: ThroughputKey = ThroughputKey {
        mode: ThroughputMode::Launch,
    };

    #[test]
    fn a_value_is_kept() {
        let mut cache = ThroughputCache::in_memory();

        cache.insert(LAUNCH, ThroughputValue::ZERO);

        assert_eq!(cache.get(&LAUNCH), Some(ThroughputValue::ZERO));
    }

    #[cfg(persistence)]
    #[test]
    fn a_value_is_kept_in_its_store() {
        let mut cache = ThroughputCache {
            stored: Some(Store::new(StoreOptions::new())),
            ..ThroughputCache::in_memory()
        };

        cache.insert(LAUNCH, ThroughputValue::ZERO);

        assert_eq!(cache.get(&LAUNCH), Some(ThroughputValue::ZERO));
    }

    #[test]
    fn a_link_is_named_in_the_order_its_bytes_move() {
        let (a, b) = (
            "cuda_l4_pci0000830".to_string(),
            "cuda_l4_pci0000860".to_string(),
        );

        assert_ne!(
            link_name("host", &[a.clone(), b.clone()]),
            link_name("host", &[b, a])
        );
    }

    #[cfg(persistence)]
    #[test]
    fn a_bundle_holds_keys_only_when_every_key_is_under_the_device_namespace() {
        use cubecl_common::profile::TimingMethod;
        use cubecl_environment::bytes::Bytes;
        use cubecl_ir::{
            DeviceIdentity, HardwareProperties, MemoryDeviceProperties, VectorSize,
            features::Features,
        };

        #[derive(Debug, Default)]
        struct MemoryBundle {
            entries: HashMap<(String, Vec<u8>), Bytes>,
        }

        impl Bundle for MemoryBundle {
            fn get(&self, namespace: &str, key: &[u8]) -> Option<Bytes> {
                self.entries.get(&(namespace.into(), key.to_vec())).cloned()
            }

            fn scan(&self, _namespace: &str, _visit: &mut dyn FnMut(&[u8], &[u8])) {}

            fn namespaces(&self) -> Vec<String> {
                Vec::new()
            }

            fn describe(&self) -> String {
                "memory".into()
            }
        }

        let hardware = HardwareProperties {
            load_width: 128,
            vector_register_count: None,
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
        };
        let properties = DeviceProperties::new(
            Features::default(),
            MemoryDeviceProperties::new(1 << 30, 256),
            hardware,
            TimingMethod::Device,
            DeviceIdentity {
                name: "Test GPU".into(),
                fingerprint: "test".into(),
                physical: None,
            },
        );
        let shared = ThroughputKey {
            mode: ThroughputMode::SharedRead,
        };
        let keys = [LAUNCH, shared];
        let namespace = ThroughputCache::device_namespace("test", &properties);
        let encode =
            |key: &ThroughputKey| Store::<ThroughputKey, ThroughputValue>::encode_key(key).to_vec();

        let mut bundle = MemoryBundle::default();
        assert!(!ThroughputCache::bundle_holds_keys(
            "test",
            &properties,
            &bundle,
            &keys
        ));

        bundle.entries.insert(
            (namespace.as_str().into(), encode(&LAUNCH)),
            Bytes::from_bytes_vec(alloc::vec![1]),
        );
        assert!(!ThroughputCache::bundle_holds_keys(
            "test",
            &properties,
            &bundle,
            &keys
        ));

        bundle.entries.insert(
            (namespace.as_str().into(), encode(&shared)),
            Bytes::from_bytes_vec(alloc::vec![1]),
        );
        assert!(ThroughputCache::bundle_holds_keys(
            "test",
            &properties,
            &bundle,
            &keys
        ));
    }
}
