//! Lifetime of cached values that can hold a device runner open.

use super::DeviceId;
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use core::any::Any;
use cubecl_environment::collections::HashMap;
use cubecl_environment::sync::{Mutex, Once};

struct Value {
    device: Arc<Once<DeviceId>>,
    value: Arc<dyn Any + Send + Sync>,
}

#[derive(Default)]
struct Registry {
    values: HashMap<usize, Arc<Value>>,
    shutdowns: usize,
}

static REGISTRY: Mutex<Option<Registry>> = Mutex::new(None);

/// Retains a value until its cache entry drops or its device shuts down.
pub struct DeviceCacheEntry(Weak<Value>);

impl DeviceCacheEntry {
    /// The first use of the value identifies its device. Until then any shutdown
    /// may evict it, since the value may already hold the device's last client.
    pub fn new(value: Arc<dyn Any + Send + Sync>, device: Arc<Once<DeviceId>>) -> Self {
        let value = Arc::new(Value { device, value });
        let entry = Self(Arc::downgrade(&value));
        let mut registry = REGISTRY.lock();
        let registry = registry.get_or_insert_with(Registry::default);
        // Queued work may still initialize a cache while shutdown drains the runner.
        // Let that caller use its value without pinning the runner again.
        if registry.shutdowns == 0 {
            registry.values.insert(entry.key(), value);
        }
        entry
    }

    fn key(&self) -> usize {
        // The weak reference reserves this allocation even after eviction.
        self.0.as_ptr() as usize
    }

    /// The value while it is still cached.
    pub fn get(&self) -> Option<Arc<dyn Any + Send + Sync>> {
        Some(self.0.upgrade()?.value.clone())
    }
}

impl Drop for DeviceCacheEntry {
    fn drop(&mut self) {
        let value = REGISTRY
            .lock()
            .as_mut()
            .and_then(|r| r.values.remove(&self.key()));
        drop(value);
    }
}

pub(super) fn during_shutdown(device: DeviceId, shutdown: impl FnOnce()) {
    struct Shutdown;
    impl Drop for Shutdown {
        fn drop(&mut self) {
            REGISTRY.lock().as_mut().unwrap().shutdowns -= 1;
        }
    }

    let values: Vec<_> = {
        let mut registry = REGISTRY.lock();
        let registry = registry.get_or_insert_with(Registry::default);
        registry.shutdowns += 1;
        registry
            .values
            .extract_if(|_, value| value.device.get().is_none_or(|owner| *owner == device))
            .collect()
    };
    let _shutdown = Shutdown;
    // A captured client or user destructor may reenter the cache.
    drop(values);
    shutdown();
}
