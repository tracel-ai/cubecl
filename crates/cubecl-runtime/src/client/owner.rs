//! The client that owns a buffer, whichever runtime and device it is of.

use super::Client;
use alloc::vec::Vec;
use core::any::TypeId;
use cubecl_common::device::{DeviceId, ServiceId};
use cubecl_environment::sync::Mutex;

/// Loads the client of one device of a runtime.
pub type ClientLoader = fn(DeviceId) -> Client;

/// The runtimes loaded in this process, each with the loader of its clients: how a buffer of
/// any device reaches the server that owns it.
///
/// # Assumptions
///
/// A runtime registers before any of its handles exist, which [`Client::try_init`] and
/// [`Client::load`] ensure.
///
/// # Guarantees
///
/// [`owner`](Self::owner) answers the client of the runtime and device a [`ServiceId`] names.
pub struct OwnerRegistry {
    /// Each runtime's server type and its loader, in the order they registered. A process
    /// loads a handful of runtimes, so a scan is the lookup.
    loaders: Mutex<Vec<(TypeId, ClientLoader)>>,
}

/// The registry of this process.
static OWNERS: OwnerRegistry = OwnerRegistry::new();

impl OwnerRegistry {
    /// A registry with no runtime.
    const fn new() -> Self {
        Self {
            loaders: Mutex::new(Vec::new()),
        }
    }

    /// The registry of this process.
    pub fn global() -> &'static Self {
        &OWNERS
    }

    /// Records `load` as the loader of the runtime whose server type is `service`. Registering
    /// a runtime again keeps its first loader: it is the same function.
    pub fn register(&self, service: TypeId, load: ClientLoader) {
        let mut loaders = self.loaders.lock();
        if loaders.iter().all(|(registered, _)| *registered != service) {
            loaders.push((service, load));
        }
    }

    /// The client of the device `service` names, of its runtime.
    ///
    /// # Panics
    ///
    /// When no runtime of `service` registered, which breaks the type's Assumption: only a
    /// handle forged for a runtime never loaded names one.
    #[track_caller]
    pub fn owner(&self, service: ServiceId) -> Client {
        let load = self
            .loaders
            .lock()
            .iter()
            .find(|(registered, _)| *registered == service.service)
            .map(|(_, load)| *load);
        let load = load.unwrap_or_else(|| {
            panic!("a handle of {service} should be made by a client of a runtime loaded in this process")
        });
        load(service.device)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn never_loads(_device: DeviceId) -> Client {
        unreachable!("the tests never load a client")
    }

    #[test]
    #[should_panic(expected = "should be made by a client of a runtime loaded in this process")]
    fn owner_of_an_unregistered_runtime_panics() {
        let registry = OwnerRegistry::new();
        registry.owner(ServiceId::of::<u8>(DeviceId::new(0, 0)));
    }

    #[test]
    fn registering_a_runtime_again_keeps_one_loader() {
        let registry = OwnerRegistry::new();
        registry.register(TypeId::of::<u8>(), never_loads);
        registry.register(TypeId::of::<u8>(), never_loads);
        assert_eq!(registry.loaders.lock().len(), 1);
    }

    #[test]
    fn each_runtime_has_its_loader() {
        let registry = OwnerRegistry::new();
        registry.register(TypeId::of::<u8>(), never_loads);
        registry.register(TypeId::of::<u16>(), never_loads);
        assert_eq!(registry.loaders.lock().len(), 2);
    }
}
