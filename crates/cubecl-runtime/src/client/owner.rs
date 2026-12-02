//! The client that owns a buffer, whichever runtime and device it is of.

use super::Client;
use alloc::vec::Vec;
use core::any::TypeId;
use cubecl_common::device::{DeviceId, ServiceId};
use cubecl_environment::sync::RwLock;

/// Reaches the client of one device of a runtime, when a server of the runtime already runs
/// there.
pub type RunningClient = fn(DeviceId) -> Option<Client>;

/// Loads the client that owns a buffer, for the runtimes started in this process, without ever
/// starting a server: memory of a device no server runs on any more is read by nobody.
///
/// # Guarantees
///
/// [`load`](Self::load) answers the client of the runtime and device a [`ServiceId`] names
/// while its server runs, and `None` otherwise.
pub struct OwnerLoader {
    /// Each runtime's server type and how to reach its clients: looked up by server type in
    /// [`load`](Self::load), and checked for a type already in it by
    /// [`register`](Self::register). A process starts a handful of runtimes, so a scan is the
    /// lookup.
    runtimes: RwLock<Vec<(TypeId, RunningClient)>>,
}

/// The loader of this process.
static OWNERS: OwnerLoader = OwnerLoader::new();

impl OwnerLoader {
    pub fn global() -> &'static Self {
        &OWNERS
    }

    /// Records `running` as how to reach the clients of the runtime whose server type is
    /// `service`. Registering a runtime again changes nothing and takes no write lock: every
    /// client load registers its runtime.
    pub fn register(&self, service: TypeId, running: RunningClient) {
        if self.knows(service) {
            return;
        }
        let mut runtimes = self.runtimes.write();
        if !contains(&runtimes, service) {
            runtimes.push((service, running));
        }
    }

    /// The client of the device `service` names, while a server of its runtime runs there.
    pub fn load(&self, service: ServiceId) -> Option<Client> {
        let running = self
            .runtimes
            .read()
            .iter()
            .find(|(known, _)| *known == service.service)
            .map(|(_, running)| *running)?;
        running(service.device)
    }
}

impl OwnerLoader {
    /// A loader that knows no runtime.
    const fn new() -> Self {
        Self {
            runtimes: RwLock::new(Vec::new()),
        }
    }

    /// Whether a runtime of server type `service` registered.
    fn knows(&self, service: TypeId) -> bool {
        contains(&self.runtimes.read(), service)
    }
}

/// Whether `runtimes` holds the runtime of server type `service`.
fn contains(runtimes: &[(TypeId, RunningClient)], service: TypeId) -> bool {
    runtimes.iter().any(|(known, _)| *known == service)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn none_running(_device: DeviceId) -> Option<Client> {
        None
    }

    fn reports_its_device(device: DeviceId) -> Option<Client> {
        panic!("reached device {}", device.index_id);
    }

    #[test]
    #[should_panic(expected = "reached device 3")]
    fn loading_calls_its_runtime_with_the_device() {
        let loader = OwnerLoader::new();
        loader.register(TypeId::of::<u8>(), none_running);
        loader.register(TypeId::of::<u16>(), reports_its_device);

        loader.load(ServiceId::of::<u16>(DeviceId::new(0, 3)));
    }

    #[test]
    fn an_unregistered_runtime_has_no_owner() {
        let loader = OwnerLoader::new();
        loader.register(TypeId::of::<u8>(), reports_its_device);

        assert!(
            loader
                .load(ServiceId::of::<u16>(DeviceId::new(0, 0)))
                .is_none()
        );
    }

    #[test]
    fn registering_a_runtime_again_keeps_its_first_entry() {
        let loader = OwnerLoader::new();
        loader.register(TypeId::of::<u8>(), none_running);
        loader.register(TypeId::of::<u8>(), reports_its_device);

        assert!(
            loader
                .load(ServiceId::of::<u8>(DeviceId::new(0, 0)))
                .is_none()
        );
    }
}
