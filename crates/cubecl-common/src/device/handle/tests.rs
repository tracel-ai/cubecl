use std::vec::Vec;

use super::*;
use crate::device::{Device, DeviceId, DeviceService};
use crate::sync::Arc;

#[test]
fn test_concurrent_increment() {
    let context = DeviceFixture::new(
        DeviceHandle::<TestDeviceState<1>>::new,
        DeviceHandle::<TestDeviceState<1>>::shutdown,
    );

    let thread_count = 10;
    let mut handles = Vec::new();

    for _ in 0..thread_count {
        let ctx = context.clone();
        handles.push(std::thread::spawn(move || {
            ctx.submit(|state| {
                state.counter += 1;
            });
        }));
    }

    for handle in handles {
        handle.join().expect("Thread panicked");
    }

    let count = context.submit_blocking(move |state| state.counter).unwrap();
    assert_eq!(count, thread_count);
}

#[test]
fn test_spawn_returns_the_result() {
    let context = DeviceFixture::new(
        DeviceHandle::<TestDeviceState<1>>::new,
        DeviceHandle::<TestDeviceState<1>>::shutdown,
    );

    let first = context.spawn(|state| {
        state.counter += 1;
        state.counter
    });
    let second = context.spawn(|state| {
        state.counter += 1;
        state.counter
    });

    assert_eq!(first.join().unwrap(), 1);
    assert_eq!(second.join().unwrap(), 2);
}

#[test]
fn test_a_sleeping_channel_runs_what_is_sent_to_it() {
    sleep_when_idle();
    let context = DeviceFixture::new(
        DeviceHandle::<TestDeviceState<1>>::new,
        DeviceHandle::<TestDeviceState<1>>::shutdown,
    );

    for round in 1..=3 {
        for _ in 0..100 {
            context.submit(|state| state.counter += 1);
        }
        // Long enough for the server to have parked.
        std::thread::sleep(core::time::Duration::from_millis(5));
        let count = context.submit_blocking(|state| state.counter).unwrap();
        assert_eq!(count, round * 100);
    }
}

#[test]
fn test_recursive_execution_different_state() {
    let context = DeviceFixture::new(
        DeviceHandle::<TestDeviceState<1>>::new,
        DeviceHandle::<TestDeviceState<1>>::shutdown,
    );
    // A second service on the same device. Declared after the fixture, so it drops
    // before the shutdown the fixture runs.
    let context_second = DeviceHandle::<TestDeviceState<2>>::new(context.device_id());

    context.submit(move |_state| {
        context_second.submit(move |_inner_state| {});
    });
}

#[test]
fn test_a_service_failing_to_start_leaves_the_other_services_of_its_device_serving() {
    let context = DeviceFixture::new(
        DeviceHandle::<TestDeviceState<1>>::new,
        DeviceHandle::<TestDeviceState<1>>::shutdown,
    );
    let device_id = context.device_id();
    // Touch the sibling first so lazy transports have it initialized before the failure.
    assert_eq!(context.submit_blocking(|state| state.counter).unwrap(), 0);

    let started = std::panic::catch_unwind(move || {
        DeviceHandle::<UnavailableService>::new(device_id).submit_blocking(|_state| {})
    });

    let payload = started.expect_err("starting an unavailable service should panic");
    let message = payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| {
            payload
                .downcast_ref::<std::string::String>()
                .map(|message| message.as_str())
        })
        .expect("the start panic should carry a string message");
    assert!(
        message.contains("the device this service starts on is unavailable"),
        "unexpected panic message: {message}"
    );
    assert_eq!(context.submit_blocking(|state| state.counter).unwrap(), 0);
}

#[test]
fn try_get_returns_none_when_unregistered() {
    let unused = next_test_device_id();
    assert!(DeviceHandle::<UnavailableService>::try_get(unused).is_none());
}

#[test]
fn try_get_returns_initialized_service() {
    let context = DeviceFixture::new(
        DeviceHandle::<TestDeviceState<1>>::new,
        DeviceHandle::<TestDeviceState<1>>::shutdown,
    );
    // Touch the service so lazy transports initialize it.
    assert_eq!(context.submit_blocking(|state| state.counter).unwrap(), 0);

    let existing = DeviceHandle::<TestDeviceState<1>>::try_get(context.device_id())
        .expect("try_get should find an initialized service");
    assert_eq!(existing.submit_blocking(|state| state.counter).unwrap(), 0);
}

#[derive(Debug, Clone, Default, new)]
/// Type is only to create different type ids. Device ids come from the test fixture,
/// so this only exists to keep the [`Device`] implementation below compiling.
#[allow(dead_code)]
pub struct TestDevice<const TYPE: u8> {
    index: u16,
}

pub struct TestDeviceState<const T: usize> {
    counter: usize,
}

impl<const TYPE: u8> Device for TestDevice<TYPE> {
    fn from_id(device_id: DeviceId) -> Self {
        Self {
            index: device_id.index_id,
        }
    }

    fn to_id(&self) -> DeviceId {
        DeviceId {
            type_id: 0,
            index_id: self.index,
        }
    }
}

impl<const T: usize> DeviceService for TestDeviceState<T> {
    fn init(_device_id: DeviceId) -> Self {
        TestDeviceState { counter: 0 }
    }

    fn utilities(&self) -> ServerUtilitiesHandle {
        Arc::new(())
    }
}

struct UnavailableService;

impl DeviceService for UnavailableService {
    fn init(_device_id: DeviceId) -> Self {
        panic!("the device this service starts on is unavailable");
    }

    fn utilities(&self) -> ServerUtilitiesHandle {
        Arc::new(())
    }
}
