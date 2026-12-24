//! `ChannelThreads::sleep_when_idle` covers the whole process, so this stays in a binary of its own.

#![cfg(feature = "std")]

use cubecl_common::{
    device::{DeviceId, DeviceService, ServerUtilitiesHandle},
    device_handle::{ChannelThreads, DeviceHandle},
};
use std::{sync::Arc, time::Duration};

struct Counter(usize);

impl DeviceService for Counter {
    fn init(_device_id: DeviceId) -> Self {
        Self(0)
    }

    fn utilities(&self) -> ServerUtilitiesHandle {
        Arc::new(())
    }
}

#[test]
fn test_a_sleeping_channel_runs_what_is_sent_to_it() {
    ChannelThreads::sleep_when_idle();
    let device = DeviceId::new(0, 0);
    let context = DeviceHandle::<Counter>::new(device);

    for round in 1..=3 {
        for _ in 0..100 {
            context.submit(|state| state.0 += 1);
        }
        // Long enough for the server to have parked.
        std::thread::sleep(Duration::from_millis(5));
        let count = context.submit_blocking(|state| state.0).unwrap();
        assert_eq!(count, round * 100);
    }

    drop(context);
    DeviceHandle::<Counter>::shutdown(device);
}
