//! The deferral behind a real device handle, whose runner thread serves the fake runner: a parked
//! read polled on that thread, inside `exclusive`, and one awaited elsewhere.

use alloc::vec::Vec;
use core::time::Duration;
use std::sync::{Barrier, mpsc};

use cubecl_common::bytes::Bytes;
use cubecl_common::device::DeviceId;
use cubecl_common::device_handle::DeviceHandle;
use cubecl_environment::future::{DynFut, block_on};
use cubecl_environment::stream::StreamId;

use super::DeferredServer;
use super::fake_runner::{Event, FakeServer, kernel};
use crate::execution::{IssuedLaunch, LaunchMode, LaunchPurpose};
use crate::server::{CubeCount, KernelArguments, Server, ServerError};

type FakeDeferred = DeferredServer<FakeServer>;

/// Long enough for any answer of a test to arrive on a loaded machine; reaching it fails the
/// test instead of hanging it.
const WATCHDOG: Duration = Duration::from_secs(30);

/// The stream that launches.
const LAUNCHING: StreamId = StreamId { value: 2 };
/// The stream that reads, which never launches, so its read parks until the batch resolves.
const READING: StreamId = StreamId { value: 1 };

/// A device of its own for one test, its service closed when the test ends.
struct Device {
    id: DeviceId,
}

impl Device {
    fn new(index: u16) -> Self {
        Self {
            id: DeviceId::new(u16::MAX - 1, index),
        }
    }

    fn handle(&self) -> DeviceHandle<FakeDeferred> {
        DeviceHandle::new(self.id)
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // A test that failed may have left the runner stuck: closing would wait for it.
        if !std::thread::panicking() {
            drop(DeviceHandle::<FakeDeferred>::close(self.id));
        }
    }
}

/// Defers a launch of a kernel not loaded yet on [`LAUNCHING`].
fn defer_launch(handle: &DeviceHandle<FakeDeferred>, tag: u32) {
    handle.submit(move |server| {
        // Isolate from parallel unit tests that open a process-wide `ProcessModeOverride`.
        IssuedLaunch::unrecorded(LaunchPurpose::Work).run(|| {
            // SAFETY: the fake server dispatches nothing to a device.
            unsafe {
                server.launch(
                    kernel(tag),
                    CubeCount::Static(tag, 1, 1),
                    KernelArguments::default(),
                    LAUNCHING,
                    LaunchMode::Execute,
                );
            }
        });
    });
}

fn read(server: &mut FakeDeferred) -> DynFut<Result<Vec<Bytes>, ServerError>> {
    server.read(Vec::new(), READING)
}

fn check_async(
    server: &mut FakeDeferred,
) -> Result<Option<DynFut<Result<(), ServerError>>>, ServerError> {
    server.check_async(Vec::new(), READING)
}

/// What `handle`'s fake server was asked, in order.
fn events(handle: &DeviceHandle<FakeDeferred>) -> Vec<Event> {
    handle
        .submit_blocking(|server| server.inner().events.clone())
        .expect("the device should serve")
}

/// Runs `answer` on a thread of its own, failing once [`WATCHDOG`] passes without its answer.
fn within_watchdog<R: Send + 'static>(answer: impl FnOnce() -> R + Send + 'static) -> R {
    let (sender, answered) = mpsc::channel();
    std::thread::spawn(move || sender.send(answer()));
    answered
        .recv_timeout(WATCHDOG)
        .expect("the call should be answered before the watchdog")
}

#[test]
fn a_read_inside_exclusive_is_answered_while_another_stream_waits() {
    let device = Device::new(1);
    let handle = device.handle();
    defer_launch(&handle, 1);

    let reading = handle.clone();
    let answer = within_watchdog(move || {
        reading.exclusive(|| {
            let read = reading
                .submit_blocking(read)
                .expect("the device should serve");
            block_on(read)
        })
    });

    answer
        .expect("exclusive should run")
        .expect("the read should succeed");
    assert_eq!(
        events(&handle),
        [
            Event::Launch(1, LaunchPurpose::Work, false),
            Event::Read(READING)
        ]
    );
}

#[test]
fn a_launch_panicking_in_a_resolution_on_the_runner_panics_the_exclusive_call() {
    let device = Device::new(2);
    let handle = device.handle();
    handle
        .submit_blocking(|server| server.inner_mut().panicking = Some(2))
        .expect("the device should serve");
    defer_launch(&handle, 2);

    let reading = handle.clone();
    let answer = within_watchdog(move || {
        reading.exclusive(|| {
            let read = reading
                .submit_blocking(read)
                .expect("the device should serve");
            block_on(read)
        })
    });

    let error = answer.expect_err("the launch's panic should reach the exclusive call");
    assert!(
        error
            .message()
            .is_some_and(|message| message.contains("should panic in this test")),
        "the exclusive call should panic with the launch's panic"
    );
}

#[test]
fn a_parked_read_is_answered_after_the_park_delay() {
    let device = Device::new(3);
    let handle = device.handle();
    defer_launch(&handle, 3);
    let read = handle
        .submit_blocking(read)
        .expect("the device should serve");

    let answer = within_watchdog(move || block_on(read));

    answer.expect("the read should succeed");
    assert_eq!(
        events(&handle),
        [
            Event::Launch(3, LaunchPurpose::Work, false),
            Event::Read(READING)
        ]
    );
}

#[test]
fn a_check_async_inside_exclusive_is_answered_while_another_stream_waits() {
    let device = Device::new(4);
    let handle = device.handle();
    defer_launch(&handle, 4);

    let checking = handle.clone();
    let answer = within_watchdog(move || {
        checking.exclusive(|| {
            let pending = checking
                .submit_blocking(check_async)
                .expect("the device should serve")
                .expect("parking check should succeed")
                .expect("check should park behind the pending launch");
            block_on(pending)
        })
    });

    answer
        .expect("exclusive should run")
        .expect("the check should succeed");
    assert_eq!(
        events(&handle),
        [
            Event::Launch(4, LaunchPurpose::Work, false),
            Event::Check(READING)
        ]
    );
}

#[test]
fn a_parked_check_async_is_answered_after_the_park_delay() {
    let device = Device::new(5);
    let handle = device.handle();
    defer_launch(&handle, 5);
    let pending = handle
        .submit_blocking(check_async)
        .expect("the device should serve")
        .expect("parking check should succeed")
        .expect("check should park behind the pending launch");

    let answer = within_watchdog(move || block_on(pending));

    answer.expect("the check should succeed");
    assert_eq!(
        events(&handle),
        [
            Event::Launch(5, LaunchPurpose::Work, false),
            Event::Check(READING)
        ]
    );
}

#[test]
fn concurrent_streams_launching_and_checking_async_compile_in_one_batch() {
    let device = Device::new(6);
    let handle = device.handle();
    let launched_together = Barrier::new(2);

    std::thread::scope(|scope| {
        for tag in [10u32, 11] {
            let handle = handle.clone();
            let launched_together = &launched_together;
            let stream = StreamId { value: tag as u64 };
            scope.spawn(move || {
                handle
                    .submit_blocking(move |server| {
                        IssuedLaunch::unrecorded(LaunchPurpose::Work).run(|| {
                            // SAFETY: the fake server dispatches nothing to a device.
                            unsafe {
                                server.launch(
                                    kernel(tag),
                                    CubeCount::Static(tag, 1, 1),
                                    KernelArguments::default(),
                                    stream,
                                    LaunchMode::Execute,
                                );
                            }
                        });
                    })
                    .expect("the device should serve");
                launched_together.wait();

                let checked = handle
                    .submit_blocking(move |server| server.check_async(Vec::new(), stream))
                    .expect("the device should serve")
                    .expect("check_async should succeed");
                if let Some(pending) = checked {
                    within_watchdog(move || block_on(pending))
                        .expect("parked check_async should succeed");
                }
            });
        }
    });

    let compile_count = handle
        .submit_blocking(|server| server.inner().compile_queued_count)
        .expect("the device should serve");
    assert_eq!(
        compile_count, 1,
        "both concurrent streams should compile in one batch"
    );
}
