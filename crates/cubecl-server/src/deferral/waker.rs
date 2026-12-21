//! The thread that wakes one device's runner at the deadlines of its parked waiters.

use alloc::format;
use std::io;
use std::sync::mpsc;
use std::time::Instant;

use cubecl_common::device::DeviceId;

/// Wakes one device's runner at the deadlines it is given, from a thread of its own, so a wake
/// that waits for a busy runner delays no other device.
///
/// # Assumptions
///
/// The deadlines it is given do not decrease.
///
/// # Guarantees
///
/// - One wake of its device per deadline accepted, never before that deadline.
/// - A deadline earlier than the one before it fires late, never lost.
/// - Its thread ends once the waker drops and the wakes already accepted fired.
#[derive(Debug)]
pub struct RunnerWaker {
    /// The thread's end of the deadlines, in the order they were accepted.
    deadlines: mpsc::Sender<Instant>,
}

impl RunnerWaker {
    /// Starts the thread `cubecl-wakeup-<device>` that calls `wake` with `device_id` at every
    /// deadline.
    ///
    /// # Errors
    ///
    /// The thread could not be spawned.
    pub fn start(device_id: DeviceId, wake: fn(DeviceId)) -> io::Result<Self> {
        let (deadlines, accepted) = mpsc::channel::<Instant>();
        std::thread::Builder::new()
            .name(format!(
                "cubecl-wakeup-{}-{}",
                device_id.type_id, device_id.index_id
            ))
            .spawn(move || {
                for deadline in accepted {
                    std::thread::sleep(deadline.saturating_duration_since(Instant::now()));
                    wake(device_id);
                }
            })?;
        Ok(Self { deadlines })
    }

    /// Asks for a wake at `deadline`: `false` once the thread is gone, when no wake is armed.
    pub fn wake_at(&self, deadline: Instant) -> bool {
        self.deadlines.send(deadline).is_ok()
    }
}

#[cfg(test)]
impl RunnerWaker {
    /// A waker whose thread is already gone.
    pub fn stopped() -> Self {
        let (deadlines, _) = mpsc::channel();
        Self { deadlines }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::time::Duration;
    use std::sync::Mutex;

    /// Long enough for any wake of a test to fire on a loaded machine; reaching it fails the
    /// test instead of hanging it.
    const WATCHDOG: Duration = Duration::from_secs(30);

    #[test]
    fn a_waker_wakes_its_device_after_its_deadline() {
        static WOKEN: Mutex<Option<mpsc::Sender<(DeviceId, Instant)>>> = Mutex::new(None);
        fn record(device_id: DeviceId) {
            let woken = WOKEN.lock().unwrap();
            let sender = woken
                .as_ref()
                .expect("the test should set the sender first");
            sender.send((device_id, Instant::now())).unwrap();
        }
        let (sender, woken) = mpsc::channel();
        *WOKEN.lock().unwrap() = Some(sender);
        let device_id = DeviceId::new(u16::MAX, 1);
        let waker = RunnerWaker::start(device_id, record).unwrap();

        let deadline = Instant::now() + Duration::from_millis(20);
        assert!(waker.wake_at(deadline));

        let (woke, at) = woken
            .recv_timeout(WATCHDOG)
            .expect("the waker should wake its device");
        assert_eq!(woke, device_id);
        assert!(at >= deadline, "the wake fired before its deadline");
    }

    #[test]
    fn a_waker_whose_thread_died_refuses_deadlines() {
        fn die(_device_id: DeviceId) {
            panic!("the wake should end its thread in this test");
        }
        let waker = RunnerWaker::start(DeviceId::new(u16::MAX, 2), die).unwrap();
        assert!(waker.wake_at(Instant::now()));

        let started = Instant::now();
        while waker.wake_at(Instant::now()) {
            assert!(
                started.elapsed() < WATCHDOG,
                "the waker should refuse deadlines once its thread died"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn a_blocked_wake_delays_no_other_device() {
        static BLOCKED: Mutex<Option<mpsc::Receiver<()>>> = Mutex::new(None);
        static WOKEN: Mutex<Option<mpsc::Sender<DeviceId>>> = Mutex::new(None);
        fn block(_device_id: DeviceId) {
            let blocked = BLOCKED.lock().unwrap();
            let release = blocked
                .as_ref()
                .expect("the test should set the release first");
            let _ = release.recv_timeout(WATCHDOG);
        }
        fn record(device_id: DeviceId) {
            let woken = WOKEN.lock().unwrap();
            let sender = woken
                .as_ref()
                .expect("the test should set the sender first");
            sender.send(device_id).unwrap();
        }
        let (release, blocked) = mpsc::channel();
        *BLOCKED.lock().unwrap() = Some(blocked);
        let (sender, woken) = mpsc::channel();
        *WOKEN.lock().unwrap() = Some(sender);
        let stuck = RunnerWaker::start(DeviceId::new(u16::MAX, 3), block).unwrap();
        let free_device = DeviceId::new(u16::MAX, 4);
        let free = RunnerWaker::start(free_device, record).unwrap();

        assert!(stuck.wake_at(Instant::now()));
        assert!(free.wake_at(Instant::now() + Duration::from_millis(5)));

        let woke = woken
            .recv_timeout(WATCHDOG)
            .expect("a blocked wake of one device should not delay another's");
        assert_eq!(woke, free_device);
        release.send(()).unwrap();
    }
}
