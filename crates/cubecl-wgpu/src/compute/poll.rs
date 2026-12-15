#[cfg(not(target_family = "wasm"))]
mod _impl {
    use crate::compute::device_poison::PoisonWatch;
    use std::thread::JoinHandle;

    #[derive(Debug)]
    pub struct WgpuPoll {
        active_handle: std::sync::Arc<()>,
        cancel_sender: std::sync::mpsc::Sender<()>,
        poll_thread: Option<JoinHandle<()>>,
    }

    impl WgpuPoll {
        pub fn new(device: wgpu::Device, queue: wgpu::Queue, poison: PoisonWatch) -> Self {
            let active_handle = std::sync::Arc::new(());
            let thread_check = active_handle.clone();

            let (cancel_sender, cancel_receiver) = std::sync::mpsc::channel();
            let poll_thread = std::thread::spawn(move || {
                loop {
                    // Check whether the WgpuPoll, this thread, and something else is holding
                    // a handle. A lost device has nothing left to complete.
                    if std::sync::Arc::strong_count(&thread_check) > 2 && !poison.is_poisoned() {
                        if let Err(e) = poison.wait_unless_lost(&device, &queue, None)
                            && !poison.is_poisoned()
                        {
                            log::warn!("wgpu: waiting on the device failed during sync. ({e})")
                        }
                    } else {
                        // Do not cancel thread while someone still needs to poll.
                        if cancel_receiver.try_recv().is_ok() {
                            break;
                        }

                        std::thread::park();
                    }
                    std::thread::yield_now();
                }
            });

            Self {
                active_handle,
                cancel_sender,
                poll_thread: Some(poll_thread),
            }
        }
        /// Get a handle, as long as it's alive the polling will be active.
        pub fn start_polling(&self) -> std::sync::Arc<()> {
            let handle = self.active_handle.clone();
            self.poll_thread.as_ref().unwrap().thread().unpark();
            handle
        }
    }

    impl Drop for WgpuPoll {
        fn drop(&mut self) {
            let thread = self.poll_thread.take().unwrap();
            let _ = self.cancel_sender.send(());
            thread.thread().unpark();
            // The worker owns a device and queue. Their destruction must finish
            // before the device runner can report that shutdown is complete.
            if thread.join().is_err() {
                log::warn!("wgpu polling thread panicked during shutdown");
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn dropping_the_poller_waits_for_worker_teardown() {
            use std::sync::mpsc::{RecvTimeoutError, channel};
            use std::time::Duration;

            let (cancel_sender, cancel) = channel();
            let (stopping, started) = channel();
            let (release, gate) = channel();
            let poll_thread = std::thread::spawn(move || {
                cancel.recv().unwrap();
                stopping.send(()).unwrap();
                gate.recv().unwrap();
            });
            let poll = WgpuPoll {
                active_handle: Default::default(),
                cancel_sender,
                poll_thread: Some(poll_thread),
            };

            let (returned, finished) = channel();
            let owner = std::thread::spawn(move || {
                drop(poll);
                returned.send(()).unwrap();
            });
            started.recv_timeout(Duration::from_secs(5)).unwrap();
            let early_return = finished.recv_timeout(Duration::from_millis(100));
            release.send(()).unwrap();
            owner.join().unwrap();
            assert_eq!(early_return, Err(RecvTimeoutError::Timeout));
        }
    }
}

// On Wasm, the browser handles the polling loop, so we don't need anything.
#[cfg(target_family = "wasm")]
mod _impl {
    use crate::compute::device_poison::PoisonWatch;

    #[derive(Debug)]
    pub struct WgpuPoll {}
    impl WgpuPoll {
        pub fn new(_device: wgpu::Device, _queue: wgpu::Queue, _poison: PoisonWatch) -> Self {
            Self {}
        }
        pub fn start_polling(&self) -> alloc::sync::Arc<()> {
            alloc::sync::Arc::new(())
        }
    }
}

pub(crate) use _impl::*;
