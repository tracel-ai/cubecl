use super::EventStreamBackend;
use crate::memory_management::release_or_leak;
use core::any::Any;
use std::{boxed::Box, sync::mpsc::SyncSender};

#[derive(Debug)]
/// A task to be enqueue on the gc stream that will be clearned after an event is reached.
pub struct GcTask<B: EventStreamBackend> {
    to_drop: Box<dyn Any + Send + 'static>,
    /// The event to sync making sure the bindings in the batch are ready to be reused by other streams.
    event: B::Event,
}

impl<B: EventStreamBackend> GcTask<B> {
    /// Creates a new task that will be clearned when the event is reached.
    pub fn new<T: Send + 'static>(to_drop: T, event: B::Event) -> Self {
        Self {
            to_drop: Box::new(to_drop),
            event,
        }
    }
}

/// The thread that waits each [`GcTask`]'s event and then releases what it
/// holds, joined when dropped.
///
/// Joined, not detached: its waits and releases call into the device's runtime,
/// so it is done before the streams that fed it are, rather than racing whatever
/// tears that runtime down after them, as a process exiting does.
#[derive(Debug)]
pub(super) struct GcThread<B: EventStreamBackend> {
    /// `None` once dropped, which ends the thread's loop.
    sender: Option<SyncSender<GcTask<B>>>,
    thread: Option<cubecl_environment::thread::JoinHandle<()>>,
}

impl<B: EventStreamBackend> GcThread<B> {
    pub(super) fn new() -> GcThread<B> {
        let (sender, recv) = std::sync::mpsc::sync_channel::<GcTask<B>>(8);

        let thread = cubecl_environment::thread::spawn(move || {
            while let Ok(event) = recv.recv() {
                match B::wait_event_sync(event.event) {
                    Ok(()) => core::mem::drop(event.to_drop),
                    Err(err) => release_or_leak(event.to_drop, &err),
                }
            }
        });

        GcThread {
            sender: Some(sender),
            thread: Some(thread),
        }
    }

    pub(super) fn register(&self, task: GcTask<B>) {
        self.sender
            .as_ref()
            .expect("the sender lives until the thread is dropped")
            .send(task)
            .unwrap()
    }
}

impl<B: EventStreamBackend> Drop for GcThread<B> {
    fn drop(&mut self) {
        // Closing the channel ends the loop once the queued tasks are released.
        core::mem::drop(self.sender.take());
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            log::warn!("the stream garbage collector panicked");
        }
    }
}
