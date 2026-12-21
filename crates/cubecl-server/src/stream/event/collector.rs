use super::{EventStreamCreator, EventStreamSyncer};
use crate::memory_management::{SharedMemoryBindings, release_or_leak};
use crate::stream::PoolTainter;
use cubecl_environment::stream::StreamId;
use std::sync::mpsc::SyncSender;

/// Memory another stream's work still reads, released once `event` is reached.
#[derive(Debug)]
pub struct GcTask<E> {
    /// The bindings kept alive until then.
    pub pinned: SharedMemoryBindings,
    /// Reached once the work that reads them is done.
    pub event: E,
}

/// The thread that waits each [`GcTask`]'s event and then releases what it holds, joined when
/// dropped.
///
/// Joined, not detached: its waits and releases call into the device's runtime, so it is done
/// before the streams that fed it are, rather than racing whatever tears that runtime down after
/// them, as a process exiting does.
pub struct GarbageCollector<B: EventStreamSyncer> {
    /// `None` once dropped, which ends the thread's loop.
    sender: Option<SyncSender<GcTask<B::Event>>>,
    thread: Option<cubecl_environment::thread::JoinHandle<()>>,
}

impl<B: EventStreamSyncer> GarbageCollector<B> {
    /// A collector with its thread started.
    pub fn new() -> Self {
        let (sender, recv) = std::sync::mpsc::sync_channel::<GcTask<B::Event>>(8);
        let thread = cubecl_environment::thread::spawn(move || {
            while let Ok(task) = recv.recv() {
                match B::sync_host(task.event) {
                    Ok(()) => core::mem::drop(task.pinned),
                    Err(err) => release_or_leak(task.pinned, &err),
                }
            }
        });
        Self {
            sender: Some(sender),
            thread: Some(thread),
        }
    }

    /// Release `pinned`, the memory of other streams the work just enqueued on `current` reads,
    /// once that work is done, leaving `pinned` empty: on a recording stream its capture holds
    /// it for the graph's life, otherwise the thread releases it.
    ///
    /// # Panics
    ///
    /// When `current` was not created: resolving creates it.
    pub fn collect_pinned(
        &self,
        tainter: &mut PoolTainter<EventStreamCreator<B>>,
        current: &StreamId,
        pinned: &mut SharedMemoryBindings,
    ) {
        if pinned.is_empty() {
            return;
        }
        let stream = tainter
            .pool_mut()
            .get_mut(current)
            .expect("the current stream should be created by resolving it")
            .stream_mut();
        let capture = B::capturing_mut(stream);
        if capture.is_recording() {
            return capture.retain_shared(pinned);
        }
        let mut held = SharedMemoryBindings::default();
        held.append(pinned);
        // Waited on by the host alone: a second device stream waiting on this one can slow every
        // launch of a long recorded graph on HIP.
        let event = B::flush(stream);
        self.collect(GcTask {
            pinned: held,
            event,
        });
    }
}

impl<B: EventStreamSyncer> GarbageCollector<B> {
    fn collect(&self, task: GcTask<B::Event>) {
        // Runs from `ResolvedStreams::drop`; if the collector thread panicked, leaking `pinned`
        // avoids a double-panic abort and prevents releasing memory whose event never completed.
        if let Err(err) = self
            .sender
            .as_ref()
            .expect("the sender should live until the collector is dropped")
            .send(task)
        {
            log::error!("the stream garbage collector stopped; leaking pinned shared bindings");
            core::mem::forget(err.0.pinned);
        }
    }
}

impl<B: EventStreamSyncer> core::fmt::Debug for GarbageCollector<B> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("GarbageCollector").finish_non_exhaustive()
    }
}

impl<B: EventStreamSyncer> Drop for GarbageCollector<B> {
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

#[cfg(test)]
mod tests {
    use super::super::test_backend::{GatedStreamSyncer, MAX_STREAM_COUNT};
    use super::*;
    use crate::logging::ServerLogger;
    use crate::server::Handle;
    use crate::stream::StreamPool;
    use crate::stream::test_harness::service;
    use core::sync::atomic::{AtomicBool, Ordering};
    use core::time::Duration;
    use std::sync::Arc;
    use std::sync::mpsc::channel;

    const STREAM: StreamId = StreamId { value: 1 };
    const PRODUCER: StreamId = StreamId { value: 2 };
    const WAIT_TIMEOUT: Duration = Duration::from_secs(30);

    fn tainter(backend: GatedStreamSyncer) -> PoolTainter<EventStreamCreator<GatedStreamSyncer>> {
        let pool = StreamPool::new(EventStreamCreator::new(backend), MAX_STREAM_COUNT);
        PoolTainter::new(pool, Arc::new(ServerLogger::default()))
    }

    #[test]
    fn nothing_pinned_looks_up_no_stream() {
        let mut tainter = tainter(GatedStreamSyncer::open());

        GarbageCollector::new().collect_pinned(
            &mut tainter,
            &STREAM,
            &mut SharedMemoryBindings::default(),
        );

        assert_eq!(tainter.parts().pool.streams().count(), 0);
    }

    #[test]
    fn pinned_memory_is_held_until_the_stream_event() {
        assert_held_until_the_gate_opens(false);
    }

    #[test]
    fn a_poisoned_device_releases_the_memory_after_the_host_wait() {
        assert_held_until_the_gate_opens(true);
    }

    fn assert_held_until_the_gate_opens(poisoned: bool) {
        let gate = Arc::new(AtomicBool::new(false));
        let mut backend = GatedStreamSyncer::new(gate.clone());
        backend.poisoned = poisoned;
        let (entered, waits) = channel();
        backend.waits = Some(entered);
        let mut tainter = tainter(backend);
        tainter.pool_mut().get_or_create(&PRODUCER).unwrap();
        tainter.pool_mut().get_or_create(&STREAM).unwrap();
        let consumer_index = 1;
        let handle = Handle::new(service(), PRODUCER, 10);
        let observer = handle.memory.clone();
        let mut pinned = SharedMemoryBindings::default();
        pinned.push(handle.binding().memory);
        let collector = GarbageCollector::new();

        collector.collect_pinned(&mut tainter, &STREAM, &mut pinned);

        let waited = waits.recv_timeout(WAIT_TIMEOUT);
        let taken = pinned.is_empty();
        let released_early = observer.is_free();
        // Opened before any assert: a panic joins the collector, which waits for the gate.
        gate.store(true, Ordering::Release);
        core::mem::drop(collector);

        assert_eq!(
            waited,
            Ok(consumer_index),
            "waits for the stream that reads"
        );
        assert!(taken, "the collector takes what is pinned");
        assert!(!released_early, "the stream's work is not done");
        assert!(observer.is_free(), "released once the wait is over");
    }
}
