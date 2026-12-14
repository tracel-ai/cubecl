//! A backend whose events complete only once a shared gate opens, emulating device work still in
//! flight, and whose streams manage no memory.

use super::{EventStreamCreator, EventStreamSyncer};
use crate::logging::ServerLogger;
use crate::memory_management::{ErrorGraph, FailureId};
use crate::server::{BufferBinding, ServerError};
use crate::stream::{PoolTainter, StreamCapture, StreamPool, Tainter};
use core::sync::atomic::{AtomicBool, Ordering};
use cubecl_runtime::server::DeviceCaptures;
use std::sync::Arc;
use std::sync::mpsc::Sender;

pub const MAX_STREAM_COUNT: u8 = 4;

pub struct GatedStreamSyncer {
    pub gate: Arc<AtomicBool>,
    pub captures: DeviceCaptures,
    /// Whether every wait on an event fails, as on a poisoned device.
    pub poisoned: bool,
    /// Told of each host wait as it starts.
    pub waits: Option<Sender<()>>,
}

impl GatedStreamSyncer {
    /// A backend whose events are reached once `gate` opens.
    pub fn new(gate: Arc<AtomicBool>) -> Self {
        Self {
            gate,
            captures: DeviceCaptures::default(),
            poisoned: false,
            waits: None,
        }
    }

    /// A backend whose events are reached at once.
    pub fn open() -> Self {
        Self::new(Arc::new(AtomicBool::new(true)))
    }
}

#[derive(Debug)]
pub struct GatedStream {
    gate: Arc<AtomicBool>,
    poisoned: bool,
    waits: Option<Sender<()>>,
    pub capturing: StreamCapture,
}

#[derive(Debug)]
pub struct GatedEvent {
    gate: Arc<AtomicBool>,
    poisoned: bool,
    waits: Option<Sender<()>>,
}

impl Tainter for GatedStream {
    fn failure(&self, _binding: &BufferBinding) -> Option<FailureId> {
        None
    }

    fn taint(&mut self, _binding: &BufferBinding, _failure: FailureId, _failures: &mut ErrorGraph) {
    }

    fn written(&mut self, _binding: &BufferBinding, _failures: &mut ErrorGraph) {}
}

impl EventStreamSyncer for GatedStreamSyncer {
    type Stream = GatedStream;
    type Event = GatedEvent;

    fn create_stream(&self) -> Result<Self::Stream, ServerError> {
        Ok(GatedStream {
            gate: self.gate.clone(),
            poisoned: self.poisoned,
            waits: self.waits.clone(),
            capturing: StreamCapture::new(&self.captures),
        })
    }

    fn flush(stream: &mut Self::Stream) -> Self::Event {
        GatedEvent {
            gate: stream.gate.clone(),
            poisoned: stream.poisoned,
            waits: stream.waits.clone(),
        }
    }

    fn sync_device(stream: &mut Self::Stream, _event: Self::Event) -> Result<(), ServerError> {
        ensure_healthy(stream.poisoned)
    }

    fn sync_host(event: Self::Event) -> Result<(), ServerError> {
        if let Some(waits) = &event.waits {
            waits
                .send(())
                .expect("the test should listen for the waits");
        }
        while !event.gate.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        ensure_healthy(event.poisoned)
    }

    fn capturing_mut(stream: &mut Self::Stream) -> &mut StreamCapture {
        &mut stream.capturing
    }

    fn handle_cursor(_stream: &Self::Stream, _handle: &BufferBinding) -> u64 {
        0
    }
}

fn ensure_healthy(poisoned: bool) -> Result<(), ServerError> {
    match poisoned {
        true => Err(crate::driver::DevicePoison::new("the test device").into()),
        false => Ok(()),
    }
}

/// The streams and failures of an open [`GatedStreamSyncer`].
pub fn tainter() -> PoolTainter<EventStreamCreator<GatedStreamSyncer>> {
    let pool = StreamPool::new(
        EventStreamCreator::new(GatedStreamSyncer::open()),
        MAX_STREAM_COUNT,
    );
    PoolTainter::new(pool, Arc::new(ServerLogger::default()))
}
