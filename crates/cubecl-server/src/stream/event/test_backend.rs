//! A backend whose events complete only once a shared gate opens, emulating device work still in
//! flight, and whose streams manage no memory.

use super::{EventStreamBackend, EventStreamCreator};
use crate::logging::ServerLogger;
use crate::memory_management::{ErrorGraph, FailureId};
use crate::server::{BufferBinding, Handle, ServerError};
use crate::stream::{PoolTainter, StreamCapture, StreamMemory, StreamPool};
use core::sync::atomic::{AtomicBool, Ordering};
use cubecl_environment::stream::StreamId;
use cubecl_runtime::server::DeviceCaptures;
use std::sync::Arc;

pub const MAX_STREAM_COUNT: u8 = 4;

pub struct GatedBackend {
    pub gate: Arc<AtomicBool>,
    pub captures: DeviceCaptures,
}

impl GatedBackend {
    /// A backend whose events are reached once `gate` opens.
    pub fn new(gate: Arc<AtomicBool>) -> Self {
        Self {
            gate,
            captures: DeviceCaptures::default(),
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
    pub capturing: StreamCapture,
}

#[derive(Debug)]
pub struct GatedEvent {
    gate: Arc<AtomicBool>,
}

impl StreamMemory for GatedStream {
    fn failure(&self, _binding: &BufferBinding) -> Option<FailureId> {
        None
    }

    fn taint(&mut self, _binding: &BufferBinding, _failure: FailureId, _failures: &mut ErrorGraph) {
    }

    fn written(&mut self, _binding: &BufferBinding, _failures: &mut ErrorGraph) {}
}

impl EventStreamBackend for GatedBackend {
    type Stream = GatedStream;
    type Event = GatedEvent;

    fn create_stream(&self) -> Result<Self::Stream, ServerError> {
        Ok(GatedStream {
            gate: self.gate.clone(),
            capturing: StreamCapture::new(&self.captures),
        })
    }

    fn flush(stream: &mut Self::Stream, _failures: &mut ErrorGraph) -> Self::Event {
        GatedEvent {
            gate: stream.gate.clone(),
        }
    }

    fn wait_event(_stream: &mut Self::Stream, _event: Self::Event) -> Result<(), ServerError> {
        Ok(())
    }

    fn wait_event_sync(event: Self::Event) -> Result<(), ServerError> {
        while !event.gate.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        Ok(())
    }

    fn capturing(stream: &mut Self::Stream) -> &mut StreamCapture {
        &mut stream.capturing
    }

    fn handle_cursor(_stream: &Self::Stream, _handle: &BufferBinding) -> u64 {
        0
    }
}

/// The streams and failures of an open [`GatedBackend`].
pub fn tainter() -> PoolTainter<EventStreamCreator<GatedBackend>> {
    let pool = StreamPool::new(
        EventStreamCreator::new(GatedBackend::open()),
        MAX_STREAM_COUNT,
        1,
    );
    PoolTainter::new(pool, Arc::new(ServerLogger::default()))
}

/// A binding of a fresh buffer on `stream`, which never reaches a device.
pub fn binding_on(stream: StreamId) -> BufferBinding {
    Handle::new(service(), stream, 10).binding()
}

/// A service for handles that never reach a device.
pub fn service() -> cubecl_common::device::ServiceId {
    cubecl_common::device::ServiceId::of::<()>(cubecl_common::device::DeviceId::new(0, 0))
}
