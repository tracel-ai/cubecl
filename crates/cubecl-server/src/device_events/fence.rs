use crate::device_events::{Event, EventApi};
#[cfg(multi_threading)]
use crate::memory_management::drop_queue;
use crate::server::ServerError;

/// An event recorded on a stream and handed out, so a caller can wait for that
/// stream's work from outside the server.
///
/// The server sits behind a mutex or a channel, so a synchronize that blocked
/// while holding it would stall every other logical stream too. Recording an
/// event costs the host nothing: the server records one and returns, and
/// whoever holds the fence waits on its own time.
///
/// `memory_management::drop_queue::StreamSyncer` is the
/// contract, and this is the implementation of it that a device event gives
/// you. Backends alias it back to `Fence` for their own call sites. Named in
/// prose rather than linked because that trait is `multi_threading`-only while
/// this type is not — the fence itself is two driver calls and wants no
/// threads.
///
/// Its event is created and destroyed outright rather than recycled through the
/// pool an [`EventProfiler`](super::EventProfiler) keeps: a fence is raised from
/// `EventStreamSyncer::flush`, which is handed a stream and nothing else, so there
/// is no pool in reach without threading one through that trait. Pool these too
/// once something else needs the same argument.
///
/// For a fence the driver refused to create or record, its stream is synchronized
/// on the spot. Only when that fails too does the fence hold the error.
pub struct EventFence<A: EventApi> {
    /// `None` when the fence was reached at creation.
    event: Result<Option<Event<A>>, ServerError>,
}

impl<A: EventApi> EventFence<A> {
    /// Record a fence at the current position of `stream`.
    ///
    /// When the driver refuses the event, `stream` is synchronized instead, which
    /// keeps every guarantee a fence gives.
    pub fn new(stream: A::Stream) -> Self {
        let event = match Event::new().and_then(|event| event.record(stream).map(|()| event)) {
            Ok(event) => Ok(Some(event)),
            Err(err) => {
                log::warn!(
                    "a fence could not be recorded, synchronizing its stream instead: {err}"
                );
                A::stream_synchronize(stream)
                    .map(|()| None)
                    .map_err(Into::into)
            }
        };

        Self { event }
    }

    /// Block until the device has reached this fence, so everything enqueued on
    /// its stream beforehand is done.
    ///
    /// # Errors
    ///
    /// Returns a [`ServerError`] if the driver refused to create or record the
    /// fence, or if the device was already faulty.
    pub fn sync_host(self) -> Result<(), ServerError> {
        match self.event? {
            Some(event) => Ok(event.sync_host()?),
            None => Ok(()),
        }
    }

    /// Make `stream` wait for this fence on the device, so work queued on it
    /// afterwards runs behind the fenced stream's. Does not block the host,
    /// unless the driver refuses the dependency: the host then waits for the
    /// fence itself, which orders the work just the same.
    ///
    /// # Errors
    ///
    /// Returns a [`ServerError`] when the fenced stream's work failed.
    pub fn sync_device(self, stream: A::Stream) -> Result<(), ServerError> {
        let Some(event) = self.event? else {
            return Ok(());
        };
        if let Err(err) = event.sync_device(stream) {
            log::warn!("a stream could not be made to wait on a fence, waiting on the host: {err}");
            event.sync_host()?;
        }
        Ok(())
    }
}

impl<A: EventApi> core::fmt::Debug for EventFence<A> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}Fence", A::BACKEND)
    }
}

/// The drop queue is where a fence pays off — a freed host buffer waits on one
/// rather than on the server — and it is `multi_threading`-only, so the impl is
/// too. Everything above it is the same fence either way.
#[cfg(multi_threading)]
impl<A: EventApi> drop_queue::StreamSyncer for EventFence<A> {
    fn sync_host(self) -> Result<(), ServerError> {
        self.sync_host()
    }

    /// A fence reached at creation, its stream synchronized in place of an
    /// event, answers `true` without asking the driver.
    fn is_reached(&self) -> Result<bool, ServerError> {
        match &self.event {
            Ok(Some(event)) => event.is_reached().map_err(Into::into),
            Ok(None) => Ok(true),
            Err(err) => Err(err.clone()),
        }
    }
}

#[cfg(all(test, multi_threading))]
mod tests {
    use super::*;
    use crate::driver::DriverError;
    use crate::memory_management::drop_queue::StreamSyncer;
    use cubecl_common::profile::Duration;

    /// A driver that refuses to record every event, on streams that
    /// synchronize when they are `true` and fail when they are `false`.
    struct RefusingRecord;

    impl EventApi for RefusingRecord {
        type Event = ();
        type Stream = bool;

        const BACKEND: &'static str = "fake";

        fn event_create() -> Result<(), DriverError> {
            Ok(())
        }

        fn event_destroy(_event: &mut ()) -> Result<(), DriverError> {
            Ok(())
        }

        fn event_record(_event: &(), _stream: bool) -> Result<(), DriverError> {
            Err(DriverError::new("event_record", 1))
        }

        fn event_query(_event: &()) -> Result<bool, DriverError> {
            unreachable!("a fence with no event should never query one")
        }

        fn event_wait(_event: &()) -> Result<(), DriverError> {
            unreachable!("a fence with no event should never wait on one")
        }

        fn event_elapsed(_start: &(), _end: &()) -> Result<Duration, DriverError> {
            unreachable!("a fence should never time events")
        }

        fn stream_wait_event(_stream: bool, _event: &()) -> Result<(), DriverError> {
            unreachable!("a fence with no event should never order streams")
        }

        fn stream_synchronize(stream: bool) -> Result<(), DriverError> {
            match stream {
                true => Ok(()),
                false => Err(DriverError::new("stream_synchronize", 2)),
            }
        }

        fn stream_create_non_blocking() -> Result<bool, DriverError> {
            unreachable!("a fence should never create a stream")
        }

        fn stream_destroy(_stream: bool) -> Result<(), DriverError> {
            unreachable!("a fence should never destroy a stream")
        }
    }

    /// A fence whose stream was synchronized in place of its event is reached.
    #[test]
    fn a_fence_synchronized_at_creation_is_reached() {
        let fence = EventFence::<RefusingRecord>::new(true);

        assert!(matches!(StreamSyncer::is_reached(&fence), Ok(true)));
    }

    /// A fence whose stream could not be synchronized either answers its error.
    #[test]
    fn a_fence_that_could_not_synchronize_answers_its_error() {
        let fence = EventFence::<RefusingRecord>::new(false);

        assert!(StreamSyncer::is_reached(&fence).is_err());
    }
}
