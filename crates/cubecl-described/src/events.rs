use cubecl_common::profile::Duration;
use cubecl_server::{device_events::EventApi, driver::DriverError};

/// The events of a card that times nothing: no communication asks for one.
pub struct NoEvents;

impl EventApi for NoEvents {
    type Event = ();
    type Stream = ();

    const BACKEND: &'static str = "described";

    fn event_create() -> Result<(), DriverError> {
        Ok(())
    }

    fn event_destroy(_event: &mut ()) -> Result<(), DriverError> {
        Ok(())
    }

    fn event_record(_event: &(), _stream: ()) -> Result<(), DriverError> {
        Ok(())
    }

    fn event_query(_event: &()) -> Result<bool, DriverError> {
        Ok(true)
    }

    fn event_wait(_event: &()) -> Result<(), DriverError> {
        Ok(())
    }

    fn event_elapsed(_start: &(), _end: &()) -> Result<Duration, DriverError> {
        Ok(Duration::ZERO)
    }

    fn stream_wait_event(_stream: (), _event: &()) -> Result<(), DriverError> {
        Ok(())
    }

    fn stream_synchronize(_stream: ()) -> Result<(), DriverError> {
        Ok(())
    }

    fn stream_create_non_blocking() -> Result<(), DriverError> {
        Ok(())
    }

    fn stream_destroy(_stream: ()) -> Result<(), DriverError> {
        Ok(())
    }
}
