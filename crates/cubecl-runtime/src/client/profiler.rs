use super::{Client, call::answer_or_closed};
use crate::server::{ProfileError, ProfilingToken, Server, ServerError};
use alloc::format;
use cubecl_common::{
    device_handle::{CallError, DeviceHandle},
    profile::ProfileDuration,
};
use cubecl_environment::{backtrace::BackTrace, stream::StreamId};

/// A profiling window opened by [`Client::profile_start`], closed by
/// [`Client::profile_end`] or dropped by [`Client::profile_abandon`].
///
/// It remembers the stream it was opened on, so closing it from another
/// thread still closes it on that stream. It is a plain value with no
/// [`Drop`]: a window that is neither ended nor abandoned stays open on the
/// server.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub struct ProfileWindow {
    /// The stream the window was opened on.
    pub stream_id: StreamId,
    /// The server's token for the window.
    pub token: ProfilingToken,
}

/// Where a profile's window opens on its stream.
#[derive(Debug, Clone, Copy)]
pub enum WindowStart {
    /// Where the stream is: everything the closure enqueues is in the window.
    Now,
    /// At the next kernel launched, for a window around one launch: the host
    /// preparing that launch stays out of it. See [`Server::start_profile_at_launch`].
    AtLaunch,
}

/// Profiles the work of a client's stream: opens and closes its windows, and measures a closure
/// with the device to itself.
pub struct Profiler<'a> {
    client: &'a Client,
}

impl<'a> Profiler<'a> {
    pub fn new(client: &'a Client) -> Self {
        Self { client }
    }

    /// A window opened where the stream is.
    pub fn start(&self) -> Result<ProfileWindow, ProfileError> {
        let stream_id = self.client.stream_id();
        let token = answer_or_closed(
            self.client
                .device()
                .submit_blocking(move |server| server.start_profile(stream_id)),
        )
        .map_err(|err| ProfileError::from(&err))?;
        Ok(ProfileWindow { stream_id, token })
    }

    /// `window`, closed where its stream is.
    pub fn end(&self, window: ProfileWindow) -> Result<ProfileDuration, ProfileError> {
        let ProfileWindow { stream_id, token } = window;
        answer_or_closed(
            self.client
                .device()
                .submit_blocking(move |server| server.end_profile(stream_id, token)),
        )
    }

    /// `window`, dropped unmeasured, and the queue flushed so the drop reaches the device.
    pub fn abandon(&self, window: ProfileWindow) {
        queue_abandon(self.client.device(), window);
        self.client.device().flush_queue();
    }

    /// `func`, run with the device to itself inside a window that opens where `start` says.
    #[track_caller]
    pub fn profile<O: Send + 'static>(
        &self,
        start: WindowStart,
        func: impl FnOnce() -> O + Send,
        #[allow(unused)] func_name: &str,
    ) -> Result<(O, ProfileDuration), ProfileError> {
        // The outer caller: for a launch, the cube kernel; otherwise whoever calls `profile`.
        #[cfg(feature = "profile-tracy")]
        let location = std::panic::Location::caller();
        // A CPU span, which is all a server with system profiling needs.
        #[cfg(feature = "profile-tracy")]
        let _span = tracy_client::Client::running().unwrap().span_alloc(
            None,
            func_name,
            location.file(),
            location.line(),
            0,
        );
        #[cfg(feature = "profile-tracy")]
        let gpu_span = tracy::gpu_span(self.client.utilities(), func_name, location);

        let stream_id = self.client.stream_id();
        let device = self.client.device().clone();
        let result = answer_or_closed(
            self.client
                .device()
                .exclusive(move || profile_in(&device, stream_id, start, func)),
        )
        .map_err(|err| ProfileError::from(&err))?;

        #[cfg(feature = "profile-tracy")]
        let result = tracy::upload(gpu_span, self.client.utilities().epoch_time, result);

        result
    }
}

/// Runs `func` in a window of `stream_id` that opens where `start` says, and abandons the window
/// when `func` panics. The device is held for the caller, and `func` reaches it in turn.
fn profile_in<O: Send + 'static>(
    device: &DeviceHandle<dyn Server>,
    stream_id: StreamId,
    start: WindowStart,
    func: impl FnOnce() -> O,
) -> Result<Result<(O, ProfileDuration), ProfileError>, ServerError> {
    let window = open_window(device, stream_id, start)?;
    let abandoner = WindowAbandoner {
        device,
        window: Some(window),
    };
    let out = func();
    let window = abandoner.release();
    Ok(close_window(device, window, out))
}

/// A window of `stream_id`, opened where `start` says.
fn open_window(
    device: &DeviceHandle<dyn Server>,
    stream_id: StreamId,
    start: WindowStart,
) -> Result<ProfileWindow, ServerError> {
    let token = device
        .submit_blocking(move |server| start_window(server, stream_id, start))
        .unwrap_or_else(|error| Err(start_refused(error)))?;
    Ok(ProfileWindow { stream_id, token })
}

/// The server's token for a window of `stream_id` that opens where `start` says.
fn start_window(
    server: &mut dyn Server,
    stream_id: StreamId,
    start: WindowStart,
) -> Result<ProfilingToken, ServerError> {
    match start {
        WindowStart::Now => server.start_profile(stream_id),
        WindowStart::AtLaunch => server.start_profile_at_launch(stream_id),
    }
}

/// `out`, beside the duration of `window`, closed where its stream is.
fn close_window<O: Send + 'static>(
    device: &DeviceHandle<dyn Server>,
    window: ProfileWindow,
    out: O,
) -> Result<(O, ProfileDuration), ProfileError> {
    let ProfileWindow { stream_id, token } = window;
    answer_or_closed(device.submit_blocking(move |server| {
        server
            .end_profile(stream_id, token)
            .map(|duration| (out, duration))
    }))
}

/// Queues the drop of `window`, unmeasured.
fn queue_abandon(device: &DeviceHandle<dyn Server>, window: ProfileWindow) {
    let ProfileWindow { stream_id, token } = window;
    device.submit(move |server| server.abandon_profile(stream_id, token));
}

/// Why a window could not be opened: the call to the device failed.
fn start_refused(error: CallError) -> ServerError {
    ServerError::Generic {
        reason: format!("Can't start profiling because of a call error: {error:?}"),
        backtrace: BackTrace::capture(),
    }
}

/// Abandons the window it holds when dropped, as when the profiled work panics, unless the
/// window was released to be closed.
struct WindowAbandoner<'d> {
    device: &'d DeviceHandle<dyn Server>,
    window: Option<ProfileWindow>,
}

impl WindowAbandoner<'_> {
    /// The window, no longer abandoned on drop.
    fn release(mut self) -> ProfileWindow {
        self.window
            .take()
            .expect("the abandoner should hold its window until released")
    }

    /// Queues the drop of the window, when it still holds one.
    fn abandon(&mut self) {
        if let Some(window) = self.window.take() {
            queue_abandon(self.device, window);
        }
    }
}

impl Drop for WindowAbandoner<'_> {
    fn drop(&mut self) {
        self.abandon();
    }
}

#[cfg(feature = "profile-tracy")]
mod tracy {
    use crate::server::{ProfileError, ServerUtilities};
    use cubecl_common::profile::{ProfileDuration, TimingMethod};

    /// The GPU span of a profile, on a device that times on the device.
    pub fn gpu_span(
        utilities: &ServerUtilities,
        func_name: &str,
        location: &core::panic::Location<'_>,
    ) -> Option<tracy_client::GpuSpan> {
        (utilities.properties.timing_method == TimingMethod::Device).then(|| {
            utilities
                .gpu_client
                .span_alloc(func_name, "profile", location.file(), location.line())
                .unwrap()
        })
    }

    /// `result`, its duration uploading the span's timestamps once resolved.
    pub fn upload<O>(
        gpu_span: Option<tracy_client::GpuSpan>,
        epoch: cubecl_environment::time::Instant,
        result: Result<(O, ProfileDuration), ProfileError>,
    ) -> Result<(O, ProfileDuration), ProfileError> {
        let Some(mut gpu_span) = gpu_span else {
            return result;
        };
        gpu_span.end_zone();
        result.map(|(out, duration)| (out, timed(gpu_span, epoch, duration)))
    }

    /// `duration`, which uploads the span's timestamps once resolved. A window that carried no
    /// measurement has no span to place: `resolve` answers `None` rather than a zero so nothing
    /// reports it as an instant at the epoch.
    fn timed(
        mut gpu_span: tracy_client::GpuSpan,
        epoch: cubecl_environment::time::Instant,
        duration: ProfileDuration,
    ) -> ProfileDuration {
        ProfileDuration::new(
            alloc::boxed::Box::pin(async move {
                let ticks = duration.resolve().await;
                if let Some(ticks) = &ticks {
                    upload_ticks(&mut gpu_span, epoch, ticks);
                }
                ticks
            }),
            TimingMethod::Device,
        )
    }

    /// Places the span at `ticks`, counted from `epoch`.
    fn upload_ticks(
        gpu_span: &mut tracy_client::GpuSpan,
        epoch: cubecl_environment::time::Instant,
        ticks: &cubecl_common::profile::ProfileTicks,
    ) {
        gpu_span.upload_timestamp_start(ticks.start_duration_since(epoch).as_nanos() as i64);
        gpu_span.upload_timestamp_end(ticks.end_duration_since(epoch).as_nanos() as i64);
    }
}
