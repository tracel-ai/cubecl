use cubecl_common::profile::{Instant, ProfileDuration};
use cubecl_environment::backtrace::BackTrace;

use crate::profile_windows::OpenWindows;
use crate::server::{ProfileError, ProfilingToken, ServerError};

#[derive(Default, Debug)]
/// A simple struct to keep track of timestamps for kernel execution.
/// This should be used for servers that do not have native device profiling.
pub struct TimestampProfiler {
    windows: OpenWindows<State>,
}

#[derive(Debug)]
enum State {
    Start(Instant),
    Error(ProfileError),
}

impl TimestampProfiler {
    /// If there is some profiling registered.
    pub fn is_empty(&self) -> bool {
        self.windows.is_empty()
    }
    /// Start measuring
    pub fn start(&mut self) -> ProfilingToken {
        self.windows.open(State::Start(Instant::now()))
    }

    /// Stop measuring
    pub fn stop(&mut self, token: ProfilingToken) -> Result<ProfileDuration, ProfileError> {
        let state = self.windows.close(token);
        let start = match state {
            Some(val) => match val {
                State::Start(instant) => instant,
                State::Error(profile_error) => return Err(profile_error),
            },
            None => {
                return Err(ProfileError::NotRegistered {
                    backtrace: BackTrace::capture(),
                });
            }
        };
        Ok(ProfileDuration::new_system_time(start, Instant::now()))
    }

    /// Drop the window `token` opened without measuring it, for a caller that
    /// has no way to record its end.
    ///
    /// Nothing to wait for: a system-timed window is two host instants, and
    /// the one that would be taken here is not going to be read.
    pub fn abandon(&mut self, token: ProfilingToken) {
        self.windows.close(token);
    }

    /// Register an error during profiling.
    pub fn error(&mut self, error: ProfileError) {
        self.windows
            .values_mut()
            .for_each(|state| *state = State::Error(error.clone()));
    }

    /// Mark the innermost open profile invalid because device work failed.
    ///
    /// This is what keeps a tuning candidate that failed from benchmarking at
    /// close to zero and winning the tune, without poisoning an outer window
    /// that wraps a nested autotune race whose failure is handled inside the
    /// inner window. A no-op with no profile open, so a failure path calls it
    /// unconditionally and pays nothing for the common case of no measurement
    /// in flight.
    ///
    /// # Assumptions
    ///
    /// - Open windows are nested in LIFO order by their [`ProfilingToken::id`].
    ///
    /// # Guarantees
    ///
    /// - Only the most recently opened window is invalidated; outer open windows
    ///   stay valid.
    /// - When no window is open, the profiler state is unchanged.
    pub fn failure(&mut self, error: &ServerError) {
        let Some(state) = self.windows.innermost_mut() else {
            return;
        };
        *state = State::Error(error.into());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failure_invalidates_only_the_innermost_open_window() {
        let mut profiler = TimestampProfiler::default();
        let outer = profiler.start();
        let inner = profiler.start();

        profiler.failure(&ServerError::Generic {
            reason: "candidate launch failed".into(),
            backtrace: BackTrace::capture(),
        });

        assert!(profiler.stop(inner).is_err());
        assert!(profiler.stop(outer).is_ok());
    }

    #[test]
    fn a_failure_with_no_open_window_leaves_subsequent_windows_valid() {
        let mut profiler = TimestampProfiler::default();
        profiler.failure(&ServerError::Generic {
            reason: "failure outside any window".into(),
            backtrace: BackTrace::capture(),
        });

        let token = profiler.start();
        assert!(profiler.stop(token).is_ok());
    }

    #[test]
    fn a_failure_after_an_inner_window_closes_invalidates_the_outer_window() {
        let mut profiler = TimestampProfiler::default();
        let outer = profiler.start();
        let inner = profiler.start();
        assert!(profiler.stop(inner).is_ok());

        profiler.failure(&ServerError::Generic {
            reason: "outer launch failed".into(),
            backtrace: BackTrace::capture(),
        });

        assert!(profiler.stop(outer).is_err());
    }
}
