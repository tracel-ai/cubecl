use core::convert::Infallible;
use core::ops::Add;
use core::time::Duration;

/// The instant type on targets built without a clock.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Instant(Infallible);

impl Instant {
    /// Reads the current time.
    ///
    /// # Panics
    ///
    /// This configuration has no clock.
    pub fn now() -> Self {
        panic!("the platform clock is unavailable without the std or std-time feature");
    }

    /// Returns the duration since an earlier instant.
    pub fn duration_since(&self, _earlier: Self) -> Duration {
        match self.0 {}
    }

    /// Returns the elapsed time since this instant.
    pub fn elapsed(&self) -> Duration {
        match self.0 {}
    }
}

impl Add<Duration> for Instant {
    type Output = Self;

    fn add(self, _duration: Duration) -> Self {
        match self.0 {}
    }
}
