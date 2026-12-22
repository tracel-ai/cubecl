//! Bare-metal applications that read the clock supply an Embassy time driver.
//! WASI uses the standard library clock because `wasm-bindgen-futures` already
//! links `std` there. Other hosted builds outside browser WebAssembly need
//! `std` or `std-time` to read the clock.

cfg_if::cfg_if! {
    if #[cfg(all(target_family = "wasm", target_os = "unknown"))] {
        pub use web_time::{Duration, Instant};
    } else if #[cfg(target_os = "none")] {
        pub use embassy_time::{Duration, Instant};
    } else if #[cfg(any(target_os = "wasi", feature = "std", feature = "std-time"))] {
        extern crate std;
        pub use std::time::{Duration, Instant};
    } else {
        use core::{convert::Infallible, ops::Add};

        pub use core::time::Duration;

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
    }
}
