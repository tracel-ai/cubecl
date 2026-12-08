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
        mod unavailable;
        pub use core::time::Duration;
        pub use unavailable::Instant;
    }
}
