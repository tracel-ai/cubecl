//! Containing a panic of the code a tune runs on behalf of one candidate, so it costs that
//! candidate rather than the tune.

#[cfg(feature = "std")]
use cubecl_environment::backtrace::BackTrace;

use crate::server::ServerError;

/// What `task` returns, or the panic it stopped on. Without `std` a panic is never caught.
pub fn caught<R>(task: impl FnOnce() -> R) -> Result<R, ServerError> {
    #[cfg(feature = "std")]
    {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(task)).map_err(|payload| {
            ServerError::Generic {
                reason: crate::panic_message::panic_message(&*payload),
                backtrace: BackTrace::capture(),
            }
        })
    }
    #[cfg(not(feature = "std"))]
    {
        Ok(task())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "std")]
    #[test]
    fn a_caught_panic_answers_with_its_message() {
        let caught = caught(|| panic!("the block divides the vector"));

        assert!(
            matches!(caught, Err(ServerError::Generic { reason, .. }) if reason == "the block divides the vector")
        );
    }
}
