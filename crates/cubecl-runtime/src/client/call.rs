//! What a call on the device thread answers: a closed service is one more error, and every
//! other failure of the call, a panic in the task or a runner that is gone, is re-raised as
//! [`CallResultExt::unwrap_or_resume`](cubecl_common::device_handle::CallResultExt::unwrap_or_resume)
//! does.

use crate::server::ServerError;
use alloc::{boxed::Box, format};
use cubecl_common::device_handle::CallError;
use cubecl_environment::{backtrace::BackTrace, future::DynFut};

/// The answer of a blocking call, or the error of a closed service: a client still issuing
/// work as the process exits ([`DeviceHandle::close`](cubecl_common::device_handle::DeviceHandle))
/// is told the device is gone.
pub fn answer_or_closed<R, E: From<ServerError>>(
    answer: Result<Result<R, E>, CallError>,
) -> Result<R, E> {
    match answer {
        Ok(answer) => answer,
        Err(error) if error.is_closed() => Err(device_closed().into()),
        Err(error) => error.resume(),
    }
}

/// [`answer_or_closed`], for a call that answers with a future.
pub fn future_or_closed<R: Send + 'static>(
    answer: Result<DynFut<Result<R, ServerError>>, CallError>,
) -> DynFut<Result<R, ServerError>> {
    match answer {
        Ok(answer) => answer,
        Err(error) if error.is_closed() => Box::pin(core::future::ready(Err(device_closed()))),
        Err(error) => error.resume(),
    }
}

/// Why a device could not be taken exclusively, or why its exclusive task failed.
pub fn exclusive_refused(error: CallError) -> ServerError {
    ServerError::Generic {
        reason: format!("{error:?}"),
        backtrace: BackTrace::capture(),
    }
}

/// The error a call on a closed service answers with.
fn device_closed() -> ServerError {
    ServerError::Generic {
        reason: "the device was closed, as the process exits".into(),
        backtrace: BackTrace::capture(),
    }
}
