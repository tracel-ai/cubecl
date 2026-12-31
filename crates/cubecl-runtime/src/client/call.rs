//! What a call on the device thread answers: a closed service is one more error, and every
//! other failure of the call, a panic in the task or a runner that is gone, is re-raised as
//! [`CallResultExt::unwrap_or_resume`](cubecl_common::device_handle::CallResultExt::unwrap_or_resume)
//! does.

use super::Client;
use crate::server::{Server, ServerError};
use alloc::{boxed::Box, format, string::String, vec::Vec};
use core::any::{Any, TypeId};
use cubecl_common::device_handle::{CallError, DeviceHandle};
use cubecl_environment::{backtrace::BackTrace, future::DynFut, stream::StreamId};

/// Queues `task` on `device`, and lets it go rather than panicking when the device can no
/// longer take it: a guard calls this while its thread may be unwinding, where a second panic
/// aborts the process.
pub fn submit_quietly(
    device: &DeviceHandle<dyn Server>,
    task: impl FnOnce(&mut dyn Server) + Send + 'static,
) {
    core::mem::drop(device.spawn(task));
}

/// The one answer of a call over one descriptor.
pub fn only<T>(answers: Vec<T>) -> T {
    answers
        .into_iter()
        .next()
        .expect("a call over one descriptor should answer one item for it")
}

/// What `call` answers, run on `client`'s device thread on the client's stream, or the error of
/// a closed service.
pub fn on_stream<R: Send, E: From<ServerError> + Send>(
    client: &Client,
    call: impl FnOnce(&mut dyn Server, StreamId) -> Result<R, E> + Send,
) -> Result<R, E> {
    let stream_id = client.stream_id();
    answer_or_closed(
        client
            .device()
            .submit_blocking(move |server| call(server, stream_id)),
    )
}

/// [`on_stream`], with the server as the `S` it is.
///
/// # Errors
///
/// [`ServerError::ServiceMismatch`] when the client's server is not an `S`, before `call` is
/// queued, and whatever `call` answers.
pub fn on_stream_as<S: Server, R: Send>(
    client: &Client,
    call: impl FnOnce(&mut S, StreamId) -> Result<R, ServerError> + Send,
) -> Result<R, ServerError> {
    // The client is erased over its server type, so a caller naming one is checked here, before
    // a downcast on the device thread turns the mismatch into a panic.
    if TypeId::of::<S>() != client.service_id().service {
        return Err(ServerError::ServiceMismatch {
            client: format!("{}", client.service_id()),
            requested: String::from(core::any::type_name::<S>()),
            backtrace: BackTrace::capture(),
        });
    }
    on_stream(client, move |server, stream_id| {
        let server = (server as &mut dyn Any)
            .downcast_mut::<S>()
            .expect("the server should be an `S`, as checked before submitting");
        call(server, stream_id)
    })
}

/// [`on_stream`], for a call that answers with a future.
pub fn future_on_stream<R: Send + 'static>(
    client: &Client,
    call: impl FnOnce(&mut dyn Server, StreamId) -> DynFut<Result<R, ServerError>> + Send,
) -> DynFut<Result<R, ServerError>> {
    let stream_id = client.stream_id();
    future_or_closed(
        client
            .device()
            .submit_blocking(move |server| call(server, stream_id)),
    )
}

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

/// Why an exclusive task did not answer.
pub fn exclusive_failed(error: CallError) -> ServerError {
    call_failed("an exclusive task", error)
}

/// The error of a call `action` names that the device thread did not answer: its runner is
/// gone, another holder has the device, or the task panicked.
pub fn call_failed(action: &str, error: CallError) -> ServerError {
    ServerError::Generic {
        reason: format!("{action} failed: {error:?}"),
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
