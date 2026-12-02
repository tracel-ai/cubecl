use super::{
    Client,
    call::{answer_or_closed, future_or_closed},
    locality::local_bindings,
};
use crate::server::{Handle, ServerError};
use alloc::boxed::Box;
use cubecl_environment::future::DynFut;

/// Syncs a client's stream with its device, and flushes the commands it queued.
pub struct Syncer<'a> {
    client: &'a Client,
}

impl<'a> Syncer<'a> {
    pub fn new(client: &'a Client) -> Self {
        Self { client }
    }

    /// The barrier on the client's stream, then the failures the buffers of `handles` carry.
    pub fn sync_buffers<'h>(
        &self,
        handles: impl IntoIterator<Item = &'h Handle>,
    ) -> DynFut<Result<(), ServerError>> {
        let stream_id = self.client.stream_id();
        let bindings = match local_bindings(self.client.service_id(), handles) {
            Ok(bindings) => bindings,
            Err(err) => return Box::pin(core::future::ready(Err(err))),
        };
        future_or_closed(
            self.client
                .device()
                .submit_blocking(move |server| server.sync(bindings, stream_id)),
        )
    }

    pub fn flush(&self) -> Result<(), ServerError> {
        let stream_id = self.client.stream_id();
        answer_or_closed(
            self.client
                .device()
                .submit_blocking(move |server| server.flush(stream_id)),
        )
    }
}
