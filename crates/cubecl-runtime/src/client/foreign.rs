//! Work refused for naming memory of another device: the memory it would have written carries
//! the failure on the device that owns it, since nothing ever wrote it.

use super::{Client, call::submit_quietly, owner::OwnerLoader};
use crate::server::{BufferBinding, PeerBinding, Server, ServerError};
use alloc::{format, vec, vec::Vec};
use cubecl_common::device::ServiceId;
use cubecl_environment::{backtrace::BackTrace, stream::StreamId};

/// Refuses work a client was handed with memory of another device, and has every owner of the
/// memory it would have written claim it for the failure.
pub struct ForeignRefuser<'a> {
    client: &'a Client,
}

/// The bindings one owner claims in one task, on one stream.
struct Claim {
    pub service: ServiceId,
    pub stream: StreamId,
    pub written: Vec<BufferBinding>,
}

impl<'a> ForeignRefuser<'a> {
    pub fn new(client: &'a Client) -> Self {
        Self { client }
    }

    /// Makes every binding of `written` carry `error` on its owner: the work that was to write
    /// them, issued on the client's stream, is not queued anywhere.
    ///
    /// # Guarantees
    ///
    /// - This client's own buffers are claimed on its stream, in its queue order, as a launch
    ///   of it that failed to compile claims its outputs. The claim is made even when none of
    ///   `written` is its own, so a capture or a profile open on the stream always hears the
    ///   failure.
    /// - Another device's are claimed on each binding's stream, in a task its owner runs in
    ///   its own order, ahead of any read submitted after the caller synced that device. The
    ///   task is not joined, so a refusal never waits on another device.
    /// - Memory of a device no server runs on any more, or of a runtime never started here, is
    ///   left alone: nobody can read it.
    pub fn refuse(&self, written: impl IntoIterator<Item = BufferBinding>, error: ServerError) {
        let own = self.client.service_id();
        for claim in claims(own, self.client.stream_id(), written) {
            self.submit(own, claim, error.clone());
        }
    }

    /// Makes the memory of other devices a launch writes through `Peer` parameters carry
    /// `error`, for the other peers that read it and on its owner, as a peer launch that
    /// failed on its server leaves it.
    pub fn refuse_peers<'p>(
        &self,
        written: impl IntoIterator<Item = &'p PeerBinding>,
        error: ServerError,
    ) {
        for peer in written {
            peer.fail_on_owner(error.clone());
        }
    }
}

impl ForeignRefuser<'_> {
    /// Has the owner of `claim` fail it: this client's device in its queue order, another
    /// device only while a server runs there.
    fn submit(&self, own: ServiceId, claim: Claim, error: ServerError) {
        let Claim {
            service,
            stream,
            written,
        } = claim;
        let task = move |server: &mut dyn Server| server.fail_writes(stream, written, error);
        if service == own {
            return self.client.device().submit(task);
        }
        let Some(owner) = OwnerLoader::global().load(service) else {
            return;
        };
        submit_quietly(owner.device(), task);
    }
}

/// The error of a binding of `binding.service` handed to the client of `own`.
pub fn foreign_error(own: ServiceId, binding: &BufferBinding) -> ServerError {
    ServerError::ForeignHandle {
        handle: format!("{}", binding.service),
        client: format!("{own}"),
        backtrace: BackTrace::capture(),
    }
}

/// `written` as the claims that fail it: first `own`'s buffers in one claim on `stream`, the
/// stream the refused work was issued on, made even when none is `own`'s, then every other
/// owner's grouped by owner and by the stream of each binding, in the order they first appear.
fn claims(
    own: ServiceId,
    stream: StreamId,
    written: impl IntoIterator<Item = BufferBinding>,
) -> Vec<Claim> {
    let mut claims = vec![Claim {
        service: own,
        stream,
        written: Vec::new(),
    }];
    for binding in written {
        let service = binding.service;
        let stream = match service == own {
            true => stream,
            false => binding.stream,
        };
        match claims
            .iter_mut()
            .find(|claim| claim.service == service && claim.stream == stream)
        {
            Some(claim) => claim.written.push(binding),
            None => claims.push(Claim {
                service,
                stream,
                written: vec![binding],
            }),
        }
    }
    claims
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::Handle;
    use cubecl_common::device::DeviceId;

    fn service(index: u16) -> ServiceId {
        ServiceId::of::<()>(DeviceId::new(0, index))
    }

    fn stream(value: u64) -> StreamId {
        StreamId { value }
    }

    fn binding_on(service: ServiceId, stream: StreamId) -> BufferBinding {
        Handle::new(service, stream, 16).binding()
    }

    fn shape(claims: &[Claim]) -> Vec<(ServiceId, StreamId, usize)> {
        claims
            .iter()
            .map(|claim| (claim.service, claim.stream, claim.written.len()))
            .collect()
    }

    #[test]
    fn own_buffers_are_claimed_on_the_issuing_stream() {
        let written = [
            binding_on(service(0), stream(1)),
            binding_on(service(0), stream(2)),
        ];

        let claims = claims(service(0), stream(7), written);

        assert_eq!(shape(&claims), vec![(service(0), stream(7), 2)]);
    }

    #[test]
    fn the_issuing_stream_is_claimed_with_no_buffer_of_its_own() {
        let written = [binding_on(service(1), stream(1))];

        let claims = claims(service(0), stream(7), written);

        assert_eq!(shape(&claims)[0], (service(0), stream(7), 0));
    }

    #[test]
    fn foreign_buffers_are_claimed_on_their_own_streams() {
        let written = [
            binding_on(service(1), stream(1)),
            binding_on(service(1), stream(2)),
            binding_on(service(1), stream(1)),
        ];

        let claims = claims(service(0), stream(7), written);

        assert_eq!(
            shape(&claims)[1..],
            [(service(1), stream(1), 2), (service(1), stream(2), 1)]
        );
    }

    #[test]
    fn other_owners_are_claimed_in_first_seen_order() {
        let written = [
            binding_on(service(2), stream(1)),
            binding_on(service(1), stream(1)),
        ];

        let owners: Vec<_> = claims(service(0), stream(7), written)
            .iter()
            .map(|claim| claim.service)
            .collect();

        assert_eq!(owners, vec![service(0), service(2), service(1)]);
    }

    #[test]
    fn a_foreign_error_names_both_services() {
        let error = foreign_error(service(0), &binding_on(service(1), stream(1)));
        let ServerError::ForeignHandle { handle, client, .. } = error else {
            panic!("a foreign error should be `ForeignHandle`");
        };
        assert_eq!(
            (handle, client),
            (format!("{}", service(1)), format!("{}", service(0)))
        );
    }
}
