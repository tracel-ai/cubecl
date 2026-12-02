//! Work refused for naming memory of another device: the memory it would have written carries
//! the failure on the device that owns it, since nothing ever wrote it.

use super::{Client, call::submit_quietly, owner::OwnerRegistry};
use crate::server::{BufferBinding, PeerBinding, ServerError};
use alloc::{format, vec, vec::Vec};
use cubecl_common::device::ServiceId;
use cubecl_environment::backtrace::BackTrace;

/// Refuses work a client was handed with memory of another device, and has every owner of the
/// memory it would have written claim it for the failure.
pub struct ForeignRefuser<'a> {
    client: &'a Client,
}

impl<'a> ForeignRefuser<'a> {
    pub fn new(client: &'a Client) -> Self {
        Self { client }
    }

    /// Makes every binding of `written` carry `error` on its owner: the work that was to write
    /// them is not queued anywhere.
    ///
    /// # Guarantees
    ///
    /// - This client's own buffers are claimed in its queue order, behind the work it queued
    ///   before.
    /// - Another device's are claimed in a task its owner runs in its own order, ahead of any
    ///   read submitted after the caller synced that device. The task is not joined, so a
    ///   refusal never waits on another device.
    #[track_caller]
    pub fn refuse(&self, written: impl IntoIterator<Item = BufferBinding>, error: ServerError) {
        let own = self.client.service_id();
        for (service, bindings) in by_owner(written) {
            let error = error.clone();
            let task =
                move |server: &mut dyn crate::server::Server| server.fail_writes(bindings, error);
            match service == own {
                true => self.client.device().submit(task),
                false => submit_quietly(OwnerRegistry::global().owner(service).device(), task),
            }
        }
    }

    /// [`refuse`](Self::refuse) for the memory of other devices a launch writes through `Peer`
    /// parameters, which also carries `error` for the other peers that read it, as a peer
    /// launch that failed on its server leaves it.
    #[track_caller]
    pub fn refuse_peers<'p>(
        &self,
        written: impl IntoIterator<Item = &'p PeerBinding>,
        error: ServerError,
    ) {
        let bindings: Vec<BufferBinding> = written
            .into_iter()
            .map(|peer| {
                peer.memory().fail(error.clone());
                peer.binding().clone()
            })
            .collect();
        self.refuse(bindings, error);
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

/// `bindings` grouped by the service that owns them, each group and the bindings in it in the
/// order they first appear, so each owner gets one task.
fn by_owner(
    bindings: impl IntoIterator<Item = BufferBinding>,
) -> Vec<(ServiceId, Vec<BufferBinding>)> {
    let mut groups: Vec<(ServiceId, Vec<BufferBinding>)> = Vec::new();
    for binding in bindings {
        match groups
            .iter_mut()
            .find(|(service, _)| *service == binding.service)
        {
            Some((_, group)) => group.push(binding),
            None => groups.push((binding.service, vec![binding])),
        }
    }
    groups
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::Handle;
    use cubecl_common::device::DeviceId;
    use cubecl_environment::stream::StreamId;

    fn service(index: u16) -> ServiceId {
        ServiceId::of::<()>(DeviceId::new(0, index))
    }

    fn binding_on(service: ServiceId) -> BufferBinding {
        Handle::new(service, StreamId::current(), 16).binding()
    }

    #[test]
    fn bindings_of_one_owner_are_one_group() {
        let groups = by_owner([binding_on(service(0)), binding_on(service(0))]);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].1.len(), 2);
    }

    #[test]
    fn owners_are_grouped_in_first_seen_order() {
        let bindings = [
            binding_on(service(1)),
            binding_on(service(0)),
            binding_on(service(1)),
        ];
        let groups = by_owner(bindings);
        let owners: Vec<_> = groups.iter().map(|(service, _)| *service).collect();
        assert_eq!(owners, vec![service(1), service(0)]);
        assert_eq!(groups[0].1.len(), 2);
    }

    #[test]
    fn a_foreign_error_names_both_services() {
        let error = foreign_error(service(0), &binding_on(service(1)));
        let ServerError::ForeignHandle { handle, client, .. } = error else {
            panic!("a foreign error should be `ForeignHandle`");
        };
        assert_eq!(
            (handle, client),
            (format!("{}", service(1)), format!("{}", service(0)))
        );
    }
}
