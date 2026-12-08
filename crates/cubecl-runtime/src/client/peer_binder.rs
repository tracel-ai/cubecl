use super::{
    Client,
    call::answer_or_closed,
    locality::{is_peer, local},
};
use crate::server::{
    BufferBinding, Handle, KernelResource, PeerAccess, PeerBinding, PeerMemory, ServerError,
};
use cubecl_common::device::DeviceId;

/// Binds the memory a kernel reaches through a `Peer` parameter, and shares a client's memory
/// with the other devices of its runtime.
pub struct PeerBinder<'a> {
    client: &'a Client,
}

impl<'a> PeerBinder<'a> {
    pub fn new(client: &'a Client) -> Self {
        Self { client }
    }

    /// `resource` as bound on the client's device: a `Peer` argument of its own device becomes
    /// an ordinary buffer, and every other resource stays as it is.
    #[track_caller]
    pub fn bind(&self, resource: &mut KernelResource) {
        if let KernelResource::Peer(peer) = resource
            && let Some(local) = self.bind_own(peer)
        {
            *resource = local;
        }
    }

    /// What the client's kernels can do with memory `peer` shared: none for itself or another
    /// runtime.
    pub fn access(&self, peer: &Client) -> PeerAccess {
        if !is_peer(self.client.service_id(), peer.service_id()) {
            return PeerAccess::None;
        }
        self.reaches(peer.device().device_id())
    }

    /// `handle`, shared with the other devices of the runtime.
    pub fn share(&self, handle: &Handle) -> Result<Handle, ServerError> {
        let mut handle = handle.clone();
        let binding = handle.to_binding();
        local(self.client.service_id(), &binding)?;
        binding.ensure_shareable()?;
        // Peer bindings add their own offsets to the allocation's address.
        let whole = BufferBinding {
            offset_start: None,
            offset_end: None,
            peer: None,
            ..binding
        };
        let pin = whole.memory.clone();
        let address = answer_or_closed(self.client.device().submit_blocking(
            move |server| -> Result<u64, ServerError> {
                let memory = whole.memory.clone();
                let address = server.peer_address(whole)?;
                // Shared only once the owner's check passed, on its thread: a failure
                // recorded there before then is one the check already refused.
                memory.descriptor().share();
                Ok(address)
            },
        ))?;
        handle.peer = Some(PeerMemory::new(pin, address));
        Ok(handle)
    }
}

impl PeerBinder<'_> {
    /// The buffer `peer` names, when it is of the client's own device. Another device's memory
    /// stays a peer binding.
    ///
    /// # Panics
    ///
    /// On memory of another runtime, or of a device this one cannot address.
    #[track_caller]
    fn bind_own(&self, peer: &PeerBinding) -> Option<KernelResource> {
        let own = self.client.service_id();
        let service = peer.binding().service;
        if service == own {
            return Some(KernelResource::Buffer(peer.binding().clone()));
        }
        assert!(
            is_peer(own, service),
            "a peer buffer of {service} was launched on {own}, of another runtime"
        );
        let access = self.reaches(service.device);
        let required = peer.required_access();
        assert!(
            access >= required,
            "{own} has {access:?} access to the memory of {:?}, short of the {required:?} \
             its peer parameter needs: check `peer_access` before launching with a buffer \
             of another device",
            service.device
        );
        None
    }

    /// The client's access to `device`'s memory, asked of the server once per device.
    fn reaches(&self, device: DeviceId) -> PeerAccess {
        let utilities = self.client.utilities();
        if let Some(reaches) = utilities.peer_access.read().get(&device) {
            return *reaches;
        }
        let reaches = self
            .client
            .device()
            .submit_blocking(move |server| server.peer_access(device))
            .unwrap_or(PeerAccess::None);
        utilities.peer_access.write().insert(device, reaches);
        reaches
    }
}
