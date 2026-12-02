use super::{
    Client, communication_issuer::CommunicationIssuer, exchange::Exchange, group::MemberBuffers,
    locality::expect_local, owner::OwnerRegistry,
};
use crate::{
    execution::ProcessMode,
    logging::{CollectivePath, ExecutionScope, WaitTarget},
    server::{
        Collective, CommunicationId, CommunicationTiming, ComputeWait, Handle, ReduceOperation,
        Reduction, Server, ServerError,
    },
};
use alloc::{format, vec::Vec};
use cubecl_common::{
    device::{DeviceId, ServiceId},
    device_handle::DeviceHandle,
};
use cubecl_environment::{stream::StreamId, sync::Mutex};
use cubecl_ir::ElemType;

/// Work that waits on the host for its peers, a communicator's setup and a transfer's two
/// halves, queues on every device in the order this hands out.
pub static PEER_ORDER: Mutex<()> = Mutex::new(());

/// Queues a client's part of the collectives over a group of devices, and sets the group up.
pub struct CollectiveQueuer<'a> {
    client: &'a Client,
}

impl<'a> CollectiveQueuer<'a> {
    pub fn new(client: &'a Client) -> Self {
        Self { client }
    }

    /// Sets the group over `device_ids` up on every one of its devices, unless it already is.
    pub fn init_group(&self, device_ids: Vec<DeviceId>) {
        self.expect_device_transport(Collective::CommInit);
        // Two ranks on one device wait on its server thread for each other, forever.
        if let Some(repeated) = repeated_device(&device_ids) {
            panic!(
                "{repeated:?} appears twice among a collective's devices, which need one rank each"
            );
        }
        let comm_id = CommunicationId::from(device_ids.clone());
        if self.is_set_up(&comm_id) {
            return;
        }
        // Each member's setup waits for the others', so none may wait in turn on work queued
        // behind it, such as this caller's next part on its own device.
        let _order = PEER_ORDER.lock();
        if self.is_set_up(&comm_id) {
            return;
        }
        let members: Vec<Client> = device_ids
            .iter()
            .map(|device| {
                let service = ServiceId {
                    device: *device,
                    service: self.client.service_id().service,
                };
                OwnerRegistry::global().owner(service)
            })
            .collect();
        for member in &members {
            let device_ids = device_ids.clone();
            member.device().submit(move |server| {
                // Logged rather than unwrapped: a panic here would answer the next call that
                // waits on this device, and the collectives over the group fail on their own.
                if let Err(err) = server.comm_init(device_ids) {
                    log::error!("setting up a collective group failed: {err}");
                }
            });
            member
                .utilities()
                .initialized_comms
                .write()
                .insert(comm_id.clone());
        }
        for member in &members {
            member.device().flush_queue();
        }
    }

    /// Whether a collective issued now queues nothing.
    pub fn discards(&self) -> bool {
        self.client.skips_communication() || ProcessMode::current() != ProcessMode::Execute
    }

    /// Waits on the communication stream.
    pub fn sync(&self) {
        if DeviceHandle::<dyn Server>::is_blocking() {
            panic!("Can't use `sync_collective` with a blocking device handle");
        }
        // Nothing was sent between devices, so there is nothing to wait for.
        if !self.client.has_device_transport() {
            return;
        }
        let stream_id = self.client.stream_id();
        let timing = crate::logging::timing_requested()
            .times_communications()
            .then(|| {
                let mut timing = CommunicationTiming::default();
                CommunicationIssuer::new(self.client)
                    .issue_wait(WaitTarget::QueuedCollectives, &mut timing);
                timing
            });

        CommunicationIssuer::new(self.client).submit_part(
            timing,
            move |server| server.sync_collective(stream_id),
            |err| format!("sync_collective failed: {err}"),
        );

        // We don't actually need or want to sync the server here, but we need to make sure any
        // task enqueued on the communication channel is done.
        self.client.device().flush_queue();
    }

    /// Queues the client's part of an `all_reduce` of `src` into `dst` over `device_ids`.
    pub fn all_reduce(
        &self,
        src: Handle,
        dst: Handle,
        dtype: ElemType,
        device_ids: Vec<DeviceId>,
        op: ReduceOperation,
    ) {
        let collective = Collective::AllReduce;
        let size = src.size_in_used();
        expect_whole_elements(collective, dtype, size);
        let held = dst.size_in_used();
        assert!(
            held == size,
            "{collective}'s destination holds {held} bytes where its source holds {size}"
        );
        let issuer = CommunicationIssuer::new(self.client);
        if self.discards() {
            issuer.issue_collective(collective, &device_ids, size, CollectivePath::Skipped);
            return;
        }
        // Checked before anything is queued: the server would refuse on the device thread, and
        // the peers that queued their part would wait in it forever.
        self.expect_reduces(collective, dtype);
        self.prepare(collective, device_ids.clone());
        let _collective = ExecutionScope::under(issuer.issue_collective(
            collective,
            &device_ids,
            size,
            self.native_path(),
        ));
        self.queue_all_reduce(
            src,
            dst,
            Reduction { dtype, op },
            device_ids,
            ComputeWait::AtSync,
        );
    }

    /// Checks `collective` can run from here, and sets up the group over `device_ids`.
    pub fn prepare(&self, collective: Collective, device_ids: Vec<DeviceId>) {
        if DeviceHandle::<dyn Server>::is_blocking() {
            panic!("Can't use `{collective}` with a blocking device handle");
        }
        self.expect_device_transport(collective);
        self.init_group(device_ids);
    }

    /// Panics on the caller when the runtime has no device transport for `operation`.
    #[track_caller]
    pub fn expect_device_transport(&self, operation: Collective) {
        // The server refuses too, but on the device thread, where the channel turns the panic into
        // a log line and the caller only sees a later read fail.
        if !self.client.has_device_transport() {
            let alternative = match operation {
                Collective::Send | Collective::Recv => "; `to_client` copies through the host",
                _ => "",
            };
            panic!(
                "Can't use `{operation}` on {}, which has no transport between its devices{alternative}",
                self.client.name()
            );
        }
    }

    /// Queues one member's part of `exchange` on the client, its compute stream waiting for it
    /// before anything queued after.
    pub fn queue_exchange(
        &self,
        exchange: Exchange,
        buffers: MemberBuffers,
        device_ids: Vec<DeviceId>,
    ) {
        let MemberBuffers { src, dst } = buffers;
        match exchange {
            Exchange::AllReduce(reduction) => {
                self.queue_all_reduce(src, dst, reduction, device_ids, ComputeWait::Now)
            }
            Exchange::AllGather => self.queue_all_gather(src, dst, device_ids),
            Exchange::ReduceScatter(reduction) => {
                self.queue_reduce_scatter(src, dst, reduction, device_ids)
            }
            Exchange::AllToAll => self.queue_all_to_all(src, dst, device_ids),
        }
    }

    /// Queues the client's part of a broadcast from `root`, with `src` when it is the root.
    pub fn queue_broadcast(
        &self,
        src: Option<Handle>,
        dst: Handle,
        root: DeviceId,
        device_ids: Vec<DeviceId>,
    ) {
        let service = self.client.service_id();
        let (src, dst) = (src.map(Handle::binding), dst.binding());
        src.iter()
            .chain([&dst])
            .for_each(|binding| expect_local(service, binding));
        self.queue(
            Collective::Broadcast,
            ComputeWait::Now,
            move |server, stream_id| server.broadcast(src, dst, stream_id, root, device_ids),
        );
    }
}

impl CollectiveQueuer<'_> {
    /// Whether the group `comm_id` names is set up on the client's device.
    fn is_set_up(&self, comm_id: &CommunicationId) -> bool {
        self.client
            .utilities()
            .initialized_comms
            .read()
            .contains(comm_id)
    }

    /// Panics on the caller when the runtime's transport does not reduce `dtype`; a runtime
    /// without one is refused by [`prepare`](Self::prepare).
    fn expect_reduces(&self, collective: Collective, dtype: ElemType) {
        let reduces = self
            .client
            .utilities()
            .device_transport
            .as_ref()
            .is_none_or(|transport| transport.reduces.contains(&dtype));
        assert!(
            reduces,
            "{collective} on {} cannot reduce {dtype:?}",
            self.client.name()
        );
    }

    /// How this runtime runs a collective, which only a runtime with a device transport does.
    fn native_path(&self) -> CollectivePath {
        let transport =
            self.client.utilities().device_transport.as_ref().expect(
                "the transport should have been checked before the collective was prepared",
            );
        CollectivePath::Native(transport.provider)
    }

    fn queue_all_reduce(
        &self,
        src: Handle,
        dst: Handle,
        reduction: Reduction,
        device_ids: Vec<DeviceId>,
        wait: ComputeWait,
    ) {
        let (src, dst) = self.local_pair(src, dst);
        self.queue(Collective::AllReduce, wait, move |server, stream_id| {
            server.all_reduce(src, dst, reduction, stream_id, device_ids, wait)
        });
    }

    fn queue_all_gather(&self, src: Handle, dst: Handle, device_ids: Vec<DeviceId>) {
        let (src, dst) = self.local_pair(src, dst);
        self.queue(
            Collective::AllGather,
            ComputeWait::Now,
            move |server, stream_id| server.all_gather(src, dst, stream_id, device_ids),
        );
    }

    fn queue_reduce_scatter(
        &self,
        src: Handle,
        dst: Handle,
        reduction: Reduction,
        device_ids: Vec<DeviceId>,
    ) {
        let (src, dst) = self.local_pair(src, dst);
        self.queue(
            Collective::ReduceScatter,
            ComputeWait::Now,
            move |server, stream_id| {
                server.reduce_scatter(src, dst, reduction, stream_id, device_ids)
            },
        );
    }

    fn queue_all_to_all(&self, src: Handle, dst: Handle, device_ids: Vec<DeviceId>) {
        let (src, dst) = self.local_pair(src, dst);
        self.queue(
            Collective::AllToAll,
            ComputeWait::Now,
            move |server, stream_id| server.all_to_all(src, dst, stream_id, device_ids),
        );
    }

    /// The bindings of `src` and `dst`, both checked to be the client's own.
    fn local_pair(
        &self,
        src: Handle,
        dst: Handle,
    ) -> (crate::server::BufferBinding, crate::server::BufferBinding) {
        let service = self.client.service_id();
        let (src, dst) = (src.binding(), dst.binding());
        expect_local(service, &src);
        expect_local(service, &dst);
        (src, dst)
    }

    /// Issues and queues this device's part of `collective`, which its compute stream waits for
    /// as `wait` says.
    fn queue(
        &self,
        collective: Collective,
        wait: ComputeWait,
        part: impl FnOnce(&mut dyn Server, StreamId) -> Result<(), ServerError> + Send + 'static,
    ) {
        let stream_id = self.client.stream_id();
        let issuer = CommunicationIssuer::new(self.client);
        let timing = issuer.issue_part(crate::logging::StreamRole::Collective, wait);
        // The tainted destination is the report; an unwrap would only become a warning here.
        issuer.submit_part(
            timing,
            move |server| part(server, stream_id),
            move |err| {
                format!(
                    "{collective} failed, so the peers that queued their part wait in it, and the \
                     destination carries the failure: {err}"
                )
            },
        );
    }
}

/// Checks `size` bytes cut into whole `dtype` elements.
pub fn expect_whole_elements(collective: Collective, dtype: ElemType, size: u64) {
    assert!(
        size.is_multiple_of(dtype.size() as u64),
        "{collective} cannot cut {size} bytes into whole {dtype:?} elements"
    );
}

/// The first device that appears twice among `device_ids`.
fn repeated_device(device_ids: &[DeviceId]) -> Option<DeviceId> {
    device_ids
        .iter()
        .enumerate()
        .find_map(|(i, id)| device_ids[..i].contains(id).then_some(*id))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32() -> ElemType {
        ElemType::Float(cubecl_ir::FloatKind::F32)
    }

    #[test]
    fn whole_elements_are_accepted() {
        expect_whole_elements(Collective::AllReduce, f32(), 8);
    }

    #[test]
    #[should_panic(expected = "cannot cut 6 bytes")]
    fn a_partial_element_is_refused() {
        expect_whole_elements(Collective::AllReduce, f32(), 6);
    }

    #[test]
    fn distinct_devices_repeat_none() {
        let devices = [DeviceId::new(0, 0), DeviceId::new(0, 1)];
        assert_eq!(repeated_device(&devices), None);
    }

    #[test]
    fn a_device_given_twice_is_repeated() {
        let devices = [
            DeviceId::new(0, 0),
            DeviceId::new(0, 1),
            DeviceId::new(0, 0),
        ];
        assert_eq!(repeated_device(&devices), Some(DeviceId::new(0, 0)));
    }
}
