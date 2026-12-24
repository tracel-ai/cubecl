use super::{
    Client,
    buffer_creator::BufferCreator,
    call::{future_on_stream, only},
    collective_queuer::{CollectiveQueuer, PEER_ORDER},
    communication_issuer::CommunicationIssuer,
    locality::{expect_local, flat_bytes, is_peer},
};
use crate::{
    logging::{Communication, ExecutionKind, ExecutionScope, StreamRole, TransferRoute},
    server::{
        Collective, ComputeWait, CopyDescriptor, Handle, MemoryLayout, MemoryLayoutDescriptor,
        MemoryLayoutStrategy, SendOutcome, ServerError,
    },
};
use alloc::{format, vec};
use cubecl_common::profile::{Instant, ProfileDuration};

/// Transfers a buffer of one client to another: device to device over the runtime's transport,
/// or through the host.
pub struct Transferrer<'a> {
    src: &'a Client,
    dst: &'a Client,
}

impl<'a> Transferrer<'a> {
    pub fn new(src: &'a Client, dst: &'a Client) -> Self {
        Self { src, dst }
    }

    /// `src` on the destination, by the route that can take it.
    #[track_caller]
    pub fn transfer(&self, src: Handle) -> Handle {
        expect_local(self.src.service_id(), &src.to_binding());
        let on_device = self.goes_on_device(&src);
        let len = src.size_in_used() as usize;
        let descriptor = flat_bytes(src.binding(), len);
        match on_device {
            true => self.transfer_on_device(descriptor),
            false => self.transfer_through_host(descriptor).memory,
        }
    }

    /// The buffer `src_descriptor` describes, sent device to device.
    #[track_caller]
    pub fn transfer_on_device(&self, src_descriptor: CopyDescriptor) -> Handle {
        self.expect_device_route(&src_descriptor);
        let stream_id_src = self.src.stream_id();
        let stream_id_dst = self.dst.stream_id();
        let device_id_src = self.src.device().device_id();
        let device_id_dst = self.dst.device().device_id();

        let bytes = src_descriptor.handle.size_in_used();
        let handle = Handle::new(self.dst.service_id(), stream_id_dst, bytes);
        let handle_cloned = handle.clone();
        let (report, outcome) = SendOutcome::channel();
        let _transfer = ExecutionScope::communication(|| Communication::Transfer {
            from: self.src.service_id(),
            to: self.dst.service_id(),
            bytes,
            route: TransferRoute::Device,
        });

        // NCCL pairs sends and recvs in the order each device queues them.
        let _order = PEER_ORDER.lock();

        let issuer_src = CommunicationIssuer::new(self.src);
        let timing = issuer_src.issue_part(StreamRole::Transfer, ComputeWait::Now);
        issuer_src.submit_part(
            timing,
            move |server| server.send(src_descriptor, stream_id_src, device_id_dst, report),
            move |err| format!("send to {device_id_dst:?} failed: {err}"),
        );
        // Flushed before the recv is queued: called from the destination's own thread, the recv
        // runs at once and waits on this send.
        self.src.device().flush_queue();

        // A failed recv taints the destination handle, so the read that consumes this transfer
        // fails on the cause.
        let issuer_dst = CommunicationIssuer::new(self.dst);
        let timing = issuer_dst.issue_part(StreamRole::Transfer, ComputeWait::Now);
        issuer_dst.submit_part(
            timing,
            move |server| server.recv(handle_cloned, stream_id_dst, device_id_src, outcome),
            move |err| {
                format!(
                    "recv from {device_id_src:?} failed; the destination carries the failure: {err}"
                )
            },
        );

        // On a pair's first transfer, the send and the recv each wait in the join for the other, so
        // neither may sit in a queue behind work that waits on this thread.
        self.dst.device().flush_queue();

        handle
    }
}

impl Transferrer<'_> {
    /// Whether `src` goes device to device: the runtime has a transport, the clients share it
    /// on distinct devices, and the memory is the device's own rather than imported.
    fn goes_on_device(&self, src: &Handle) -> bool {
        self.src.has_device_transport()
            && is_peer(self.src.service_id(), self.dst.service_id())
            && src.memory.is_shareable()
    }

    /// Checks the device route can take `src_descriptor`.
    #[track_caller]
    fn expect_device_route(&self, src_descriptor: &CopyDescriptor) {
        CollectiveQueuer::new(self.src).expect_device_transport(Collective::Send);
        expect_local(self.src.service_id(), &src_descriptor.handle);
        assert!(
            src_descriptor.handle.memory.descriptor().is_shareable(),
            "a device to device transfer refuses imported host memory"
        );
        let (src, dst) = (self.src.service_id(), self.dst.service_id());
        assert!(
            is_peer(src, dst),
            "a device to device transfer from {src} should go to another device of its runtime, \
             not {dst}"
        );
    }

    /// The buffer `src_descriptor` describes, read to the host and written on the destination.
    #[track_caller]
    fn transfer_through_host(&self, src_descriptor: CopyDescriptor) -> MemoryLayout {
        let alloc_descriptor = MemoryLayoutDescriptor::new(
            MemoryLayoutStrategy::Contiguous,
            src_descriptor.shape.clone(),
            src_descriptor.elem_size,
        );
        let shape = src_descriptor.shape.clone();
        let elem_size = src_descriptor.elem_size;
        let carried = carries_failed_read(&src_descriptor, self.dst);
        let transfer = crate::logging::issue(|| {
            ExecutionKind::Communication(Communication::Transfer {
                from: self.src.service_id(),
                to: self.dst.service_id(),
                bytes: src_descriptor.handle.size_in_used(),
                route: TransferRoute::Host,
            })
        })
        .filter(crate::logging::ReportedExecution::times_communications)
        .map(|transfer| (transfer, Instant::now()));

        let read = future_on_stream(self.src, move |server, stream_id| {
            server.read(vec![src_descriptor], stream_id)
        });
        let read = cubecl_environment::future::block_on(read);
        // Between devices that run no kernel there are no bytes to miss.
        let uncomputed =
            matches!(read, Err(ServerError::NeverComputed { .. })) && !self.dst.runs_kernels();
        if let Err(error) = &read
            && !carried
            && !uncomputed
        {
            panic!("a transfer through the host should read its source: {error}");
        }
        if let Some((transfer, started)) = transfer {
            transfer.deliver_unread(ProfileDuration::new_system_time(started, Instant::now()));
        }

        // The allocation belongs to the destination: it is initialized and
        // written there, so it takes that device's layout policy, stream and
        // `ServiceId`. Stamping it from the source would hand back a handle the
        // destination refuses as foreign.
        let creator = BufferCreator::new(self.dst);
        let (base, layouts) = creator.place(&[alloc_descriptor]);
        let layout = only(layouts);
        let dst_descriptor = CopyDescriptor {
            handle: base.to_binding(),
            shape,
            strides: layout.strides.clone(),
            elem_size,
        };
        // What the destination is left carrying, when there are no bytes to write.
        let read = read.map_err(|error| (!uncomputed).then_some(error));
        creator.fill(base, move |server, stream_id_dst| match read {
            Ok(data) => server.write(vec![(dst_descriptor, only(data))], stream_id_dst),
            Err(failure) => server.peer_wrote(vec![dst_descriptor.handle], failure),
        });
        layout
    }
}

/// Whether `dst` carries a failed read of `src` onto its copy, rather than the copy panicking: a
/// read of imported host memory fails where a refused write failed it, and a runtime that
/// imports host memory taints the buffers a
/// [`peer_wrote`](crate::server::ServerCommunication::peer_wrote) failed, whichever runtime the
/// source is of.
fn carries_failed_read(src: &CopyDescriptor, dst: &Client) -> bool {
    src.handle.memory.descriptor().is_imported() && dst.features().host_memory_import
}
