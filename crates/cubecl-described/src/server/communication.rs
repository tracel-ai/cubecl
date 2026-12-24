use cubecl_common::device::DeviceId;
use cubecl_environment::stream::StreamId;
use cubecl_server::{
    command::{CollectiveServer, Collectives, Command, DeviceResource},
    device_events::EventProfiler,
    server::{
        BufferBinding, ComputeWait, CopyDescriptor, Handle, Reduction, SendOutcome, SendReport,
        ServerCommunication, ServerError,
    },
    stream::{MultiStream, ScopedWriter},
};

use super::DescribedServer;
use crate::{driver::DescribedDriver, events::NoEvents, stream::DescribedStreamSyncer};

impl ServerCommunication for DescribedServer {
    fn sync_collective(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        CollectiveServer::sync_collective(self, stream_id)
    }

    fn comm_init(&mut self, device_ids: Vec<DeviceId>) -> Result<(), ServerError> {
        CollectiveServer::comm_init(self, device_ids)
    }

    fn all_reduce(
        &mut self,
        src: BufferBinding,
        dst: BufferBinding,
        reduction: Reduction,
        stream_id: StreamId,
        device_ids: Vec<DeviceId>,
        wait: ComputeWait,
    ) -> Result<(), ServerError> {
        CollectiveServer::all_reduce(self, src, dst, reduction, stream_id, device_ids, wait)
    }

    fn all_gather(
        &mut self,
        src: BufferBinding,
        dst: BufferBinding,
        stream_id: StreamId,
        device_ids: Vec<DeviceId>,
    ) -> Result<(), ServerError> {
        CollectiveServer::all_gather(self, src, dst, stream_id, device_ids)
    }

    fn reduce_scatter(
        &mut self,
        src: BufferBinding,
        dst: BufferBinding,
        reduction: Reduction,
        stream_id: StreamId,
        device_ids: Vec<DeviceId>,
    ) -> Result<(), ServerError> {
        CollectiveServer::reduce_scatter(self, src, dst, reduction, stream_id, device_ids)
    }

    fn broadcast(
        &mut self,
        src: Option<BufferBinding>,
        dst: BufferBinding,
        stream_id: StreamId,
        root: DeviceId,
        device_ids: Vec<DeviceId>,
    ) -> Result<(), ServerError> {
        CollectiveServer::broadcast(self, src, dst, stream_id, root, device_ids)
    }

    fn all_to_all(
        &mut self,
        src: BufferBinding,
        dst: BufferBinding,
        stream_id: StreamId,
        device_ids: Vec<DeviceId>,
    ) -> Result<(), ServerError> {
        CollectiveServer::all_to_all(self, src, dst, stream_id, device_ids)
    }

    fn peer_wrote(&mut self, written: Vec<BufferBinding>, error: Option<ServerError>) {
        let Some(stream_id) = written.first().map(|binding| binding.stream) else {
            return;
        };
        match error {
            Some(error) => self.fail_writing(stream_id, written, error),
            None => self.streams.written(written.iter()),
        }
    }

    fn send(
        &mut self,
        desc: CopyDescriptor,
        stream_id: StreamId,
        device_id_dst: DeviceId,
        report: SendReport,
    ) -> Result<(), ServerError> {
        CollectiveServer::send(self, desc, stream_id, device_id_dst, report)
    }

    fn recv(
        &mut self,
        handle: Handle,
        stream_id: StreamId,
        device_id_src: DeviceId,
        outcome: SendOutcome,
    ) -> Result<(), ServerError> {
        CollectiveServer::recv(self, handle, stream_id, device_id_src, outcome)
    }
}

impl CollectiveServer for DescribedServer {
    type Driver = DescribedDriver;
    type Events = NoEvents;

    fn device_id(&self) -> DeviceId {
        self.utilities.service.device
    }

    fn collectives(&mut self) -> &mut Collectives<DescribedDriver, NoEvents> {
        &mut self.collectives
    }

    fn profiler(&mut self) -> &mut EventProfiler<NoEvents> {
        &mut self.profiler
    }

    fn streams(&mut self) -> &mut MultiStream<DescribedStreamSyncer> {
        &mut self.streams
    }

    fn command<'a>(
        &mut self,
        stream_id: StreamId,
        handles: impl Iterator<Item = &'a BufferBinding>,
    ) -> Result<Command<'_, DescribedDriver>, ServerError> {
        DescribedServer::command(self, stream_id, handles)
    }

    fn comm_stream(&self) {}

    fn transfer_stream(&self) {}

    fn connect_element(&self) -> &DeviceResource<DescribedDriver> {
        &()
    }
}
