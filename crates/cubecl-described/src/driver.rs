use cubecl_common::bytes::Bytes;
use cubecl_ir::ElemType;
use cubecl_server::{
    command::{
        CollectiveDriver, CopyLayout, DeviceResource, Driver, Elements, GraphDriver, HostResource,
    },
    id::KernelId,
    memory_management::ManagedMemoryBinding,
    server::{CommunicationId, IoError, LaunchError, ReduceOperation, ServerError},
};

use crate::stream::{DescribedStream, DescribedStreamSyncer};

/// The driver of a described card: it accepts every call and does nothing.
pub struct DescribedDriver;

impl Driver for DescribedDriver {
    type Backend = DescribedStreamSyncer;
    type Stream = DescribedStream;
    type Context = ();
    type LaunchArgs = ();
    type Loaded = ();

    unsafe fn pinned_bytes(
        _binding: ManagedMemoryBinding,
        _resource: HostResource<Self>,
        size: usize,
    ) -> Bytes {
        Bytes::from_bytes_vec(vec![0; size])
    }

    unsafe fn copy_to_host(
        _resource: &DeviceResource<Self>,
        _layout: &CopyLayout<'_>,
        _bytes: &mut Bytes,
        _stream: &DescribedStream,
    ) -> Result<(), IoError> {
        Ok(())
    }

    unsafe fn copy_to_device(
        _resource: &DeviceResource<Self>,
        _layout: &CopyLayout<'_>,
        _data: &[u8],
        _stream: &DescribedStream,
    ) -> Result<(), IoError> {
        Ok(())
    }

    unsafe fn copy_on_device(
        _source: &DeviceResource<Self>,
        _target: &DeviceResource<Self>,
        _queue: (),
    ) -> Result<(), IoError> {
        Ok(())
    }

    fn launch(
        _ctx: &mut (),
        _stream: &mut DescribedStream,
        _id: &KernelId,
        _kernel: &(),
        _count: (u32, u32, u32),
        _args: &mut (),
    ) -> Result<(), LaunchError> {
        Ok(())
    }
}

impl GraphDriver for DescribedDriver {
    type Executable = ();

    fn begin(_stream: &mut DescribedStream) -> Result<(), ServerError> {
        Ok(())
    }

    fn instantiate(
        _stream: &mut DescribedStream,
        doomed: Option<ServerError>,
    ) -> Result<(), ServerError> {
        doomed.map_or(Ok(()), Err)
    }

    fn upload(_exec: &(), _stream: &mut DescribedStream) {}

    fn replay(_exec: &(), _stream: &mut DescribedStream) -> Result<(), ServerError> {
        Ok(())
    }
}

/// Nothing is sent between described cards: every operation is accepted and does nothing.
impl CollectiveDriver for DescribedDriver {
    type Communicator = ();
    type UniqueId = ();
    type DataType = ();

    const LIBRARY: &'static str = "a described transport";

    fn wait_for(_stream: (), _queued_on: ()) -> Result<(), ServerError> {
        Ok(())
    }

    fn group_id(_id: &CommunicationId) -> Result<(), ServerError> {
        Ok(())
    }

    fn join(_id: (), _ranks: usize, _rank: usize) -> Result<(), ServerError> {
        Ok(())
    }

    // What a transport reduces is checked against the description, before anything is queued.
    fn data_type(_dtype: ElemType) -> Option<()> {
        Some(())
    }

    fn all_reduce(
        _comm: &(),
        _src: &DeviceResource<Self>,
        _dst: &DeviceResource<Self>,
        _elements: Elements<()>,
        _op: ReduceOperation,
        _stream: (),
    ) -> Result<(), ServerError> {
        Ok(())
    }

    fn all_gather(
        _comm: &(),
        _src: &DeviceResource<Self>,
        _dst: &DeviceResource<Self>,
        _elements: Elements<()>,
        _stream: (),
    ) -> Result<(), ServerError> {
        Ok(())
    }

    fn reduce_scatter(
        _comm: &(),
        _src: &DeviceResource<Self>,
        _dst: &DeviceResource<Self>,
        _elements: Elements<()>,
        _op: ReduceOperation,
        _stream: (),
    ) -> Result<(), ServerError> {
        Ok(())
    }

    fn broadcast(
        _comm: &(),
        _src: Option<&DeviceResource<Self>>,
        _dst: &DeviceResource<Self>,
        _elements: Elements<()>,
        _root: usize,
        _stream: (),
    ) -> Result<(), ServerError> {
        Ok(())
    }

    fn all_to_all(
        _comm: &(),
        _src: &DeviceResource<Self>,
        _dst: &DeviceResource<Self>,
        _elements: Elements<()>,
        _ranks: usize,
        _stream: (),
    ) -> Result<(), ServerError> {
        Ok(())
    }

    fn send(
        _comm: &(),
        _src: &DeviceResource<Self>,
        _elements: Elements<()>,
        _peer: usize,
        _stream: (),
    ) -> Result<(), ServerError> {
        Ok(())
    }

    fn recv(
        _comm: &(),
        _dst: &DeviceResource<Self>,
        _elements: Elements<()>,
        _peer: usize,
        _stream: (),
    ) -> Result<(), ServerError> {
        Ok(())
    }
}
