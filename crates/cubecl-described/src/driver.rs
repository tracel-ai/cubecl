use cubecl_common::bytes::Bytes;
use cubecl_server::{
    command::{CopyLayout, DeviceResource, Driver, GraphDriver, HostResource},
    id::KernelId,
    memory_management::ManagedMemoryBinding,
    server::{IoError, LaunchError, ServerError},
};

use crate::stream::{DescribedEventStreamSyncer, DescribedStream};

/// The driver of a described card: it accepts every call and does nothing.
pub struct DescribedDriver;

impl Driver for DescribedDriver {
    type Backend = DescribedEventStreamSyncer;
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
