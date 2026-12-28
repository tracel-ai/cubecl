use super::{
    Client,
    call::{answer_or_closed, on_stream, on_stream_as, only, submit_quietly},
    locality::{contiguous_bytes, expect_local, flat_bytes, local},
};
use crate::{
    memory_management::MemoryAllocationMode,
    server::{
        CopyDescriptor, Handle, IoError, MemoryLayout, MemoryLayoutDescriptor,
        MemoryLayoutStrategy, Server, ServerError, ServerStorage, UnregisterExternalError,
    },
    storage::{HostImport, StorageAllocator},
};
use alloc::{format, vec, vec::Vec};
use cubecl_common::{
    bytes::{AllocationProperty, Bytes},
    device_handle::DeviceHandle,
};
use cubecl_environment::{backtrace::BackTrace, stream::StreamId};
use cubecl_zspace::Shape;

/// Creates a client's buffers on its stream, fills them, and sets the mode its stream
/// allocates in.
pub struct BufferCreator<'a> {
    client: &'a Client,
    stream_id: StreamId,
}

impl<'a> BufferCreator<'a> {
    pub fn new(client: &'a Client) -> Self {
        Self {
            client,
            stream_id: client.stream_id(),
        }
    }

    /// Runs `task` with every allocation of the stream in `mode`, and restores the mode that was
    /// in force before however `task` ends.
    pub fn create_in_window<Re, Input>(
        &self,
        mode: MemoryAllocationMode,
        input: Input,
        task: impl FnOnce(Input) -> Re,
    ) -> Re {
        let window = self.open_window(mode);
        let output = task(input);
        window.close();
        output
    }

    /// Sets the mode of the stream, until a later call sets it again.
    pub fn set_mode(&self, mode: MemoryAllocationMode) {
        let stream_id = self.stream_id;
        self.client
            .device()
            .submit(move |server| server.allocation_mode(mode, stream_id));
    }

    /// One buffer holding `data`.
    pub fn create_contiguous(&self, data: Bytes) -> Handle {
        let descriptor = contiguous_bytes(data.len());
        only(self.create(vec![descriptor], vec![data])).memory
    }

    /// One tensor holding `data`, laid out as the runtime prefers.
    pub fn create_optimized(&self, data: Bytes, shape: Shape, elem_size: usize) -> MemoryLayout {
        let descriptor =
            MemoryLayoutDescriptor::new(MemoryLayoutStrategy::Optimized, shape, elem_size);
        only(self.create(vec![descriptor], vec![data]))
    }

    /// [`create_pairs`](Self::create_pairs), each slice copied once.
    pub fn create_from_slices(
        &self,
        descriptors: Vec<(MemoryLayoutDescriptor, &[u8])>,
    ) -> Vec<MemoryLayout> {
        let descriptors = descriptors
            .into_iter()
            .map(|(descriptor, slice)| (descriptor, bytes_of(slice)))
            .collect();
        self.create_pairs(descriptors)
    }

    /// [`create`](Self::create), each layout beside its data.
    pub fn create_pairs(
        &self,
        descriptors: Vec<(MemoryLayoutDescriptor, Bytes)>,
    ) -> Vec<MemoryLayout> {
        let (descriptors, data) = descriptors.into_iter().unzip();
        self.create(descriptors, data)
    }

    /// One storage buffer laid out as `descriptors` say, each part filled with its `data`.
    pub fn create(
        &self,
        descriptors: Vec<MemoryLayoutDescriptor>,
        data: Vec<Bytes>,
    ) -> Vec<MemoryLayout> {
        assert_eq!(
            descriptors.len(),
            data.len(),
            "every layout created should come with its data"
        );
        let (base, layouts) = self.place(&descriptors);
        let writes = descriptors
            .into_iter()
            .zip(layouts.iter())
            .zip(data)
            .map(|((descriptor, layout), data)| {
                let copy = CopyDescriptor::new(
                    layout.memory.to_binding(),
                    descriptor.shape,
                    layout.strides.clone(),
                    descriptor.elem_size,
                );
                (copy, data)
            })
            .collect::<Vec<_>>();
        self.fill(base, move |server, stream_id| {
            server.write(writes, stream_id)
        });
        layouts
    }

    /// One storage buffer laid out as `descriptors` say, left unwritten.
    pub fn empty(&self, descriptors: Vec<MemoryLayoutDescriptor>) -> Vec<MemoryLayout> {
        let (base, layouts) = self.place(&descriptors);
        self.fill(base, |_, _| {});
        layouts
    }

    /// One buffer of `size` bytes, left unwritten.
    pub fn empty_contiguous(&self, size: usize) -> Handle {
        only(self.empty(vec![contiguous_bytes(size)])).memory
    }

    /// One tensor of `shape`, laid out as the runtime prefers and left unwritten.
    pub fn empty_optimized(&self, shape: Shape, elem_size: usize) -> MemoryLayout {
        let descriptor =
            MemoryLayoutDescriptor::new(MemoryLayoutStrategy::Optimized, shape, elem_size);
        only(self.empty(vec![descriptor]))
    }

    /// The handles `descriptors` lay out on one storage buffer of the stream, and the handle of
    /// that whole buffer, which nothing allocated yet.
    pub fn place(&self, descriptors: &[MemoryLayoutDescriptor]) -> (Handle, Vec<MemoryLayout>) {
        self.client.utilities().layout_policy.apply(
            self.client.service_id(),
            self.stream_id,
            descriptors,
        )
    }

    /// Allocates `base` on the device, then runs `then` there with the stream, unless the
    /// allocation failed: memory that was not initialized cannot be written, and the buffer
    /// carries the failure to the next sync point.
    pub fn fill(
        &self,
        base: Handle,
        then: impl FnOnce(&mut dyn Server, StreamId) + Send + 'static,
    ) {
        let stream_id = self.stream_id;
        let (size, memory) = (base.size(), base.memory);
        self.client.device().submit(move |server| {
            if server.initialize_memory(memory, size, stream_id).is_ok() {
                then(server, stream_id);
            }
        });
    }

    /// Writes `data` into `handle`, in place.
    #[track_caller]
    pub fn write(&self, handle: &Handle, data: Bytes) {
        let stream_id = self.stream_id;
        let descriptor = flat_bytes(handle.to_binding(), data.len());
        expect_local(self.client.service_id(), &descriptor.handle);
        self.client.device().submit(move |server| {
            server.write(vec![(descriptor, data)], stream_id);
        });
    }

    /// A handle to `host`, which the device reads in place.
    pub fn import_host_memory(&self, host: HostImport) -> Result<Handle, ServerError> {
        match host {
            HostImport::FileRange(_) => self.require_file_memory_import()?,
            HostImport::Range(_) | HostImport::AtomicRange(_) => {
                self.require_host_memory_import()?
            }
        }
        on_stream(self.client, move |server, stream_id| {
            server.import_host_memory(host, stream_id)
        })
    }

    /// A handle to `resource`, allocated outside the runtime, on a server of type `S`.
    pub fn register_external<S: ServerStorage>(
        &self,
        resource: <S::Storage as StorageAllocator>::Resource,
    ) -> Result<Handle, ServerError> {
        on_stream_as::<S, _>(self.client, move |server, stream_id| {
            server.register_external(resource, stream_id)
        })
    }

    /// The resource `handle`, registered from outside the runtime, was registered with, on a
    /// server of type `S`, or `handle` back with why it was refused.
    pub fn unregister_external<S: ServerStorage>(
        &self,
        handle: Handle,
    ) -> Result<<S::Storage as StorageAllocator>::Resource, UnregisterExternalError> {
        if let Err(error) = local(self.client.service_id(), &handle.to_binding()) {
            return Err(UnregisterExternalError::new(handle, error));
        }
        // Lent to the call, so a call refused before it runs leaves the handle to give back.
        let mut handle = Some(handle);
        on_stream_as::<S, _>(self.client, |server, stream_id| {
            let handle = handle.take().expect("the call should take the handle once");
            Ok(server.unregister_external(handle, stream_id))
        })
        .unwrap_or_else(|error| {
            let handle = handle.expect("a call refused before it runs should leave the handle");
            Err(UnregisterExternalError::new(handle, error))
        })
    }

    /// Moves each of `bytes` that [needs it](needs_staging) into a staging buffer the device
    /// hands out, and leaves every one as it was when the device hands out none.
    pub fn stage<'b>(&self, bytes: impl Iterator<Item = &'b mut Bytes>, file_only: bool) {
        let staged: Vec<&mut Bytes> = bytes
            .filter(|bytes| needs_staging(bytes.property(), file_only))
            .collect();
        if staged.is_empty() {
            return;
        }
        let sizes: Vec<usize> = staged.iter().map(|bytes| bytes.len()).collect();
        let Ok(stagings) = on_stream(self.client, move |server, stream_id| {
            server.staging(&sizes, stream_id)
        }) else {
            return;
        };
        for (bytes, mut staging) in staged.into_iter().zip(stagings) {
            bytes.copy_into(&mut staging);
            core::mem::swap(bytes, &mut staging);
        }
    }

    /// Releases the memory every stream of the device can release, past a stream that fails to
    /// unless it poisoned the device, and reports that poisoning or else the first failure.
    pub fn cleanup(&self) -> Result<(), ServerError> {
        answer_or_closed(self.client.device().submit_blocking(move |server| {
            server
                .stream_ids()
                .into_iter()
                .try_fold(Ok(()), |first, id| match server.memory_cleanup(id) {
                    Err(err) if err.is_device_poisoned() => Err(err),
                    cleaned => Ok(first.and(cleaned)),
                })?
        }))
    }
}

impl<'a> BufferCreator<'a> {
    /// Puts `mode` in force on the stream, until the returned closer closes it.
    fn open_window(&self, mode: MemoryAllocationMode) -> WindowCloser<'a> {
        self.set_mode(mode);
        WindowCloser {
            device: self.client.device(),
            stream_id: self.stream_id,
        }
    }

    fn require_host_memory_import(&self) -> Result<(), ServerError> {
        match self.client.features().host_memory_import {
            true => Ok(()),
            false => Err(IoError::HostMemoryRefused {
                reason: format!("{} imports no host memory", self.client.service_id()).into(),
                backtrace: BackTrace::capture(),
            }
            .into()),
        }
    }

    fn require_file_memory_import(&self) -> Result<(), ServerError> {
        match self.client.features().file_memory_import {
            true => Ok(()),
            false => Err(IoError::HostMemoryRefused {
                reason: format!("{} imports no file memory", self.client.service_id()).into(),
                backtrace: BackTrace::capture(),
            }
            .into()),
        }
    }
}

/// Closes an allocation window of a stream when dropped, on a panic too, which puts back the
/// mode that was in force before it opened.
struct WindowCloser<'a> {
    device: &'a DeviceHandle<dyn Server>,
    stream_id: StreamId,
}

impl WindowCloser<'_> {
    /// Closes the window, which puts back the mode in force before it opened.
    pub fn close(self) {
        core::mem::drop(self);
    }
}

impl WindowCloser<'_> {
    fn close_window(&self) {
        let stream_id = self.stream_id;
        // `Auto` closes the innermost window, the server's windows being a stack.
        submit_quietly(self.device, move |server| {
            server.allocation_mode(MemoryAllocationMode::Auto, stream_id)
        });
    }
}

impl Drop for WindowCloser<'_> {
    fn drop(&mut self) {
        self.close_window();
    }
}

/// `slice`, copied once into [`Bytes`].
pub fn bytes_of(slice: &[u8]) -> Bytes {
    Bytes::from_bytes_vec(slice.to_vec())
}

/// Whether bytes of `property` move to a staging buffer before a copy to the device: pinned
/// bytes already copy fast, and bytes a device holds materialize on access and are staged by
/// the write path when it needs to.
fn needs_staging(property: AllocationProperty, file_only: bool) -> bool {
    match property {
        AllocationProperty::Pinned => false,
        AllocationProperty::File => true,
        AllocationProperty::Device => false,
        AllocationProperty::Native | AllocationProperty::Other => !file_only,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinned_bytes_are_not_staged() {
        assert!(!needs_staging(AllocationProperty::Pinned, false));
    }

    #[test]
    fn file_bytes_are_staged_even_when_only_files_are() {
        assert!(needs_staging(AllocationProperty::File, true));
    }

    #[test]
    fn device_bytes_are_not_staged() {
        assert!(!needs_staging(AllocationProperty::Device, false));
    }

    #[test]
    fn host_bytes_are_staged() {
        assert!(needs_staging(AllocationProperty::Native, false));
    }

    #[test]
    fn host_bytes_are_not_staged_when_only_files_are() {
        assert!(!needs_staging(AllocationProperty::Other, true));
    }
}
