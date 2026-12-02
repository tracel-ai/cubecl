use super::{
    Client,
    call::{answer_or_closed, future_or_closed},
    locality::{flat_bytes, local, local_bindings},
};
#[cfg(not(target_family = "wasm"))]
use super::{lazy::LazyDeviceAllocationController, locality::expect_local};
use crate::{
    server::{CopyDescriptor, Handle, ServerError, ServerStorage},
    storage::{ManagedResource, StorageAllocator},
};
use alloc::{boxed::Box, format, string::String, vec, vec::Vec};
use core::any::{Any, TypeId};
use cubecl_common::bytes::Bytes;
use cubecl_environment::{backtrace::BackTrace, future::DynFut, future::reader::read_sync};

/// Reads a client's buffers back to the host, and checks or syncs what they carry without reading
/// them.
pub struct Reader<'a> {
    client: &'a Client,
}

impl<'a> Reader<'a> {
    pub fn new(client: &'a Client) -> Self {
        Self { client }
    }

    /// The bytes behind `handles`, each as a flat run of bytes.
    pub fn read_handles(&self, handles: Vec<Handle>) -> DynFut<Result<Vec<Bytes>, ServerError>> {
        let descriptors = handles
            .into_iter()
            .map(|handle| {
                let len = handle.size_in_used() as usize;
                flat_bytes(handle.binding(), len)
            })
            .collect();
        self.read_descriptors(descriptors)
    }

    pub fn read_one(&self, handle: Handle) -> Result<Bytes, ServerError> {
        read_sync(self.read_handles(vec![handle])).map(only)
    }

    pub fn read_one_unchecked(&self, handle: Handle) -> Bytes {
        self.read_one(handle)
            .expect("the read should succeed; `read_one` hands back its error")
    }

    /// The bytes `descriptors` lay out.
    pub fn read_descriptors(
        &self,
        descriptors: Vec<CopyDescriptor>,
    ) -> DynFut<Result<Vec<Bytes>, ServerError>> {
        let service = self.client.service_id();
        if let Err(err) = descriptors
            .iter()
            .try_for_each(|descriptor| local(service, &descriptor.handle))
        {
            return Box::pin(core::future::ready(Err(err)));
        }
        let stream_id = self.client.stream_id();
        future_or_closed(
            self.client
                .device()
                .submit_blocking(move |server| server.read(descriptors, stream_id)),
        )
    }

    pub fn read_one_descriptor(
        &self,
        descriptor: CopyDescriptor,
    ) -> impl Future<Output = Result<Bytes, ServerError>> + Send + use<> {
        let read = self.read_descriptors(vec![descriptor]);
        async { read.await.map(only) }
    }

    pub fn read_one_descriptor_unchecked(&self, descriptor: CopyDescriptor) -> Bytes {
        read_sync(self.read_descriptors(vec![descriptor]))
            .map(only)
            .expect("the read should succeed; `read_one_tensor_async` hands back its error")
    }

    /// `source`, read on first access to the returned [`Bytes`].
    #[cfg(not(target_family = "wasm"))]
    #[track_caller]
    pub fn read_lazy(&self, source: CopyDescriptor<Handle>) -> Bytes {
        expect_local(self.client.service_id(), &source.handle.to_binding());
        LazyDeviceAllocationController::new(self.client.clone(), source).into_bytes()
    }

    /// [`read_lazy`](Self::read_lazy), once the failures `source` carries were checked.
    #[cfg(not(target_family = "wasm"))]
    pub fn read_lazy_async(
        &self,
        source: CopyDescriptor<Handle>,
    ) -> core::future::Ready<Result<Bytes, ServerError>> {
        let checked = self.check_source(&source);
        core::future::ready(checked.map(|()| {
            LazyDeviceAllocationController::new(self.client.clone(), source).into_bytes()
        }))
    }

    /// `source` read at once: on `wasm` the deferred copy cannot run inside the synchronous
    /// access path.
    #[cfg(target_family = "wasm")]
    pub fn read_lazy_async(
        &self,
        source: CopyDescriptor<Handle>,
    ) -> impl Future<Output = Result<Bytes, ServerError>> + Send + use<> {
        self.read_one_descriptor(source.binding())
    }

    /// The storage resource behind `handle`, on a server of type `S`.
    pub fn resource<S: ServerStorage>(
        &self,
        handle: Handle,
    ) -> Result<ManagedResource<<S::Storage as StorageAllocator>::Resource>, ServerError> {
        let stream_id = self.client.stream_id();
        let binding = handle.binding();
        local(self.client.service_id(), &binding)?;
        if !self.serves::<S>() {
            return Err(ServerError::ServiceMismatch {
                client: format!("{}", self.client.service_id()),
                requested: String::from(core::any::type_name::<S>()),
                backtrace: BackTrace::capture(),
            });
        }
        answer_or_closed(self.client.device().submit_blocking(move |server| {
            let server = (server as &mut dyn Any)
                .downcast_mut::<S>()
                .expect("the server should be an `S`, as checked before submitting");
            server.get_resource(binding, stream_id)
        }))
    }

    /// Whether the failures the buffers of `handles` carry let them be trusted, with no barrier.
    pub fn check<'h>(
        &self,
        handles: impl IntoIterator<Item = &'h Handle>,
    ) -> Result<(), ServerError> {
        let bindings = local_bindings(self.client.service_id(), handles)?;
        let stream_id = self.client.stream_id();
        answer_or_closed(
            self.client
                .device()
                .submit_blocking(move |server| server.check(bindings, stream_id)),
        )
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
}

impl Reader<'_> {
    /// Whether the server behind the client is an `S`. The client is erased over its server
    /// type, so a caller naming one has to be checked here, before a downcast on the device
    /// thread turns the mismatch into a panic.
    fn serves<S: 'static>(&self) -> bool {
        TypeId::of::<S>() == self.client.service_id().service
    }

    /// The failures `source` carries when queued.
    #[cfg(not(target_family = "wasm"))]
    fn check_source(&self, source: &CopyDescriptor<Handle>) -> Result<(), ServerError> {
        let binding = source.handle.to_binding();
        local(self.client.service_id(), &binding)?;
        let stream_id = self.client.stream_id();
        answer_or_closed(
            self.client
                .device()
                .submit_blocking(move |server| server.check(vec![binding], stream_id)),
        )
    }
}

/// The only bytes of a read of one buffer.
fn only(mut bytes: Vec<Bytes>) -> Bytes {
    bytes.remove(0)
}
