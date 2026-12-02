//! Whether memory is the client's own, and the flat byte copies a client describes.

use crate::server::{
    BufferBinding, CopyDescriptor, Handle, MemoryLayoutDescriptor, MemoryLayoutStrategy,
    ServerError,
};
use alloc::{format, vec::Vec};
use cubecl_common::device::ServiceId;
use cubecl_environment::backtrace::BackTrace;
use cubecl_zspace::Strides;

/// The size of the element of a flat run of bytes.
const BYTE_SIZE: usize = 1;

/// Whether `binding` addresses the device of `service`. Memory coordinates mean nothing on
/// another device, so a foreign binding is refused before anything is submitted, rather than
/// read there.
pub fn local(service: ServiceId, binding: &BufferBinding) -> Result<(), ServerError> {
    if binding.service == service {
        return Ok(());
    }
    Err(ServerError::ForeignHandle {
        handle: format!("{}", binding.service),
        client: format!("{service}"),
        backtrace: BackTrace::capture(),
    })
}

/// [`local`] for a call that has no error to return: a foreign handle is a bug in the caller,
/// and the alternative to stopping here is reading another device's memory.
#[track_caller]
pub fn expect_local(service: ServiceId, binding: &BufferBinding) {
    if let Err(err) = local(service, binding) {
        panic!("{err}");
    }
}

/// The bindings `handles` name, each checked [`local`] to `service`: what crosses to the device
/// thread, since a `Handle` borrows and the closure that answers for it runs somewhere else.
pub fn local_bindings<'a>(
    service: ServiceId,
    handles: impl IntoIterator<Item = &'a Handle>,
) -> Result<Vec<BufferBinding>, ServerError> {
    handles
        .into_iter()
        .map(|handle| {
            let binding = handle.to_binding();
            local(service, &binding)?;
            Ok(binding)
        })
        .collect()
}

/// A copy of `len` bytes of `handle`, as one flat run.
pub fn flat_bytes<B>(handle: B, len: usize) -> CopyDescriptor<B> {
    let strides: Strides = [1].into();
    CopyDescriptor::new(handle, [len].into(), strides, BYTE_SIZE)
}

/// A contiguous run of `len` bytes.
pub fn contiguous_bytes(len: usize) -> MemoryLayoutDescriptor {
    MemoryLayoutDescriptor::new(MemoryLayoutStrategy::Contiguous, [len].into(), BYTE_SIZE)
}
