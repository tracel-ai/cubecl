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
const FLAT_ELEM_SIZE_BYTES: usize = 1;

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

/// Whether `other` is a peer of `own`: another device of the same runtime, which a transport
/// between devices or a peer mapping can reach.
pub fn is_peer(own: ServiceId, other: ServiceId) -> bool {
    other.service == own.service && other.device != own.device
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
    CopyDescriptor::new(handle, [len].into(), strides, FLAT_ELEM_SIZE_BYTES)
}

/// A contiguous run of `len` bytes.
pub fn contiguous_bytes(len: usize) -> MemoryLayoutDescriptor {
    MemoryLayoutDescriptor::new(
        MemoryLayoutStrategy::Contiguous,
        [len].into(),
        FLAT_ELEM_SIZE_BYTES,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl_common::device::DeviceId;
    use cubecl_environment::stream::StreamId;

    fn service(index: u16) -> ServiceId {
        ServiceId::of::<()>(DeviceId::new(0, index))
    }

    fn handle_on(service: ServiceId) -> Handle {
        Handle::new(service, StreamId::current(), 16)
    }

    #[test]
    fn binding_of_its_own_device_is_local() {
        assert!(local(service(0), &handle_on(service(0)).binding()).is_ok());
    }

    #[test]
    fn binding_of_another_device_is_foreign() {
        let answer = local(service(0), &handle_on(service(1)).binding());
        assert!(matches!(answer, Err(ServerError::ForeignHandle { .. })));
    }

    #[test]
    #[should_panic]
    fn expecting_a_binding_of_another_device_panics() {
        expect_local(service(0), &handle_on(service(1)).binding());
    }

    #[test]
    fn another_device_of_the_runtime_is_a_peer() {
        assert!(is_peer(service(0), service(1)));
    }

    #[test]
    fn its_own_device_is_no_peer() {
        assert!(!is_peer(service(0), service(0)));
    }

    #[test]
    fn a_device_of_another_runtime_is_no_peer() {
        let other_runtime = ServiceId::of::<u8>(DeviceId::new(0, 1));
        assert!(!is_peer(service(0), other_runtime));
    }

    #[test]
    fn bindings_of_its_own_device_are_all_answered() {
        let handles = [handle_on(service(0)), handle_on(service(0))];
        assert_eq!(local_bindings(service(0), &handles).unwrap().len(), 2);
    }

    #[test]
    fn bindings_with_one_of_another_device_are_foreign() {
        let handles = [handle_on(service(0)), handle_on(service(1))];
        let answer = local_bindings(service(0), &handles);
        assert!(matches!(answer, Err(ServerError::ForeignHandle { .. })));
    }
}
