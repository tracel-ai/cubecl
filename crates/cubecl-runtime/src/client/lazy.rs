//! Allocation controller that lazily reads a device resource into host memory.

use super::{Client, locality::flat_bytes};
use crate::server::{CopyDescriptor, Handle};
use alloc::boxed::Box;
use alloc::format;
use core::mem::MaybeUninit;
use cubecl_common::bytes::{
    AccessError, AccessPolicy, AllocationController, AllocationProperty, Bytes,
};
use cubecl_environment::sync::{Mutex, Once};
use cubecl_zspace::striding::has_contiguous_row_major_strides;

/// Allocation controller that lazily copies a device resource into host memory on first access.
///
/// Constructing the [`Bytes`] is cheap: it only captures the [`Client`] and the source's
/// [`CopyDescriptor`]. The device-to-host copy goes through the regular read path, including
/// pinned staging, and only happens the first time the bytes are read (e.g. during
/// serialization); the result is cached for subsequent accesses.
///
/// Until the first access the controller holds the source's [`Handle`], so
/// [`Handle::can_mut`] is false for it and a caller that honours it does not write the buffer in
/// place: the data read is the data as it was at [`read_lazy`]. The source is let go once the
/// host bytes are independent of it. A zero-copy host read retains the handle until dropped
/// or copied for mutation.
///
/// [`read_lazy`]: Client::read_lazy
pub struct LazyDeviceAllocationController {
    client: Client,
    /// The source until the host bytes no longer alias it.
    source: Mutex<Option<CopyDescriptor<Handle>>>,
    /// The host byte length, known without the source.
    len: usize,
    /// Host bytes, materialized from the device on first access.
    materialized: Once<Bytes>,
}

impl LazyDeviceAllocationController {
    pub fn new(client: Client, source: CopyDescriptor<Handle>) -> Self {
        Self {
            client,
            len: source.shape.iter().product::<usize>() * source.elem_size,
            source: Mutex::new(Some(source)),
            materialized: Once::new(),
        }
    }

    /// The [`Bytes`] this controller reads into on first access.
    pub fn into_bytes(self) -> Bytes {
        let len = self.len;
        // SAFETY: the controller materializes exactly `len` bytes on first access.
        unsafe { Bytes::from_controller(Box::new(self), len) }
    }
}

impl LazyDeviceAllocationController {
    /// Materialize the device resource into host memory on first call, returning the cached
    /// [`Bytes`] afterwards. Thread-safe: concurrent first accesses read exactly once.
    ///
    /// Honors `policy`: if not yet materialized and the policy forbids copies, returns
    /// [`AccessError::WouldCopy`]. A failed device read returns [`AccessError::Read`] and leaves
    /// the cell uninitialized (retryable).
    fn ensure_init(&self, policy: AccessPolicy) -> Result<&Bytes, AccessError> {
        if let Some(bytes) = self.materialized.get() {
            return Ok(bytes);
        }
        if !policy.copy_allowed() {
            return Err(AccessError::WouldCopy);
        }

        let bytes = self
            .materialized
            .try_call_once(|| -> Result<Bytes, AccessError> {
                let source = self
                    .source
                    .lock()
                    .clone()
                    .expect("the source should be held until its bytes are on the host");
                cubecl_environment::future::reader::read_sync(
                    self.client.read_one_tensor_async(source.binding()),
                )
                .map_err(|err| AccessError::Read(format!("{err:?}")))
            })?;
        if !bytes.may_alias_mutable_storage() {
            self.source.lock().take();
        }
        Ok(bytes)
    }
}

impl AllocationController for LazyDeviceAllocationController {
    fn alloc_align(&self) -> usize {
        // Avoid materializing just to answer. `try_detach` is never implemented, so this is not
        // used for `Vec` reconstruction; a conservative value is fine before materialization.
        match self.materialized.get() {
            Some(bytes) => bytes.align(),
            None => core::mem::align_of::<u128>(),
        }
    }

    fn property(&self) -> AllocationProperty {
        match self.materialized.get() {
            Some(bytes) => bytes.property(),
            None => AllocationProperty::Device,
        }
    }

    fn may_alias_mutable_storage(&self) -> bool {
        match self.materialized.get() {
            Some(bytes) => bytes.may_alias_mutable_storage(),
            None => true,
        }
    }

    // The host byte length, known without materializing.
    fn capacity(&self) -> usize {
        self.len
    }

    /// A zero-copy (until materialized) device sub-view over the byte range `[start, end)`:
    /// a new lazy controller that, when read, copies only those bytes off the device.
    fn view(&self, start: usize, end: usize) -> Option<Box<dyn AllocationController>> {
        // Aliasing host bytes can still hold the source; views must not bypass cached data.
        if self.materialized.get().is_some() {
            return None;
        }
        let source = self.source.lock().clone()?;
        let window = byte_window(source, self.len, start, end)?;
        Some(Box::new(LazyDeviceAllocationController::new(
            self.client.clone(),
            window,
        )))
    }

    fn memory(&self, policy: AccessPolicy) -> Result<&[MaybeUninit<u8>], AccessError> {
        let bytes = self.ensure_init(policy)?;
        let slice: &[u8] = bytes;
        // SAFETY: `&[u8]` and `&[MaybeUninit<u8>]` share a layout, and every byte read from the
        // device is initialized.
        Ok(unsafe { core::slice::from_raw_parts(slice.as_ptr().cast(), slice.len()) })
    }

    unsafe fn memory_mut(
        &mut self,
        policy: AccessPolicy,
    ) -> Result<&mut [MaybeUninit<u8>], AccessError> {
        self.ensure_init(policy)?;

        // SAFETY: `ensure_init` guarantees the cell is initialized, and `&mut self` is exclusive.
        let bytes = self
            .materialized
            .get_mut()
            .expect("the bytes should be materialized once `ensure_init` succeeded");
        let slice: &mut [u8] = bytes;
        let (ptr, len) = (slice.as_mut_ptr(), slice.len());
        if !bytes.may_alias_mutable_storage() {
            self.source.lock().take();
        }
        // SAFETY: every byte is initialized. Querying aliasing does not invalidate the
        // pointer, and the source is released only when the host bytes are independent.
        Ok(unsafe { core::slice::from_raw_parts_mut(ptr.cast(), len) })
    }

    unsafe fn copy_into(&self, buf: &mut [u8]) {
        let bytes = self
            .ensure_init(AccessPolicy::default())
            .expect("the device's bytes should be readable to the host");
        let len = buf.len().min(bytes.len());
        buf[..len].copy_from_slice(&bytes[..len]);
    }
}

/// The bytes `[start, end)` of `source`, `len` bytes long, as one flat copy, or `None` when the
/// window is out of its bounds, or when the source is strided: a strided or padded tensor has
/// gaps the byte offsets can't express.
fn byte_window(
    source: CopyDescriptor<Handle>,
    len: usize,
    start: usize,
    end: usize,
) -> Option<CopyDescriptor<Handle>> {
    if start > end || end > len {
        return None;
    }
    if !has_contiguous_row_major_strides(&source.shape, &source.strides) {
        return None;
    }
    // Offsets are byte-level and `offset_end` is trimmed-from-the-end (see
    // `Binding::size_in_used`).
    let mut handle = source.handle;
    let base = handle.offset_start.unwrap_or(0);
    handle.offset_end = Some(handle.size - (base + end as u64));
    handle.offset_start = Some(base + start as u64);
    Some(flat_bytes(handle, end - start))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::Handle;
    use cubecl_common::device::{DeviceId, ServiceId};
    use cubecl_environment::stream::StreamId;

    fn source(size: u64) -> CopyDescriptor<Handle> {
        let service = ServiceId::of::<()>(DeviceId::new(0, 0));
        let handle = Handle::new(service, StreamId::current(), size);
        flat_bytes(handle, size as usize)
    }

    #[test]
    fn window_narrows_the_handle_to_its_bytes() {
        let window = byte_window(source(64), 64, 8, 24).unwrap();
        assert_eq!(
            (window.handle.offset_start, window.handle.offset_end),
            (Some(8), Some(40))
        );
    }

    #[test]
    fn window_of_a_window_adds_the_offsets() {
        let outer = byte_window(source(64), 64, 8, 24).unwrap();
        let inner = byte_window(outer, 16, 4, 12).unwrap();
        assert_eq!(
            (inner.handle.offset_start, inner.handle.offset_end),
            (Some(12), Some(44))
        );
    }

    #[test]
    fn window_holds_its_length() {
        let window = byte_window(source(64), 64, 8, 24).unwrap();
        assert_eq!(window.shape.iter().product::<usize>(), 16);
    }

    #[test]
    fn window_past_the_end_is_refused() {
        assert!(byte_window(source(64), 64, 8, 72).is_none());
    }

    #[test]
    fn window_ending_before_its_start_is_refused() {
        assert!(byte_window(source(64), 64, 24, 8).is_none());
    }

    #[test]
    fn window_of_a_strided_source_is_refused() {
        let mut strided = source(64);
        strided.shape = [4, 4].into();
        strided.strides = [8, 1].into();
        assert!(byte_window(strided, 16, 0, 8).is_none());
    }
}
