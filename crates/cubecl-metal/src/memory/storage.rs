use cubecl_environment::backtrace::BackTrace;
use cubecl_server::command::CopyLayout;
use cubecl_server::server::{IoError, ServerError};
use cubecl_server::storage::{
    HostImport, StorageAllocator, StorageHandle, StorageId, StorageUtilization,
};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions};
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;

/// A slice of a Metal buffer: what a storage handle resolves to.
///
/// The buffer and the slice travel together because Metal binds a buffer at
/// an offset, and every use of one — a dispatch, a blit, a host copy — needs
/// both.
#[derive(Debug, Clone)]
pub struct MetalResource {
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    offset: u64,
    size: u64,
}

// SAFETY: GPU memory access is synchronized via command buffer ordering.
unsafe impl Send for MetalResource {}
unsafe impl Sync for MetalResource {}

impl MetalResource {
    /// The buffer the slice is carved from.
    pub fn buffer(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.buffer
    }

    /// The buffer the slice is carved from, retained.
    pub fn retained(&self) -> Retained<ProtocolObject<dyn MTLBuffer>> {
        self.buffer.clone()
    }

    /// Where the slice starts in its buffer, in bytes.
    pub fn offset(&self) -> usize {
        self.offset as usize
    }

    /// The bytes in the slice.
    pub fn size(&self) -> usize {
        self.size as usize
    }

    /// The slice's first byte, as the host sees it, for a host copy of `len`
    /// bytes laid out as `layout`: Metal buffers are shared with the host, so
    /// this is the memory the device reads and writes.
    ///
    /// # Errors
    ///
    /// A copy that reaches past the slice. The host's `memcpy` has no device
    /// to fault on it: it would read or overwrite whatever pool slice sits
    /// past this one, memory no failure ever claimed.
    pub fn host_ptr(&self, layout: &CopyLayout<'_>, len: usize) -> Result<*mut u8, IoError> {
        let extent = match layout.pitch {
            None => len,
            Some(pitch) => pitch
                .height
                .checked_sub(1)
                .map_or(0, |rows| rows * pitch.stride_bytes + pitch.width_bytes),
        };
        if extent > self.size() {
            return Err(IoError::Unknown {
                description: format!(
                    "a host copy spanning {extent} bytes exceeds the {} byte buffer",
                    self.size()
                ),
                backtrace: BackTrace::capture(),
            });
        }
        // SAFETY: the slice lies inside the buffer, so the offset stays in
        // the allocation `contents` points at.
        Ok(unsafe { (self.buffer.contents().as_ptr() as *mut u8).add(self.offset()) })
    }
}

/// Metal buffer storage
#[derive(Debug)]
pub struct MetalStorage {
    buffers: HashMap<StorageId, Retained<ProtocolObject<dyn MTLBuffer>>>,
    /// The bytes `buffers` holds.
    allocated: u64,
    /// Host memory wrapped in place, which the device does not hold.
    imports: HashMap<StorageId, Retained<ProtocolObject<dyn MTLBuffer>>>,
    /// A command buffer may still retain an import removed from `imports`.
    import_release_pending: bool,
    device: Retained<ProtocolObject<dyn MTLDevice>>,
}

// SAFETY: GPU memory access is synchronized via command buffer ordering.
unsafe impl Send for MetalStorage {}

impl MetalStorage {
    pub fn new(device: Retained<ProtocolObject<dyn MTLDevice>>) -> Self {
        Self {
            buffers: HashMap::new(),
            allocated: 0,
            imports: HashMap::new(),
            import_release_pending: false,
            device,
        }
    }
}

impl MetalStorage {
    /// Wait only for outstanding releases. A failed wait leaves them pending.
    pub(crate) fn complete_import_releases(
        &mut self,
        wait: impl FnOnce() -> Result<(), ServerError>,
    ) -> Result<(), ServerError> {
        if !self.import_release_pending {
            return Ok(());
        }
        wait()?;
        self.import_release_pending = false;
        Ok(())
    }
}

impl StorageAllocator for MetalStorage {
    type Resource = MetalResource;

    fn get(&mut self, handle: &StorageHandle) -> Self::Resource {
        let buffer = self
            .buffers
            .get(&handle.id)
            .or_else(|| self.imports.get(&handle.id))
            .expect("the handle should name a live allocation of this storage");
        MetalResource {
            buffer: buffer.clone(),
            offset: handle.offset(),
            size: handle.size(),
        }
    }

    fn allocate_bytes(&mut self, size: u64) -> Result<StorageHandle, cubecl_core::server::IoError> {
        use objc2_metal::MTLDevice;

        let id = StorageId::new();

        // MTLResourceStorageModeShared allows both CPU and GPU to access the buffer. Metal returns
        // nil for a zero-byte buffer, so an empty tensor still gets one byte behind its handle.
        let length = size.max(1) as usize;
        let buffer = (*self.device)
            .newBufferWithLength_options(length, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| cubecl_core::server::IoError::Unknown {
                description: format!("Failed to allocate Metal buffer of size {}", size),
                backtrace: cubecl_environment::backtrace::BackTrace::capture(),
            })?;

        // The device may round the length up; that is what it holds.
        self.allocated += buffer.length() as u64;
        self.buffers.insert(id, buffer);

        Ok(StorageHandle::new(
            id,
            StorageUtilization {
                offset_bytes: 0,
                size_bytes: size,
            },
        ))
    }

    fn import_host_memory(&mut self, host: &HostImport) -> Result<StorageHandle, IoError> {
        let HostImport::Range(host) = host else {
            return Err(IoError::HostMemoryRefused {
                reason: "Metal does not support importing host atomic ranges".into(),
                backtrace: BackTrace::capture(),
            });
        };
        let memory = host.memory().clone();
        let start = host.as_ptr();
        let length = host.len() as usize;
        // Metal releases the block once it frees the buffer, and a command buffer that binds the
        // buffer keeps it until that work completes, so the memory outlives every read of it.
        let deallocator = block2::RcBlock::new(move |_: NonNull<c_void>, _: usize| {
            let _ = &memory;
        });
        // SAFETY: `HostRange` guarantees the range is page aligned and written by no other
        // owner, and the block keeps it alive as long as the buffer. Metal also requires the
        // host allocator to back the range with a single VM region; `HostRange` does not check this.
        let buffer = unsafe {
            (*self.device).newBufferWithBytesNoCopy_length_options_deallocator(
                NonNull::new_unchecked(start as *mut c_void),
                length,
                MTLResourceOptions::StorageModeShared,
                Some(&deallocator),
            )
        }
        .ok_or_else(|| IoError::HostMemoryRefused {
            reason: format!("Metal refused to wrap {length} bytes of host memory").into(),
            backtrace: BackTrace::capture(),
        })?;

        let id = StorageId::new();
        self.imports.insert(id, buffer);
        Ok(StorageHandle::new(
            id,
            StorageUtilization {
                offset_bytes: 0,
                size_bytes: length as u64,
            },
        ))
    }

    fn deallocate(&mut self, id: StorageId) {
        if let Some(buffer) = self.buffers.remove(&id) {
            self.allocated -= buffer.length() as u64;
        }
        self.import_release_pending |= self.imports.remove(&id).is_some();
    }

    fn flush(&mut self) {
        // No deferred deallocations to flush.
    }

    fn bytes_allocated(&self) -> u64 {
        self.allocated
    }
}

#[cfg(test)]
mod tests {
    use super::MetalStorage;
    use crate::MetalRuntime;
    use crate::device::default_device;
    use cubecl_common::bytes::Bytes;
    use cubecl_environment::backtrace::BackTrace;
    use cubecl_server::runtime::Runtime;
    use cubecl_server::server::{IoError, ServerError};
    use cubecl_server::storage::{
        HOST_MEMORY_ALIGNMENT_BYTES, HostAtomicRange, HostRange, StorageAllocator,
    };
    use std::sync::Arc;

    #[test]
    fn metal_refuses_atomic_host_memory() {
        let client = MetalRuntime::client(&Default::default());
        let result = client.import_host_memory(HostAtomicRange::zeroed(1));
        assert!(matches!(
            result,
            Err(ServerError::Io(IoError::HostMemoryRefused { .. }))
        ));
    }

    #[test]
    fn a_failed_import_wait_is_retried_until_it_succeeds() {
        let mut storage = MetalStorage::new(default_device().unwrap());
        let size = HOST_MEMORY_ALIGNMENT_BYTES;
        let bytes = Bytes::zeroed_aligned(size, size).unwrap();
        let range = HostRange::new(Arc::new(bytes), 0..size as u64).unwrap();
        let import = storage.import_host_memory(&range.into()).unwrap();
        storage.deallocate(import.id);

        let failed = storage.complete_import_releases(|| {
            Err(ServerError::Generic {
                reason: "wait timed out".into(),
                backtrace: BackTrace::capture(),
            })
        });
        assert!(failed.is_err());
        let mut waits = 0;
        for _ in 0..2 {
            storage
                .complete_import_releases(|| {
                    waits += 1;
                    Ok(())
                })
                .unwrap();
        }
        assert_eq!(waits, 1);
    }
}
