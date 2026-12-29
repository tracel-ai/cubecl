use cubecl_common::backtrace::BackTrace;
use cubecl_server::command::CopyLayout;
use cubecl_server::server::{IoError, ServerError};
use cubecl_server::storage::{
    HostFileRange, HostImport, HostRange, StorageAllocator, StorageHandle, StorageId,
    StorageUtilization,
};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLDevice, MTLGPUFamily, MTLResourceOptions};
use std::collections::HashMap;
use std::ffi::c_void;
use std::os::fd::AsRawFd;
use std::ptr::NonNull;
use std::sync::Arc;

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

    fn import_host_range(&mut self, host: &HostRange) -> Result<StorageHandle, IoError> {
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

    fn import_file_range(&mut self, host: &HostFileRange) -> Result<StorageHandle, IoError> {
        let refused = |reason: String| IoError::HostMemoryRefused {
            reason: reason.into(),
            backtrace: BackTrace::capture(),
        };
        if !self.device.hasUnifiedMemory() {
            return Err(refused(
                "Metal file memory import requires unified memory".to_string(),
            ));
        }
        let Some(window) = host.bytes().file_window() else {
            return Err(refused(
                "file range is no longer backed by an unread file window".to_string(),
            ));
        };
        let (file, offset, len) =
            window.map_err(|err| refused(format!("cannot open file window: {err}")))?;
        let file_len = file
            .metadata()
            .map_err(|err| refused(format!("cannot stat file window: {err}")))?
            .len();
        if len == 0 || offset.checked_add(len).is_none_or(|end| end > file_len) {
            return Err(refused(format!(
                "file window {offset}..+{len} exceeds file length {file_len}"
            )));
        }
        let alignment = if self.device.supportsFamily(MTLGPUFamily::Apple7) {
            32
        } else {
            256
        };
        if !offset.is_multiple_of(alignment) {
            return Err(refused(format!(
                "file window offset {offset} is not aligned to {alignment} bytes"
            )));
        }
        // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions.
        let page_size_raw = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if page_size_raw <= 0 {
            return Err(refused("invalid OS page size".to_string()));
        }
        let page_size = page_size_raw as u64;
        if !page_size.is_power_of_two() {
            return Err(refused(format!("non-power-of-two page size {page_size}")));
        }

        let aligned_start = offset & !(page_size - 1);
        let head_pad = offset - aligned_start;
        let map_len_u64 = head_pad
            .checked_add(len)
            .and_then(|total| total.checked_next_multiple_of(page_size))
            .ok_or_else(|| refused("file mapping length overflow".to_string()))?;
        let map_len = usize::try_from(map_len_u64)
            .map_err(|_| refused("file mapping length exceeds address space".to_string()))?;
        let map_offset = libc::off_t::try_from(aligned_start)
            .map_err(|_| refused("file mapping offset exceeds off_t".to_string()))?;

        // SAFETY: `file` is a valid open descriptor, `map_len` is non-zero and page-aligned, and
        // `map_offset` is page-aligned. `PROT_READ | MAP_PRIVATE` creates a clean read-only file
        // mapping that is unmapped when `MappedFileRegion` drops.
        let mapped = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                map_len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                map_offset,
            )
        };
        if mapped == libc::MAP_FAILED {
            let err = std::io::Error::last_os_error();
            return Err(refused(format!(
                "mmap({aligned_start}, {map_len}) failed: {err}"
            )));
        }
        let ptr = NonNull::new(mapped).ok_or_else(|| {
            // SAFETY: `mapped` came from a successful `mmap` of `map_len` bytes.
            unsafe { libc::munmap(mapped, map_len) };
            refused("mmap returned null pointer".to_string())
        })?;
        let region = Arc::new(MappedFileRegion { ptr, len: map_len });
        let held = Arc::clone(&region);
        // Metal releases the block once it frees the buffer, after every command buffer that bound
        // the buffer has completed, so the mapping outlives every GPU read.
        let deallocator = block2::RcBlock::new(move |_: NonNull<c_void>, _: usize| {
            let _ = &held;
        });
        // SAFETY: `region.ptr` is page-aligned, `region.len` is a page-size multiple covering a
        // single read-only VM region, and `deallocator` keeps `region` alive until Metal frees the
        // buffer. CubeCL forbids device writes to imported handles.
        let buffer = unsafe {
            (*self.device).newBufferWithBytesNoCopy_length_options_deallocator(
                region.ptr,
                region.len,
                MTLResourceOptions::StorageModeShared,
                Some(&deallocator),
            )
        }
        .ok_or_else(|| {
            refused(format!(
                "Metal refused to wrap {map_len}-byte read-only file mapping"
            ))
        })?;

        let id = StorageId::new();
        self.imports.insert(id, buffer);
        Ok(StorageHandle::new(
            id,
            StorageUtilization {
                offset_bytes: head_pad,
                size_bytes: len,
            },
        ))
    }
}

/// An immutable `PROT_READ | MAP_PRIVATE` file mapping unmapped on drop.
struct MappedFileRegion {
    ptr: NonNull<c_void>,
    len: usize,
}

// SAFETY: The mapping is read-only and immutable until dropped.
unsafe impl Send for MappedFileRegion {}
// SAFETY: The mapping is read-only and immutable until dropped.
unsafe impl Sync for MappedFileRegion {}

impl Drop for MappedFileRegion {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` and `self.len` come from a successful `mmap` and are unmapped once.
        unsafe {
            libc::munmap(self.ptr.as_ptr(), self.len);
        }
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
                backtrace: cubecl_common::backtrace::BackTrace::capture(),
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
        match host {
            HostImport::Range(host) => self.import_host_range(host),
            HostImport::FileRange(host) => self.import_file_range(host),
            HostImport::AtomicRange(_) => Err(IoError::HostMemoryRefused {
                reason: "Metal does not support importing host atomic ranges".into(),
                backtrace: BackTrace::capture(),
            }),
        }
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
    use cubecl_common::backtrace::BackTrace;
    use cubecl_common::bytes::Bytes;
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

    #[test]
    fn metal_imports_file_range_at_non_page_offset() {
        use cubecl_common::bytes::OpenedFile;
        use cubecl_server::storage::HostFileRange;
        use std::io::Write;

        let client = MetalRuntime::client(&Default::default());
        if !client.features().file_memory_import {
            return;
        }
        let path = std::env::temp_dir().join(format!(
            "cubecl-metal-file-import-{}.bin",
            std::process::id()
        ));
        let prefix = vec![0xAAu8; 256];
        let payload: Vec<u8> = (0..1024u32).flat_map(|v| v.to_le_bytes()).collect();
        let suffix = vec![0x55u8; 512];
        {
            let mut file = std::fs::File::create(&path).unwrap();
            file.write_all(&prefix).unwrap();
            file.write_all(&payload).unwrap();
            file.write_all(&suffix).unwrap();
            file.flush().unwrap();
        }

        let file = std::fs::File::open(&path).unwrap();
        let opened = OpenedFile::new(file, &path);
        let bytes = Bytes::from_opened_file(&opened, payload.len() as u64, 256);
        let range = HostFileRange::new(bytes).unwrap();
        let handle = client.import_host_memory(range).unwrap();
        assert_eq!(handle.size(), payload.len() as u64);

        let read_back = client.read_one(handle).unwrap();
        assert_eq!(&read_back[..], &payload[..]);

        let _ = std::fs::remove_file(&path);
    }
}
