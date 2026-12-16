use super::{HostImport, StorageHandle, StorageId};
use crate::server::IoError;
use alloc::format;
use cubecl_environment::backtrace::BackTrace;

/// What a runtime allocates device memory with: the pools carve their pages
/// from it and hand its allocations back to it.
pub trait StorageAllocator: Send {
    /// What a kernel or a copy is given to reach an allocation, such as a
    /// device pointer or a buffer.
    type Resource: Send;

    /// The resource of the allocation `handle` names, covering at least the
    /// part of it the handle covers.
    ///
    /// # Assumptions
    ///
    /// `handle` names an allocation of this storage that has not been
    /// [deallocated](Self::deallocate), and lies within it.
    ///
    /// # Panics
    ///
    /// An implementation may panic when `handle` names no live allocation, or
    /// reaches past the end of the one it names.
    fn get(&mut self, handle: &StorageHandle) -> Self::Resource;

    /// A new allocation of `size` bytes, held until it is
    /// [deallocated](Self::deallocate).
    ///
    /// # Errors
    ///
    /// Every implementation returns an error when the device cannot hold
    /// `size` more bytes, and may return one for a size it does not accept.
    fn allocate_bytes(&mut self, size: u64) -> Result<StorageHandle, IoError>;

    /// Make `host` readable by this device's kernels in place, and a handle to it.
    ///
    /// # Guarantees
    ///
    /// Every implementation keeps `host`'s memory pinned until the device's last work on the
    /// handle completes, which can be after its id is [deallocated](Self::deallocate), and pins
    /// it once per runtime per memory, counting each import of it by any device of the runtime.
    ///
    /// # Errors
    ///
    /// [`IoError::HostMemoryRefused`] when this storage imports no host memory, which is the
    /// default, or no atomic range, or the driver refuses to pin it.
    fn import_host_memory(&mut self, host: &HostImport) -> Result<StorageHandle, IoError> {
        Err(IoError::HostMemoryRefused {
            reason: format!("this storage imports no host memory ({host:?})").into(),
            backtrace: BackTrace::capture(),
        })
    }

    /// Hold `resource`, allocated outside this storage, as an allocation of its own, and a handle
    /// to it.
    ///
    /// # Guarantees
    ///
    /// Every implementation holds `resource` until it is
    /// [unregistered](Self::unregister_external) or its id is [deallocated](Self::deallocate),
    /// either of which hands it back to its owner, and never counts it in
    /// [`bytes_allocated`](Self::bytes_allocated): the memory stays its owner's.
    ///
    /// # Errors
    ///
    /// [`IoError::ExternalResourceRefused`] when this storage registers no external storage,
    /// which is the default, or refuses `resource`.
    fn register_external(&mut self, resource: Self::Resource) -> Result<StorageHandle, IoError> {
        let _ = resource;
        Err(IoError::ExternalResourceRefused {
            reason: "this storage registers no external storage".into(),
            backtrace: BackTrace::capture(),
        })
    }

    /// Stop holding the [registered](Self::register_external) storage `handle` names, and hand
    /// back the resource it was registered with.
    ///
    /// # Assumptions
    ///
    /// `handle` came from a registration of this storage that was neither unregistered nor
    /// deallocated since.
    ///
    /// # Errors
    ///
    /// [`IoError::ExternalResourceRefused`] when this storage registers no external storage,
    /// which is the default, or `handle` names no registration.
    fn unregister_external(&mut self, handle: StorageHandle) -> Result<Self::Resource, IoError> {
        let _ = handle;
        Err(IoError::ExternalResourceRefused {
            reason: "this storage registers no external storage".into(),
            backtrace: BackTrace::capture(),
        })
    }

    /// Gives the allocation `id` back. An implementation may defer the
    /// release to the next [`flush`](Self::flush), but never reuses `id`.
    fn deallocate(&mut self, id: StorageId);

    /// Releases every deallocation still deferred.
    fn flush(&mut self);

    /// Waits for the device's work queued before each release a [`flush`](Self::flush) started,
    /// then completes those releases.
    ///
    /// # Errors
    ///
    /// When the driver fails the wait.
    fn complete_releases(&mut self) -> Result<(), IoError> {
        Ok(())
    }

    /// The bytes this storage holds from the device right now: allocated and
    /// not yet returned. A deallocation still waiting on [`flush`](Self::flush)
    /// is still held.
    fn bytes_allocated(&self) -> u64;
}
