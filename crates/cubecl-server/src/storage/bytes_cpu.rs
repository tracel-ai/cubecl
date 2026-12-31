use crate::server::IoError;

use super::{StorageAllocator, StorageHandle, StorageId, StorageUtilization};
use alloc::alloc::{Layout, alloc_zeroed, dealloc};
use alloc::sync::Arc;
use cubecl_environment::backtrace::BackTrace;
use cubecl_environment::collections::HashMap;

/// The bytes storage maps ids to pointers of bytes in a contiguous layout.
#[derive(Default)]
pub struct BytesStorage {
    memory: HashMap<StorageId, Arc<AllocatedBytes>>,
    /// The bytes `memory` holds.
    allocated: u64,
}

impl BytesStorage {
    /// Base alignment for host buffers, including 512-bit SIMD accesses.
    pub const ALIGNMENT: usize = 64;
}

impl core::fmt::Debug for BytesStorage {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("BytesStorage")
    }
}

/// This struct is a reference-counted handle to a memory chunk or slice.
#[derive(Debug)]
pub struct BytesResource {
    allocation: Arc<AllocatedBytes>,
    utilization: StorageUtilization,
}

/// This struct owns a specific (contiguous) layout of bytes.
#[derive(Debug)]
struct AllocatedBytes {
    ptr: *mut u8,
    layout: Layout,
}

// SAFETY: `AllocatedBytes` owns its heap allocation through `Arc`; the pointer
// stays valid across threads until the last `Arc` drops.
unsafe impl Send for AllocatedBytes {}
unsafe impl Sync for AllocatedBytes {}

impl Drop for AllocatedBytes {
    fn drop(&mut self) {
        if self.layout.size() > 0 {
            // SAFETY: `ptr` was allocated with `alloc_zeroed(self.layout)` with `size > 0`,
            // and `Drop` runs only when the last `Arc<AllocatedBytes>` is dropped.
            unsafe {
                dealloc(self.ptr, self.layout);
            }
        }
    }
}

impl BytesResource {
    /// Returns a mutable pointer to the start of the resource and its length.
    pub fn get_write_ptr_and_length(&self) -> (*mut u8, usize) {
        (
            // SAFETY:
            // - `BytesStorage::get` checks the part lies within its allocation.
            unsafe {
                self.allocation
                    .ptr
                    .add(self.utilization.offset_bytes as usize)
            },
            self.utilization.size_bytes as usize,
        )
    }

    /// Returns the resource as a mutable slice of bytes.
    ///
    /// The returned slice is tied to `&mut self`, and `self` keeps the underlying
    /// allocation alive for as long as it exists. Multiple resources may point to
    /// non-overlapping regions of the same allocation (like `split_at_mut`); each
    /// resource owns its region exclusively.
    pub fn write(&mut self) -> &mut [u8] {
        let (ptr, len) = self.get_write_ptr_and_length();

        // SAFETY:
        // - ptr is non-null and aligned (from BytesStorage::allocate_bytes).
        // - The allocation stays alive for at least `&mut self` via `self.allocation`.
        // - The region [ptr..ptr+len) is within one allocation, which `BytesStorage::get` checks.
        // - Memory is initialized (BytesStorage uses alloc_zeroed).
        // - `&mut self` ensures exclusive access to this resource's region.
        // - `StorageHandle` assigns non-overlapping regions per resource.
        // - Systems must make sure this is the only `BytesResource` with an outstanding mutable borrow.
        unsafe { core::slice::from_raw_parts_mut(ptr, len) }
    }

    /// Returns the resource as an immutable slice of bytes.
    ///
    /// The returned slice is tied to `&self`, and `self` keeps the underlying
    /// allocation alive for as long as it exists.
    pub fn read(&self) -> &[u8] {
        let (ptr, len) = self.get_write_ptr_and_length();

        // SAFETY:
        // - ptr is non-null and aligned (from BytesStorage::allocate_bytes).
        // - The allocation stays alive for at least `&self` via `self.allocation`.
        // - The region [ptr..ptr+len) is within one allocation, which `BytesStorage::get` checks.
        // - Memory is initialized (BytesStorage uses alloc_zeroed).
        unsafe { core::slice::from_raw_parts(ptr, len) }
    }
}

impl StorageAllocator for BytesStorage {
    type Resource = BytesResource;

    fn get(&mut self, handle: &StorageHandle) -> Self::Resource {
        let allocated_bytes = self
            .memory
            .get(&handle.id)
            .expect("the handle should name a live allocation of this storage");
        // Every read and write of the resource offsets its pointer by the
        // handle, so this is checked rather than assumed.
        assert!(
            handle
                .offset()
                .checked_add(handle.size())
                .is_some_and(|end| end <= allocated_bytes.layout.size() as u64),
            "the handle should lie within its allocation"
        );

        BytesResource {
            allocation: Arc::clone(allocated_bytes),
            utilization: handle.utilization.clone(),
        }
    }

    fn allocate_bytes(&mut self, size: u64) -> Result<StorageHandle, IoError> {
        let id = StorageId::new();
        self.allocated += size;
        let handle = StorageHandle {
            id,
            utilization: StorageUtilization {
                offset_bytes: 0,
                size_bytes: size,
            },
        };

        if size == 0 {
            // Zero-size allocations are valid handles but don't need real memory.
            let memory = AllocatedBytes {
                ptr: core::ptr::without_provenance_mut(Self::ALIGNMENT),
                layout: Layout::from_size_align(0, Self::ALIGNMENT).unwrap(),
            };
            self.memory.insert(id, Arc::new(memory));
        } else {
            unsafe {
                let layout = Layout::from_size_align(size as usize, Self::ALIGNMENT).unwrap();

                // We allocate zeroed memory since we expose it as &[u8] / &mut [u8]
                // which requires initialization.
                let ptr = alloc_zeroed(layout);
                if ptr.is_null() {
                    self.allocated -= size;
                    return Err(IoError::BufferTooBig {
                        size,
                        backtrace: BackTrace::capture(),
                    });
                }
                let memory = AllocatedBytes { ptr, layout };
                self.memory.insert(id, Arc::new(memory));
            }
        }

        Ok(handle)
    }

    fn deallocate(&mut self, id: StorageId) {
        if let Some(memory) = self.memory.remove(&id) {
            self.allocated -= memory.layout.size() as u64;
        }
    }

    fn flush(&mut self) {
        // We don't wait for dealloc.
    }

    fn bytes_allocated(&self) -> u64 {
        self.allocated
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test_log::test]
    fn test_can_alloc_and_dealloc() {
        let mut storage = BytesStorage::default();
        let handle_1 = storage.allocate_bytes(64).unwrap();

        assert_eq!(handle_1.size(), 64);
        storage.deallocate(handle_1.id);
    }

    #[test_log::test]
    fn test_slices() {
        let mut storage = BytesStorage::default();
        let handle_1 = storage.allocate_bytes(64).unwrap();
        let handle_2 = StorageHandle::new(
            handle_1.id,
            StorageUtilization {
                offset_bytes: 24,
                size_bytes: 8,
            },
        );

        storage
            .get(&handle_1)
            .write()
            .iter_mut()
            .enumerate()
            .for_each(|(i, b)| {
                *b = i as u8;
            });

        let bytes = storage.get(&handle_2).read().to_vec();

        storage.deallocate(handle_1.id);
        assert_eq!(bytes, &[24, 25, 26, 27, 28, 29, 30, 31]);
    }

    /// Miri catches: "reading memory, but memory is uninitialized"
    #[test_log::test]
    fn test_read_after_alloc_without_write() {
        let mut storage = BytesStorage::default();
        let handle = storage.allocate_bytes(16).unwrap();
        let resource = storage.get(&handle);
        assert!(resource.read().iter().all(|&b| b == 0));
        storage.deallocate(handle.id);
    }

    /// Miri catches: "creating allocation with size 0"
    #[test_log::test]
    fn test_zero_size_alloc_and_dealloc() {
        let mut storage = BytesStorage::default();
        let handle = storage.allocate_bytes(0).unwrap();
        assert_eq!(handle.size(), 0);
        storage.deallocate(handle.id);
    }

    #[test_log::test]
    fn test_alloc_dealloc_realloc() {
        let mut storage = BytesStorage::default();
        let h1 = storage.allocate_bytes(32).unwrap();
        storage.get(&h1).write()[0] = 0xAA;
        storage.deallocate(h1.id);
        let h2 = storage.allocate_bytes(32).unwrap();
        storage.deallocate(h2.id);
    }

    #[test_log::test]
    fn test_multiple_non_overlapping_regions() {
        let mut storage = BytesStorage::default();
        let base = storage.allocate_bytes(64).unwrap();

        let regions: alloc::vec::Vec<_> = (0..4)
            .map(|i| {
                StorageHandle::new(
                    base.id,
                    StorageUtilization {
                        offset_bytes: i * 16,
                        size_bytes: 16,
                    },
                )
            })
            .collect();

        for (i, region) in regions.iter().enumerate() {
            storage.get(region).write().fill(i as u8);
        }
        for (i, region) in regions.iter().enumerate() {
            assert!(storage.get(region).read().iter().all(|&b| b == i as u8));
        }
        storage.deallocate(base.id);
    }

    #[test_log::test]
    fn test_resource_outlives_deallocate_and_storage_drop() {
        let mut storage = BytesStorage::default();
        let handle = storage.allocate_bytes(64).unwrap();
        let mut resource = storage.get(&handle);
        resource.write().fill(0x5A);

        storage.deallocate(handle.id);
        assert_eq!(storage.bytes_allocated(), 0);
        drop(storage);

        assert_eq!(resource.read().len(), 64);
        assert!(resource.read().iter().all(|&b| b == 0x5A));
        resource.write().fill(0xA5);
        assert!(resource.read().iter().all(|&b| b == 0xA5));
    }

    #[test_log::test]
    fn test_zero_size_resource_after_deallocate() {
        let mut storage = BytesStorage::default();
        let handle = storage.allocate_bytes(0).unwrap();
        let mut resource = storage.get(&handle);
        storage.deallocate(handle.id);

        assert!(resource.read().is_empty());
        assert!(resource.write().is_empty());
    }

    #[cfg(feature = "std")]
    #[test_log::test]
    fn test_read_after_cross_thread_deallocate() {
        let mut storage = BytesStorage::default();
        let handle = storage.allocate_bytes(64).unwrap();
        let resource = storage.get(&handle);
        let id = handle.id;

        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let worker = std::thread::spawn(move || {
            storage.deallocate(id);
            let _ = done_tx.send(());
        });

        done_rx.recv().expect("deallocate finished");
        let bytes = resource.read();
        assert_eq!(bytes.len(), 64);
        assert!(bytes.iter().all(|&b| b == 0));
        let _ = worker.join();
    }
}
