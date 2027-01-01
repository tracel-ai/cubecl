use cubecl_core::server::{IoError, ServerError};
use cubecl_environment::backtrace::BackTrace;
use cubecl_environment::collections::HashMap;
use cubecl_server::storage::{
    HostImport, HostRange, StorageAllocator, StorageHandle, StorageId, StorageUtilization,
};
use std::{num::NonZeroU64, ptr::NonNull};
use wgpu::BufferUsages;

/// Minimum buffer size in bytes. The WebGPU spec requires buffer sizes > 0, and shaders
/// declare typed arrays (e.g. `array<vec4<f32>>`) that impose a minimum binding size.
/// 32 bytes covers the largest possible binding type (`vec4<f64>`).
const MIN_BUFFER_SIZE: u64 = 32;

/// Buffer storage for wgpu.
pub struct WgpuStorage {
    memory: HashMap<StorageId, WgpuMemory>,
    /// Keyed by storage id: host memory the device reads in place, which `allocated` leaves out.
    imported: HashMap<StorageId, WgpuMemory>,
    /// Whether an import was let go of that wgpu may still hold for the work reading it.
    import_release_pending: bool,
    /// The bytes `memory` holds.
    allocated: u64,
    device: wgpu::Device,
    buffer_usages: BufferUsages,
    #[cfg_attr(not(feature = "spirv"), allow(unused))]
    vk_storage: bool,
    /// The heap this storage's buffers are bound to, when the driver reports a budget for it.
    budget_heap: Option<u32>,
    #[cfg(feature = "spirv")]
    host_importer: Option<crate::backend::vulkan::host_memory::HostImporter>,
}

impl core::fmt::Debug for WgpuStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(format!("WgpuStorage {{ device: {:?} }}", self.device).as_str())
    }
}

/// A buffer's persistent host mapping. Crate private: writes through it need an idle queue.
#[derive(Debug, Clone, Copy)]
pub(crate) struct HostPtr(pub(crate) NonNull<u8>);

// SAFETY: Only the stream owning the buffer writes through it.
unsafe impl Send for HostPtr {}
unsafe impl Sync for HostPtr {}

/// The memory resource that can be allocated for wgpu.
#[derive(new, Debug, Clone)]
pub struct WgpuResource {
    /// The wgpu buffer.
    pub buffer: wgpu::Buffer,
    /// The buffer device address, if supported
    pub address: Option<NonZeroU64>,
    /// The buffer host mapping, if host visible.
    #[new(default)]
    pub(crate) host_ptr: Option<HostPtr>,
    /// The buffer offset.
    pub offset: u64,
    /// The size of the resource.
    ///
    /// # Notes
    ///
    /// The result considers the offset.
    pub size: u64,
}

/// The memory that can be allocated for wgpu.
#[derive(new, Debug)]
pub struct WgpuMemory {
    /// The wgpu buffer.
    pub buffer: wgpu::Buffer,
    /// The buffer device address, if supported
    pub address: Option<NonZeroU64>,
    /// The buffer host mapping, if host visible.
    #[new(default)]
    pub(crate) host_ptr: Option<HostPtr>,
}

impl WgpuResource {
    /// Return the binding view of the buffer.
    pub fn as_wgpu_bind_resource(&self) -> wgpu::BindingResource<'_> {
        // wgpu enforces 4-byte alignment for buffer binding sizes per the WebGPU spec.
        // - https://github.com/gfx-rs/wgpu/pull/8041
        //
        // This padding is safe because:
        // 1. In checked mode, bounds checks prevent reading beyond the logical size.
        // 2. In unchecked mode, OOB access is already undefined behavior.
        //
        // For zero-sized resources, pass None (use rest of buffer from offset).
        // The allocator guarantees the buffer is at least MIN_BUFFER_SIZE bytes.
        let size = NonZeroU64::new(self.size.next_multiple_of(4));

        let binding = wgpu::BufferBinding {
            buffer: &self.buffer,
            offset: self.offset,
            size,
        };
        wgpu::BindingResource::Buffer(binding)
    }
}

/// Keeps actual wgpu buffer references in a hashmap with ids as key.
impl WgpuStorage {
    /// Create a new storage on the given [device](wgpu::Device).
    pub fn new(device: wgpu::Device, usages: BufferUsages, vk_storage: bool) -> Self {
        Self {
            #[cfg(feature = "spirv")]
            host_importer: None,
            memory: HashMap::new(),
            imported: HashMap::new(),
            import_release_pending: false,
            allocated: 0,
            budget_heap: crate::backend::storage_heap(&device, usages, vk_storage),
            device,
            buffer_usages: usages,
            vk_storage,
        }
    }
}

impl StorageAllocator for WgpuStorage {
    type Resource = WgpuResource;

    fn get(&mut self, handle: &StorageHandle) -> Self::Resource {
        let memory = self
            .memory
            .get(&handle.id)
            .or_else(|| self.imported.get(&handle.id))
            .expect("the handle should name a live allocation of this storage");
        // A mapped write offsets the host pointer by the handle, so this is
        // checked rather than assumed.
        assert!(
            handle.offset() + handle.size() <= memory.buffer.size(),
            "the handle should lie within its allocation"
        );
        WgpuResource {
            host_ptr: memory.host_ptr,
            ..WgpuResource::new(
                memory.buffer.clone(),
                memory.address,
                handle.offset(),
                handle.size(),
            )
        }
    }

    fn allocate_bytes(&mut self, size: u64) -> Result<StorageHandle, IoError> {
        let id = StorageId::new();

        let alloc_size = size.max(MIN_BUFFER_SIZE);

        let memory = self.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: alloc_size,
            usage: self.buffer_usages,
            mapped_at_creation: false,
        })?;

        self.memory.insert(id, memory);
        self.allocated += alloc_size;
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
                reason: "a wgpu device imports no atomic range".into(),
                backtrace: BackTrace::capture(),
            });
        };
        let memory = self.import_buffer(host)?;
        let id = StorageId::new();
        self.imported.insert(id, memory);
        Ok(StorageHandle::new(
            id,
            StorageUtilization {
                offset_bytes: 0,
                size_bytes: host.len(),
            },
        ))
    }

    fn deallocate(&mut self, id: StorageId) {
        if let Some(memory) = self.memory.remove(&id) {
            self.allocated -= memory.buffer.size();
        }
        self.import_release_pending |= self.imported.remove(&id).is_some();
    }

    fn flush(&mut self) {
        // We don't wait for dealloc
    }

    fn bytes_allocated(&self) -> u64 {
        self.allocated
    }
}

impl WgpuStorage {
    /// This storage, importing host memory when it is Vulkan storage. Only the runtime's own
    /// storage imports, since whoever holds a storage reaches the raw buffer of its imports.
    pub(crate) fn with_host_import(self) -> Self {
        #[cfg(feature = "spirv")]
        return Self {
            host_importer: self
                .vk_storage
                .then(|| crate::backend::vulkan::host_memory::HostImporter::new(&self.device)),
            ..self
        };
        #[cfg(not(feature = "spirv"))]
        self
    }

    /// Runs `wait` when wgpu may still hold an import this storage let go of.
    ///
    /// # Errors
    ///
    /// The failure of `wait`, after which the release stays pending.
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

    fn import_buffer(&self, host: &HostRange) -> Result<WgpuMemory, IoError> {
        #[cfg(feature = "spirv")]
        if let Some(importer) = &self.host_importer {
            return importer.import(host, self.buffer_usages);
        }
        Err(IoError::HostMemoryRefused {
            reason: format!("this device imports no host memory ({host:?})").into(),
            backtrace: BackTrace::capture(),
        })
    }

    fn create_buffer(&self, desc: &wgpu::BufferDescriptor<'_>) -> Result<WgpuMemory, IoError> {
        #[cfg(feature = "spirv")]
        if self.vk_storage {
            // wgpu currently doesn't expose this, even though it's used internally for acceleration
            // structures. While we could use the acceleration structure input flag, that would
            // then require ray tracing to be supported. So we need to allocate manually, then import
            // the native buffer into wgpu using `from_raw_managed`.
            // This actually skips some of the buffer batching stuff we don't really want in `gpu_allocator`.
            return crate::backend::vulkan::create_storage_buffer(&self.device, desc);
        }
        create_wgpu_buffer(&self.device, desc).map(|buffer| WgpuMemory::new(buffer, None))
    }

    /// Bytes the device has left for the buffers this storage creates, when its driver says
    /// so. `None` where it has no figure.
    pub(crate) fn memory_available(&self) -> Option<u64> {
        crate::backend::heap_available(&self.device, self.budget_heap?)
    }
}

/// Creates a buffer, returning [`IoError::BufferTooBig`] if `desc.size` exceeds
/// `device.limits().max_buffer_size`, or on native [`IoError::OutOfMemory`] when the device has
/// no room for it.
fn create_wgpu_buffer(
    device: &wgpu::Device,
    desc: &wgpu::BufferDescriptor<'_>,
) -> Result<wgpu::Buffer, IoError> {
    if desc.size > device.limits().max_buffer_size {
        return Err(IoError::BufferTooBig {
            size: desc.size,
            backtrace: BackTrace::capture(),
        });
    }

    // The browser reports the failure asynchronously, to the device's uncaptured-error handler.
    #[cfg(target_family = "wasm")]
    return Ok(device.create_buffer(desc));

    #[cfg(not(target_family = "wasm"))]
    {
        let scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let buffer = device.create_buffer(desc);
        match cubecl_environment::future::block_on(scope.pop()) {
            Some(_) => Err(IoError::OutOfMemory {
                size: desc.size,
                backtrace: BackTrace::capture(),
            }),
            None => Ok(buffer),
        }
    }
}

#[cfg(test)]
mod host_atomic_tests {
    use crate::WgpuRuntime;
    use cubecl_core::storage::HostAtomicRange;
    use cubecl_server::runtime::Runtime;
    use cubecl_server::server::{IoError, ServerError};

    #[test]
    fn a_wgpu_device_imports_no_atomic_range() {
        let client = <WgpuRuntime>::client(&Default::default());
        if !client.features().host_memory_import {
            return;
        }
        let refused = client.import_host_memory(HostAtomicRange::zeroed(1));
        assert!(matches!(
            refused,
            Err(ServerError::Io(IoError::HostMemoryRefused { .. }))
        ));
    }

    #[test]
    fn buffer_over_max_buffer_size_returns_buffer_too_big() {
        let instance = wgpu::Instance::default();
        let adapter = cubecl_environment::future::block_on(
            instance.request_adapter(&wgpu::RequestAdapterOptions::default()),
        )
        .expect("an adapter should be available");
        let (device, _queue) = cubecl_environment::future::block_on(
            adapter.request_device(&wgpu::DeviceDescriptor::default()),
        )
        .expect("a device should be created");

        let max_buffer_size = device.limits().max_buffer_size;
        let Some(oversize) = max_buffer_size.checked_add(4) else {
            return;
        };

        let err = super::create_wgpu_buffer(
            &device,
            &wgpu::BufferDescriptor {
                label: None,
                size: oversize,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        )
        .expect_err("buffer larger than max_buffer_size should fail instead of panicking");
        assert!(matches!(err, IoError::BufferTooBig { size, .. } if size == oversize));

        let properties =
            cubecl_ir::MemoryDeviceProperties::new(max_buffer_size.saturating_mul(2), 32);
        let mut aux = crate::mem_manager::AuxiliaryMemory::new(
            &device,
            &properties,
            std::sync::Arc::new(cubecl_server::logging::ServerLogger::default()),
        );
        let err = aux
            .reserve_staging(oversize)
            .expect_err("staging reservation larger than max_buffer_size should fail");
        assert!(matches!(err, IoError::BufferTooBig { size, .. } if size == oversize));
    }
}
