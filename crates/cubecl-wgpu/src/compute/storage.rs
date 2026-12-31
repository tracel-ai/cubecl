use cubecl_core::server::{IoError, ServerError};
use cubecl_environment::backtrace::BackTrace;
use cubecl_environment::collections::HashMap;
use cubecl_server::storage::{
    HostImport, HostRange, StorageAllocator, StorageHandle, StorageId, StorageUtilization,
};
use std::{any::Any, num::NonZeroU64, ptr::NonNull, sync::Arc};
use wgpu::BufferUsages;

/// The usages an external buffer needs: kernels bind it, reads copy out of it and writes copy
/// into it.
const EXTERNAL_USAGES: BufferUsages = BufferUsages::STORAGE
    .union(BufferUsages::COPY_SRC)
    .union(BufferUsages::COPY_DST);

/// Minimum buffer size in bytes. The WebGPU spec requires buffer sizes > 0, and shaders
/// declare typed arrays (e.g. `array<vec4<f32>>`) that impose a minimum binding size.
/// 32 bytes covers the largest possible binding type (`vec4<f64>`).
const MIN_BUFFER_SIZE: u64 = 32;

/// Buffer storage for wgpu.
pub struct WgpuStorage {
    memory: HashMap<StorageId, WgpuMemory>,
    /// Keyed by storage id: host memory the device reads in place, which `allocated` leaves out.
    imported: HashMap<StorageId, WgpuMemory>,
    /// Keyed by storage id: buffers registered from outside, which stay their owners' memory and
    /// which `allocated` leaves out.
    external: HashMap<StorageId, WgpuMemory>,
    /// Whether an import was let go of that wgpu may still hold for the work reading it.
    import_release_pending: bool,
    /// The bytes `memory` holds.
    allocated: u64,
    device: wgpu::Device,
    buffer_usages: BufferUsages,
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

/// The owner's claim on an external buffer, kept alive while the runtime may still use the buffer.
pub(crate) type Retention = Arc<dyn Any + Send + Sync>;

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
    /// The buffer device address, if supported: see [`address`](Self::address).
    pub(crate) address: Option<NonZeroU64>,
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
    /// The owner's claim on an external buffer, which every view of it keeps alive.
    #[new(default)]
    pub(crate) retention: Option<Retention>,
    /// Whether `address` is the device address of `buffer` on the caller's word
    /// ([`from_external_buffer_with_address`](Self::from_external_buffer_with_address)), the only
    /// address a registration uses: `buffer` is public, so a view the runtime handed out may
    /// carry the address of another buffer than its own.
    #[new(default)]
    pub(crate) address_vouched: bool,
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
    /// The owner's claim on an external buffer, released with the memory.
    #[new(default)]
    pub(crate) retention: Option<Retention>,
}

impl WgpuResource {
    /// A view of `size` bytes at `offset` in `buffer`, allocated outside the runtime, to register
    /// with [`Client::register_external`](cubecl_server::client::Client::register_external).
    ///
    /// The buffer must come from the client's [`wgpu::Device`] and have
    /// [`STORAGE`](BufferUsages::STORAGE), [`COPY_SRC`](BufferUsages::COPY_SRC) and
    /// [`COPY_DST`](BufferUsages::COPY_DST) usage, for kernels, reads and writes. `size` must be a
    /// multiple of 4 bytes, and `offset` a multiple of the device's storage binding alignment or,
    /// with the SPIR-V compiler, of the alignment the runtime gives its own memory. Registration
    /// does not check that the buffer comes from the client's device, is unmapped, holds at least
    /// one element of the type a kernel reads, or overlaps no other view bound writable in the
    /// same launch: wgpu reports these on the device thread.
    ///
    /// With the SPIR-V compiler (Vulkan), kernels reach buffers by device address, which wgpu
    /// does not give the buffers it creates. There only a view built with
    /// [`from_external_buffer_with_address`](Self::from_external_buffer_with_address) registers,
    /// so a buffer made by [`wgpu::Device::create_buffer`] is refused.
    ///
    /// When the view comes back, from
    /// [`Client::unregister_external`](cubecl_server::client::Client::unregister_external) or as a
    /// cleanup drops its [retention](Self::retain), the work queued on it was submitted to the
    /// device's queue, though it may still run. wgpu tracks the buffer through that work, by its
    /// binding with WGSL and by its transition with SPIR-V, so whatever the owner then does with
    /// the buffer through wgpu, a queue write, a submission, a map or
    /// [`destroy`](wgpu::Buffer::destroy), waits for it. An owner reaching the memory any other way
    /// waits for the device first.
    pub fn from_external_buffer(buffer: wgpu::Buffer, offset: u64, size: u64) -> Self {
        Self::new(buffer, None, offset, size)
    }

    /// [`from_external_buffer`](Self::from_external_buffer), for a buffer whose device `address`
    /// kernels use where they reach buffers by device address (the SPIR-V compiler). Elsewhere the
    /// address is not used.
    ///
    /// # Safety
    ///
    /// `address` is the device address of `buffer` (`vkGetBufferDeviceAddress` on Vulkan), and
    /// stays valid for as long as the runtime holds the view. Kernels read and write the view at
    /// `address + offset` with no further check, so a wrong address corrupts other device memory
    /// or loses the device.
    pub unsafe fn from_external_buffer_with_address(
        buffer: wgpu::Buffer,
        address: NonZeroU64,
        offset: u64,
        size: u64,
    ) -> Self {
        Self {
            address: Some(address),
            address_vouched: true,
            ..Self::from_external_buffer(buffer, offset, size)
        }
    }

    /// This view, keeping `owner` alive for as long as the runtime holds it: the owner's claim on
    /// the buffer, such as an engine's lease on it, which holding a [`wgpu::Buffer`] does not keep.
    /// Each call keeps its own `owner`.
    ///
    /// The view [`unregister_external`](cubecl_server::client::Client::unregister_external)
    /// hands back carries the claim, which goes when that view is dropped. A cleanup that
    /// releases the registration drops the claim instead.
    pub fn retain(mut self, owner: impl Any + Send + Sync) -> Self {
        self.retention = Some(match self.retention.take() {
            Some(retained) => Arc::new((retained, owner)),
            None => Arc::new(owner),
        });
        self
    }

    /// The device address of the buffer, where kernels reach buffers by one. A view the runtime
    /// handed out registers with it only when rebuilt with
    /// [`from_external_buffer_with_address`](Self::from_external_buffer_with_address).
    pub fn address(&self) -> Option<NonZeroU64> {
        self.address
    }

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
            external: HashMap::new(),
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
            .or_else(|| self.external.get(&handle.id))
            .expect("the handle should name a live allocation of this storage");
        // A mapped write offsets the host pointer by the handle, so this is
        // checked rather than assumed.
        assert!(
            handle.offset() + handle.size() <= memory.buffer.size(),
            "the handle should lie within its allocation"
        );
        WgpuResource {
            host_ptr: memory.host_ptr,
            retention: memory.retention.clone(),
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

    fn register_external(&mut self, resource: Self::Resource) -> Result<StorageHandle, IoError> {
        // A write through a host mapping assumes the runtime owns the buffer, so an external one
        // always takes the queue.
        let WgpuResource {
            buffer,
            address,
            host_ptr: _,
            offset,
            size,
            retention,
            address_vouched,
        } = resource;
        // Only the caller's word makes an address the buffer's (see `address_vouched`).
        let address = address.filter(|_| address_vouched);

        if size == 0 {
            return Err(refused("an external buffer view must not be empty".into()));
        }
        // Reads, writes and bindings all cover whole words, which must stay within the view.
        let word = wgpu::COPY_BUFFER_ALIGNMENT;
        if !size.is_multiple_of(word) {
            return Err(refused(format!(
                "external buffer view of {size} bytes is not a multiple of {word} bytes"
            )));
        }
        let missing = EXTERNAL_USAGES.difference(buffer.usage());
        if !missing.is_empty() {
            let missing: Vec<_> = missing.iter_names().map(|(name, _)| name).collect();
            return Err(refused(format!(
                "an external buffer needs STORAGE, COPY_SRC and COPY_DST usage, and lacks {}",
                missing.join(", ")
            )));
        }
        let limits = self.device.limits();
        // Kernels bind the view at its offset, and reads and writes copy at it. SPIR-V kernels
        // instead load through the device address, assuming the runtime's own memory alignment.
        let alignment = if self.vk_storage {
            memory_alignment(&limits)
        } else {
            u64::from(limits.min_storage_buffer_offset_alignment).max(word)
        };
        if !offset.is_multiple_of(alignment) {
            return Err(refused(format!(
                "external buffer offset {offset} is not a multiple of {alignment} bytes"
            )));
        }
        if size > limits.max_storage_buffer_binding_size {
            return Err(refused(format!(
                "external buffer view of {size} bytes exceeds the device's storage binding limit \
                 of {} bytes",
                limits.max_storage_buffer_binding_size
            )));
        }
        if offset
            .checked_add(size)
            .is_none_or(|end| end > buffer.size())
        {
            return Err(refused(format!(
                "external buffer view of {size} bytes at offset {offset} exceeds the buffer's {} \
                 bytes",
                buffer.size()
            )));
        }
        if self.vk_storage && address.is_none() {
            return Err(refused(
                "kernels on this device reach buffers by device address: build the view with \
                 `WgpuResource::from_external_buffer_with_address`"
                    .into(),
            ));
        }

        let id = StorageId::new();
        self.external.insert(
            id,
            WgpuMemory {
                retention,
                ..WgpuMemory::new(buffer, address)
            },
        );
        Ok(StorageHandle::new(
            id,
            StorageUtilization {
                offset_bytes: offset,
                size_bytes: size,
            },
        ))
    }

    fn unregister_external(&mut self, handle: StorageHandle) -> Result<Self::Resource, IoError> {
        let memory = self
            .external
            .remove(&handle.id)
            .ok_or_else(|| refused("the storage holds no such external buffer".into()))?;
        Ok(WgpuResource {
            retention: memory.retention,
            ..WgpuResource::new(
                memory.buffer,
                memory.address,
                handle.offset(),
                handle.size(),
            )
        })
    }

    fn deallocate(&mut self, id: StorageId) {
        if let Some(memory) = self.memory.remove(&id) {
            self.allocated -= memory.buffer.size();
        }
        self.import_release_pending |= self.imported.remove(&id).is_some();
        // Forgetting an external buffer hands it back to its owner.
        self.external.remove(&id);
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

/// The alignment of every buffer offset the runtime binds on a device with `limits`, which its own
/// memory has.
pub(crate) fn memory_alignment(limits: &wgpu::Limits) -> u64 {
    limits
        .min_uniform_buffer_offset_alignment
        .max(limits.min_storage_buffer_offset_alignment) as u64
}

/// The refusal of an external buffer, for `reason`.
fn refused(reason: String) -> IoError {
    IoError::ExternalResourceRefused {
        reason: reason.into(),
        backtrace: BackTrace::capture(),
    }
}

/// Creates a buffer, or on native returns [`IoError::OutOfMemory`] when the device has no room for it.
fn create_wgpu_buffer(
    device: &wgpu::Device,
    desc: &wgpu::BufferDescriptor<'_>,
) -> Result<wgpu::Buffer, IoError> {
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
}
