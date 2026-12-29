use alloc::{boxed::Box, format, string::String};
use core::num::NonZeroU64;

use ash::ext::external_memory_host;
use ash::vk::{
    self, BufferDeviceAddressInfo, BufferUsageFlags, MemoryAllocateFlags, MemoryAllocateFlagsInfo,
    MemoryAllocateInfo, MemoryPropertyFlags, PhysicalDevice, PhysicalDeviceMemoryProperties,
    SharingMode,
};
use cubecl_core::server::IoError;
use cubecl_environment::backtrace::BackTrace;
use cubecl_server::storage::{HOST_MEMORY_ALIGNMENT_BYTES, HostRange};
use tracel_ash::vk::PhysicalDeviceExternalMemoryHostPropertiesEXT;
use wgpu::{
    BufferUsages,
    hal::{self, vulkan},
};

use super::map_buffer_usage;
use crate::WgpuMemory;
use crate::compute::mem_manager::MAIN_STORAGE_USAGES;

const HANDLE_TYPE: vk::ExternalMemoryHandleTypeFlags =
    vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;

// An import is read in place, so nothing copies or resolves into it, and wgpu-hal panics on a map
// of a buffer it does not own.
const DROPPED_USAGES: BufferUsages = BufferUsages::MAP_READ
    .union(BufferUsages::MAP_WRITE)
    .union(BufferUsages::COPY_DST)
    .union(BufferUsages::QUERY_RESOLVE);

/// Imports host memory as buffers of one Vulkan device, which its kernels read in place.
pub struct HostImporter {
    wgpu_device: wgpu::Device,
    instance: ash::Instance,
    phys_device: PhysicalDevice,
    device: ash::Device,
    /// `None` on a device opened without `VK_EXT_external_memory_host`.
    host_api: Option<external_memory_host::Device>,
    memory_props: PhysicalDeviceMemoryProperties,
}

impl HostImporter {
    /// The importer of `wgpu_device`.
    ///
    /// # Panics
    ///
    /// When `wgpu_device` is no Vulkan device.
    pub fn new(wgpu_device: &wgpu::Device) -> Self {
        let hal_device = unsafe { wgpu_device.as_hal::<hal::api::Vulkan>() }
            .expect("a Vulkan storage should be on a Vulkan device");
        let instance = hal_device.shared_instance().raw_instance().clone();
        let phys_device = hal_device.raw_physical_device();
        let device = hal_device.raw_device().clone();
        // A device opened by the caller rather than by this runtime may lack the extension, and ash
        // aborts on a command the device does not have.
        // SAFETY: the device is live and the name is a valid command name.
        let enabled = unsafe {
            instance.get_device_proc_addr(
                device.handle(),
                c"vkGetMemoryHostPointerPropertiesEXT".as_ptr(),
            )
        };
        let host_api = enabled.map(|_| external_memory_host::Device::new(&instance, &device));
        // SAFETY: the physical device is live.
        let memory_props = unsafe { instance.get_physical_device_memory_properties(phys_device) };
        Self {
            wgpu_device: wgpu_device.clone(),
            instance,
            phys_device,
            device,
            host_api,
            memory_props,
        }
    }

    /// Whether the device imports host memory, at the alignment every range has, as buffers of
    /// the main storage. `host` is the extension's properties, `None` when the device lacks it.
    pub fn is_supported(
        instance: &ash::Instance,
        phys_device: PhysicalDevice,
        host: Option<&PhysicalDeviceExternalMemoryHostPropertiesEXT<'_>>,
    ) -> bool {
        let range_size = HOST_MEMORY_ALIGNMENT_BYTES as u64;
        // SAFETY: the physical device is live.
        let memory_props = unsafe { instance.get_physical_device_memory_properties(phys_device) };
        host.is_some_and(|host| host.min_imported_host_pointer_alignment <= range_size)
            && cache_coherent_types(&memory_props, range_size) != 0
            && imports_host_allocations(
                instance,
                phys_device,
                usage_flags(MAIN_STORAGE_USAGES - DROPPED_USAGES),
            )
    }

    /// Whether the device was opened with `VK_EXT_external_memory_host`, as one a caller opened
    /// may not be.
    pub fn has_extension(&self) -> bool {
        self.host_api.is_some()
    }

    /// `host` as a buffer the device reads in place. The buffer holds `host`'s memory until wgpu
    /// destroys it, which wgpu does once the last work that reads it completes.
    ///
    /// # Errors
    ///
    /// [`IoError::HostMemoryRefused`] when the device or its driver refuses the memory.
    pub fn import(&self, host: &HostRange, usage: BufferUsages) -> Result<WgpuMemory, IoError> {
        let usage = usage - DROPPED_USAGES;
        self.import_buffer(host, usage)
            .map_err(|reason| IoError::HostMemoryRefused {
                reason: format!("{} bytes of host memory: {reason}", host.len()).into(),
                backtrace: BackTrace::capture(),
            })
    }
}

impl HostImporter {
    fn import_buffer(&self, host: &HostRange, usage: BufferUsages) -> Result<WgpuMemory, String> {
        let flags = usage_flags(usage);
        let host_api = self.host_api_for(host.len(), flags)?;
        let (buffer, memory) = self.create_bound_buffer(host_api, host, flags)?;
        let addr_info = BufferDeviceAddressInfo::default().buffer(buffer);
        // SAFETY: the buffer is bound to memory allocated with a device address.
        let address = unsafe { self.device.get_buffer_device_address(&addr_info) };
        let buffer = self.register(buffer, memory, host, usage)?;
        Ok(WgpuMemory {
            buffer,
            address: NonZeroU64::new(address),
            host_ptr: None,
        })
    }

    /// The extension's commands, when the device imports `size` bytes as a buffer of `usage`.
    fn host_api_for(
        &self,
        size: u64,
        usage: BufferUsageFlags,
    ) -> Result<&external_memory_host::Device, String> {
        check_size(size, self.wgpu_device.limits().max_buffer_size)?;
        let host_api = self
            .host_api
            .as_ref()
            .ok_or("the device was opened without VK_EXT_external_memory_host")?;
        if !imports_host_allocations(&self.instance, self.phys_device, usage) {
            return Err("the driver imports no host allocation as a storage buffer".into());
        }
        Ok(host_api)
    }

    /// A buffer of `usage` bound to `host`'s memory, imported with a device address.
    fn create_bound_buffer(
        &self,
        host_api: &external_memory_host::Device,
        host: &HostRange,
        usage: BufferUsageFlags,
    ) -> Result<(vk::Buffer, vk::DeviceMemory), String> {
        let size = host.len();
        let pointer = host.as_ptr().cast_mut().cast();
        let mut pointer_props = vk::MemoryHostPointerPropertiesEXT::default();
        // SAFETY: `pointer` is the start of `size` bytes the host owns, aligned as the device
        // imports.
        unsafe {
            (host_api.fp().get_memory_host_pointer_properties_ext)(
                self.device.handle(),
                HANDLE_TYPE,
                pointer,
                &mut pointer_props,
            )
        }
        .result()
        .map_err(|err| format!("vkGetMemoryHostPointerPropertiesEXT: {err}"))?;

        let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(HANDLE_TYPE);
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(SharingMode::EXCLUSIVE)
            .push_next(&mut external);
        // SAFETY: the create info is complete, and the buffer is destroyed if binding fails.
        let buffer = unsafe { self.device.create_buffer(&info, None) }
            .map_err(|err| format!("vkCreateBuffer: {err}"))?;
        let types = cache_coherent_types(&self.memory_props, size) & pointer_props.memory_type_bits;
        self.bind_host_memory(buffer, pointer, size, types)
            // SAFETY: the buffer was created above, and nothing else holds it.
            .inspect_err(|_| unsafe { self.device.destroy_buffer(buffer, None) })
            .map(|memory| (buffer, memory))
    }

    /// `size` bytes of host memory at `pointer`, imported as one of the memory types `types`
    /// names and bound to `buffer` with a device address.
    fn bind_host_memory(
        &self,
        buffer: vk::Buffer,
        pointer: *mut core::ffi::c_void,
        size: u64,
        types: u32,
    ) -> Result<vk::DeviceMemory, String> {
        // SAFETY: `buffer` is a live buffer of the device.
        let requirements = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let types = requirements.memory_type_bits & types;
        if types == 0 {
            return Err(
                "no cache-coherent memory type on a heap this large imports it as this buffer"
                    .into(),
            );
        }
        if requirements.size > size {
            return Err(format!("the buffer needs {} bytes", requirements.size));
        }
        let mut import = vk::ImportMemoryHostPointerInfoEXT::default()
            .handle_type(HANDLE_TYPE)
            .host_pointer(pointer);
        let mut flags =
            MemoryAllocateFlagsInfo::default().flags(MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc_info = MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(types.trailing_zeros())
            .push_next(&mut import)
            .push_next(&mut flags);
        // SAFETY: the host owns `size` bytes at `pointer` for as long as the memory lives.
        let memory = unsafe { self.device.allocate_memory(&alloc_info, None) }
            .map_err(|err| format!("vkAllocateMemory: {err}"))?;
        // SAFETY: both are live, and the memory is as large as the buffer requires.
        if let Err(err) = unsafe { self.device.bind_buffer_memory(buffer, memory, 0) } {
            // SAFETY: the memory was allocated above, and nothing else holds it.
            unsafe { self.device.free_memory(memory, None) };
            return Err(format!("vkBindBufferMemory: {err}"));
        }
        Ok(memory)
    }

    /// `buffer` as a wgpu buffer of `usage`, which frees `buffer` and `memory` and lets go of
    /// `host`'s memory once wgpu destroys it.
    fn register(
        &self,
        buffer: vk::Buffer,
        memory: vk::DeviceMemory,
        host: &HostRange,
        usage: BufferUsages,
    ) -> Result<wgpu::Buffer, String> {
        let device = self.device.clone();
        let held = host.memory().clone();
        let release = Box::new(move || {
            // SAFETY: wgpu runs this once, after the last work that reads the buffer completes,
            // and `held` keeps the host memory until the memory imported from it is freed.
            unsafe {
                device.destroy_buffer(buffer, None);
                device.free_memory(memory, None);
            }
            drop(held);
        });
        // SAFETY: the buffer and its memory outlive the wgpu buffer: `release` frees them as wgpu
        // destroys it, and wgpu never maps it.
        let raw = unsafe { vulkan::Buffer::from_raw_externally_owned(buffer, release) };
        let desc = wgpu::BufferDescriptor {
            label: None,
            size: host.len(),
            usage,
            mapped_at_creation: false,
        };
        // A buffer wgpu fails to register has already run `release`, so its address points
        // nowhere.
        let validation = self
            .wgpu_device
            .push_error_scope(wgpu::ErrorFilter::Validation);
        let out_of_memory = self
            .wgpu_device
            .push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let buffer = unsafe {
            self.wgpu_device
                .create_buffer_from_hal::<hal::api::Vulkan>(raw, &desc)
        };
        let out_of_memory = out_of_memory.pop();
        let validation = validation.pop();
        let failure = cubecl_environment::future::block_on(async {
            out_of_memory.await.or(validation.await)
        });
        if let Some(error) = failure {
            return Err(format!("wgpu refused the imported buffer: {error}"));
        }
        // A device lost while registering drops the buffer without reporting to either scope.
        // SAFETY: the raw buffer is only checked for presence.
        if unsafe { buffer.as_hal::<hal::api::Vulkan>() }.is_none() {
            return Err("the device was lost while wgpu registered the import".into());
        }
        Ok(buffer)
    }
}

/// Why no buffer of `size` bytes fits a device whose largest is `max_size` bytes, if none does.
fn check_size(size: u64, max_size: u64) -> Result<(), String> {
    if size > max_size {
        return Err(format!(
            "past the device's largest buffer, {max_size} bytes"
        ));
    }
    Ok(())
}

/// The Vulkan usage of an imported buffer of `usage`, which kernels reach by its device address.
fn usage_flags(usage: BufferUsages) -> BufferUsageFlags {
    // wgpu's indirect validation binds an indirect buffer as a storage buffer.
    vulkan::conv::map_buffer_usage(map_buffer_usage(usage))
        | BufferUsageFlags::SHADER_DEVICE_ADDRESS
        | BufferUsageFlags::STORAGE_BUFFER
}

/// Whether the driver imports host allocations as buffers of `usage`: the extension alone may
/// cover only foreign mapped memory.
fn imports_host_allocations(
    instance: &ash::Instance,
    phys_device: PhysicalDevice,
    usage: BufferUsageFlags,
) -> bool {
    let info = vk::PhysicalDeviceExternalBufferInfo::default()
        .usage(usage)
        .handle_type(HANDLE_TYPE);
    let mut props = vk::ExternalBufferProperties::default();
    // SAFETY: the physical device is live and both structures are complete.
    unsafe {
        instance.get_physical_device_external_buffer_properties(phys_device, &info, &mut props)
    };
    props
        .external_memory_properties
        .external_memory_features
        .contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
}

/// The memory types, on a heap of at least `size` bytes, through which the device reads what the
/// host's caches hold. Coherence alone is not enough: it covers only Vulkan's own mappings, and
/// the host writes through its cached pages.
fn cache_coherent_types(props: &PhysicalDeviceMemoryProperties, size: u64) -> u32 {
    let coherent = MemoryPropertyFlags::HOST_VISIBLE
        | MemoryPropertyFlags::HOST_COHERENT
        | MemoryPropertyFlags::HOST_CACHED;
    props.memory_types[..props.memory_type_count as usize]
        .iter()
        .enumerate()
        .filter(|(_, memory_type)| memory_type.property_flags.contains(coherent))
        .filter(|(_, memory_type)| props.memory_heaps[memory_type.heap_index as usize].size >= size)
        .fold(0, |types, (index, _)| types | 1 << index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::{MemoryHeap, MemoryHeapFlags, MemoryType};

    const HEAP_BYTES: u64 = 1 << 20;
    const UNCACHED: MemoryPropertyFlags = MemoryPropertyFlags::from_raw(
        MemoryPropertyFlags::HOST_VISIBLE.as_raw() | MemoryPropertyFlags::HOST_COHERENT.as_raw(),
    );
    const CACHE_COHERENT: MemoryPropertyFlags = MemoryPropertyFlags::from_raw(
        UNCACHED.as_raw() | MemoryPropertyFlags::HOST_CACHED.as_raw(),
    );

    /// Memory types, each as its flags and heap index, over heaps of the given sizes.
    fn memory(
        types: &[(MemoryPropertyFlags, u32)],
        heaps: &[u64],
    ) -> PhysicalDeviceMemoryProperties {
        let mut props = PhysicalDeviceMemoryProperties {
            memory_type_count: types.len() as u32,
            memory_heap_count: heaps.len() as u32,
            ..Default::default()
        };
        for (slot, &(property_flags, heap_index)) in props.memory_types.iter_mut().zip(types) {
            *slot = MemoryType {
                property_flags,
                heap_index,
            };
        }
        for (slot, &size) in props.memory_heaps.iter_mut().zip(heaps) {
            *slot = MemoryHeap {
                size,
                flags: MemoryHeapFlags::empty(),
            };
        }
        props
    }

    #[test]
    fn a_range_as_large_as_the_largest_buffer_fits() {
        assert!(check_size(HEAP_BYTES, HEAP_BYTES).is_ok());
    }

    #[test]
    fn a_range_past_the_largest_buffer_is_refused() {
        assert!(check_size(HEAP_BYTES + 1, HEAP_BYTES).is_err());
    }

    #[test]
    fn a_cache_coherent_type_on_a_large_enough_heap_is_kept() {
        let props = memory(&[(CACHE_COHERENT, 0)], &[HEAP_BYTES]);
        assert_eq!(cache_coherent_types(&props, HEAP_BYTES), 0b1);
    }

    #[test]
    fn a_type_the_host_must_flush_is_left_out() {
        let flushed = MemoryPropertyFlags::HOST_VISIBLE | MemoryPropertyFlags::HOST_CACHED;
        let props = memory(&[(flushed, 0), (CACHE_COHERENT, 0)], &[HEAP_BYTES]);
        assert_eq!(cache_coherent_types(&props, HEAP_BYTES), 0b10);
    }

    #[test]
    fn a_type_past_the_host_caches_is_left_out() {
        let props = memory(&[(UNCACHED, 0), (CACHE_COHERENT, 0)], &[HEAP_BYTES]);
        assert_eq!(cache_coherent_types(&props, HEAP_BYTES), 0b10);
    }

    #[test]
    fn a_type_on_a_heap_smaller_than_the_range_is_left_out() {
        let props = memory(
            &[(CACHE_COHERENT, 0), (CACHE_COHERENT, 1)],
            &[HEAP_BYTES / 2, HEAP_BYTES],
        );
        assert_eq!(cache_coherent_types(&props, HEAP_BYTES), 0b10);
    }
}
