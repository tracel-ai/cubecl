//! What a Vulkan device has left for storage buffers, read through the handles wgpu holds.

use ash::vk;
use wgpu::{BufferUsages, BufferUses, hal};

/// The memory type a storage buffer is bound to and whether it is a unified one: the first
/// type `memory_type_bits` allows whose flags hold `DEVICE_LOCAL`, or, when `unified` is asked
/// on an integrated GPU, the first one host visible and coherent as well, as
/// `create_storage_buffer` picks it there, where host memory is the device's.
pub fn storage_memory_type(
    instance: &ash::Instance,
    phys_device: vk::PhysicalDevice,
    memory_type_bits: u32,
    unified: bool,
) -> Option<(usize, bool)> {
    // SAFETY: queries on a physical device wgpu holds open, answered by value.
    let (memory, properties) = unsafe {
        (
            instance.get_physical_device_memory_properties(phys_device),
            instance.get_physical_device_properties(phys_device),
        )
    };
    let find = |flags: vk::MemoryPropertyFlags| {
        memory
            .memory_types_as_slice()
            .iter()
            .enumerate()
            .filter(|(index, _)| memory_type_bits & (1 << *index) != 0)
            .find(|(_, memory_type)| memory_type.property_flags.contains(flags))
            .map(|(index, _)| index)
    };
    // On a discrete GPU, host-visible memory is the BAR window, often only 256 MiB.
    let integrated = unified && properties.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU;
    let unified = integrated
        .then(|| {
            find(
                vk::MemoryPropertyFlags::DEVICE_LOCAL
                    | vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
        })
        .flatten()
        .map(|index| (index, true));
    unified.or_else(|| find(vk::MemoryPropertyFlags::DEVICE_LOCAL).map(|index| (index, false)))
}

/// The heap a storage buffer of `usage` is bound to, when the driver reports its budget through
/// the `VK_EXT_memory_budget` wgpu enables where the driver offers it. `vk_storage` says whether
/// `create_storage_buffer` or wgpu's allocator binds the buffer; the heap is the one that
/// allocator picks. `None` on another backend, without the extension or before Vulkan 1.1.
///
/// Read once per storage: a probe buffer, bound to no memory, asks the driver which memory types
/// such a buffer may take.
pub fn storage_heap(device: &wgpu::Device, usage: BufferUsages, vk_storage: bool) -> Option<u32> {
    // SAFETY: the handles are used only for the calls below, while `device` keeps them alive.
    let hal = unsafe { device.as_hal::<hal::api::Vulkan>() }?;
    let instance = hal.shared_instance();
    // wgpu's instance only carries the core `get_physical_device_memory_properties2`, which
    // needs 1.1.
    if instance.instance_api_version() < vk::API_VERSION_1_1
        || !hal
            .enabled_device_extensions()
            .contains(&ash::ext::memory_budget::NAME)
    {
        return None;
    }
    let instance = instance.raw_instance();
    let phys_device = hal.raw_physical_device();
    let mut flags = hal::vulkan::conv::map_buffer_usage(map_buffer_usage(usage));
    if vk_storage {
        flags |= vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    }
    let info = vk::BufferCreateInfo::default()
        .size(1)
        .usage(flags)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // SAFETY: a buffer bound to no memory, destroyed once its requirements are read. Creating
    // and destroying a buffer needs no external synchronization on the device.
    let memory_type_bits = unsafe {
        let raw = hal.raw_device();
        let probe = raw.create_buffer(&info, None).ok()?;
        let requirements = raw.get_buffer_memory_requirements(probe);
        raw.destroy_buffer(probe, None);
        requirements.memory_type_bits
    };
    // SAFETY: a query on a physical device wgpu holds open, answered by value.
    let memory = unsafe { instance.get_physical_device_memory_properties(phys_device) };
    let memory_type_bits = match vk_storage {
        true => memory_type_bits,
        false => memory_type_bits & wgpu_memory_types(&memory),
    };
    let (memory_type, _) =
        storage_memory_type(instance, phys_device, memory_type_bits, vk_storage)?;
    Some(memory.memory_types[memory_type].heap_index)
}

/// What the driver's budget leaves on `heap`, as [`storage_heap`] found it on `device`.
pub fn heap_available(device: &wgpu::Device, heap: u32) -> Option<u64> {
    // SAFETY: the handles are used only for the query below, while `device` keeps them alive.
    let hal = unsafe { device.as_hal::<hal::api::Vulkan>() }?;
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut properties = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
    // SAFETY: a Vulkan 1.1 query, which `storage_heap` checked the instance offers, into
    // structures this function owns.
    unsafe {
        hal.shared_instance()
            .raw_instance()
            .get_physical_device_memory_properties2(hal.raw_physical_device(), &mut properties)
    };
    let heap = heap as usize;
    Some(budget.heap_budget[heap].saturating_sub(budget.heap_usage[heap]))
}

/// The memory types wgpu's allocator may bind a buffer to: those whose flags are all ones it
/// knows, as wgpu-hal masks them.
fn wgpu_memory_types(memory: &vk::PhysicalDeviceMemoryProperties) -> u32 {
    let known = vk::MemoryPropertyFlags::DEVICE_LOCAL
        | vk::MemoryPropertyFlags::HOST_VISIBLE
        | vk::MemoryPropertyFlags::HOST_COHERENT
        | vk::MemoryPropertyFlags::HOST_CACHED
        | vk::MemoryPropertyFlags::LAZILY_ALLOCATED;
    memory
        .memory_types_as_slice()
        .iter()
        .enumerate()
        .filter(|(_, memory_type)| known.contains(memory_type.property_flags))
        .fold(0, |bits, (index, _)| bits | (1 << index))
}

pub fn map_buffer_usage(usage: BufferUsages) -> BufferUses {
    let mut u = BufferUses::empty();
    u.set(BufferUses::MAP_READ, usage.contains(BufferUsages::MAP_READ));
    u.set(
        BufferUses::MAP_WRITE,
        usage.contains(BufferUsages::MAP_WRITE),
    );
    u.set(BufferUses::COPY_SRC, usage.contains(BufferUsages::COPY_SRC));
    u.set(BufferUses::COPY_DST, usage.contains(BufferUsages::COPY_DST));
    u.set(BufferUses::INDEX, usage.contains(BufferUsages::INDEX));
    u.set(BufferUses::VERTEX, usage.contains(BufferUsages::VERTEX));
    u.set(BufferUses::UNIFORM, usage.contains(BufferUsages::UNIFORM));
    u.set(
        BufferUses::STORAGE_READ_ONLY | BufferUses::STORAGE_READ_WRITE,
        usage.contains(BufferUsages::STORAGE),
    );
    u.set(BufferUses::INDIRECT, usage.contains(BufferUsages::INDIRECT));
    u.set(
        BufferUses::QUERY_RESOLVE,
        usage.contains(BufferUsages::QUERY_RESOLVE),
    );
    u.set(
        BufferUses::BOTTOM_LEVEL_ACCELERATION_STRUCTURE_INPUT,
        usage.contains(BufferUsages::BLAS_INPUT),
    );
    u.set(
        BufferUses::TOP_LEVEL_ACCELERATION_STRUCTURE_INPUT,
        usage.contains(BufferUsages::TLAS_INPUT),
    );
    u
}
