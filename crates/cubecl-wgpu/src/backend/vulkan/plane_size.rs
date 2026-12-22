use std::{collections::BTreeMap, sync::Mutex};

use ash::vk::{self, Handle};
use wgpu::hal::{self, vulkan};

/// PCI vendor id of Intel, whose matrix units run only at the narrowest plane.
const INTEL_VENDOR_ID: u32 = 0x8086;

/// The devices whose pipelines are created at one plane size, by raw handle.
///
/// Global because Vulkan calls [`create_compute_pipelines`] with nothing but the device's handle
/// to know it by. Keyed Usage.
static SIZED_DEVICES: Mutex<BTreeMap<u64, SizedDevice>> = Mutex::new(BTreeMap::new());

/// What a device's replaced commands need: the size they ask for and the driver's own commands.
#[derive(Clone, Copy)]
struct SizedDevice {
    pub plane_size: u32,
    pub create_compute_pipelines: vk::PFN_vkCreateComputePipelines,
    pub destroy_device: vk::PFN_vkDestroyDevice,
}

/// Creates every compute pipeline of a Vulkan device at one plane size.
///
/// A driver with a range of sizes picks one per pipeline, and wgpu has no way to ask for one. The
/// device handed to wgpu therefore carries a pipeline creation command that adds the request.
pub struct PlaneSizer {
    plane_size: u32,
}

impl PlaneSizer {
    /// The sizer of `adapter`'s devices, `None` where the size is already single or cannot be
    /// asked for.
    pub fn new(
        adapter: &vulkan::Adapter,
        has_cooperative_matrix: bool,
        max_units_per_cube: u32,
    ) -> Option<Self> {
        let mut control = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
        let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut control);
        let mut sizes = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut sizes);
        let instance = adapter.shared_instance().raw_instance();
        // SAFETY: the physical device is live, and an unknown structure is left as it is.
        unsafe {
            instance.get_physical_device_features2(adapter.raw_physical_device(), &mut features);
            instance
                .get_physical_device_properties2(adapter.raw_physical_device(), &mut properties);
        }
        let vendor_id = properties.properties.vendor_id;
        // Asking for the widest plane there would run its cooperative matrices at a width they
        // do not have.
        if vendor_id == INTEL_VENDOR_ID && has_cooperative_matrix {
            return None;
        }
        if control.subgroup_size_control == vk::FALSE {
            return None;
        }
        requested_plane_size(&sizes, max_units_per_cube).map(|plane_size| Self { plane_size })
    }

    /// `device` with its compute pipelines created at the size, until it is destroyed.
    ///
    /// # Safety
    ///
    /// `device` is live, was created with the `subgroupSizeControl` feature and is not sized yet.
    pub unsafe fn size(&self, device: &ash::Device) -> ash::Device {
        let mut commands = device.fp_v1_0().clone();
        let sized = SizedDevice {
            plane_size: self.plane_size,
            create_compute_pipelines: commands.create_compute_pipelines,
            destroy_device: commands.destroy_device,
        };
        SIZED_DEVICES
            .lock()
            .expect("the sized devices should not be poisoned")
            .insert(device.handle().as_raw(), sized);
        commands.create_compute_pipelines = create_compute_pipelines;
        commands.destroy_device = destroy_device;
        ash::Device::from_parts_1_3(
            device.handle(),
            commands,
            device.fp_v1_1().clone(),
            device.fp_v1_2().clone(),
            device.fp_v1_3().clone(),
        )
    }

    /// The one plane size `device` runs its kernels at, `None` where the driver picks it.
    pub fn plane_size(device: &wgpu::Device) -> Option<u32> {
        // SAFETY: the handle is only read.
        let device = unsafe { device.as_hal::<hal::api::Vulkan>() }?;
        sized_device(device.raw_device().handle()).map(|sized| sized.plane_size)
    }
}

/// The widest plane, the one a cube is laid out for, where a compute pipeline can ask for it and
/// the largest cube still fits the planes a cube may hold.
fn requested_plane_size(
    sizes: &vk::PhysicalDeviceSubgroupSizeControlProperties<'_>,
    max_units_per_cube: u32,
) -> Option<u32> {
    let plane_size = sizes.max_subgroup_size;
    let is_range = sizes.min_subgroup_size != plane_size;
    let in_compute = (sizes.required_subgroup_size_stages).contains(vk::ShaderStageFlags::COMPUTE);
    let max_units = plane_size.saturating_mul(sizes.max_compute_workgroup_subgroups);
    (is_range && in_compute && max_units >= max_units_per_cube).then_some(plane_size)
}

fn sized_device(device: vk::Device) -> Option<SizedDevice> {
    SIZED_DEVICES
        .lock()
        .expect("the sized devices should not be poisoned")
        .get(&device.as_raw())
        .copied()
}

/// `vkCreateComputePipelines` with the device's plane size required of every stage.
///
/// Full planes are not required: wgpu creates pipelines of its own whose workgroup is one unit,
/// and Vulkan refuses the flag on a workgroup that is no multiple of the size.
///
/// # Safety
///
/// The arguments are valid for `vkCreateComputePipelines`.
unsafe extern "system" fn create_compute_pipelines(
    device: vk::Device,
    cache: vk::PipelineCache,
    count: u32,
    infos: *const vk::ComputePipelineCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    pipelines: *mut vk::Pipeline,
) -> vk::Result {
    let Some(sized) = sized_device(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    // SAFETY: Vulkan requires `infos` to point to `count` infos.
    let mut infos = unsafe { core::slice::from_raw_parts(infos, count as usize) }.to_vec();
    let mut sizes = vec![
        vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(sized.plane_size);
        infos.len()
    ];
    for (info, size) in infos.iter_mut().zip(&mut sizes) {
        size.p_next = info.stage.p_next.cast_mut();
        info.stage.p_next = core::ptr::from_mut(size).cast();
        // wgpu lets the size vary, which Vulkan refuses beside a required one.
        info.stage.flags &= !vk::PipelineShaderStageCreateFlags::ALLOW_VARYING_SUBGROUP_SIZE;
    }
    // SAFETY: the caller's arguments, whose infos and the sizes they point to outlive the call.
    unsafe {
        (sized.create_compute_pipelines)(device, cache, count, infos.as_ptr(), allocator, pipelines)
    }
}

/// `vkDestroyDevice`, forgetting the device first: its handle may name another one afterwards.
///
/// # Safety
///
/// The arguments are valid for `vkDestroyDevice`.
unsafe extern "system" fn destroy_device(
    device: vk::Device,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let sized = SIZED_DEVICES
        .lock()
        .expect("the sized devices should not be poisoned")
        .remove(&device.as_raw());
    let Some(sized) = sized else {
        return;
    };
    // SAFETY: the caller's arguments, given to the driver's own command.
    unsafe { (sized.destroy_device)(device, allocator) }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAX_UNITS_PER_CUBE: u32 = 1024;

    fn rdna() -> vk::PhysicalDeviceSubgroupSizeControlProperties<'static> {
        vk::PhysicalDeviceSubgroupSizeControlProperties::default()
            .min_subgroup_size(32)
            .max_subgroup_size(64)
            .max_compute_workgroup_subgroups(u32::MAX)
            .required_subgroup_size_stages(vk::ShaderStageFlags::COMPUTE)
    }

    #[test]
    fn a_range_asks_for_its_widest_plane() {
        assert_eq!(requested_plane_size(&rdna(), MAX_UNITS_PER_CUBE), Some(64));
    }

    #[test]
    fn a_single_size_asks_for_nothing() {
        let sizes = rdna().min_subgroup_size(64);
        assert_eq!(requested_plane_size(&sizes, MAX_UNITS_PER_CUBE), None);
    }

    #[test]
    fn a_size_compute_cannot_require_is_not_asked_for() {
        let sizes = rdna().required_subgroup_size_stages(vk::ShaderStageFlags::FRAGMENT);
        assert_eq!(requested_plane_size(&sizes, MAX_UNITS_PER_CUBE), None);
    }

    #[test]
    fn a_size_the_largest_cube_does_not_fit_is_not_asked_for() {
        let sizes = rdna().max_compute_workgroup_subgroups(8);
        assert_eq!(requested_plane_size(&sizes, MAX_UNITS_PER_CUBE), None);
    }
}
