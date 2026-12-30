//! Vulkan device creation shared by the WGSL and SPIR-V compilers.

use ash::vk;
use std::ffi::CStr;
use wgpu::{DeviceDescriptor, Features, hal};

use crate::WgpuInitError;

mod plane_size;
pub(crate) use plane_size::PlaneSizer;

// Match wgpu-hal's Adapter::open in both device creation and registration.
pub(super) const QUEUE_FAMILY: u32 = 0;

/// WGSL tiles are laid out for the widest plane too. Only open the device
/// ourselves if its compute pipelines can actually request that width.
pub(super) fn try_sized_wgsl_device(
    adapter: &wgpu::Adapter,
    descriptor: &DeviceDescriptor<'_>,
) -> Result<Option<(wgpu::Device, wgpu::Queue)>, WgpuInitError> {
    let features = descriptor.required_features;
    if !features.contains(Features::SUBGROUP) {
        return Ok(None);
    }
    // SAFETY: the adapter stays alive while we borrow its Vulkan handle.
    let Some(hal) = (unsafe { adapter.as_hal::<hal::api::Vulkan>() }) else {
        return Ok(None);
    };
    if hal.shared_instance().instance_api_version() < vk::API_VERSION_1_1 {
        return Ok(None);
    }
    // WGSL does not enable the native cooperative matrix extensions.
    let Some(sizer) = PlaneSizer::new(
        &hal,
        false,
        descriptor
            .required_limits
            .max_compute_invocations_per_workgroup,
    ) else {
        return Ok(None);
    };

    // Enable the same extensions and features as wgpu-hal's Adapter::open.
    let extensions = hal.required_device_extensions(features);
    let names: Vec<_> = extensions.iter().map(|name| name.as_ptr()).collect();
    let queues = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(QUEUE_FAMILY)
        .queue_priorities(&[1.0])];
    let info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queues)
        .enabled_extension_names(&names);
    let mut physical = hal.physical_device_features(&extensions, features);
    let info = physical.add_to_device_create(info);

    // SAFETY: the features and extensions above are exactly those wgpu requested
    // from this adapter, including subgroup size control for SUBGROUP.
    unsafe { create_device(adapter, &hal, descriptor, &extensions, &info, Some(sizer)).map(Some) }
}

/// Create the Vulkan device and hand ownership to wgpu.
///
/// # Safety
///
/// `hal` must belong to `adapter`. The create info must include wgpu's required
/// features, extensions and queue zero of `QUEUE_FAMILY`. A sizer requires the
/// subgroup size control feature to be enabled.
pub(super) unsafe fn create_device(
    adapter: &wgpu::Adapter,
    hal: &hal::vulkan::Adapter,
    descriptor: &DeviceDescriptor<'_>,
    extensions: &[&'static CStr],
    info: &vk::DeviceCreateInfo<'_>,
    sizer: Option<PlaneSizer>,
) -> Result<(wgpu::Device, wgpu::Queue), WgpuInitError> {
    // SAFETY: the caller provided a valid device request for this adapter.
    let raw = unsafe {
        hal.shared_instance()
            .raw_instance()
            .create_device(hal.raw_physical_device(), info, None)
    }
    .map_err(|err| WgpuInitError::RequestDevice {
        message: err.to_string(),
    })?;
    // SAFETY: the device is new and the caller enabled size control when requested.
    let raw = match sizer {
        Some(sizer) => unsafe { sizer.size(&raw) },
        None => raw,
    };
    // SAFETY: these are the features, limits and queue used to create the device.
    // With no drop callback the HAL takes ownership.
    let device = unsafe {
        hal.device_from_raw(
            raw,
            None,
            extensions,
            descriptor.required_features,
            &descriptor.required_limits,
            &descriptor.memory_hints,
            QUEUE_FAMILY,
            0,
        )
    }
    .map_err(|err| WgpuInitError::RequestDevice {
        message: err.to_string(),
    })?;
    // SAFETY: the device was opened on this adapter for this descriptor.
    unsafe { adapter.create_device_from_hal(device, descriptor) }.map_err(|err| {
        WgpuInitError::RequestDevice {
            message: err.to_string(),
        }
    })
}
