mod base;
pub(crate) mod wgsl;

#[cfg(feature = "spirv")]
pub mod vulkan;

// The same targets that read the Vulkan memory budget have ash and the Vulkan HAL.
#[cfg(vulkan_memory)]
pub(crate) mod vulkan_device;

#[cfg(vulkan_memory)]
mod vulkan_memory;

#[cfg(all(feature = "msl", target_os = "macos"))]
pub mod metal;

#[cfg(windows)]
pub mod dx12;

#[cfg(target_vendor = "apple")]
pub mod metal_card;

pub use base::*;
