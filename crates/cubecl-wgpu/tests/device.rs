//! Native device requests reject mismatched adapters without panicking.
#![cfg(all(
    not(target_family = "wasm"),
    any(feature = "spirv", all(feature = "msl", target_os = "macos"))
))]

#[cfg(feature = "spirv")]
use cubecl_core::{self as cubecl, prelude::*};
use cubecl_environment::future::block_on;
use cubecl_wgpu::{WgpuInitError, wgpu};

fn noop_adapter() -> wgpu::Adapter {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::NOOP;
    descriptor.backend_options.noop.enable = true;
    let instance = wgpu::Instance::new(descriptor);
    block_on(instance.request_adapter(&Default::default())).unwrap()
}

#[cfg(feature = "spirv")]
#[test]
fn vulkan_rejects_a_non_vulkan_adapter() {
    let result = block_on(cubecl_wgpu::vulkan::try_request_vulkan_device(
        &noop_adapter(),
    ));
    assert!(matches!(
        result,
        Err(WgpuInitError::InvalidConfiguration { .. })
    ));
}

#[cfg(all(feature = "msl", target_os = "macos"))]
#[test]
fn metal_rejects_a_non_metal_adapter() {
    let result = block_on(cubecl_wgpu::metal::try_request_metal_device(&noop_adapter()));
    assert!(matches!(
        result,
        Err(WgpuInitError::InvalidConfiguration { .. })
    ));
}

/// Metal reports no GPU core count, so the runtime reads the one the driver states. On Apple
/// silicon it is there, and it is a count a GPU has: a grid sized against a made-up one is wrong
/// everywhere, and silently.
#[cfg(all(feature = "msl", target_os = "macos", target_arch = "aarch64"))]
#[test]
fn a_mac_gpu_reports_its_cores() {
    use cubecl_server::runtime::Runtime;

    let client = <cubecl_wgpu::WgpuRuntime>::client(&Default::default());
    let cores = client.properties().hardware.num_streaming_multiprocessors;
    let cores = cores.expect("an Apple silicon GPU states its core count");
    assert!(
        (1..=1024).contains(&cores),
        "{cores} is not a core count any GPU has"
    );
}

/// A card's description states the capacity a client on it reports, read without opening a
/// device, so a listing can say what fits on a card before anything runs there.
#[cfg(feature = "spirv")]
#[test]
fn a_vulkan_card_describes_the_capacity_its_client_reports() {
    use cubecl_common::device::Device;
    use cubecl_server::runtime::Runtime;
    use cubecl_wgpu::{WgpuBackend, WgpuDevice, WgpuRuntime};

    for id in <WgpuRuntime>::enumerate_all_devices() {
        let device = WgpuDevice::from_id(id).on(WgpuBackend::Vulkan);
        let described = <WgpuRuntime>::description(&device).and_then(|card| card.max_memory);
        let reported = <WgpuRuntime>::client(&device)
            .properties()
            .memory
            .max_memory();

        assert_eq!(described, reported);
    }
}

/// Writes, for each unit, its plane's size, the units active in it and whether they share a row.
#[cfg(feature = "spirv")]
#[cube(launch)]
fn plane_shapes(output: &mut [u32]) {
    let at = ABSOLUTE_POS * 3;
    output[at] = PLANE_DIM;
    output[at + 1] = plane_sum(1u32);
    output[at + 2] = u32::cast_from(plane_min(UNIT_POS_Y) == plane_max(UNIT_POS_Y));
}

/// A device that reports one plane size runs its kernels at it, each row of a cube that wide one
/// full plane, also where the driver has a range to pick from.
#[cfg(feature = "spirv")]
#[test]
fn a_vulkan_device_runs_the_plane_size_it_reports() {
    use cubecl_core::ir::features::Plane;
    use cubecl_server::runtime::Runtime;
    use cubecl_wgpu::{WgpuBackend, WgpuDevice, WgpuRuntime};

    let client = <WgpuRuntime>::client(&WgpuDevice::default().on(WgpuBackend::Vulkan));
    let hardware = &client.properties().hardware;
    let plane_size = hardware.plane_size_max;
    if !client.features().plane.contains(Plane::Ops) || hardware.plane_size_min != plane_size {
        return;
    }
    let units = 4 * plane_size as usize;
    let output = client.empty(units * 3 * size_of::<u32>());
    plane_shapes::launch(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_2d(plane_size, 4),
        // SAFETY: the buffer holds three elements for each of the `units` units.
        unsafe { BufferArg::from_raw_parts(output.clone(), units * 3) },
    );

    let actual = client.read_one_unchecked(output);
    assert_eq!(
        u32::from_bytes(&actual),
        [plane_size, plane_size, 1].repeat(units)
    );
}
