//! The card and the kernel the crate's tests share, its unit tests included.

// Each test binary takes what it needs.
#![allow(dead_code)]

use cubecl_core as cubecl;
use cubecl_core::prelude::*;
use cubecl_environment::stream::StreamId;
use cubecl_ir::devices::{
    Codegen, card::CardReport, hip::HipDeviceReport, metal::MetalDeviceReport,
};
use cubecl_server::server::Handle;

/// An AMD card of `memory_bytes`.
pub fn hip_report(memory_bytes: u64) -> HipDeviceReport {
    HipDeviceReport {
        arch_name: "gfx1201".into(),
        name: "AMD Radeon".into(),
        memory_bytes,
        plane_lane_count: 32,
        multiprocessor_count: None,
        max_shared_memory_bytes: 64 << 10,
        max_cube_count: (65535, 65535, 65535),
        max_cube_unit_count: 1024,
        max_cube_dim: (1024, 1024, 1024),
        alignment_bytes: 256,
        integrated: false,
        host_memory_import: true,
        physical: None,
    }
}

/// The card of [`hip_report`].
pub fn hip_card(memory_bytes: u64) -> CardReport {
    CardReport::Hip {
        report: hip_report(memory_bytes),
        codegen: Codegen::Llvm,
    }
}

pub fn metal_report() -> MetalDeviceReport {
    MetalDeviceReport {
        name: "Apple M5".into(),
        supports_apple7: true,
        supports_apple10: true,
        supports_metal4: true,
        unified_memory: true,
        max_buffer_bytes: 8 << 30,
        recommended_max_working_set_bytes: 11 << 30,
        max_shared_memory_bytes: 32 << 10,
        max_cube_dim: (1024, 1024, 1024),
        core_count: None,
        physical: None,
    }
}

#[cube(launch)]
fn copy(input: &[f32], output: &mut [f32]) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS];
    }
}

/// Launches a copy of two elements of `input` into `output`.
pub fn launch_copy(client: &Client, input: &Handle, output: &Handle, cube_dim: CubeDim) {
    copy::launch(
        client,
        CubeCount::new_single(),
        cube_dim,
        unsafe { BufferArg::from_raw_parts(input.clone(), 2) },
        unsafe { BufferArg::from_raw_parts(output.clone(), 2) },
    );
}

/// A client of the same device whose work goes out on the stream `value`.
pub fn on_stream(client: &Client, value: u64) -> Client {
    let mut pinned = client.clone();
    // SAFETY: no kernel runs, so no work of one stream can race another's.
    unsafe { pinned.set_stream(StreamId { value }) };
    pinned
}
