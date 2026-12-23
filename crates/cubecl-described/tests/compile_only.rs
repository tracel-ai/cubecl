//! A process mode covers the whole process, so this stays in a binary of its own.

use cubecl_core as cubecl;
use cubecl_core::prelude::*;
use cubecl_described::{CardReport, DescribedRuntime};
use cubecl_environment::future::block_on;
use cubecl_ir::devices::{Codegen, hip::HipDeviceReport};
use cubecl_server::{
    execution::{ProcessMode, ProcessModeOverride, StatisticsCollector},
    runtime::Runtime,
};

#[cube(launch)]
fn copy(input: &[f32], output: &mut [f32]) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS];
    }
}

#[test]
fn a_compile_only_pass_larger_than_the_card_backs_no_buffer() {
    let report = HipDeviceReport {
        arch_name: "gfx1201".into(),
        name: "AMD Radeon".into(),
        memory_bytes: 1 << 30,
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
    };
    let report = CardReport::Hip {
        report,
        codegen: Codegen::Llvm,
    };
    let device = DescribedRuntime::describe_with_free_bytes(report, 1 << 30)
        .expect("the report should describe a card");
    let collector = StatisticsCollector::new();
    let pass = ProcessModeOverride::new(ProcessMode::CompileOnly, &collector);
    let client = DescribedRuntime::client(&device);

    let held: Vec<_> = (0..8).map(|_| client.empty(200 << 20)).collect();
    for pair in held.windows(2) {
        copy::launch(
            &client,
            CubeCount::new_single(),
            CubeDim::new_1d(2),
            unsafe { BufferArg::from_raw_parts(pair[0].clone(), 2) },
            unsafe { BufferArg::from_raw_parts(pair[1].clone(), 2) },
        );
    }

    block_on(client.sync()).expect("a compile-only pass backs no buffer");
    assert_eq!(client.memory_available(), Some(1 << 30));
    drop((held, pass));
}
