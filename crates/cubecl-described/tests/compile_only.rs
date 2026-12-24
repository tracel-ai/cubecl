//! A process mode covers the whole process, so this stays in a binary of its own.

#[path = "fixtures/cards.rs"]
mod cards;

use cards::{hip_report, launch_copy};
use cubecl_core::prelude::*;
use cubecl_described::{CardReport, DescribedRuntime};
use cubecl_environment::future::block_on;
use cubecl_ir::devices::Codegen;
use cubecl_server::{
    execution::{ProcessMode, ProcessModeOverride, StatisticsCollector},
    runtime::Runtime,
};

#[test]
fn a_compile_only_pass_larger_than_the_card_backs_no_buffer() {
    let report = CardReport::Hip {
        report: hip_report(1 << 30),
        codegen: Codegen::Llvm,
    };
    let device = DescribedRuntime::describe_with_free_bytes(report, 1 << 30)
        .expect("the report should describe a card");
    let collector = StatisticsCollector::new();
    let pass = ProcessModeOverride::new(ProcessMode::CompileOnly, &collector);
    let client = DescribedRuntime::client(&device);

    let held: Vec<_> = (0..8).map(|_| client.empty(200 << 20)).collect();
    for pair in held.windows(2) {
        launch_copy(&client, &pair[0], &pair[1], CubeDim::new_1d(2));
    }

    block_on(client.sync()).expect("a compile-only pass backs no buffer");
    assert_eq!(client.memory_available(), Some(1 << 30));
    drop((held, pass));
}
