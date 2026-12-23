//! The execution observer is process wide, so the tests that install one have a binary to
//! themselves.

use cubecl_described::{CardDescription, CardGroup, CardReport, DescribedRuntime};
use cubecl_environment::future::block_on;
use cubecl_ir::{
    ElemType, FloatKind,
    devices::{Codegen, hip::HipDeviceReport},
};
use cubecl_server::{
    client::Client,
    logging::{
        Communication, Execution, ExecutionKind, ExecutionObservation, ExecutionObserver,
        TransferRoute,
    },
    memory_management::MemoryScope,
    runtime::Runtime,
    server::{DeviceTransport, TransportProvider},
};
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct Communications(Mutex<Vec<Communication>>);

impl ExecutionObserver for Communications {
    fn observe(&self, execution: &Execution) {
        let communication = match &execution.kind {
            ExecutionKind::Communication(communication) => Some(communication.clone()),
            _ => None,
        };
        let mut seen = self.0.lock().expect("no observation panics");
        seen.extend(communication);
    }
}

/// The clients of `card_count` equal cards of 1 GiB, linked by a transport.
fn group(card_count: usize) -> Vec<Client> {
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
    let card = CardDescription {
        report: CardReport::Hip {
            report,
            codegen: Codegen::Llvm,
        },
        free_bytes: None,
        throughputs: Vec::new(),
    };
    let devices = DescribedRuntime::describe_group(CardGroup {
        cards: vec![card; card_count],
        transport: Some(DeviceTransport {
            provider: TransportProvider::Rccl,
            reduces: [ElemType::Float(FloatKind::F32)].into(),
        }),
    })
    .expect("the reports should describe cards");

    devices.iter().map(DescribedRuntime::client).collect()
}

#[test]
fn a_buffer_hops_across_a_group_and_each_hop_is_counted() {
    let mut cards = group(3);
    let observer = Arc::new(Communications::default());
    let watching = ExecutionObservation::new(observer.clone());

    let buffer = cards[0].empty(1 << 20);
    let second = cards[1].clone();
    let third = cards[2].clone();
    let moved = cards[0].to_client(buffer, &second);
    let moved = cards[1].to_client(moved, &third);
    block_on(third.sync()).expect("the card holds what it received");
    drop(watching);

    let hop = |from: &Client, to: &Client| Communication::Transfer {
        from: from.service_id(),
        to: to.service_id(),
        bytes: 1 << 20,
        route: TransferRoute::Device,
    };
    assert_eq!(
        *observer.0.lock().expect("no observation panics"),
        [hop(&cards[0], &second), hop(&second, &third)]
    );
    let held = third
        .memory_report(MemoryScope::Device)
        .usage()
        .in_use_bytes;
    assert!(held >= 1 << 20);
    drop(moved);
}
