//! The execution observer is process wide, so the tests that install one have a binary to
//! themselves.

use cubecl_core as cubecl;
use cubecl_core::prelude::*;
use cubecl_described::{CardDescription, CardGroup, CardReport, DescribedRuntime};
use cubecl_environment::future::block_on;
use cubecl_ir::{
    ElemType, FloatKind,
    devices::{Codegen, hip::HipDeviceReport},
};
use cubecl_server::{
    client::{Client, ClientGroup, MemberBuffers},
    logging::{
        CollectivePath, Communication, Execution, ExecutionKind, ExecutionObservation,
        ExecutionObserver, TransferRoute,
    },
    memory_management::MemoryScope,
    runtime::Runtime,
    server::{Collective, DeviceTransport, ReduceOperation, TransportProvider},
};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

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
    let card = CardDescription::from(CardReport::Hip {
        report,
        codegen: Codegen::Llvm,
    });
    let mut group = CardGroup::from(vec![card; card_count]);
    group.transport = Some(DeviceTransport {
        provider: TransportProvider::Rccl,
        reduces: [ElemType::Float(FloatKind::F32)].into(),
    });
    let devices =
        DescribedRuntime::describe_group(group).expect("the reports should describe cards");

    devices.iter().map(DescribedRuntime::client).collect()
}

/// Held while a test observes: there is one observer in a process.
static OBSERVING: Mutex<()> = Mutex::new(());

fn observing() -> MutexGuard<'static, ()> {
    OBSERVING.lock().unwrap_or_else(PoisonError::into_inner)
}

#[test]
fn a_buffer_hops_across_a_group_and_each_hop_is_counted() {
    let _alone = observing();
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

#[test]
fn a_group_all_reduce_is_counted_once_over_its_members_and_waits_for_no_value() {
    let _alone = observing();
    let cards = group(3);
    let members: Vec<_> = cards
        .iter()
        .map(|card| MemberBuffers {
            src: card.empty(1 << 20),
            dst: card.empty(1 << 20),
        })
        .collect();
    let observer = Arc::new(Communications::default());
    let watching = ExecutionObservation::new(observer.clone());

    let clients = ClientGroup::new(cards.clone()).expect("the cards share a transport");
    clients.all_reduce(
        members,
        ElemType::Float(FloatKind::F32),
        ReduceOperation::Sum,
    );
    for card in &cards {
        card.sync_collective();
        block_on(card.sync()).expect("every part was accepted");
    }
    drop(watching);

    let counted = Communication::Collective {
        operation: Collective::AllReduce,
        members: cards.iter().map(Client::service_id).collect(),
        bytes: 1 << 20,
        path: CollectivePath::Native(TransportProvider::Rccl),
    };
    assert_eq!(
        *observer.0.lock().expect("no observation panics"),
        [counted]
    );
}
