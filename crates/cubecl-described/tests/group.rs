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
    server::{Collective, DeviceTransport, PeerAccess, ReduceOperation, TransportProvider},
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

/// Every ordered pair of two of `card_count` cards.
fn pairs(card_count: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..card_count)
        .flat_map(move |from| (0..card_count).map(move |to| (from, to)))
        .filter(|(from, to)| from != to)
}

#[cube(launch)]
fn copy_from_peer(input: &Peer<[f32]>, output: &mut [f32]) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS];
    }
}

/// The clients of `card_count` equal cards of 1 GiB, linked by a transport and by peer access.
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
        peer_access: pairs(card_count)
            .map(|pair| (pair, PeerAccess::MemoryAndAtomics))
            .collect(),
    })
    .expect("the reports should describe cards");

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

#[test]
fn a_kernel_binds_the_buffer_a_peer_shared() {
    let cards = group(2);
    let shared = cards[0]
        .share_with_peers(&cards[0].empty(8))
        .expect("the card shares its memory");
    let output = cards[1].empty(8);

    copy_from_peer::launch(
        &cards[1],
        CubeCount::new_single(),
        CubeDim::new_1d(2),
        unsafe { PeerArg::from_raw_parts(&shared, 2) },
        unsafe { BufferArg::from_raw_parts(output, 2) },
    );

    block_on(cards[1].sync()).expect("the launch should be accepted");
}
