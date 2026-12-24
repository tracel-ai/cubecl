#[path = "fixtures/cards.rs"]
mod cards;

use cards::{hip_report, launch_copy, on_stream};
use cubecl_common::bytes::Bytes;
use cubecl_core::prelude::*;
use cubecl_described::{CardReport, DescribedRuntime};
use cubecl_environment::future::block_on;
use cubecl_ir::{
    ElemType, FloatKind,
    devices::{Codegen, metal::MetalDeviceReport},
};
use cubecl_server::{
    device::DescribedDevice,
    memory_management::{MemoryScope, StreamMemoryReport},
    runtime::{DeviceKind, Runtime},
    server::Handle,
    storage::{HOST_MEMORY_ALIGNMENT_BYTES, HostRange},
    throughput::{ThroughputError, ThroughputKey, ThroughputValue},
    tune::{LocalTuner, Tunable, TunableSet, TuneGroup},
};
use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

fn card(memory_bytes: u64) -> DescribedDevice {
    let report = CardReport::Hip {
        report: hip_report(memory_bytes),
        codegen: Codegen::Llvm,
    };
    DescribedRuntime::describe(report).expect("the report should describe a card")
}

fn in_use_bytes(client: &Client) -> u64 {
    client
        .memory_report(MemoryScope::Device)
        .usage()
        .in_use_bytes
}

fn reserved_bytes(client: &Client) -> u64 {
    client
        .memory_report(MemoryScope::Device)
        .usage()
        .reserved_bytes
}

fn stream_report(client: &Client) -> StreamMemoryReport {
    client
        .memory_report(MemoryScope::CurrentStream)
        .streams
        .remove(0)
}

#[test]
fn equal_cards_are_distinct_devices() {
    let first = card(1 << 30);
    let second = card(1 << 30);

    assert_ne!(first, second);
    assert_ne!(
        DescribedRuntime::client(&first).name(),
        DescribedRuntime::client(&second).name()
    );
}

#[test]
fn a_described_card_is_never_enumerated() {
    card(1 << 30);

    assert!(DescribedRuntime::enumerate_all_devices().is_empty());
    assert!(!DescribedRuntime::is_available());
}

#[test]
fn a_described_card_has_the_properties_of_its_report() {
    let client = DescribedRuntime::client(&card(16 << 30));

    let expected = hip_report(16 << 30)
        .device_properties(Codegen::Llvm)
        .expect("the report should describe a card");
    assert_eq!(client.properties(), &expected);
}

#[test]
fn a_hundred_gigabytes_are_counted_with_none_allocated() {
    let client = DescribedRuntime::client(&card(128 << 30));

    let held: Vec<_> = (0..4).map(|_| client.empty(25_000_000_000)).collect();

    block_on(client.sync()).expect("the card should hold them");
    assert!(in_use_bytes(&client) >= 100_000_000_000);
    drop(held);
}

#[test]
fn a_tune_takes_the_first_planned_candidate_and_runs_no_other() {
    let client = DescribedRuntime::client(&card(1 << 30));
    let tuner = LocalTuner::<String, u8>::new("described-untimed-order");
    let first_runs = Arc::new(AtomicUsize::new(0));
    let second_runs = Arc::new(AtomicUsize::new(0));
    let (first, second) = (first_runs.clone(), second_runs.clone());
    let group = TuneGroup::<String>::new("ordered", |_| 1);

    let set = tuner.init(&0, move || {
        let (first, second) = (first.clone(), second.clone());
        TunableSet::new(|_: &()| "key".to_string(), |_: &String, _: &()| {})
            .with(
                Tunable::new("planned-second", move |_: ()| {
                    second.fetch_add(1, Ordering::Relaxed);
                    Ok::<(), String>(())
                })
                .group(&group, |_| 0),
            )
            .with(
                Tunable::new("planned-first", move |_: ()| {
                    first.fetch_add(1, Ordering::Relaxed);
                    Ok::<(), String>(())
                })
                .group(&group, |_| 1),
            )
    });
    tuner.execute(&0, &client, set, ());

    assert_eq!(first_runs.load(Ordering::Relaxed), 1);
    assert_eq!(second_runs.load(Ordering::Relaxed), 0);
}

#[test]
fn memory_held_on_one_card_is_not_counted_on_another() {
    let holding = DescribedRuntime::client(&card(1 << 30));
    let other = DescribedRuntime::client(&card(1 << 30));

    let held = holding.empty(1 << 20);

    assert!(in_use_bytes(&holding) >= 1 << 20);
    assert_eq!(in_use_bytes(&other), 0);
    drop(held);
}

#[test]
fn a_released_card_starts_empty() {
    let device = card(1 << 30);
    let held = {
        let client = DescribedRuntime::client(&device);
        client.empty(1 << 20)
    };

    DescribedRuntime::release(&device).expect("the runner should reach the release");

    assert_eq!(reserved_bytes(&DescribedRuntime::client(&device)), 0);
    drop(held);
}

#[test]
fn a_cleanup_moves_live_buffers_off_outdated_pages() {
    let client = DescribedRuntime::client(&card(1 << 30));
    let small = client.empty(512 << 10);
    let large = client.empty(100 << 20);
    let spread_over_two_pages = reserved_bytes(&client);

    client.memory_cleanup().expect("nothing records a graph");

    assert!(reserved_bytes(&client) < spread_over_two_pages);
    drop((small, large));
}

#[test]
fn a_stream_keeps_its_allocation_mode_and_free_memory_to_itself() {
    let client = DescribedRuntime::client(&card(1 << 30));
    let (first, second) = (on_stream(&client, 1), on_stream(&client, 2));
    drop(first.empty(1 << 20));
    let freed_by_first = stream_report(&first).usage().reserved_bytes;

    let held = first.memory_persistent_allocation((), |_| second.empty(1 << 20));

    let report = stream_report(&second);
    assert_eq!(report.pools.persistent.usage.allocation_count, 0);
    assert!(report.usage().reserved_bytes >= 1 << 20);
    assert_eq!(stream_report(&first).usage().reserved_bytes, freed_by_first);
    drop(held);
}

#[test]
fn a_cleanup_gives_back_the_pages_of_every_stream() {
    let client = DescribedRuntime::client(&card(1 << 30));
    let (first, second) = (on_stream(&client, 1), on_stream(&client, 2));
    drop(first.empty(1 << 20));
    drop(second.empty(1 << 20));

    client.memory_cleanup().expect("nothing records a graph");

    assert_eq!(reserved_bytes(&client), 0);
}

#[test]
fn a_metal_device_report_counts_another_stream() {
    let report = MetalDeviceReport {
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
    };
    let device = DescribedRuntime::describe(CardReport::Metal { report })
        .expect("the report should describe a card");
    let client = DescribedRuntime::client(&device);
    let (holding, asking) = (on_stream(&client, 1), on_stream(&client, 2));

    let held = holding.empty(1 << 20);

    assert!(in_use_bytes(&asking) >= 1 << 20);
    drop(held);
}

#[test]
fn memory_freed_on_a_stream_serves_its_next_allocation() {
    let client = DescribedRuntime::client(&card(1 << 30));
    drop(client.empty(1 << 20));
    let reserved_once = reserved_bytes(&client);

    let again = client.empty(1 << 20);

    assert_eq!(reserved_bytes(&client), reserved_once);
    drop(again);
}

#[test]
fn an_allocation_is_retried_once_free_pages_are_given_back() {
    let client = DescribedRuntime::client(&card(1 << 30));
    let parked: Vec<Handle> = client
        .memory_persistent_allocation((), |_| (0..4).map(|_| client.empty(200 << 20)).collect());
    drop(parked);

    let held: Vec<_> = (0..2).map(|_| client.empty(150 << 20)).collect();

    block_on(client.sync()).expect("the card should hold them once the freed pages are back");
    assert!(in_use_bytes(&client) >= 300 << 20);
    drop(held);
}

#[test]
fn imported_host_memory_is_read_and_takes_none_of_the_card() {
    let client = DescribedRuntime::client(&card(1 << 30));
    let chunk = HOST_MEMORY_ALIGNMENT_BYTES;
    let host = Arc::new(Bytes::zeroed_aligned(chunk, chunk).expect("the host should hold it"));
    let range = HostRange::new(host, 0..chunk as u64).expect("the range is whole and aligned");

    let imported = client
        .import_host_memory(range)
        .expect("the card imports host memory");

    assert_eq!(in_use_bytes(&client), 0);
    let output = client.empty(8);
    launch_copy(&client, &imported, &output, CubeDim::new_1d(2));
    block_on(client.sync()).expect("a kernel may read imported memory");
}

#[test]
fn a_launch_counts_its_info_on_the_card() {
    let client = DescribedRuntime::client(&card(1 << 30));
    let input = client.empty(8);
    let output = client.empty(8);
    let buffers_only = reserved_bytes(&client);

    launch_copy(&client, &input, &output, CubeDim::new_1d(2));

    assert!(reserved_bytes(&client) > buffers_only);
}

/// Copies `input` through a temporary dropped before the output is allocated.
fn copy_through_a_temporary(client: &Client, input: &Handle) -> Handle {
    let temporary = client.empty(100 << 20);
    launch_copy(client, input, &temporary, CubeDim::new_1d(2));
    drop(temporary);
    let output = client.empty(100 << 20);
    launch_copy(client, input, &output, CubeDim::new_1d(2));
    output
}

#[test]
fn a_graph_holds_its_working_set_until_it_is_dropped() {
    let client = DescribedRuntime::client(&card(1 << 30));
    let input = client.empty(100 << 20);
    let (graph, output) = client
        .capture(|| copy_through_a_temporary(&client, &input))
        .expect("a described card records a graph");
    // SAFETY: no kernel runs, so the replay touches no buffer.
    unsafe { graph.replay() }.expect("a replay runs nothing");
    drop((input, output));

    client.memory_cleanup().expect("nothing records a graph");
    let held_by_the_graph = reserved_bytes(&client);
    drop(graph);
    client.memory_cleanup().expect("nothing records a graph");

    assert!(held_by_the_graph >= 100 << 20);
    assert_eq!(reserved_bytes(&client), 0);
}

#[test]
fn a_graph_output_is_placed_apart_from_its_temporaries() {
    let eager = DescribedRuntime::client(&card(1 << 30));
    let input = eager.empty(100 << 20);
    let output = copy_through_a_temporary(&eager, &input);
    let captured = DescribedRuntime::client(&card(1 << 30));
    let captured_input = captured.empty(100 << 20);

    let (graph, captured_output) = captured
        .capture(|| copy_through_a_temporary(&captured, &captured_input))
        .expect("a described card records a graph");

    assert!(reserved_bytes(&captured) >= reserved_bytes(&eager) + (100 << 20));
    drop((graph, output, captured_output));
}

#[test]
fn a_described_card_is_described_from_its_report() {
    let device = card(1 << 30);

    let description = DescribedRuntime::description(&device).expect("the card is described");

    assert_eq!(description.name, "AMD Radeon");
    assert_eq!(description.kind, DeviceKind::Discrete);
    assert_eq!(description.max_memory, Some(1 << 30));
}

#[test]
fn a_hip_card_answers_its_available_memory_only_when_told_what_is_free() {
    let silent = DescribedRuntime::client(&card(1 << 30));
    let report = CardReport::Hip {
        report: hip_report(1 << 30),
        codegen: Codegen::Llvm,
    };
    let device = DescribedRuntime::describe_with_free_bytes(report, 1 << 30)
        .expect("the report should describe a card");
    let told = DescribedRuntime::client(&device);

    let held = told.empty(1 << 20);

    assert_eq!(silent.memory_available(), None);
    let available = told.memory_available().expect("the free figure was given");
    assert!(available <= (1 << 30) - (1 << 20));
    drop(held);
}

#[test]
fn a_card_described_with_free_memory_has_no_more_available() {
    let device = DescribedRuntime::describe_with_free_bytes(
        CardReport::Hip {
            report: hip_report(1 << 30),
            codegen: Codegen::Llvm,
        },
        1 << 29,
    )
    .expect("the report should describe a card");

    let client = DescribedRuntime::client(&device);

    assert_eq!(client.memory_available(), Some(1 << 29));
}

#[test]
fn a_buffer_shared_by_two_streams_is_counted_the_same_every_run() {
    let reserved: HashSet<u64> = (0..50)
        .map(|_| {
            let client = DescribedRuntime::client(&card(1 << 30));
            let (first, second) = (on_stream(&client, 1), on_stream(&client, 2));
            let shared = first.empty(100 << 20);
            let output = second.empty(8);
            launch_copy(&second, &shared, &output, CubeDim::new_1d(2));
            drop(shared);
            let again = first.empty(100 << 20);
            let reserved = reserved_bytes(&first);
            drop((again, output));
            reserved
        })
        .collect();

    assert_eq!(reserved.len(), 1, "{reserved:?}");
}

#[test]
fn a_graph_holds_what_it_writes_until_it_is_dropped() {
    let client = DescribedRuntime::client(&card(1 << 30));
    let target = client.empty(100 << 20);
    let (graph, ()) = client
        .capture(|| client.write(&target, Bytes::from_bytes_vec(vec![0; 4])))
        .expect("a described card records a write");
    drop(target);

    client.memory_cleanup().expect("nothing records a graph");
    let held_by_the_graph = reserved_bytes(&client);
    drop(graph);
    client.memory_cleanup().expect("nothing records a graph");

    assert!(held_by_the_graph >= 100 << 20);
    assert_eq!(reserved_bytes(&client), 0);
}

#[test]
fn the_memory_peak_holds_what_no_report_saw() {
    const TEMPORARY_BYTES: u64 = 128 << 20;
    let client = DescribedRuntime::client(&card(1 << 30));
    let other = on_stream(&client, 1);
    let (input, output) = (client.empty(8), client.empty(8));
    launch_copy(&client, &input, &output, CubeDim::new_1d(2));
    let before = reserved_bytes(&client);
    client.take_memory_peak_bytes();

    let temporaries = [&client, &other].map(|client| client.empty(TEMPORARY_BYTES as usize));
    // A buffer dropped before the server allocates the next one would lend it its memory.
    client.flush().expect("nothing was refused");
    drop(temporaries);
    client.memory_cleanup().expect("nothing records a graph");
    launch_copy(&client, &input, &output, CubeDim::new_1d(2));
    let after = reserved_bytes(&client);

    let peak = client.take_memory_peak_bytes().expect("a described card");
    assert!(peak >= before + 2 * TEMPORARY_BYTES, "{before} then {peak}");
    assert!(after < before + TEMPORARY_BYTES, "{before} then {after}");
    let next = client.take_memory_peak_bytes().expect("a described card");
    assert!(next < peak, "{next} after {peak}");
}

fn compute_key(dtype: FloatKind) -> ThroughputKey {
    let elem = ElemType::Float(dtype);
    ThroughputKey::compute(None, elem, elem)
}

/// A card told that it does `ops_count` of each type's arithmetic in a pass.
fn card_with_speeds(speeds: &[(FloatKind, usize)]) -> Client {
    let report = CardReport::Hip {
        report: hip_report(1 << 30),
        codegen: Codegen::Llvm,
    };
    let throughputs = speeds.iter().map(|&(dtype, ops_count)| {
        let value = ThroughputValue {
            ops_count,
            ..ThroughputValue::ZERO
        };
        (compute_key(dtype), value)
    });
    let device = DescribedRuntime::describe_with_throughputs(report, None, throughputs)
        .expect("the report should describe a card");
    DescribedRuntime::client(&device)
}

fn speed_of(client: &Client, dtype: FloatKind) -> Result<usize, ThroughputError> {
    client
        .measure_throughput(compute_key(dtype), || unreachable!("no kernel runs"))
        .map(|value| value.ops_count)
}

/// The type whose candidate a tune of `client` runs, of one in `f32` registered before one in
/// `f16`, each ranked by the speed `client` answers for its type.
fn tuned_type(client: &Client, id: u8) -> FloatKind {
    let tuner = LocalTuner::<String, u8>::new("described-speed-order");
    let ran = Arc::new(Mutex::new(None));
    let (measuring, running) = (client.clone(), ran.clone());
    let set = tuner.init(&id, move || {
        let group = TuneGroup::<String>::new("by-speed", |_| 1);
        [FloatKind::F32, FloatKind::F16].into_iter().fold(
            TunableSet::new(|_: &()| "key".to_string(), |_: &String, _: &()| {}),
            |set, dtype| {
                let (measuring, running) = (measuring.clone(), running.clone());
                let candidate = Tunable::new(&format!("{dtype:?}"), move |_: ()| {
                    *running.lock().expect("no candidate panics") = Some(dtype);
                    Ok::<(), String>(())
                });
                set.with(candidate.group(&group, move |_| {
                    let speed = speed_of(&measuring, dtype).unwrap_or(0);
                    i8::try_from(speed).expect("the speeds of the test are small")
                }))
            },
        )
    });
    tuner.execute(&id, client, set, ());

    ran.lock()
        .expect("no candidate panics")
        .expect("a candidate should run")
}

#[test]
fn a_card_answers_the_throughputs_it_was_described_with() {
    let client = card_with_speeds(&[(FloatKind::F32, 1000)]);

    assert_eq!(speed_of(&client, FloatKind::F32), Ok(1000));
}

#[test]
fn a_throughput_the_card_was_not_described_with_is_disabled() {
    let client = card_with_speeds(&[(FloatKind::F32, 1000)]);

    assert_eq!(
        speed_of(&client, FloatKind::F16),
        Err(ThroughputError::Disabled)
    );
}

#[test]
fn a_tune_follows_the_throughputs_the_card_was_described_with() {
    let client = card_with_speeds(&[(FloatKind::F32, 10), (FloatKind::F16, 20)]);

    assert_eq!(tuned_type(&client, 0), FloatKind::F16);
}

#[test]
fn a_tune_without_throughputs_keeps_the_registration_order() {
    let client = card_with_speeds(&[]);

    assert_eq!(tuned_type(&client, 1), FloatKind::F32);
}
