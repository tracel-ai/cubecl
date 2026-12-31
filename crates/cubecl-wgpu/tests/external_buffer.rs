//! A buffer another wgpu user allocated, registered as a handle, used in place and handed back.
//!
//! Each test registers the shared setup as a runtime of its own, the way an engine hands its
//! device and queue over, so the memory each one reports is its own.
#![cfg(not(target_family = "wasm"))]

use std::fmt::Debug;
use std::sync::{Arc, LazyLock};

use cubecl_common::bytes::Bytes;
use cubecl_core as cubecl;
use cubecl_core::prelude::*;
use cubecl_core::server::Handle;
use cubecl_environment::future::block_on;
use cubecl_server::memory_management::{MemoryPoolReport, MemoryScope};
use cubecl_server::runtime::Runtime;
use cubecl_server::server::{IoError, ServerError, UnregisterExternalError};
use cubecl_wgpu::{
    AutoCompiler, AutoGraphicsApi, RuntimeOptions, WgpuDevice, WgpuResource, WgpuRuntime,
    WgpuServer, WgpuSetup, WgslCompiler, wgpu,
};

type Server = WgpuServer<AutoCompiler>;

const LEN: usize = 64;
const VIEW: u64 = (LEN * size_of::<f32>()) as u64;
/// A multiple of every storage offset alignment WebGPU allows.
const OFFSET: u64 = 256;
/// What an external buffer needs: kernels bind it, reads copy out of it, writes copy into it.
const USAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
    .union(wgpu::BufferUsages::COPY_SRC)
    .union(wgpu::BufferUsages::COPY_DST);

static SETUP: LazyLock<WgpuSetup> = LazyLock::new(|| {
    cubecl_wgpu::try_init_setup::<AutoGraphicsApi>(
        &WgpuDevice::default(),
        RuntimeOptions::default(),
    )
    .expect("a wgpu device should be available to share")
});

/// A runtime of its own on the shared device and queue.
fn runtime() -> (&'static WgpuSetup, WgpuDevice) {
    let setup = &*SETUP;
    let device = cubecl_wgpu::try_init_device(setup.clone(), RuntimeOptions::default())
        .expect("the shared setup should register as a runtime");
    (setup, device)
}

/// Stands for the owner's claim on a buffer, which an engine may recycle once released.
struct Lease;

#[cube(launch)]
fn double(values: &mut [f32]) {
    if ABSOLUTE_POS < values.len() {
        values[ABSOLUTE_POS] *= 2.0;
    }
}

/// Doubles the `LEN` values `handle` holds, in place.
fn double_in_place(client: &Client, handle: &Handle) {
    double::launch(
        client,
        CubeCount::new_single(),
        CubeDim::new_1d(LEN as u32),
        unsafe { BufferArg::from_raw_parts(handle.clone(), LEN) },
    );
}

/// `0, 1, 2, ...`, and the same values doubled.
fn values() -> (Vec<f32>, Vec<f32>) {
    let values: Vec<f32> = (0..LEN).map(|i| i as f32).collect();
    let doubled = values.iter().map(|value| value * 2.0).collect();
    (values, doubled)
}

fn buffer(setup: &WgpuSetup, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    setup.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("external"),
        size,
        usage,
        mapped_at_creation: false,
    })
}

/// Every word of `buffer`, read by the owner through wgpu.
fn owner_read(setup: &WgpuSetup, buffer: &wgpu::Buffer) -> Vec<f32> {
    let staging = self::buffer(
        setup,
        buffer.size(),
        wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
    );
    let mut encoder = setup.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
    setup.queue.submit([encoder.finish()]);

    staging.slice(..).map_async(wgpu::MapMode::Read, |result| {
        result.expect("the staging buffer should map")
    });
    setup
        .device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("the device should finish its work");
    let bytes = staging
        .slice(..)
        .get_mapped_range()
        .expect("the mapped staging buffer should be readable");
    let (words, _) = bytes.as_chunks::<{ size_of::<f32>() }>();
    words.iter().copied().map(f32::from_le_bytes).collect()
}

fn external_pool(client: &Client) -> MemoryPoolReport {
    let report = client.memory_report(MemoryScope::Device);
    assert_eq!(report.streams.len(), 1, "one stream registered and used");
    report.streams[0].pools.external.clone()
}

/// Why `result` was refused as external storage.
fn refusal<T: Debug>(result: Result<T, ServerError>) -> String {
    match result {
        Err(ServerError::Io(IoError::ExternalResourceRefused { reason, .. })) => reason.to_string(),
        other => panic!("expected an external resource refusal, got {other:?}"),
    }
}

/// Why unregistering was refused as external storage, and the handle the refusal gave back.
fn unregister_refusal(result: Result<WgpuResource, UnregisterExternalError>) -> (Handle, String) {
    let (handle, error) = result
        .expect_err("the unregistration should be refused")
        .into_parts();
    (handle, refusal::<()>(Err(error)))
}

/// A view of `values` that registers here: in a buffer of the owner's, or where kernels reach
/// buffers by device address (SPIR-V), in one another runtime allocated, with its address and
/// the claim that keeps it allocated.
fn registrable_view(setup: &WgpuSetup, client: &Client, values: &[f32]) -> WgpuResource {
    if client.name() != "wgpu<spirv>" {
        let buffer = buffer(setup, VIEW, USAGE);
        setup.queue.write_buffer(&buffer, 0, f32::as_bytes(values));
        setup.queue.submit([]);
        return WgpuResource::from_external_buffer(buffer, 0, VIEW);
    }
    let (_, owner_device) = runtime();
    let owner = <WgpuRuntime>::client(&owner_device);
    let resource = owner
        .get_resource::<Server>(owner.create_from_slice(f32::as_bytes(values)))
        .expect("the owner's handle should resolve");
    let view = resource.resource().clone();
    let address = view
        .address()
        .expect("a SPIR-V runtime's buffer should carry its device address");
    // SAFETY: `address` is the device address of `view.buffer`, which the claim keeps allocated.
    unsafe {
        WgpuResource::from_external_buffer_with_address(view.buffer, address, view.offset, VIEW)
    }
    .retain(Arc::new(resource))
}

/// Whether kernels here address buffers by device address, which no buffer wgpu allocates
/// carries; if so, check that registering `buffer` as it is gets refused.
fn refused_without_address(client: &Client, buffer: &wgpu::Buffer) -> bool {
    if client.name() != "wgpu<spirv>" {
        return false;
    }
    let reason = refusal(
        client.register_external::<Server>(WgpuResource::from_external_buffer(
            buffer.clone(),
            0,
            VIEW,
        )),
    );
    assert!(reason.contains("device address"), "{reason}");
    true
}

#[test]
fn a_registered_buffer_is_read_and_written_in_place() {
    let (setup, device) = runtime();
    let client = <WgpuRuntime>::client(&device);

    // A view in the middle of the owner's buffer, which the runtime must leave alone around it.
    let size = OFFSET + VIEW + OFFSET;
    let buffer = buffer(setup, size, USAGE);
    let mut owned = vec![-1.0f32; size as usize / size_of::<f32>()];
    let view = OFFSET as usize / size_of::<f32>()..(OFFSET + VIEW) as usize / size_of::<f32>();
    let (values, doubled) = values();
    owned[view.clone()].copy_from_slice(&values);
    setup
        .queue
        .write_buffer(&buffer, 0, f32::as_bytes(owned.as_slice()));
    setup.queue.submit([]);
    if refused_without_address(&client, &buffer) {
        return;
    }

    let handle = client
        .register_external::<Server>(WgpuResource::from_external_buffer(
            buffer.clone(),
            OFFSET,
            VIEW,
        ))
        .expect("a valid view should register");
    assert_eq!(handle.size(), VIEW);

    let resource = client
        .get_resource::<Server>(handle.clone())
        .expect("the handle should resolve");
    assert!(
        resource.resource().buffer == buffer,
        "the same buffer, not a copy"
    );
    assert_eq!(resource.resource().offset, OFFSET);
    assert_eq!(resource.resource().size, VIEW);
    drop(resource);

    let read = client
        .read_one(handle.clone())
        .expect("the owner's data should be readable");
    assert_eq!(f32::from_bytes(&read), values.as_slice());

    double_in_place(&client, &handle);
    let read = client
        .read_one(handle.clone())
        .expect("the kernel's output should be readable");
    assert_eq!(f32::from_bytes(&read), doubled.as_slice());

    let mut expected = owned.clone();
    expected[view.clone()].copy_from_slice(&doubled);
    assert_eq!(
        owner_read(setup, &buffer),
        expected,
        "the kernel wrote in place"
    );

    let written: Vec<f32> = (0..LEN).map(|i| 100.0 + i as f32).collect();
    client.write(
        &handle,
        Bytes::from_bytes_vec(f32::as_bytes(&written).to_vec()),
    );
    block_on(client.sync()).expect("the write should land");
    expected[view].copy_from_slice(&written);
    assert_eq!(
        owner_read(setup, &buffer),
        expected,
        "the write landed in place"
    );

    let pool = external_pool(&client);
    assert_eq!(pool.page_count, 1);
    assert_eq!(pool.usage.in_use_bytes, VIEW);
    let report = client.memory_report(MemoryScope::Device);
    assert_eq!(
        report.streams[0].pools.usage().allocation_count,
        1,
        "nothing else allocated"
    );
}

/// The owner gets its buffer back with the kernel's results, no sync needed, and a cleanup after
/// it releases nothing twice.
#[test]
fn an_unregistered_buffer_comes_back_with_the_kernels_results() {
    let (setup, device) = runtime();
    let client = <WgpuRuntime>::client(&device);
    let buffer = buffer(setup, OFFSET + VIEW, USAGE);
    if refused_without_address(&client, &buffer) {
        return;
    }
    let (values, doubled) = values();
    setup
        .queue
        .write_buffer(&buffer, OFFSET, f32::as_bytes(&values));
    setup.queue.submit([]);
    let lease = Arc::new(Lease);
    let retained = Arc::downgrade(&lease);

    let handle = client
        .register_external::<Server>(
            WgpuResource::from_external_buffer(buffer.clone(), OFFSET, VIEW).retain(lease),
        )
        .expect("a valid view should register");
    double_in_place(&client, &handle);
    let view = client
        .unregister_external::<Server>(handle)
        .expect("the only handle should unregister");

    assert!(view.buffer == buffer, "the registered buffer");
    assert_eq!((view.offset, view.size), (OFFSET, VIEW));
    let owned = owner_read(setup, &buffer);
    assert_eq!(
        &owned[OFFSET as usize / size_of::<f32>()..],
        doubled.as_slice(),
        "the kernel's results"
    );
    assert!(retained.upgrade().is_some(), "the view carries the claim");
    drop(view);
    assert!(retained.upgrade().is_none(), "the claim goes with the view");
    assert_eq!(external_pool(&client).page_count, 0);

    // The registration that takes the released position survives a cleanup.
    let next = self::buffer(setup, VIEW, USAGE);
    let lease = Arc::new(Lease);
    let retained = Arc::downgrade(&lease);
    let handle = client
        .register_external::<Server>(
            WgpuResource::from_external_buffer(next, 0, VIEW).retain(lease),
        )
        .expect("a valid view should register");
    client.memory_cleanup().expect("the cleanup should succeed");
    assert!(retained.upgrade().is_some(), "nothing released twice");
    let pool = external_pool(&client);
    assert_eq!((pool.page_count, pool.peak_page_count), (1, 1));
    let read = client
        .read_one(handle)
        .expect("the next registration should be readable");
    assert_eq!(f32::from_bytes(&read), vec![0.0; LEN].as_slice());
}

/// A registration another handle holds is not handed back: the refusal gives the handle back,
/// still usable, and unregistering it again once nothing else holds it hands the buffer back.
#[test]
fn a_refused_unregistration_gives_the_handle_back() {
    let (setup, device) = runtime();
    let client = <WgpuRuntime>::client(&device);
    let (values, doubled) = values();
    let view = registrable_view(setup, &client, &values);
    let buffer = view.buffer.clone();

    let handle = client
        .register_external::<Server>(view)
        .expect("a valid view should register");
    let clone = handle.clone();
    let (handle, reason) = unregister_refusal(client.unregister_external::<Server>(handle));
    assert!(reason.contains("still holds"), "{reason}");

    double_in_place(&client, &handle);
    let read = client
        .read_one(handle.clone())
        .expect("the handle given back should be readable");
    assert_eq!(f32::from_bytes(&read), doubled.as_slice());
    drop(clone);
    let view = client
        .unregister_external::<Server>(handle)
        .expect("the handle given back, held alone, should unregister");
    assert!(view.buffer == buffer, "the registered buffer");
    assert_eq!(external_pool(&client).page_count, 0);
}

/// A handle the client refuses before the device sees it, as another device's or for another
/// server type, comes back too, still registered.
#[test]
fn a_handle_the_client_refuses_comes_back() {
    let (setup, device) = runtime();
    let (_, other_device) = runtime();
    let client = <WgpuRuntime>::client(&device);
    let other = <WgpuRuntime>::client(&other_device);
    let view = registrable_view(setup, &client, &values().0);
    let buffer = view.buffer.clone();
    let handle = client
        .register_external::<Server>(view)
        .expect("a valid view should register");

    let refused = other
        .unregister_external::<Server>(handle)
        .expect_err("another device's client should refuse the handle");
    assert!(
        matches!(refused.error(), ServerError::ForeignHandle { .. }),
        "{refused}"
    );
    let refused = client
        .unregister_external::<WgpuServer<WgslCompiler>>(refused.into_handle())
        .expect_err("another server type should be refused");
    assert!(
        matches!(refused.error(), ServerError::ServiceMismatch { .. }),
        "{refused}"
    );
    let view = client
        .unregister_external::<Server>(refused.into_handle())
        .expect("the handle given back should unregister");
    assert!(view.buffer == buffer, "the registered buffer");
}

/// The owner's data is not the runtime's to overwrite: no handle of a registration, even one held
/// alone, is mutable in place, which is what lets an operation write its output over an input. A
/// write aimed at the registration still lands, and its last handle still unregisters it.
#[test]
fn a_registered_buffer_is_never_mutable_in_place() {
    let (setup, device) = runtime();
    let client = <WgpuRuntime>::client(&device);
    let buffer = buffer(setup, VIEW, USAGE);
    if refused_without_address(&client, &buffer) {
        return;
    }

    let handle = client
        .register_external::<Server>(WgpuResource::from_external_buffer(buffer.clone(), 0, VIEW))
        .expect("a valid view should register");
    assert!(!handle.can_mut(), "the registration's only handle");
    let clone = handle.clone();
    drop(handle);
    assert!(!clone.can_mut(), "a clone left on its own");
    let upper = clone.offset_start(VIEW / 2);
    assert!(!upper.can_mut(), "a view into it");

    let scratch = client.empty(VIEW as usize);
    block_on(client.sync()).expect("the reservation should land");
    assert!(scratch.can_mut(), "the runtime's own allocation still is");

    let written: Vec<f32> = (0..LEN / 2).map(|i| 100.0 + i as f32).collect();
    client.write(
        &upper,
        Bytes::from_bytes_vec(f32::as_bytes(&written).to_vec()),
    );
    block_on(client.sync()).expect("the write should land");
    let mut expected = vec![0.0; LEN];
    expected[LEN / 2..].copy_from_slice(&written);
    assert_eq!(
        owner_read(setup, &buffer),
        expected,
        "the write landed in place"
    );

    let view = client
        .unregister_external::<Server>(upper)
        .expect("the last handle, a view, should unregister");
    assert!(view.buffer == buffer, "the registered buffer");
}

/// Neither a registration nor its release reaches a stream that records a graph, and the graph
/// holds the registration it recorded until it is dropped.
#[test]
fn registration_is_refused_while_a_stream_records() {
    let (setup, device) = runtime();
    let client = <WgpuRuntime>::client(&device);
    let recorded = buffer(setup, VIEW, USAGE);
    if refused_without_address(&client, &recorded) {
        return;
    }
    let (values, doubled) = values();
    setup
        .queue
        .write_buffer(&recorded, 0, f32::as_bytes(&values));
    setup.queue.submit([]);
    let handle = client
        .register_external::<Server>(WgpuResource::from_external_buffer(recorded, 0, VIEW))
        .expect("a valid view should register");

    client.graph_prepare().expect("the graph should prepare");
    double_in_place(&client, &handle);
    while !client.graph_end_run().expect("the warm-up run should end") {
        client
            .graph_start_run()
            .expect("the next warm-up run should start");
        double_in_place(&client, &handle);
    }
    client.start_capture().expect("the capture should start");
    double_in_place(&client, &handle);
    let registered = client.register_external::<Server>(WgpuResource::from_external_buffer(
        buffer(setup, VIEW, USAGE),
        0,
        VIEW,
    ));
    let (handle, unregistered) = unregister_refusal(client.unregister_external::<Server>(handle));
    let graph = client.stop_capture().expect("the recording should seal");
    for reason in [refusal(registered), unregistered] {
        assert!(reason.contains("recording a graph"), "{reason}");
    }

    unsafe { graph.replay() }.expect("a replay should enqueue");
    let read = client
        .read_one(handle.clone())
        .expect("the replay's output should be readable");
    assert_eq!(f32::from_bytes(&read), doubled.as_slice(), "doubled once");
    let (handle, reason) = unregister_refusal(client.unregister_external::<Server>(handle));
    assert!(
        reason.contains("still holds"),
        "the graph holds it: {reason}"
    );
    drop(graph);
    client
        .unregister_external::<Server>(handle)
        .expect("the registration should unregister once the graph is gone");
}

/// Without an unregistration, the registration goes back with its retention on the explicit
/// cleanup after nothing holds it, and never on a periodic one.
#[test]
fn a_released_buffer_goes_back_with_its_retention() {
    let (setup, device) = runtime();
    let client = <WgpuRuntime>::client(&device);
    let buffer = buffer(setup, VIEW, USAGE);
    if refused_without_address(&client, &buffer) {
        return;
    }
    let lease = Arc::new(Lease);
    let retained = Arc::downgrade(&lease);

    let handle = client
        .register_external::<Server>(
            WgpuResource::from_external_buffer(buffer.clone(), 0, VIEW).retain(lease),
        )
        .expect("a valid view should register");
    double_in_place(&client, &handle);

    client.memory_cleanup().expect("the cleanup should succeed");
    assert!(retained.upgrade().is_some(), "the handle holds the buffer");

    let binding = handle.binding();
    client.memory_cleanup().expect("the cleanup should succeed");
    assert!(retained.upgrade().is_some(), "a binding holds the buffer");
    drop(binding);

    // Nothing holds it now, but a reservation's periodic cleanup leaves it be.
    let scratch = client.empty(VIEW as usize);
    client
        .read_one(scratch)
        .expect("the reservation should be readable");
    assert!(
        retained.upgrade().is_some(),
        "only an explicit cleanup releases it"
    );
    assert_eq!(external_pool(&client).usage.in_use_bytes, 0);
    assert_eq!(external_pool(&client).usage.reserved_bytes, VIEW);

    client.memory_cleanup().expect("the cleanup should succeed");
    assert!(retained.upgrade().is_none(), "the cleanup handed it back");
    let pool = external_pool(&client);
    assert_eq!(pool.page_count, 0);
    assert_eq!(pool.peak_page_count, 1);
    assert_eq!(pool.usage.reserved_bytes, 0);

    // The buffer is still the owner's to use.
    assert_eq!(owner_read(setup, &buffer), vec![0.0; LEN]);
}

/// A view that carries its buffer's device address is used in place by SPIR-V kernels: here a
/// buffer the owner's own runtime allocated, whose resource the registration holds as the owner's
/// claim until it hands the buffer back.
#[cfg(feature = "spirv")]
#[test]
fn a_view_with_its_device_address_is_used_in_place() {
    let (_, owner_device) = runtime();
    let (_, device) = runtime();
    let owner = <WgpuRuntime>::client(&owner_device);
    let client = <WgpuRuntime>::client(&device);
    if client.name() != "wgpu<spirv>" {
        return;
    }
    let (values, doubled) = values();
    let owned = owner.create_from_slice(f32::as_bytes(&values));
    let resource = owner
        .get_resource::<Server>(owned.clone())
        .expect("the owner's handle should resolve");
    let view = resource.resource().clone();
    let address = view
        .address()
        .expect("a SPIR-V runtime's buffer should carry its device address");

    // The view as the runtime handed it out: its address is not the caller's word.
    let reason = refusal(client.register_external::<Server>(view.clone()));
    assert!(reason.contains("device address"), "{reason}");

    let lease = Arc::new(resource);
    let retained = Arc::downgrade(&lease);
    // SAFETY: `address` is the device address of `view.buffer`, which the lease keeps allocated.
    let external = unsafe {
        WgpuResource::from_external_buffer_with_address(
            view.buffer.clone(),
            address,
            view.offset,
            VIEW,
        )
    }
    .retain(lease);
    let handle = client
        .register_external::<Server>(external)
        .expect("a view with its device address should register");
    double_in_place(&client, &handle);
    let returned = client
        .unregister_external::<Server>(handle)
        .expect("the only handle should unregister");
    assert!(returned.buffer == view.buffer, "the registered buffer");
    drop(returned);
    assert!(retained.upgrade().is_none(), "the claim went with the view");

    let read = owner
        .read_one(owned)
        .expect("the owner's handle should be readable");
    assert_eq!(
        f32::from_bytes(&read),
        doubled.as_slice(),
        "the kernel wrote in place"
    );
}

#[test]
fn an_invalid_view_is_refused() {
    let (setup, device) = runtime();
    let client = <WgpuRuntime>::client(&device);
    let usable = buffer(setup, 2 * OFFSET, USAGE);
    let without = |usage: wgpu::BufferUsages| buffer(setup, 2 * OFFSET, USAGE.difference(usage));

    // Without COPY_SRC a read, and without COPY_DST a write, would fail inside wgpu, on the
    // device thread: both are refused here instead. A view of 2 bytes would be read, written
    // and bound as a whole word, past its end.
    let views = [
        ("empty", usable.clone(), 0, 0, "must not be empty"),
        (
            "not whole words",
            usable.clone(),
            0,
            2,
            "of 2 bytes is not a multiple of 4 bytes",
        ),
        (
            "no STORAGE",
            without(wgpu::BufferUsages::STORAGE),
            0,
            VIEW,
            "lacks STORAGE",
        ),
        (
            "no COPY_SRC",
            without(wgpu::BufferUsages::COPY_SRC),
            0,
            VIEW,
            "lacks COPY_SRC",
        ),
        (
            "no COPY_DST",
            without(wgpu::BufferUsages::COPY_DST),
            0,
            VIEW,
            "lacks COPY_DST",
        ),
        (
            "misaligned offset",
            usable.clone(),
            2,
            VIEW,
            "offset 2 is not a multiple",
        ),
        (
            "past the end",
            usable,
            OFFSET,
            2 * OFFSET,
            "exceeds the buffer",
        ),
    ];
    for (case, buffer, offset, size, why) in views {
        let lease = Arc::new(Lease);
        let retained = Arc::downgrade(&lease);
        let reason = refusal(client.register_external::<Server>(
            WgpuResource::from_external_buffer(buffer, offset, size).retain(lease),
        ));
        assert!(reason.contains(why), "{case}: {reason}");
        assert!(retained.upgrade().is_none(), "{case}: nothing kept");
    }

    let pool = external_pool(&client);
    assert_eq!(pool.peak_page_count, 0, "nothing registered");
}
