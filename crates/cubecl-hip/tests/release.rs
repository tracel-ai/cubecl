#![cfg(any(target_os = "linux", target_os = "windows"))]

//! Releasing a device gives back what the process holds on it. In its own binary: the memory a
//! release gives back is counted on the whole device.

use cubecl_core::prelude::*;
use cubecl_hip::{AmdDevice, HipRuntime};
use cubecl_server::runtime::Runtime;
use std::sync::{Mutex, MutexGuard};

/// Serializes the tests: they start and release the same device.
static DEVICE: Mutex<()> = Mutex::new(());

/// The bytes a test buffer holds: large enough that a leak of it stands out of the device's free
/// memory, which other processes also move.
const BUFFER_SIZE_BYTES: usize = 256 * 1024 * 1024;

fn hold_the_device() -> MutexGuard<'static, ()> {
    DEVICE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The device memory nothing holds, as the driver counts it on device 0.
fn free_device_memory_bytes() -> usize {
    let (mut free, mut total) = (0, 0);
    // SAFETY: both pointers are to locals the call writes.
    let status = unsafe {
        cubecl_hip_sys::hipSetDevice(0);
        cubecl_hip_sys::hipMemGetInfo(&mut free, &mut total)
    };
    assert_eq!(status, 0, "the driver should answer the device's memory");
    free
}

/// The values written to a new buffer of `client`, read back.
fn read_back(client: &Client, values: &[f32]) -> Vec<f32> {
    let bytes = client
        .read_one(client.create_from_slice(f32::as_bytes(values)))
        .expect("the buffer should read back");
    f32::from_bytes(&bytes).to_vec()
}

#[test]
fn a_released_device_gives_its_memory_back() {
    let _device = hold_the_device();
    let device = AmdDevice::new(0);
    let values = vec![1.0f32; BUFFER_SIZE_BYTES / size_of::<f32>()];
    drop(read_back(&HipRuntime::client(&device), &values));
    let held = free_device_memory_bytes();

    HipRuntime::release(&device).expect("the release should reach the device's runner");

    let freed = free_device_memory_bytes().saturating_sub(held);
    assert!(
        freed >= BUFFER_SIZE_BYTES,
        "the release should free the buffer's pool, freed {freed} bytes"
    );
}

#[test]
fn a_released_device_starts_again() {
    let _device = hold_the_device();
    let device = AmdDevice::new(0);
    drop(read_back(&HipRuntime::client(&device), &[1.0, 2.0]));
    HipRuntime::release(&device).expect("the release should reach the device's runner");

    let after = read_back(&HipRuntime::client(&device), &[3.0, 4.0]);

    assert_eq!(after, [3.0, 4.0]);
    HipRuntime::release(&device).expect("the release should reach the device's runner");
}
