#![cfg(any(target_os = "linux", target_os = "windows"))]

//! Releasing a device gives back everything the process holds on it. In its own binary: the
//! device's primary context is the whole process's.

use cubecl_common::bytes::AllocationProperty;
use cubecl_core::prelude::*;
use cubecl_cuda::{CudaDevice, CudaRuntime};
use cubecl_server::runtime::Runtime;
use cudarc::driver::result::device;
use cudarc::driver::sys::cuDevicePrimaryCtxGetState;
use std::sync::{Mutex, MutexGuard};

/// Serializes the tests: they start and release the same device.
static DEVICE: Mutex<()> = Mutex::new(());

fn hold_the_device() -> MutexGuard<'static, ()> {
    DEVICE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Whether device 0's primary context exists: destroying it is what frees every allocation the
/// process made in it.
fn primary_context_is_active() -> bool {
    let device = device::get(0).expect("device 0 should be there to read");
    let (mut flags, mut active) = (0, 0);
    // SAFETY: both pointers are to locals the call writes.
    unsafe { cuDevicePrimaryCtxGetState(device, &mut flags, &mut active) }
        .result()
        .expect("the driver should answer the primary context's state");
    active != 0
}

/// The values written to a new buffer of `client`, read back.
fn read_back(client: &Client, values: &[f32]) -> cubecl_common::bytes::Bytes {
    client
        .read_one(client.create_from_slice(f32::as_bytes(values)))
        .expect("the buffer should read back")
}

#[test]
fn a_released_device_holds_no_context() {
    let _device = hold_the_device();
    let device = CudaDevice::new(0);
    drop(read_back(&CudaRuntime::client(&device), &[1.0, 2.0]));

    CudaRuntime::release(&device).expect("the release should reach the device's runner");

    assert!(!primary_context_is_active());
}

#[test]
fn a_released_device_starts_again() {
    let _device = hold_the_device();
    let device = CudaDevice::new(0);
    drop(read_back(&CudaRuntime::client(&device), &[1.0, 2.0]));
    CudaRuntime::release(&device).expect("the release should reach the device's runner");

    let after = read_back(&CudaRuntime::client(&device), &[3.0, 4.0]);

    assert_eq!(f32::from_bytes(&after), &[3.0, 4.0]);
    drop(after);
    CudaRuntime::release(&device).expect("the release should reach the device's runner");
}

/// Bytes read back into pinned memory stay readable after the release: they keep the context
/// that holds their memory.
#[test]
fn pinned_bytes_keep_a_released_device_s_context() {
    let _device = hold_the_device();
    let device = CudaDevice::new(0);
    let bytes = read_back(&CudaRuntime::client(&device), &[5.0, 6.0]);
    assert_eq!(
        bytes.property(),
        AllocationProperty::Pinned,
        "the read should land in pinned memory, or the test checks nothing"
    );

    CudaRuntime::release(&device).expect("the release should reach the device's runner");

    assert_eq!(f32::from_bytes(&bytes), &[5.0, 6.0]);
    assert!(
        primary_context_is_active(),
        "the bytes should keep the context"
    );
}
