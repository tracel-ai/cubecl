use crate::compute::events::Hip;
use crate::compute::status::checked;
use cubecl_server::driver::DriverError;
use cubecl_server::storage::{HostMemoryApi, HostMemoryKind, HostPins};

/// What `hipHostRegister` pins a [`HostRange`](cubecl_server::storage::HostRange) with.
const HOST_RANGE_FLAGS: u32 =
    cubecl_hip_sys::hipHostRegisterPortable | cubecl_hip_sys::hipHostRegisterMapped;

/// What `hipHostRegister` pins a [`HostAtomicRange`](cubecl_server::storage::HostAtomicRange)
/// with.
const HOST_ATOMIC_RANGE_FLAGS: u32 =
    cubecl_hip_sys::hipHostRegisterPortable | cubecl_hip_sys::hipHostRegisterMapped;

fn registration_flags(kind: HostMemoryKind) -> u32 {
    match kind {
        HostMemoryKind::Range => HOST_RANGE_FLAGS,
        HostMemoryKind::AtomicRange => HOST_ATOMIC_RANGE_FLAGS,
    }
}

/// The memory HIP pinned for this process's devices: `hipHostRegister` pins a range once.
static PINS: HostPins = HostPins::new();

impl HostMemoryApi for Hip {
    fn host_pins() -> &'static HostPins {
        &PINS
    }

    unsafe fn host_register(
        ptr: *const u8,
        len: usize,
        kind: HostMemoryKind,
    ) -> Result<(), DriverError> {
        // SAFETY: the caller keeps `len` bytes at `ptr` until `host_unregister`.
        let status = unsafe {
            cubecl_hip_sys::hipHostRegister(ptr as *mut _, len, registration_flags(kind))
        };
        checked("hipHostRegister", status)
    }

    unsafe fn host_unregister(ptr: *const u8) -> Result<(), DriverError> {
        // SAFETY: the caller registered `ptr`, and no device reads it any more.
        let status = unsafe { cubecl_hip_sys::hipHostUnregister(ptr as *mut _) };
        checked("hipHostUnregister", status)
    }

    fn host_device_ptr(host: *const u8) -> Result<u64, DriverError> {
        let mut ptr: cubecl_hip_sys::hipDeviceptr_t = std::ptr::null_mut();
        // SAFETY: `ptr` is a live out-parameter, and the driver only looks `host` up, failing for
        // memory it has not mapped.
        let status =
            unsafe { cubecl_hip_sys::hipHostGetDevicePointer(&mut ptr, host as *mut _, 0) };
        checked("hipHostGetDevicePointer", status)?;
        Ok(ptr as u64)
    }

    fn device_synchronize() -> Result<(), DriverError> {
        // SAFETY: no pointer is passed; the call waits for the current device's work.
        let status = unsafe { cubecl_hip_sys::hipDeviceSynchronize() };
        checked("hipDeviceSynchronize", status)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_host_range_registers_portable_and_mapped() {
        assert_eq!(registration_flags(HostMemoryKind::Range), 0x1 | 0x2);
    }

    #[test]
    fn a_host_atomic_range_registers_its_own_flags() {
        assert_eq!(
            registration_flags(HostMemoryKind::AtomicRange),
            HOST_ATOMIC_RANGE_FLAGS
        );
    }
}
