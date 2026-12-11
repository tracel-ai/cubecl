use crate::compute::events::{Cuda, driver_error};
use cubecl_server::driver::DriverError;
use cubecl_server::storage::{HostMemoryApi, HostMemoryKind, HostPins};
use cudarc::driver::sys::{self, CUresult};

/// What `cuMemHostRegister` pins a [`HostRange`](cubecl_server::storage::HostRange) with.
const HOST_RANGE_FLAGS: u32 = sys::CU_MEMHOSTREGISTER_PORTABLE | sys::CU_MEMHOSTREGISTER_DEVICEMAP;

/// What `cuMemHostRegister` pins a [`HostAtomicRange`](cubecl_server::storage::HostAtomicRange)
/// with.
const HOST_ATOMIC_RANGE_FLAGS: u32 =
    sys::CU_MEMHOSTREGISTER_PORTABLE | sys::CU_MEMHOSTREGISTER_DEVICEMAP;

fn registration_flags(kind: HostMemoryKind) -> u32 {
    match kind {
        HostMemoryKind::Range => HOST_RANGE_FLAGS,
        HostMemoryKind::AtomicRange => HOST_ATOMIC_RANGE_FLAGS,
    }
}

/// The memory CUDA pinned for this process's devices: `cuMemHostRegister` pins a range once.
static PINS: HostPins = HostPins::new();

fn checked(op: &'static str, status: CUresult) -> Result<(), DriverError> {
    status.result().map_err(|err| driver_error(op, err))
}

impl HostMemoryApi for Cuda {
    fn host_pins() -> &'static HostPins {
        &PINS
    }

    unsafe fn host_register(
        ptr: *const u8,
        len: usize,
        kind: HostMemoryKind,
    ) -> Result<(), DriverError> {
        // SAFETY: the caller keeps `len` bytes at `ptr` until `host_unregister`.
        let status =
            unsafe { sys::cuMemHostRegister_v2(ptr as *mut _, len, registration_flags(kind)) };
        checked("cuMemHostRegister", status)
    }

    unsafe fn host_unregister(ptr: *const u8) -> Result<(), DriverError> {
        // SAFETY: the caller registered `ptr`, and no device reads it any more.
        let status = unsafe { sys::cuMemHostUnregister(ptr as *mut _) };
        checked("cuMemHostUnregister", status)
    }

    fn host_device_ptr(host: *const u8) -> Result<u64, DriverError> {
        let mut ptr: sys::CUdeviceptr = 0;
        // SAFETY: `ptr` is a live out-parameter, and the driver only looks `host` up, failing for
        // memory it has not mapped.
        let status = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut ptr, host as *mut _, 0) };
        checked("cuMemHostGetDevicePointer", status)?;
        Ok(ptr)
    }

    fn device_synchronize() -> Result<(), DriverError> {
        // SAFETY: no pointer is passed; the call waits for the current context's work.
        let status = unsafe { sys::cuCtxSynchronize() };
        checked("cuCtxSynchronize", status)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_host_range_registers_portable_and_devicemap() {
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
