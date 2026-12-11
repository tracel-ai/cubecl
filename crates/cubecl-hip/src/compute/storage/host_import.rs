use crate::compute::events::Hip;
use crate::compute::status::checked;
use cubecl_server::driver::DriverError;
use cubecl_server::storage::{HostMemoryApi, HostPins};

/// What `hipHostRegister` pins host memory with, whether the device reads it unwritten or the
/// host stores to it meanwhile.
const HOST_REGISTRATION_FLAGS: u32 =
    cubecl_hip_sys::hipHostRegisterPortable | cubecl_hip_sys::hipHostRegisterMapped;

/// The memory HIP pinned for this process's devices: `hipHostRegister` pins a range once.
static PINS: HostPins = HostPins::new();

impl HostMemoryApi for Hip {
    fn host_pins() -> &'static HostPins {
        &PINS
    }

    unsafe fn host_register(ptr: *const u8, len: usize) -> Result<(), DriverError> {
        // SAFETY: the caller keeps `len` bytes at `ptr` until `host_unregister`.
        let status =
            unsafe { cubecl_hip_sys::hipHostRegister(ptr as *mut _, len, HOST_REGISTRATION_FLAGS) };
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
    fn host_memory_registers_portable_and_mapped() {
        assert_eq!(HOST_REGISTRATION_FLAGS, 0x1 | 0x2);
    }
}
