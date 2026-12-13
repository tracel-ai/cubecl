use crate::{self as cubecl, as_type};
use cubecl_runtime::runtime::Runtime;

use cubecl::prelude::*;

#[cube(launch)]
pub fn kernel_properties(output: &mut [u32]) {
    if UNIT_POS == 0 {
        let properties = comptime::device_properties().comptime();
        output[0] = properties.hardware.plane_size_min;
        output[1] = properties.hardware.plane_size_max;
    }
}

pub fn test_kernel_properties<R: Runtime>(client: Client) {
    let handle = client.create_from_slice(u32::as_bytes(as_type![u32: 0, 0]));

    kernel_properties::launch(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        unsafe { BufferArg::from_raw_parts(handle.clone(), 2) },
    );

    let actual = client.read_one_unchecked(handle);
    let actual = u32::from_bytes(&actual);
    let plane_size_min = client.properties().hardware.plane_size_min;
    let plane_size_max = client.properties().hardware.plane_size_max;

    assert_eq!(actual[0], plane_size_min);
    assert_eq!(actual[1], plane_size_max);
}

/// What the device has left never exceeds what it holds at once, where the runtime states both.
pub fn test_memory_available_within_capacity<R: Runtime>(client: Client) {
    let available = client.memory_available();
    let capacity = client.properties().memory.max_memory();
    if let (Some(available), Some(capacity)) = (available, capacity) {
        assert!(
            available <= capacity,
            "{available} bytes left on a device of {capacity}"
        );
    }
}

#[allow(missing_docs)]
#[macro_export]
macro_rules! testgen_properties {
    () => {
        use super::*;

        #[$crate::runtime_tests::test_log::test]
        fn test_device_properties() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::properties::test_kernel_properties::<TestRuntime>(client);
        }

        #[$crate::runtime_tests::test_log::test]
        fn test_memory_available_within_capacity() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::properties::test_memory_available_within_capacity::<
                TestRuntime,
            >(client);
        }
    };
}
