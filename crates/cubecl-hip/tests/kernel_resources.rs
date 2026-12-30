#![cfg(any(target_os = "linux", target_os = "windows"))]

//! Kernel resource attributes queried at module load time on HIP, and load-time rejection when a
//! launch requests more units per cube than the compiled function permits.

use cubecl_core::{
    self as cubecl,
    ir::{AddressType, ElemType, UIntKind, settings::KernelSettings},
    prelude::*,
};
use cubecl_hip::HipRuntime;
use cubecl_server::{
    id::KernelId,
    kernel::{CubeKernel, KernelDefinition, KernelMetadata},
    runtime::Runtime,
    server::KernelArguments,
};

#[cube(launch)]
fn write_one(output: &mut [u32]) {
    if UNIT_POS == 0 {
        output[0] = 42;
    }
}

/// Wraps [`write_one`] compiled for a 64-unit cube (`.amdhsa_max_flat_workgroup_size 64`), while
/// claiming a 128-unit launch in [`KernelMetadata::id`] so `validate_units` passes against the
/// device's 1024-unit limit and `HipDeviceLoader::load` catches the per-function
/// `MAX_THREADS_PER_BLOCK` mismatch.
struct MismatchedLaunchBoundsKernel {
    inner: write_one::WriteOne,
}

impl KernelMetadata for MismatchedLaunchBoundsKernel {
    fn name(&self) -> &'static str {
        "mismatched_launch_bounds"
    }

    fn id(&self) -> KernelId {
        self.inner.id().with_cube_dim(*CubeDim::new_1d(128))
    }

    fn address_type(&self) -> ElemType {
        ElemType::UInt(UIntKind::U32)
    }
}

impl CubeKernel for MismatchedLaunchBoundsKernel {
    fn define(&self) -> KernelDefinition {
        self.inner.define()
    }
}

#[test]
fn launch_exceeding_compiled_max_threads_per_block_is_refused_with_resource_attributes() {
    let client = HipRuntime::client(&Default::default());
    let output = client.empty(size_of::<u32>());

    let settings = KernelSettings::new(
        *CubeDim::new_1d(64),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    let inner = write_one::WriteOne::new(
        settings,
        client.properties_shared(),
        client.target_properties_shared(),
        BufferCompilationArg { inplace: None },
    );
    let kernel = Box::new(MismatchedLaunchBoundsKernel { inner });
    let args = KernelArguments::new().with_buffer(output.clone().binding());

    client.launch(kernel, CubeCount::Static(1, 1, 1), args);
    let err = client
        .read_one(output)
        .expect_err("a 128-unit launch against a 64-unit compiled kernel must fail");
    let msg = err.to_string();
    assert!(
        msg.contains("requests 128 units per cube") && msg.contains("compiled limit of 64"),
        "expected per-function max_threads_per_block refusal, got:\n{msg}"
    );
    assert!(
        msg.contains("regs="),
        "expected queried register attributes in error message, got:\n{msg}"
    );
}
