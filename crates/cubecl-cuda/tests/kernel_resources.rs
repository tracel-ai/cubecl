//! Kernel resource attributes queried at module load time, load-time rejection when register
//! pressure lowers `MAX_THREADS_PER_BLOCK` below the requested `CubeDim`, and launch-error
//! diagnostics naming the failing CUDA driver call and queried function resources.

use cubecl_core::{
    self as cubecl,
    ir::{AddressType, ElemType, UIntKind, settings::KernelSettings},
    prelude::*,
};
use cubecl_cuda::CudaRuntime;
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

/// Keeps 48 independent `f64` values (>= 96 32-bit registers) live simultaneously across a
/// runtime loop so `CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK` drops below 1024 when compiled for a
/// 256-unit block.
#[cube(launch)]
fn register_heavy(input: &[f64], steps: u32, output: &mut [f64]) {
    let base = UNIT_POS as usize;
    let mut acc = Array::<f64>::new(48usize);
    #[unroll]
    for i in 0..48usize {
        acc[i] = input[base + i];
    }
    for _ in 0..steps {
        #[unroll]
        for i in 0..48usize {
            let next = (i + 1) % 48usize;
            acc[i] = acc[i] * 1.000001 + acc[next] * 0.000001;
        }
    }
    let mut sum = 0.0f64;
    #[unroll]
    for i in 0..48usize {
        sum += acc[i];
    }
    output[base] = sum;
}

/// Wraps an inner kernel with an overridden launch `CubeDim` in [`KernelMetadata::id`].
struct OverriddenCubeDimKernel<K> {
    inner: K,
    launch_dim: CubeDim,
}

impl<K: CubeKernel> KernelMetadata for OverriddenCubeDimKernel<K> {
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn id(&self) -> KernelId {
        self.inner.id().with_cube_dim(*self.launch_dim)
    }

    fn address_type(&self) -> ElemType {
        ElemType::UInt(UIntKind::U32)
    }
}

impl<K: CubeKernel> CubeKernel for OverriddenCubeDimKernel<K> {
    fn define(&self) -> KernelDefinition {
        self.inner.define()
    }
}

#[test]
fn failed_launch_reports_driver_call_kernel_and_queried_resources() {
    let client = CudaRuntime::client(&Default::default());
    let output = client.empty(size_of::<u32>());

    let settings = KernelSettings::new(
        *CubeDim::new_1d(32),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    let inner = write_one::WriteOne::new(
        settings,
        client.properties_shared(),
        client.target_properties_shared(),
        BufferCompilationArg { inplace: None },
    );
    let kernel = Box::new(OverriddenCubeDimKernel {
        inner,
        launch_dim: CubeDim::new_1d(64),
    });
    let args = KernelArguments::new().with_buffer(output.clone().binding());

    client.launch(kernel, CubeCount::Static(1, 1, 1), args);
    let err = client
        .read_one(output)
        .expect_err("a 64-unit launch against `.reqntid 32` must fail in cuLaunchKernel");
    let msg = err.to_string();
    assert!(
        msg.contains("cuLaunchKernel failed") && msg.contains("write_one"),
        "expected failing call and kernel name in error, got:\n{msg}"
    );
    assert!(
        msg.contains("regs=")
            && msg.contains("local_bytes=")
            && msg.contains("max_threads_per_block="),
        "expected queried function attributes in error, got:\n{msg}"
    );
}

#[test]
fn register_heavy_launch_above_compiled_max_threads_is_refused_at_load_time() {
    let client = CudaRuntime::client(&Default::default());
    let input = client.empty(2048 * size_of::<f64>());
    let output = client.empty(1024 * size_of::<f64>());

    let settings = KernelSettings::new(
        *CubeDim::new_1d(256),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    let inner = register_heavy::RegisterHeavy::new(
        settings,
        client.properties_shared(),
        client.target_properties_shared(),
        BufferCompilationArg { inplace: None },
        (),
        BufferCompilationArg { inplace: None },
    );
    let kernel = Box::new(OverriddenCubeDimKernel {
        inner,
        launch_dim: CubeDim::new_1d(1024),
    });
    let args = KernelArguments::new()
        .with_buffer(input.binding())
        .with_buffer(output.clone().binding());

    client.launch(kernel, CubeCount::Static(1, 1, 1), args);
    let err = client
        .read_one(output)
        .expect_err("1024 units exceeds the register-constrained max_threads_per_block");
    let msg = err.to_string();
    assert!(
        msg.contains("requests 1024 units per cube")
            && msg.contains("exceeding its compiled limit"),
        "expected load-time max_threads_per_block refusal, got:\n{msg}"
    );
    assert!(
        msg.contains("regs="),
        "expected queried register count in refusal, got:\n{msg}"
    );
}
