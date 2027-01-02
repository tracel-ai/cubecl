use cubecl_runtime::runtime::Runtime;
use std::{boxed::Box, println};

use alloc::string::{String, ToString};

use crate::{self as cubecl, as_bytes};
use cubecl::prelude::*;
use cubecl_runtime::config::{CubeClRuntimeConfig, RuntimeConfig, compilation::KernelNames};
use cubecl_runtime::id::entrypoint_base;
use cubecl_runtime::server::{
    ArgumentOverflow, Handle, LaunchError, ResourceLimitError, ServerError,
};

#[derive(CubeLaunch, CubeType)]
pub struct ComptimeTag {
    array: Box<[f32]>,
    #[cube(comptime)]
    tag: String,
}

#[cube(launch)]
pub fn kernel_with_comptime_tag(mut output: ComptimeTag) {
    if UNIT_POS == 0 {
        if comptime![&output.tag == "zero"] {
            output.array[0] = f32::new(0.0);
        } else {
            output.array[0] = f32::new(1.0);
        }
    }
}

#[cube(launch)]
pub fn kernel_with_comptime(#[comptime] factor: u32) {
    let _ = factor;
}

#[cube(launch)]
pub fn kernel_with_generics<F: Float>(output: &mut [F]) {
    if UNIT_POS == 0 {
        output[0] = F::new(5.0);
    }
}

#[cube(launch)]
pub fn kernel_without_generics(output: &mut [f32]) {
    if UNIT_POS == 0 {
        output[0] = 5.0;
    }
}

#[cube(launch)]
pub fn kernel_with_tuple(output: &mut [f32], u: (f32, f32)) {
    if UNIT_POS == 0 {
        output[0] = u.0 - u.1;
    }
}

#[cube(launch, address_type = "dynamic")]
pub fn kernel_dynamic_addressing(output: &mut [f32]) {
    if UNIT_POS == 0 {
        output[0] = 5.0;
    }
}

#[cube(launch)]
pub fn kernel_inplace(input: &[f32], output: &mut [f32]) {
    if UNIT_POS == 0 {
        output[0] = input[0] + 5.0;
    }
}

#[cube(launch)]
pub fn kernel_with_max_shared(
    output: &mut [u32],
    #[comptime] shared_size_1: usize,
    #[comptime] shared_size_2: usize,
) {
    let mut shared_1 = Shared::new_slice(shared_size_1);
    let mut shared_2 = Shared::new_slice(shared_size_2);
    if UNIT_POS < 8 {
        shared_1[shared_size_1 - UNIT_POS as usize - 1] = output[UNIT_POS as usize];
        shared_2[shared_size_2 - UNIT_POS as usize - 1] = output[8 - UNIT_POS as usize];
    }
    sync_cube();
    if UNIT_POS < 8 {
        let a = shared_1[shared_size_1 - UNIT_POS as usize - 2];
        let b = shared_2[shared_size_2 - UNIT_POS as usize - 1];
        output[UNIT_POS as usize] = a + b;
    }
}

#[cube(launch)]
pub fn kernel_resource_errors(output: &mut [u32], #[comptime] shared_size: usize) {
    let mut shared = Shared::new_slice(shared_size);
    // Add some dummy code to prevent smem from being optimized out
    shared[0] = 0;
    sync_cube();
    output[0] = shared[0];
}

/// A kernel whose expansion panics: the assertion runs while the kernel is defined, before
/// anything is compiled or dispatched.
#[cube(launch)]
pub fn kernel_panicking_in_expansion(output: &mut [u32], #[comptime] refuse: bool) {
    comptime!(assert!(!refuse, "this kernel refuses to expand"));
    output[0] = 1;
}

/// [`kernel_panicking_in_expansion`] with its output an atomic buffer taken by `&`, which is
/// written through `&`.
#[cube(launch)]
pub fn atomic_kernel_panicking_in_expansion(output: &[Atomic<u32>], #[comptime] refuse: bool) {
    comptime!(assert!(!refuse, "this kernel refuses to expand"));
    output[0].fetch_add(1u32);
}

pub fn test_kernel_with_comptime_tag<R: Runtime>(client: Client) {
    let handle = client.create_from_slice(f32::as_bytes(&[5.0]));
    let array_arg = unsafe { BufferArg::from_raw_parts(handle.clone(), 1) };

    kernel_with_comptime_tag::launch(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        ComptimeTagLaunch::new(array_arg, "zero".to_string()),
    );

    let actual = client.read_one_unchecked(handle);
    let actual = f32::from_bytes(&actual);

    assert_eq!(actual[0], f32::new(0.0));

    let handle = client.create_from_slice(f32::as_bytes(&[5.0]));
    let array_arg = unsafe { BufferArg::from_raw_parts(handle.clone(), 1) };

    kernel_with_comptime_tag::launch(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        ComptimeTagLaunch::new(array_arg, "not_zero".to_string()),
    );

    let actual = client.read_one_unchecked(handle);
    let actual = f32::from_bytes(&actual);

    assert_eq!(actual[0], f32::new(1.0));
}

pub fn test_kernel_comptime_name_disambiguation<R: Runtime>(client: Client) {
    let settings = KernelSettings::new(
        *CubeDim::new_single(),
        ExecutionMode::Checked,
        AddressType::U32,
    );

    let k1 = kernel_with_comptime::KernelWithComptime::new(
        settings.clone(),
        client.properties_shared(),
        client.target_properties_shared(),
        1,
    );
    let k2 = kernel_with_comptime::KernelWithComptime::new(
        settings,
        client.properties_shared(),
        client.target_properties_shared(),
        2,
    );

    let def1 = k1.define();
    let def2 = k2.define();

    assert_ne!(
        def1.settings.dump_name(),
        def2.settings.dump_name(),
        "Kernels with distinct comptime arguments must have distinct dump names"
    );
    let base = alloc::format!("{}_kernel_with_comptime_", entrypoint_base(module_path!()));
    for def in [&def1, &def2] {
        assert!(def.settings.dump_name().starts_with(&base));
    }
    // Only the default mode names entry points by their comptime arguments too.
    if CubeClRuntimeConfig::get().compilation.kernel_names == KernelNames::Full {
        assert_ne!(
            def1.settings.kernel_name, def2.settings.kernel_name,
            "Kernels with distinct comptime arguments must have distinct kernel names"
        );
    }
}

pub fn test_kernel_with_generics<R: Runtime, F: Float + CubeElement>(client: Client) {
    let handle = client.create_from_slice(as_bytes![F: 0.0, 1.0]);

    kernel_with_generics::launch::<F>(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        unsafe { BufferArg::from_raw_parts(handle.clone(), 2) },
    );

    let actual = client.read_one_unchecked(handle);
    let actual = F::from_bytes(&actual);

    assert_eq!(actual[0], F::new(5.0));
}

pub fn test_kernel_without_generics<R: Runtime>(client: Client) {
    let handle = client.create_from_slice(f32::as_bytes(&[0.0, 1.0]));

    kernel_without_generics::launch(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        unsafe { BufferArg::from_raw_parts(handle.clone(), 2) },
    );

    let actual = client.read_one_unchecked(handle);
    let actual = f32::from_bytes(&actual);

    assert_eq!(actual[0], 5.0);
}

pub fn test_kernel_with_tuple<R: Runtime>(client: Client) {
    let handle = client.create_from_slice(f32::as_bytes(&[0.0]));

    kernel_with_tuple::launch(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        unsafe { BufferArg::from_raw_parts(handle.clone(), 1) },
        (7.0, 2.0),
    );

    let actual = client.read_one_unchecked(handle);
    let actual = f32::from_bytes(&actual);

    // 7 - 2 tells the elements apart: swapped, they would give -3.
    assert_eq!(actual[0], 5.0);
}

pub fn test_kernel_inplace<R: Runtime>(client: Client) {
    let handle = client.create_from_slice(f32::as_bytes(&[0.0, 1.0]));

    kernel_inplace::launch(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        unsafe { BufferArg::from_raw_parts(handle.clone(), 2) },
        BufferArg::alias(0, 2),
    );

    let actual = client.read_one_unchecked(handle);
    let actual = f32::from_bytes(&actual);

    assert_eq!(actual[0], 5.0);
}

pub fn test_kernel_zero_cube_count<R: Runtime>(client: Client) {
    // A zero-element fill resolves to `Static(0, 0, 0)`. Launching it is a no-op.
    let handle = client.create_from_slice(f32::as_bytes(&[7.0, 8.0]));

    kernel_without_generics::launch(
        &client,
        CubeCount::Static(0, 0, 0),
        CubeDim::new_1d(1),
        unsafe { BufferArg::from_raw_parts(handle.clone(), 2) },
    );

    let actual = client.read_one_unchecked(handle);
    let actual = f32::from_bytes(&actual);

    assert_eq!(actual, &[7.0, 8.0]);
}

pub fn test_kernel_dynamic_zero_cube_count<R: Runtime>(client: Client) {
    // The (0, 0, 0) count lives in a buffer, so the client guard can't see it.
    // Scoped to CUDA/HIP because wgpu can't bind a storage buffer for indirect
    // dispatch.
    let handle = client.create_from_slice(f32::as_bytes(&[7.0, 8.0]));
    let count = client.create_from_slice(u32::as_bytes(&[0, 0, 0]));

    kernel_without_generics::launch(
        &client,
        CubeCount::Dynamic(count.binding()),
        CubeDim::new_1d(1),
        unsafe { BufferArg::from_raw_parts(handle.clone(), 2) },
    );

    let actual = client.read_one_unchecked(handle);
    let actual = f32::from_bytes(&actual);

    assert_eq!(actual, &[7.0, 8.0]);
}

pub fn test_kernel_max_shared<R: Runtime>(client: Client) {
    let total_shared_size = client.properties().hardware.max_shared_memory_size;

    let handle = client.create_from_slice(u32::as_bytes(&[0, 1, 2, 3, 4, 5, 6, 7]));

    // Allocate 24kibi to a check buffer, and the rest to the second buffer
    let shared_size_1 = 24576 / size_of::<u32>();
    let shared_size_2 = (total_shared_size - 24576) / size_of::<u32>();

    kernel_with_max_shared::launch(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        unsafe { BufferArg::from_raw_parts(handle.clone(), 8) },
        shared_size_1,
        shared_size_2,
    );

    let actual = client.read_one_unchecked(handle);
    let actual = u32::from_bytes(&actual);

    assert_eq!(actual, &[1, 9, 9, 9, 9, 9, 9, 1]);
}

/// The resource-limit error a launch was refused with, taken from the buffer
/// the launch was going to write.
///
/// A refused launch is not the flush's to report — it left the output
/// unwritten, and the claim on those bytes is what carries the reason. So the
/// read is the assertion: it must fail, and it must fail on the limit that
/// stopped the launch rather than on anything the runtime invented.
fn resource_error(client: &Client, out: Handle) -> ResourceLimitError {
    let err = client
        .read_one(out)
        .expect_err("a refused launch never wrote the buffer, so the read must fail");

    let ServerError::Several { mut errors, .. } = err else {
        panic!("a read of an unwritten buffer reports its failures, got: {err}");
    };
    match errors.remove(0) {
        ServerError::Unwritten { root, .. } => match *root {
            ServerError::Launch(LaunchError::TooManyResources(inner)) => inner,
            other => panic!("should be a resource error, is {other:?}"),
        },
        other => panic!("should be an unwritten-bytes report, is {other:?}"),
    }
}

/// A launch whose kernel panicked while expanding never wrote its output, so the read fails on
/// that panic instead of handing back the bytes the buffer held before, and fails as a defect,
/// not as a refusal.
///
/// The launch runs on the device thread inside a task nobody waits on, so the panic cannot reach
/// the caller there: the output's claim is what carries it.
pub fn test_expansion_panic_fails_the_read<R: Runtime>(client: Client) {
    let output = client.create_from_slice(u32::as_bytes(&[7]));

    kernel_panicking_in_expansion::launch(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        unsafe { BufferArg::from_raw_parts(output.clone(), 1) },
        true,
    );

    let err = client.read_one(output).expect_err(
        "a kernel that panicked while expanding never wrote the buffer, so the read must fail",
    );
    let report = alloc::format!("{err:?}");
    assert!(
        report.contains("this kernel refuses to expand"),
        "the read must fail on the expansion's panic, got: {report}"
    );
    assert!(
        !err.is_refusal(),
        "a panic is a defect a test harness must report, not a refusal it may skip: {report}"
    );
}

/// [`test_expansion_panic_fails_the_read`] for an atomic buffer taken by `&`: an atomic is written
/// through `&`, so the launch declares it written whatever its signature says, and the read fails
/// on the panic instead of handing back the bytes it held.
pub fn test_expansion_panic_fails_the_read_of_a_shared_atomic<R: Runtime>(client: Client) {
    let output = client.create_from_slice(u32::as_bytes(&[7]));

    atomic_kernel_panicking_in_expansion::launch(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        unsafe { BufferArg::from_raw_parts(output.clone(), 1) },
        true,
    );

    let err = client.read_one(output).expect_err(
        "a kernel that panicked while expanding never added into the atomic, so the read must fail",
    );
    let report = alloc::format!("{err:?}");
    assert!(
        report.contains("this kernel refuses to expand"),
        "the read must fail on the expansion's panic, got: {report}"
    );
}

pub fn test_shared_memory_error<R: Runtime>(client: Client) {
    // A CPU runtime emulates the cube model rather than dispatching it, so it
    // enforces none of these limits and refuses nothing.
    if client.properties().hardware.num_cpu_cores.is_some() {
        return;
    }

    let max_shared_size = client.properties().hardware.max_shared_memory_size;

    let shared_size = (max_shared_size + 1).div_ceil(size_of::<u32>());
    let requested_bytes = shared_size * size_of::<u32>();

    let handle = client.create_from_slice(u32::as_bytes(&[0]));
    kernel_resource_errors::launch(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        unsafe { BufferArg::from_raw_parts(handle.clone(), 1) },
        shared_size,
    );

    match resource_error(&client, handle) {
        ResourceLimitError::SharedMemory { requested, max, .. } => {
            assert_eq!(
                requested_bytes, requested,
                "Requested should be equal to requested size"
            );
            assert_eq!(
                max_shared_size, max,
                "Max should be equal to max shared size"
            );
        }
        other => panic!("should be a shared-memory limit, is {other:?}"),
    }
}

pub fn test_cube_dim_error<R: Runtime>(client: Client) {
    // A CPU runtime emulates the cube model rather than dispatching it, so it
    // enforces none of these limits and refuses nothing. Same reason the
    // shared-memory case skips it.
    if client.properties().hardware.num_cpu_cores.is_some() {
        return;
    }
    let max_cube_dim = client.properties().hardware.max_cube_dim;
    let max_units = client.properties().hardware.max_units_per_cube;

    // CPU has no limit, and + 1 will overflow
    if max_cube_dim.2 == u32::MAX {
        return;
    }

    let handle = client.create_from_slice(u32::as_bytes(&[0]));

    kernel_resource_errors::launch(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_3d(1, 1, max_cube_dim.2 + 1),
        unsafe { BufferArg::from_raw_parts(handle.clone(), 1) },
        1,
    );
    match resource_error(&client, handle) {
        ResourceLimitError::CubeDim { requested, max, .. } => {
            assert_eq!((1, 1, max_cube_dim.2 + 1), requested);
            assert_eq!(max_cube_dim, max);
        }
        // Could also be valid
        ResourceLimitError::Units { requested, max, .. } if max_cube_dim.2 >= max_units => {
            assert_eq!(max_cube_dim.2 + 1, requested);
            assert_eq!(max_units, max);
        }
        other => panic!("should be a cube-dim limit, is {other:?}"),
    }
}

pub fn test_max_units_error<R: Runtime>(client: Client) {
    // A CPU runtime emulates the cube model rather than dispatching it, so it
    // enforces none of these limits and refuses nothing. Same reason the
    // shared-memory case skips it.
    if client.properties().hardware.num_cpu_cores.is_some() {
        return;
    }
    let max_cube_dim = client.properties().hardware.max_cube_dim;
    // CPU has no limit, and num_elems will overflow
    if max_cube_dim.2 == u32::MAX {
        return;
    }

    let max_units = client.properties().hardware.max_units_per_cube;
    let cube_dim: CubeDim = max_cube_dim.into();
    let requested_units = cube_dim.num_elems();

    let handle = client.create_from_slice(u32::as_bytes(&[0]));

    kernel_resource_errors::launch(
        &client,
        CubeCount::Static(1, 1, 1),
        cube_dim,
        unsafe { BufferArg::from_raw_parts(handle.clone(), 1) },
        1,
    );

    match resource_error(&client, handle) {
        ResourceLimitError::Units { requested, max, .. } => {
            assert_eq!(requested_units, requested);
            assert_eq!(max_units, max);
        }
        other => panic!("should be a units limit, is {other:?}"),
    }
}

pub fn test_kernel_dynamic_addressing<R: Runtime>(client: Client, address_type: AddressType) {
    let handle = client.create_from_slice(f32::as_bytes(&[0.0, 1.0]));

    if !client.properties().supports_address(address_type) {
        println!("Skipping dynamic addressing kernel, no type support");
        return;
    }

    kernel_dynamic_addressing::launch(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        address_type,
        unsafe { BufferArg::from_raw_parts(handle.clone(), 2) },
    );

    let actual = client.read_one_unchecked(handle);
    let actual = f32::from_bytes(&actual);

    assert_eq!(actual[0], 5.0);
}

#[cube(launch)]
pub fn kernel_buffer_len<N: Size>(input: &[Vector<f32, N>], output: &mut [u32]) {
    if UNIT_POS == 0 {
        output[0] = input.len() as u32;
    }
}

#[cube(launch)]
pub fn kernel_alias_len(input: &[u32], output: &mut [u32]) {
    if UNIT_POS == 0 {
        output[0] = input[0] + output.len() as u32;
    }
}

/// The scalars a buffer is declared with, on a handle that holds `HANDLE_SCALARS`.
const DECLARED_SCALARS: usize = 8;
const HANDLE_SCALARS: usize = 16;
/// A vector size that does not divide `PARTIAL_SCALARS`, which leaves a trailing partial vector.
const PARTIAL_VECTOR_SIZE: usize = 4;
const PARTIAL_SCALARS: usize = 6;

/// What `buf.len()` reads in a kernel taking vectors of `vector_size`, for a buffer declared
/// with `declared` scalars on a handle of `HANDLE_SCALARS`.
fn buffer_len_seen(client: &Client, vector_size: usize, declared: usize) -> u32 {
    let input = client.create_from_slice(f32::as_bytes(&[1.0; HANDLE_SCALARS]));
    let output = client.create_from_slice(u32::as_bytes(&[u32::MAX]));

    kernel_buffer_len::launch(
        client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        vector_size,
        unsafe { BufferArg::from_raw_parts(input, declared) },
        unsafe { BufferArg::from_raw_parts(output.clone(), 1) },
    );

    let actual = client.read_one_unchecked(output);
    let actual = u32::from_bytes(&actual);
    assert_eq!(actual.len(), 1, "a failed launch reads back nothing");
    actual[0]
}

/// A buffer declared shorter than its handle is as long as declared, counted in the kernel's
/// vectors. A trailing partial vector is not one of them.
pub fn test_buffer_len_is_the_declared_length<R: Runtime>(client: Client) {
    for vector_size in [1, 2, 4] {
        assert_eq!(
            buffer_len_seen(&client, vector_size, DECLARED_SCALARS),
            (DECLARED_SCALARS / vector_size) as u32,
            "at {vector_size} scalars a vector"
        );
    }
    assert_eq!(
        buffer_len_seen(&client, PARTIAL_VECTOR_SIZE, PARTIAL_SCALARS),
        (PARTIAL_SCALARS / PARTIAL_VECTOR_SIZE) as u32,
        "{PARTIAL_SCALARS} scalars in vectors of {PARTIAL_VECTOR_SIZE}"
    );
}

/// An alias has no length of its own: the kernel reads the declared length of the buffer it
/// aliases.
pub fn test_alias_len_is_the_aliased_length<R: Runtime>(client: Client) {
    let handle = client.create_from_slice(u32::as_bytes(&[100; HANDLE_SCALARS]));

    kernel_alias_len::launch(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        unsafe { BufferArg::from_raw_parts(handle.clone(), DECLARED_SCALARS) },
        BufferArg::alias(0, DECLARED_SCALARS),
    );

    let actual = client.read_one_unchecked(handle);
    let actual = u32::from_bytes(&actual);
    assert_eq!(
        actual.len(),
        HANDLE_SCALARS,
        "a failed launch reads back nothing"
    );
    assert_eq!(actual[0], 100 + DECLARED_SCALARS as u32);
}

/// The message of the panic `launch` raises, on a thread of its own so that a launch left half
/// registered leaves nothing behind on the test's thread.
fn launch_panic(launch: impl FnOnce() + Send + 'static) -> String {
    let payload = std::thread::spawn(launch)
        .join()
        .expect_err("the launch should panic");
    match payload.downcast::<String>() {
        Ok(message) => *message,
        Err(payload) => payload
            .downcast::<&str>()
            .map(|message| message.to_string())
            .unwrap_or_default(),
    }
}

/// A declared length past the end of the handle is refused before anything runs.
pub fn test_buffer_len_beyond_the_handle_panics<R: Runtime>(client: Client) {
    let expected = alloc::format!("which holds {HANDLE_SCALARS} scalars");
    for vector_size in [1, 4] {
        let input = client.create_from_slice(f32::as_bytes(&[1.0; HANDLE_SCALARS]));
        let output = client.create_from_slice(u32::as_bytes(&[0]));
        let client = client.clone();
        let message = launch_panic(move || {
            kernel_buffer_len::launch(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(1),
                vector_size,
                unsafe { BufferArg::from_raw_parts(input, HANDLE_SCALARS + 1) },
                unsafe { BufferArg::from_raw_parts(output, 1) },
            );
        });
        assert!(
            message.contains(&expected),
            "at {vector_size} scalars a vector, got: {message}"
        );
    }
}

/// Writes what the kernel reads of its arguments' address-typed values, divided by `1 << 16` so a
/// value past `u32` still fits the `u32` output.
#[cube(launch, address_type = "dynamic")]
pub fn kernel_address_values(input: &Tensor<f32>, extent: usize, output: &mut [u32]) {
    if UNIT_POS == 0 {
        output[0] = (input.stride(0) / 65536) as u32;
        output[1] = (input.shape(1) / 65536) as u32;
        output[2] = (extent / 65536) as u32;
    }
}

/// One past the largest `u32`: the smallest value a 32-bit address type cannot hold.
const PAST_U32: usize = 1 << 32;

/// Launches [`kernel_address_values`] on a two-element buffer viewed with `strides` and `shape`,
/// which may reach far past it: the kernel reads only the values, never the elements.
fn launch_address_values(
    client: &Client,
    address_type: AddressType,
    strides: [usize; 2],
    shape: [usize; 2],
    extent: usize,
) -> Handle {
    let input = client.create_from_slice(f32::as_bytes(&[1.0, 2.0]));
    let output = client.create_from_slice(u32::as_bytes(&[7, 7, 7]));

    kernel_address_values::launch(
        client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        address_type,
        unsafe { TensorArg::from_raw_parts(input, strides.into(), shape.into()) },
        extent,
        unsafe { BufferArg::from_raw_parts(output.clone(), 3) },
    );
    output
}

/// The overflow a launch was refused with, taken from the buffer it was going to write.
///
/// The refusal reaches no one at the launch: it lives on the outputs, so the read is the
/// assertion. It must fail, on the overflow rather than anything else, and as a defect: the
/// launch was handed a value it would have truncated, which a harness must not skip.
fn argument_overflow(client: &Client, output: Handle) -> ArgumentOverflow {
    let err = client
        .read_one(output)
        .expect_err("a refused launch never wrote the buffer, so the read must fail");
    assert!(
        !err.is_refusal(),
        "a value the address type cannot hold is a defect, not a refusal: {err}"
    );
    let ServerError::Several { mut errors, .. } = err else {
        panic!("a read of an unwritten buffer reports its failures, got: {err}");
    };
    match errors.remove(0) {
        ServerError::Unwritten { root, .. } => match *root {
            ServerError::Launch(LaunchError::ArgumentOverflow(overflow)) => *overflow,
            other => panic!("should be an argument overflow, is {other:?}"),
        },
        other => panic!("should be an unwritten-bytes report, is {other:?}"),
    }
}

/// A stride past `u32` is refused at a 32-bit address type instead of reaching the kernel
/// truncated, and the refusal names the argument, the stride and its value.
pub fn test_stride_past_the_address_type_is_refused<R: Runtime>(client: Client) {
    let output = launch_address_values(&client, AddressType::U32, [PAST_U32, 1], [1, 2], 1);

    let overflow = argument_overflow(&client, output);
    assert_eq!(overflow.argument, "input");
    assert_eq!(overflow.quantity, "stride 0");
    assert_eq!(overflow.value, PAST_U32 as i128);
    assert_eq!(overflow.ty, "u32");
    assert!(
        overflow.kernel.contains("kernel_address_values")
            || overflow.kernel.contains("KernelAddressValues"),
        "the refusal names the kernel, got `{}`",
        overflow.kernel
    );
}

/// An extent past `u32` — a broadcast view, stride 0, needs no memory behind it — is refused at a
/// 32-bit address type.
pub fn test_shape_past_the_address_type_is_refused<R: Runtime>(client: Client) {
    let output = launch_address_values(&client, AddressType::U32, [1, 0], [1, PAST_U32], 1);

    let overflow = argument_overflow(&client, output);
    assert_eq!(overflow.argument, "input");
    assert_eq!(overflow.quantity, "shape 1");
    assert_eq!(overflow.value, PAST_U32 as i128);
}

/// A `usize` scalar past `u32` is refused at a 32-bit address type, where it used to panic on an
/// unwrap that named nothing.
pub fn test_usize_past_the_address_type_is_refused<R: Runtime>(client: Client) {
    let output = launch_address_values(&client, AddressType::U32, [2, 1], [1, 2], PAST_U32);

    let overflow = argument_overflow(&client, output);
    assert_eq!(overflow.argument, "extent");
    assert_eq!(overflow.quantity, "value");
    assert_eq!(overflow.value, PAST_U32 as i128);
    assert_eq!(overflow.ty, "u32");
}

/// The same values launch at a 64-bit address type, and the kernel reads them whole.
pub fn test_values_past_u32_launch_at_a_64_bit_address_type<R: Runtime>(client: Client) {
    if !client.properties().supports_address(AddressType::U64) {
        println!("Skipping 64-bit address values, no type support");
        return;
    }
    let output = launch_address_values(
        &client,
        AddressType::U64,
        [PAST_U32, 0],
        [1, PAST_U32],
        PAST_U32,
    );

    let actual = client
        .read_one(output)
        .expect("every value fits a 64-bit address type");
    let expected = (PAST_U32 / 65536) as u32;
    assert_eq!(u32::from_bytes(&actual), &[expected; 3]);
}

#[allow(missing_docs)]
#[macro_export]
macro_rules! testgen_launch {
    () => {
        use super::*;

        #[$crate::runtime_tests::test_log::test]
        fn test_launch_with_generics() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::launch::test_kernel_with_generics::<TestRuntime, FloatType>(
                client,
            );
        }

        #[$crate::runtime_tests::test_log::test]
        fn test_launch_without_generics() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::launch::test_kernel_without_generics::<TestRuntime>(client);
        }

        #[$crate::runtime_tests::test_log::test]
        fn test_launch_with_tuple() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::launch::test_kernel_with_tuple::<TestRuntime>(client);
        }

        #[$crate::runtime_tests::test_log::test]
        fn test_launch_zero_cube_count() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::launch::test_kernel_zero_cube_count::<TestRuntime>(client);
        }

        #[$crate::runtime_tests::test_log::test]
        fn test_launch_with_comptime_tag() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::launch::test_kernel_with_comptime_tag::<TestRuntime>(
                client,
            );
        }

        #[$crate::runtime_tests::test_log::test]
        fn test_launch_with_comptime_name_disambiguation() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::launch::test_kernel_comptime_name_disambiguation::<
                TestRuntime,
            >(client);
        }

        #[ignore = "Seemingly flaky with CPU emulation"]
        #[$crate::runtime_tests::test_log::test]
        fn test_launch_with_max_shared() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::launch::test_kernel_max_shared::<TestRuntime>(client);
        }
    };
}

/// Launch tests for backends that resolve a dynamic cube count to host (CUDA, HIP).
#[allow(missing_docs)]
#[macro_export]
macro_rules! testgen_launch_dynamic_count {
    () => {
        mod launch_dynamic_count {
            use super::*;

            #[$crate::runtime_tests::test_log::test]
            fn test_launch_dynamic_zero_cube_count() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::launch::test_kernel_dynamic_zero_cube_count::<
                    TestRuntime,
                >(client);
            }

            #[$crate::runtime_tests::test_log::test]
            fn test_a_zero_cube_count_launch_does_not_untaint_its_outputs() {
                let client = TestRuntime::client(&Default::default());
                cubecl_core::runtime_tests::stream_errors::test_a_zero_cube_count_launch_does_not_untaint_its_outputs::<
                    TestRuntime,
                >(client);
            }
        }
    };
}

#[macro_export]
macro_rules! testgen_launch_untyped {
    () => {
        #[test]
        fn test_launch_dynamic_addressing_32() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::launch::test_kernel_dynamic_addressing::<TestRuntime>(
                client.clone(),
                AddressType::U32,
            );
        }

        #[test]
        fn test_launch_dynamic_addressing_64() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::launch::test_kernel_dynamic_addressing::<TestRuntime>(
                client,
                AddressType::U64,
            );
        }

        #[test]
        fn test_launch_expansion_panic_fails_the_read() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::launch::test_expansion_panic_fails_the_read::<TestRuntime>(
                client,
            );
        }

        #[test]
        fn test_launch_stride_past_the_address_type_is_refused() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::launch::test_stride_past_the_address_type_is_refused::<
                TestRuntime,
            >(client);
        }

        #[test]
        fn test_launch_shape_past_the_address_type_is_refused() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::launch::test_shape_past_the_address_type_is_refused::<
                TestRuntime,
            >(client);
        }

        #[test]
        fn test_launch_usize_past_the_address_type_is_refused() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::launch::test_usize_past_the_address_type_is_refused::<
                TestRuntime,
            >(client);
        }

        #[test]
        fn test_launch_values_past_u32_launch_at_a_64_bit_address_type() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::launch::test_values_past_u32_launch_at_a_64_bit_address_type::<
                TestRuntime,
            >(client);
        }

        #[test]
        fn test_launch_expansion_panic_fails_the_read_of_a_shared_atomic() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::launch::test_expansion_panic_fails_the_read_of_a_shared_atomic::<
                TestRuntime,
            >(client);
        }

        #[test]
        fn test_launch_shared_memory_error() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::launch::test_shared_memory_error::<TestRuntime>(client);
        }

        #[test]
        fn test_launch_cube_dim_error() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::launch::test_cube_dim_error::<TestRuntime>(client);
        }

        #[test]
        fn test_launch_units_error() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::launch::test_max_units_error::<TestRuntime>(client);
        }

        #[test]
        fn test_launch_buffer_len_is_the_declared_length() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::launch::test_buffer_len_is_the_declared_length::<
                TestRuntime,
            >(client);
        }

        #[test]
        fn test_launch_alias_len_is_the_aliased_length() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::launch::test_alias_len_is_the_aliased_length::<
                TestRuntime,
            >(client);
        }

        #[test]
        fn test_launch_buffer_len_beyond_the_handle_panics() {
            let client = TestRuntime::client(&Default::default());
            cubecl_core::runtime_tests::launch::test_buffer_len_beyond_the_handle_panics::<
                TestRuntime,
            >(client);
        }
    };
}
