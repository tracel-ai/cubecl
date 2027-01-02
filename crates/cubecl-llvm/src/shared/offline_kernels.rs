//! Real kernels for the offline tests of both GPU targets: compiled from `#[cube]` without a
//! device, so a test can assert on the instructions a lowering produces.
#![cfg_attr(not(any(feature = "amdgpu", feature = "nvptx")), allow(dead_code))]

use cubecl_core as cubecl;
use cubecl_core::ir::features::MmaConfig;
#[cfg(any(feature = "cpu", feature = "nvptx"))]
use cubecl_core::ir::settings::DebugInfo;
use cubecl_core::prelude::*;
use cubecl_core::runtime_tests::offline::{self, offline_device_properties};
#[cfg(feature = "nvptx")]
use cubecl_core::{
    ir::types::MatrixShape,
    prelude::barrier::{Barrier, copy_async},
};
use cubecl_runtime::kernel::CubeKernel;
use half::bf16;
#[cfg(feature = "nvptx")]
use half::f16;
use std::sync::Arc;

pub(crate) fn device_properties(plane_dim: u32) -> Arc<DeviceProperties> {
    Arc::new(offline_device_properties(plane_dim))
}

#[cube(launch)]
fn scale(input: &[f32], output: &mut [f32]) {
    if ABSOLUTE_POS < input.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS] * 2.0;
    }
}

pub(crate) fn scale_kernel(address_type: AddressType) -> impl CubeKernel {
    let settings = KernelSettings::new(*CubeDim::new_1d(64), ExecutionMode::Checked, address_type);
    scale::Scale::new(
        settings,
        device_properties(32),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
    )
}

/// [`scale_kernel`] at 32-bit addresses, its input marked as a narrow binding and its output not.
#[cfg(feature = "amdgpu")]
pub(crate) fn narrow_input_scale_kernel() -> impl CubeKernel {
    let mut settings = KernelSettings::new(
        *CubeDim::new_1d(64),
        ExecutionMode::Checked,
        AddressType::U32,
    );
    settings.narrow_bindings.insert_position(0);
    scale::Scale::new(
        settings,
        device_properties(32),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
    )
}

/// A buffer struct: two coordinates and two indices, 16 bytes.
#[cfg(feature = "nvptx")]
#[derive(CubeType, Clone, Copy)]
#[repr(C)]
pub(crate) struct Observation {
    x: f32,
    y: f32,
    cam: u32,
    point: u32,
}

#[cfg(feature = "nvptx")]
#[cube(launch)]
fn struct_fields(obs: &[Observation], output: &mut [f32]) {
    let o = obs[ABSOLUTE_POS];
    output[ABSOLUTE_POS] = o.x + o.y + f32::cast_from(o.cam + o.point);
}

#[cfg(feature = "nvptx")]
pub(crate) fn struct_fields_kernel() -> impl CubeKernel {
    let settings = KernelSettings::new(
        *CubeDim::new_1d(64),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    struct_fields::StructFields::new(
        settings,
        device_properties(32),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
    )
}

#[cube(launch)]
fn plane_moves(input: &[f32], output: &mut [f32]) {
    let value = input[UNIT_POS as usize];
    let first = plane_broadcast(value, 0u32);
    let swapped = plane_shuffle_xor(value, 1u32);
    output[UNIT_POS as usize] = first + swapped;
}

pub(crate) fn plane_moves_kernel() -> impl CubeKernel {
    let settings = KernelSettings::new(
        *CubeDim::new_1d(32),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    plane_moves::PlaneMoves::new(
        settings,
        device_properties(32),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
    )
}

/// Keeps the `K` largest values seen, in a local array updated by a loop of `K` steps per
/// input: the shape of a top-k accumulator.
// Cube code indexes: it has no iterators to lower.
#[allow(clippy::needless_range_loop)]
#[cube(launch)]
fn keep_largest(input: &[f32], output: &mut [f32], #[comptime] k: usize) {
    let mut largest = Array::<f32>::new(k);
    #[unroll]
    for i in 0..k {
        largest[i] = f32::min_value();
    }
    for r in 0..input.len() {
        let mut candidate = input[r];
        for j in 0..k {
            let keep = largest[j] > candidate;
            let displaced = select(keep, candidate, largest[j]);
            largest[j] = select(keep, largest[j], candidate);
            candidate = displaced;
        }
    }
    #[unroll]
    for i in 0..k {
        output[i] = largest[i];
    }
}

pub(crate) fn keep_largest_kernel(k: usize) -> impl CubeKernel {
    let settings = KernelSettings::new(
        *CubeDim::new_1d(32),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    keep_largest::KeepLargest::new(
        settings,
        device_properties(32),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
        k,
    )
}

/// Scales `n` values of each unit's own, held in a local array, once per input, every loop over
/// the array unrolled: each index is a constant, so the array is vector registers, all of them
/// live across the loop over the inputs.
// Cube code indexes: it has no iterators to lower.
#[cfg(feature = "amdgpu")]
#[allow(clippy::needless_range_loop)]
#[cube(launch)]
fn scale_held(input: &[f32], output: &mut [f32], #[comptime] n: usize) {
    let mut held = Array::<f32>::new(n);
    #[unroll]
    for i in 0..n {
        held[i] = input[ABSOLUTE_POS * n + i];
    }
    for r in 0..input.len() {
        let factor = input[r];
        #[unroll]
        for i in 0..n {
            held[i] = held[i] * factor + held[(i + 1) % n];
        }
    }
    #[unroll]
    for i in 0..n {
        output[ABSOLUTE_POS * n + i] = held[i];
    }
}

#[cfg(feature = "amdgpu")]
pub(crate) fn scale_held_kernel(n: usize) -> impl CubeKernel {
    let settings = KernelSettings::new(
        *CubeDim::new_1d(32),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    scale_held::ScaleHeld::new(
        settings,
        device_properties(32),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
        n,
    )
}

/// Copies `n` inputs into a local array, then writes the one each unit's own input picks: an
/// index known only when the kernel runs, so the array lives in scratch memory.
#[cfg(feature = "amdgpu")]
#[cube(launch)]
fn pick_held(input: &[u32], output: &mut [u32], #[comptime] n: usize) {
    let mut held = Array::<u32>::new(n);
    #[unroll]
    for i in 0..n {
        held[i] = input[i];
    }
    let picked = input[ABSOLUTE_POS] as usize % n;
    output[ABSOLUTE_POS] = held[picked];
}

#[cfg(feature = "amdgpu")]
pub(crate) fn pick_held_kernel(n: usize) -> impl CubeKernel {
    let settings = KernelSettings::new(
        *CubeDim::new_1d(32),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    pick_held::PickHeld::new(
        settings,
        device_properties(32),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
        n,
    )
}

/// [`keep_largest`] repeated by a loop of 256 turns, whose counter indexes nothing.
// Cube code indexes: it has no iterators to lower.
#[cfg(feature = "nvptx")]
#[allow(clippy::needless_range_loop)]
#[cube(launch)]
fn keep_largest_rounds(input: &[f32], output: &mut [f32], #[comptime] k: usize) {
    let mut largest = Array::<f32>::new(k);
    #[unroll]
    for i in 0..k {
        largest[i] = f32::min_value();
    }
    for _ in 0..256u32 {
        for r in 0..input.len() {
            let mut candidate = input[r];
            for j in 0..k {
                let keep = largest[j] > candidate;
                let displaced = select(keep, candidate, largest[j]);
                largest[j] = select(keep, largest[j], candidate);
                candidate = displaced;
            }
        }
    }
    #[unroll]
    for i in 0..k {
        output[i] = largest[i];
    }
}

#[cfg(feature = "nvptx")]
pub(crate) fn keep_largest_rounds_kernel(k: usize) -> impl CubeKernel {
    keep_largest_rounds::KeepLargestRounds::new(
        walk_settings(),
        device_properties(32),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
        k,
    )
}

#[cfg(feature = "nvptx")]
fn walk_settings() -> KernelSettings {
    KernelSettings::new(
        *CubeDim::new_1d(32),
        ExecutionMode::Unchecked,
        AddressType::U32,
    )
}

/// A sum carried through a loop of 256 turns around a walk of a local array: the outer loop
/// carries a value its inner counter does not depend on.
// Cube code indexes: it has no iterators to lower.
#[cfg(feature = "nvptx")]
#[allow(clippy::needless_range_loop)]
#[cube(launch)]
fn carried_sum_around_walk(input: &[f32], output: &mut [f32]) {
    let mut values = Array::<f32>::new(64usize);
    #[unroll]
    for i in 0..64usize {
        values[i] = input[i];
    }
    let mut sum = 0.0f32;
    for _ in 0..256u32 {
        for j in 0..64usize {
            sum += values[j];
        }
    }
    output[UNIT_POS as usize] = sum;
}

#[cfg(feature = "nvptx")]
pub(crate) fn carried_sum_around_walk_kernel() -> impl CubeKernel {
    carried_sum_around_walk::CarriedSumAroundWalk::new(
        walk_settings(),
        device_properties(32),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
    )
}

/// Fills a local array with a counter kept in a variable, so the index is carried from turn to
/// turn rather than being the loop's own counter.
#[cfg(feature = "nvptx")]
#[allow(
    clippy::explicit_counter_loop,
    reason = "Exercise a loop-carried counter separate from the loop index"
)]
#[cube(launch)]
fn counted_walk(input: &[f32], output: &mut [f32]) {
    let mut values = Array::<f32>::new(256usize);
    let mut count = 0usize;
    for _ in 0..256u32 {
        values[count] = input[count];
        count += 1;
    }
    output[UNIT_POS as usize] = values[0usize] + values[255usize];
}

#[cfg(feature = "nvptx")]
pub(crate) fn counted_walk_kernel() -> impl CubeKernel {
    counted_walk::CountedWalk::new(
        walk_settings(),
        device_properties(32),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
    )
}

/// How a cube waits for its turn on a relay's counter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Wait {
    /// Spins on an atomic load, as cubek's `Relay::take` does.
    Load,
    /// Spins on a compare-exchange that writes back what it reads.
    CompareExchange,
}

/// One turn of a relay between cubes: wait until `turns` names this cube, add the `weights`
/// into the `carry` the turn before left, and hand the turn on. The shape of a hypercube
/// routine, whose cubes take turns at the same rows within a launch.
#[cube(launch)]
fn relay(
    turns: &[Atomic<u32>],
    carry: &mut [f32],
    weights: &[f32],
    out: &mut [f32],
    #[comptime] wait: Wait,
) {
    let turn = CUBE_POS as u32;
    if UNIT_POS_PLANE == 0 {
        loop {
            if comptime!(wait == Wait::Load) {
                if turns[0].load() == turn {
                    break;
                }
            } else if turns[0].compare_exchange_weak(turn, turn) == turn {
                break;
            }
        }
    }
    sync_storage();
    let sum = carry[0] + weights[0];
    out[ABSOLUTE_POS] = sum;
    sync_storage();
    if UNIT_POS_PLANE == 0 {
        carry[0] = sum;
        turns[0].store(turn + 1);
    }
}

pub(crate) fn relay_kernel(wait: Wait) -> impl CubeKernel {
    let settings = KernelSettings::new(
        *CubeDim::new_1d(32),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    relay::Relay::new(
        settings,
        device_properties(32),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
        wait,
    )
}

/// A word read as four `e2m1x2` and cast to eight `f16`, then the eight cast back: what a reader
/// of a packed fp4 weight does.
#[cfg(any(feature = "nvptx", feature = "amdgpu"))]
#[cube(launch)]
fn fp4_round_trip(words: &[u32], out: &mut [u32]) {
    let codes = Vector::<cubecl_core::e2m1x2, Const<4>>::reinterpret(words[ABSOLUTE_POS]);
    let values = Vector::<half::f16, Const<8>>::cast_from(codes);
    let encoded = Vector::<cubecl_core::e2m1x2, Const<4>>::cast_from(values);
    out[ABSOLUTE_POS] = u32::reinterpret(encoded);
}

#[cfg(any(feature = "nvptx", feature = "amdgpu"))]
pub(crate) fn fp4_round_trip_kernel() -> impl CubeKernel {
    let settings = KernelSettings::new(
        *CubeDim::new_1d(32),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    fp4_round_trip::Fp4RoundTrip::new(
        settings,
        device_properties(32),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
    )
}

/// A word read as four `e4m3` codes and cast to four `F`: what a reader of `e4m3` block scales
/// or an `e4m3` cache decoded into a stage holds.
///
/// # Operands
///
/// - `words`: packed `u32` words, each holding four `e4m3` codes (lowest byte first).
/// - `out`: destination buffer receiving one `Vector<F, Const<4>>` per word.
#[cube(launch)]
fn e4m3_decode<F: Float>(words: &[u32], out: &mut [Vector<F, Const<4>>]) {
    let codes = Vector::<cubecl_core::e4m3, Const<4>>::reinterpret(words[ABSOLUTE_POS]);
    out[ABSOLUTE_POS] = Vector::<F, Const<4>>::cast_from(codes);
}

pub fn e4m3_decode_kernel<F: Float>() -> impl CubeKernel {
    let settings = KernelSettings::new(
        *CubeDim::new_1d(32),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    e4m3_decode::E4m3Decode::<F>::new(
        settings,
        device_properties(32),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
    )
}

/// Four `f32` cast to `e4m3` and stored as one word: what a stage of probabilities beside `e4m3`
/// values holds.
#[cube(launch)]
fn e4m3_encode(values: &[Vector<f32, Const<4>>], out: &mut [u32]) {
    let codes = Vector::<cubecl_core::e4m3, Const<4>>::cast_from(values[ABSOLUTE_POS]);
    out[ABSOLUTE_POS] = u32::reinterpret(codes);
}

pub(crate) fn e4m3_encode_kernel() -> impl CubeKernel {
    let settings = KernelSettings::new(
        *CubeDim::new_1d(32),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    e4m3_encode::E4m3Encode::new(
        settings,
        device_properties(32),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
    )
}

/// Scales `input` into `output` and counts the units into `tally`, dropping what the count was:
/// an accumulation no cube waits on.
#[cube(launch)]
fn tally(input: &[f32], output: &mut [f32], tally: &[Atomic<u32>]) {
    output[ABSOLUTE_POS] = input[ABSOLUTE_POS] * 2.0;
    tally[0].fetch_add(1u32);
}

/// [`tally`] counting into a `Peer` buffer, which kernels on other devices reach while it runs.
#[cfg(feature = "amdgpu")]
#[cube(launch)]
fn peer_tally(input: &[f32], output: &mut [f32], tally: &Peer<[Atomic<u32>]>) {
    output[ABSOLUTE_POS] = input[ABSOLUTE_POS] * 2.0;
    sync_system();
    tally[0].fetch_add(1u32);
}

#[cfg(feature = "amdgpu")]
pub(crate) fn peer_tally_kernel() -> impl CubeKernel {
    let settings = KernelSettings::new(
        *CubeDim::new_1d(32),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    peer_tally::PeerTally::new(
        settings,
        device_properties(32),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
        PeerCompilationArg,
    )
}

/// Bytes permuted by selectors only known when it runs.
#[cube(launch)]
fn byte_permutes(low: &[u32], high: &[u32], selectors: &[u32], out: &mut [u32]) {
    let unit = UNIT_POS as usize;
    out[unit] = byte_permute(low[unit], high[unit], selectors[unit]);
}

pub(crate) fn byte_permutes_kernel() -> impl CubeKernel {
    let settings = KernelSettings::new(
        *CubeDim::new_1d(32),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    byte_permutes::BytePermutes::new(
        settings,
        device_properties(32),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
    )
}

#[cfg(feature = "nvptx")]
#[cube(launch)]
fn packed_dot_products(a: &[i32], b: &[i32], sums: &mut [i32]) {
    let unit = UNIT_POS as usize;
    sums[unit] = dp4a(a[unit], b[unit], sums[unit]);
}

#[cfg(feature = "nvptx")]
pub(crate) fn packed_dot_products_kernel() -> impl CubeKernel {
    let settings = KernelSettings::new(
        *CubeDim::new_1d(32),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    packed_dot_products::PackedDotProducts::new(
        settings,
        device_properties(32),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
    )
}

/// A store to global memory and one to shared memory ahead of a cube barrier, and a load of each
/// past it.
#[cfg(feature = "amdgpu")]
#[cube(launch)]
fn cube_meeting(stored: &mut [u32], read: &[u32], out: &mut [u32]) {
    let mut handed = Shared::<[u32]>::new_slice(64usize);
    let unit = UNIT_POS as usize;
    stored[unit] = UNIT_POS;
    handed[unit] = UNIT_POS;
    sync_cube();
    out[unit] = handed[63 - unit] + read[unit];
}

#[cfg(feature = "amdgpu")]
pub(crate) fn cube_meeting_kernel() -> impl CubeKernel {
    // Two planes, or the barrier is a plane's own.
    let settings = KernelSettings::new(
        *CubeDim::new_1d(64),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    cube_meeting::CubeMeeting::new(
        settings,
        device_properties(32),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
    )
}

/// Plain stores into a peer's `data`, a fence of `order` at `sync`, then a flag store: a hand-off
/// with no barrier.
#[cube(launch)]
fn fence_send(
    data: &mut Peer<[u32]>,
    flag: &Peer<[Atomic<u32>]>,
    #[comptime] order: MemoryOrder,
    #[comptime] sync: SyncScope,
) {
    data[ABSOLUTE_POS] = ABSOLUTE_POS as u32;
    fence(comptime![order], comptime![sync]);
    flag[ABSOLUTE_POS].store(1u32);
}

pub(crate) fn fence_send_kernel(order: MemoryOrder, sync: SyncScope) -> impl CubeKernel {
    fence_kernel(|settings| {
        fence_send::FenceSend::new(
            settings,
            device_properties(32),
            Arc::new(TargetProperties::default()),
            PeerCompilationArg,
            PeerCompilationArg,
            order,
            sync,
        )
    })
}

/// Polls a peer's flag, then fences with `order` at `sync` and reads the data it guards.
#[cube(launch)]
fn fence_poll(
    flag: &Peer<[Atomic<u32>]>,
    data: &Peer<[u32]>,
    out: &mut [u32],
    #[comptime] order: MemoryOrder,
    #[comptime] sync: SyncScope,
) {
    while flag[ABSOLUTE_POS].load() == 0u32 {}
    fence(comptime![order], comptime![sync]);
    out[ABSOLUTE_POS] = data[ABSOLUTE_POS];
}

pub(crate) fn fence_poll_kernel(order: MemoryOrder, sync: SyncScope) -> impl CubeKernel {
    fence_kernel(|settings| {
        fence_poll::FencePoll::new(
            settings,
            device_properties(32),
            Arc::new(TargetProperties::default()),
            PeerCompilationArg,
            PeerCompilationArg,
            BufferCompilationArg { inplace: None },
            order,
            sync,
        )
    })
}

fn fence_kernel<K: CubeKernel>(build: impl FnOnce(KernelSettings) -> K) -> K {
    build(KernelSettings::new(
        *CubeDim::new_1d(32),
        ExecutionMode::Unchecked,
        AddressType::U32,
    ))
}

pub(crate) fn tally_kernel() -> impl CubeKernel {
    let settings = KernelSettings::new(
        *CubeDim::new_1d(32),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    tally::Tally::new(
        settings,
        device_properties(32),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
    )
}

/// Walks a column in steps of 32 rows, one row per unit: how a matmul reads its weight along
/// the reduced axis. A cube starts at its position split by a runtime count, so the start of
/// every address holds a division by a value only known at launch.
#[cfg(feature = "nvptx")]
#[cube(launch)]
fn strided_walk(
    input: &[f32],
    output: &mut [f32],
    bands: u32,
    pitch: u32,
    stride: u32,
    steps: u32,
) {
    let start = (CUBE_POS_Y % bands) * pitch;
    let mut sum = 0.0f32;
    for step in 0..steps {
        let row = step * 32 + UNIT_POS_X;
        sum += input[(row * stride + start) as usize];
    }
    output[ABSOLUTE_POS] = sum;
}

#[cfg(feature = "nvptx")]
pub(crate) fn strided_walk_kernel() -> impl CubeKernel {
    let settings = KernelSettings::new(
        *CubeDim::new_1d(32),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    strided_walk::StridedWalk::new(
        settings,
        device_properties(32),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
        (),
        (),
        (),
        (),
    )
}

#[cfg(feature = "nvptx")]
#[cube(launch)]
fn tf32_round(input: &[Vector<f32, Const<4>>], output: &mut [Vector<f32, Const<4>>]) {
    if ABSOLUTE_POS < input.len() {
        let rounded = Vector::<tf32, Const<4>>::cast_from(input[ABSOLUTE_POS]);
        output[ABSOLUTE_POS] = Vector::<f32, Const<4>>::cast_from(rounded);
    }
}

#[cfg(feature = "nvptx")]
pub(crate) fn tf32_round_kernel() -> impl CubeKernel {
    let settings = KernelSettings::new(
        *CubeDim::new_1d(32),
        ExecutionMode::Checked,
        AddressType::U32,
    );
    tf32_round::Tf32Round::new(
        settings,
        device_properties(32),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
    )
}

#[cfg(feature = "nvptx")]
type Tf32 = tf32;

#[allow(clippy::excessive_precision)]
#[cfg(feature = "nvptx")]
#[cube(launch)]
fn tf32_round_constants(output: &mut [f32]) {
    output[0] = f32::cast_from(Tf32::cast_from(1.00048828125f32));
    output[1] = f32::cast_from(Tf32::cast_from(-1.00048828125f32));
    output[2] = f32::cast_from(Tf32::cast_from(2049i32));
    output[3] = f32::cast_from(Tf32::cast_from(4098u32));
}

#[cfg(feature = "nvptx")]
pub(crate) fn tf32_round_constants_kernel() -> impl CubeKernel {
    let settings = KernelSettings::new(
        *CubeDim::new_1d(1),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    tf32_round_constants::Tf32RoundConstants::new(
        settings,
        device_properties(32),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
    )
}

/// `nested_calls` of `cubecl-core` at `level`: two inlined `#[cube]` functions.
#[cfg(any(feature = "cpu", feature = "nvptx"))]
pub(crate) fn nested_calls_kernel(level: DebugInfo) -> impl CubeKernel {
    offline::nested_calls_kernel(device_properties(32), level)
}

/// `nested_calls_with_source` of `cubecl-core`: full debug data with the text of its file.
pub(crate) fn nested_calls_with_source_kernel() -> impl CubeKernel {
    offline::nested_calls_with_source_kernel(device_properties(32))
}

/// `bf16` arithmetic, a comparison, a square root and a plane reduction, which the backend
/// lowers as native `bfloat`.
#[cube(launch)]
fn bf16_math(input: &[Vector<bf16, Const<4>>], output: &mut [Vector<bf16, Const<4>>]) {
    let value = input[UNIT_POS as usize];
    let scaled = value * Vector::new(bf16::new(1.5)) + Vector::new(bf16::new(0.25));
    let positive = select_many(
        scaled.greater_than(&Vector::new(bf16::new(0.0))),
        scaled,
        scaled.abs().sqrt(),
    );
    output[UNIT_POS as usize] = plane_sum(positive);
}

pub(crate) fn bf16_math_kernel() -> impl CubeKernel {
    let settings = KernelSettings::new(
        *CubeDim::new_1d(32),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    bf16_math::Bf16Math::new(
        settings,
        device_properties(32),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
    )
}

/// One tile product of `A` by `B` accumulating in `CD`.
#[cube(launch)]
fn tile_product<A: Scalar, B: Scalar, CD: Numeric>(
    lhs: &[A],
    rhs: &[B],
    out: &mut [CD],
    #[comptime] m: usize,
    #[comptime] n: usize,
    #[comptime] k: usize,
) {
    let a = cmma::Matrix::<A>::from_slice(
        cmma::MatrixIdent::A,
        m,
        n,
        k,
        cmma::MatrixLayout::RowMajor,
        lhs,
        k as u32,
    );
    let b = cmma::Matrix::<B>::from_slice(
        cmma::MatrixIdent::B,
        m,
        n,
        k,
        cmma::MatrixLayout::ColMajor,
        rhs,
        k as u32,
    );
    let c = cmma::Matrix::<CD>::from_value(
        cmma::MatrixIdent::Accumulator,
        m,
        n,
        k,
        cmma::MatrixLayout::Undefined,
        CD::from_int(0),
    );
    cmma::execute(&a, &b, &c, &c);
    cmma::store(out, &c, n as u32, cmma::MatrixLayout::RowMajor);
}

/// The side of the square tile [`fragment_registers`] multiplies, and its depth.
const FRAGMENT_TILE: usize = 16;

/// One `16 × 16 × 16` `f16` product summed in `CD`, whose sum each lane copies out of its
/// fragment into its registers and writes out, its `cells` registers one after another.
///
/// - `lhs`: the `A` tile, row-major, `FRAGMENT_TILE` values a row.
/// - `rhs`: the `B` tile, column-major, `FRAGMENT_TILE` values a column.
/// - `out`: the lanes' registers, lane after lane, `cells` to a lane.
#[cube(launch)]
fn fragment_registers<CD: Numeric>(
    lhs: &[half::f16],
    rhs: &[half::f16],
    out: &mut [CD],
    #[comptime] cells: usize,
) {
    let a = cmma::Matrix::<half::f16>::from_slice(
        cmma::MatrixIdent::A,
        FRAGMENT_TILE,
        FRAGMENT_TILE,
        FRAGMENT_TILE,
        cmma::MatrixLayout::RowMajor,
        lhs,
        FRAGMENT_TILE as u32,
    );
    let b = cmma::Matrix::<half::f16>::from_slice(
        cmma::MatrixIdent::B,
        FRAGMENT_TILE,
        FRAGMENT_TILE,
        FRAGMENT_TILE,
        cmma::MatrixLayout::ColMajor,
        rhs,
        FRAGMENT_TILE as u32,
    );
    let c = cmma::Matrix::<CD>::from_value(
        cmma::MatrixIdent::Accumulator,
        FRAGMENT_TILE,
        FRAGMENT_TILE,
        FRAGMENT_TILE,
        cmma::MatrixLayout::Undefined,
        CD::from_int(0),
    );
    cmma::execute(&a, &b, &c, &c);
    let registers = c.to_registers::<Const<1>>();
    let first = UNIT_POS_PLANE as usize * cells;
    #[unroll]
    for i in 0..cells {
        out[first + i] = registers[i].extract(0usize);
    }
}

/// [`fragment_registers`] for one plane of `plane_dim` units, under `target`.
pub fn fragment_registers_kernel<CD: Numeric + cubecl_core::CubeElement>(
    target: TargetProperties,
    plane_dim: u32,
) -> impl CubeKernel {
    let settings = KernelSettings::new(
        *CubeDim::new_1d(plane_dim),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    let mut props = (*device_properties(plane_dim)).clone();
    let half = half::f16::cube_type();
    props.features.matmul.cmma.insert(MmaConfig {
        a_type: half,
        b_type: half,
        cd_type: CD::cube_type(),
        m: FRAGMENT_TILE as u32,
        n: FRAGMENT_TILE as u32,
        k: FRAGMENT_TILE as u32,
    });
    let cells = FRAGMENT_TILE * FRAGMENT_TILE / plane_dim as usize;
    fragment_registers::FragmentRegisters::<CD>::new(
        settings,
        Arc::new(props),
        Arc::new(target),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
        cells,
    )
}

/// How the lanes of [`register_lines`] hold a line of its sum, as cubecl-tile's register drain
/// reads them off the target's positions.
#[cfg(feature = "amdgpu")]
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(crate) enum LineHolding {
    /// A lane holds its lines as they lie (RDNA4).
    One,
    /// Each of four neighbouring lanes holds one cell of each line of a block (CDNA).
    Neighbours,
    /// A lane and the lane half a plane away hold a row every other column each (RDNA3).
    Halves,
}

/// One `16 × 16 × 16` `f16` product summed in `f32`, its sum written row-major out of the
/// registers its lanes hold it in, four cells a line: the code cubecl-tile's register drain emits
/// into a destination bound four values a line. Where four neighbouring lanes share a line, as on
/// CDNA, each group of four first transposes its blocks of four cells by a butterfly of plane
/// shuffles; where a lane and the lane half a plane away split a row by column parity, as on
/// RDNA3, they exchange half their cells and each holds its half of the row; where a lane holds
/// its lines as they lie, as on RDNA4, it writes them so.
///
/// - `lhs`: the `A` tile, row-major, `FRAGMENT_TILE` values a row.
/// - `rhs`: the `B` tile, column-major, `FRAGMENT_TILE` values a column.
/// - `out`: the sum, row-major, four values a line.
#[cfg(feature = "amdgpu")]
#[cube(launch)]
fn register_lines(
    lhs: &[half::f16],
    rhs: &[half::f16],
    out: &mut [Vector<f32, Const<4>>],
    #[comptime] holding: LineHolding,
) {
    let a = cmma::Matrix::<half::f16>::from_slice(
        cmma::MatrixIdent::A,
        FRAGMENT_TILE,
        FRAGMENT_TILE,
        FRAGMENT_TILE,
        cmma::MatrixLayout::RowMajor,
        lhs,
        FRAGMENT_TILE as u32,
    );
    let b = cmma::Matrix::<half::f16>::from_slice(
        cmma::MatrixIdent::B,
        FRAGMENT_TILE,
        FRAGMENT_TILE,
        FRAGMENT_TILE,
        cmma::MatrixLayout::ColMajor,
        rhs,
        FRAGMENT_TILE as u32,
    );
    let c = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        FRAGMENT_TILE,
        FRAGMENT_TILE,
        FRAGMENT_TILE,
        cmma::MatrixLayout::Undefined,
        0.0,
    );
    cmma::execute(&a, &b, &c, &c);
    let def =
        cmma::MmaDefinition::<f32, f32, f32>::new(FRAGMENT_TILE, FRAGMENT_TILE, FRAGMENT_TILE);
    let size!(NC) = def.vector_size(cmma::MatrixIdent::Accumulator);
    let run = def.vector_size(cmma::MatrixIdent::Accumulator);
    let elems = def.elems_per_lane(cmma::MatrixIdent::Accumulator);
    let registers = c.to_registers::<NC>();
    let mut cells = Array::<f32>::new(elems);
    #[unroll]
    for i in 0..comptime!(elems / run) {
        #[unroll]
        for e in 0..run {
            cells[i * run + e] = registers[i].extract(e);
        }
    }
    let holders = comptime!(match holding {
        LineHolding::Neighbours => 4usize,
        LineHolding::One | LineHolding::Halves => 1usize,
    });
    #[unroll]
    for bit in 0..comptime!(holders.trailing_zeros() as usize) {
        let mask = 1usize << bit;
        let upper = (UNIT_POS_PLANE / comptime!(mask as u32)) % 2 == 1;
        #[unroll]
        for pair in 0..comptime!(elems / 2) {
            let low = (pair / mask) * 2 * mask + pair % mask;
            let high = low + mask;
            let sent = select(upper, cells[low], cells[high]);
            let got = plane_shuffle_xor(sent, comptime!(mask as u32));
            cells[low] = select(upper, got, cells[low]);
            cells[high] = select(upper, cells[high], got);
        }
    }
    if comptime!(holding == LineHolding::Halves) {
        let lanes = comptime::target_properties()
            .comptime()
            .mma
            .const_plane_lane_count;
        let half = lanes / 2;
        let second = UNIT_POS_PLANE >= half;
        let pairs = comptime!(elems / 2);
        let mut regrouped = Array::<f32>::new(elems);
        #[unroll]
        for m in 0..pairs {
            let sent = select(second, cells[m], cells[pairs + m]);
            let got = plane_shuffle_xor(sent, half);
            regrouped[2 * m] = select(second, got, cells[m]);
            regrouped[2 * m + 1] = select(second, cells[pairs + m], got);
        }
        let place = UNIT_POS_PLANE / half;
        let (row, first) =
            def.position_of_nth(UNIT_POS_PLANE % half, 0u32, cmma::MatrixIdent::Accumulator);
        #[unroll]
        for line in 0..comptime!(elems / 4) {
            let col = first + place * comptime!(elems as u32) + comptime!((line * 4) as u32);
            let mut value = Vector::<f32, Const<4>>::empty();
            #[unroll]
            for e in 0..4usize {
                value.insert(e, regrouped[line * 4 + e]);
            }
            out[(row * comptime!((FRAGMENT_TILE / 4) as u32) + col / 4) as usize] = value;
        }
    } else {
        let first_holder = UNIT_POS_PLANE / comptime!(holders as u32) * comptime!(holders as u32);
        let place = UNIT_POS_PLANE % comptime!(holders as u32);
        #[unroll]
        for line in 0..comptime!(elems / 4) {
            let (row, col) = def.position_of_nth(
                first_holder,
                (line * 4) as u32 + place,
                cmma::MatrixIdent::Accumulator,
            );
            let mut value = Vector::<f32, Const<4>>::empty();
            #[unroll]
            for e in 0..4usize {
                value.insert(e, cells[line * 4 + e]);
            }
            out[(row * comptime!((FRAGMENT_TILE / 4) as u32) + col / 4) as usize] = value;
        }
    }
}

/// [`register_lines`] for one plane of `arch`, under `target`.
#[cfg(feature = "amdgpu")]
pub(crate) fn register_lines_kernel(
    arch: &cubecl_core::ir::amd::GfxArch,
    target: TargetProperties,
) -> impl CubeKernel {
    let plane_dim = arch
        .plane_dim()
        .expect("the architecture should have a known plane width");
    let core = arch
        .matrix_core()
        .expect("the architecture should have matrix instructions");
    let settings = KernelSettings::new(
        *CubeDim::new_1d(plane_dim),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    let mut props = (*device_properties(plane_dim)).clone();
    let half = half::f16::cube_type();
    props.features.matmul.cmma.insert(MmaConfig {
        a_type: half,
        b_type: half,
        cd_type: f32::cube_type(),
        m: FRAGMENT_TILE as u32,
        n: FRAGMENT_TILE as u32,
        k: FRAGMENT_TILE as u32,
    });
    use cubecl_core::ir::amd::{AmdMatrixCore, AmdWmma};
    let holding = match core {
        AmdMatrixCore::Wmma(AmdWmma::Rdna4) => LineHolding::One,
        AmdMatrixCore::Wmma(AmdWmma::Rdna3) => LineHolding::Halves,
        AmdMatrixCore::Mfma(_) => LineHolding::Neighbours,
    };
    register_lines::RegisterLines::new(
        settings,
        Arc::new(props),
        Arc::new(target),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
        holding,
    )
}

/// Values of `k` between one column of the `B` stage of [`transposed_stage_product`] and the
/// next: sixteen of `k` and one 16-byte chunk of padding, so each column starts on its own chunk.
#[cfg(feature = "amdgpu")]
const TRANSPOSED_STAGE_PITCH: usize = 24;

/// One `16 × 16 × 16` `f16` product summed in `f32`, its `B` stored row-major `[k, n]` in 8-wide
/// lines and staged with each column's `k` contiguous: each of the first eight units reads a block
/// of four rows of one line, transposes it in registers and stores each of its eight columns as
/// one 8-byte line of `k`, then the plane loads `B` column-major from the stage. The fill a stage
/// laid along its run takes in cubecl-tile.
#[cfg(feature = "amdgpu")]
#[cube(launch)]
fn transposed_stage_product(
    lhs: &[half::f16],
    rhs: &[Vector<half::f16, Const<8>>],
    out: &mut [f32],
) {
    let mut stage = Shared::<[half::f16]>::new_aligned_slice(16 * TRANSPOSED_STAGE_PITCH, 16usize);
    let unit = UNIT_POS as usize;
    if unit < 8 {
        let k0 = (unit % 4) * 4;
        let chunk = unit / 4;
        let mut rows = Array::<Vector<half::f16, Const<8>>>::new(4usize);
        #[unroll]
        for r in 0..4usize {
            rows[r] = rhs[(k0 + r) * 2 + chunk];
        }
        let lines = stage.as_vectorized_mut().with_vector_size_mut::<Const<4>>();
        #[unroll]
        for v in 0..8usize {
            let mut column = Vector::<half::f16, Const<4>>::empty();
            #[unroll]
            for r in 0..4usize {
                column.insert(r, rows[r].extract(v));
            }
            lines[((chunk * 8 + v) * TRANSPOSED_STAGE_PITCH + k0) / 4] = column;
        }
    }
    sync_cube();
    let a = cmma::Matrix::<half::f16>::from_slice(
        cmma::MatrixIdent::A,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        lhs,
        16u32,
    );
    let b = cmma::Matrix::<half::f16>::from_slice(
        cmma::MatrixIdent::B,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::ColMajor,
        &stage,
        TRANSPOSED_STAGE_PITCH as u32,
    );
    let c = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::Undefined,
        0.0,
    );
    cmma::execute(&a, &b, &c, &c);
    cmma::store(out, &c, 16u32, cmma::MatrixLayout::RowMajor);
}

/// [`transposed_stage_product`] for one plane of `arch`.
#[cfg(feature = "amdgpu")]
pub(crate) fn transposed_stage_product_kernel(
    arch: &cubecl_core::ir::amd::GfxArch,
) -> impl CubeKernel {
    let plane_dim = arch
        .plane_dim()
        .expect("the architecture has a known plane width");
    let core = arch
        .matrix_core()
        .expect("the architecture has matrix instructions");
    let settings = KernelSettings::new(
        *CubeDim::new_1d(plane_dim),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    let mut props = (*device_properties(plane_dim)).clone();
    let half = half::f16::cube_type();
    props.features.matmul.cmma.insert(MmaConfig {
        a_type: half,
        b_type: half,
        cd_type: f32::cube_type(),
        m: 16,
        n: 16,
        k: 16,
    });
    let target = TargetProperties {
        mma: core.mma_properties(),
    };
    transposed_stage_product::TransposedStageProduct::new(
        settings,
        Arc::new(props),
        Arc::new(target),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
    )
}

/// Each lane of the plane loads the elements of role `ident` it holds of `def`'s tile into
/// `registers`, from `source`, where a row is `row_stride` elements after the one before it and
/// a column `col_stride`.
#[cfg(feature = "amdgpu")]
#[cube]
fn plane_load_manual_registers<A: Scalar, B: Scalar, CD: Scalar, E: Scalar, N: Size>(
    def: &cmma::MmaDefinition<A, B, CD>,
    source: &[E],
    row_stride: u32,
    col_stride: u32,
    registers: &mut Array<Vector<E, N>>,
    #[comptime] ident: cmma::MatrixIdent,
) {
    let lane = UNIT_POS_PLANE;
    let size = def.vector_size(ident);
    let elems = def.elems_per_lane(ident);
    let count = comptime!(elems / size);
    #[unroll]
    for i in 0..count {
        let mut reg = Vector::empty();
        #[unroll]
        for j in 0..size {
            let (row, col) = def.position_of_nth(lane, (i * size + j) as u32, ident);
            reg.insert(j, source[(row * row_stride + col * col_stride) as usize]);
        }
        registers[i] = reg;
    }
}

/// Each lane of the plane stores the sums it holds of `registers` into `destination`, where a
/// row is `row_stride` elements after the one before it and a column `col_stride`.
#[cfg(feature = "amdgpu")]
#[cube]
fn plane_store_manual_sums<A: Scalar, B: Scalar, CD: Scalar, N: Size>(
    def: &cmma::MmaDefinition<A, B, CD>,
    registers: &Array<Vector<CD, N>>,
    destination: &mut [CD],
    row_stride: u32,
    col_stride: u32,
) {
    let lane = UNIT_POS_PLANE;
    let size = def.vector_size(cmma::MatrixIdent::Accumulator);
    let elems = def.elems_per_lane(cmma::MatrixIdent::Accumulator);
    let count = comptime!(elems / size);
    #[unroll]
    for i in 0..count {
        let reg = registers[i];
        #[unroll]
        for j in 0..size {
            let nth = (i * size + j) as u32;
            let (row, col) = def.position_of_nth(lane, nth, cmma::MatrixIdent::Accumulator);
            destination[(row * row_stride + col * col_stride) as usize] = reg.extract(j);
        }
    }
}

/// Each lane of the plane zeroes the sums it holds.
#[cfg(feature = "amdgpu")]
#[cube]
fn plane_zero_manual_sums<CD: Numeric, N: Size>(registers: &mut Array<Vector<CD, N>>) {
    #[unroll]
    for i in 0..registers.len() {
        registers[i] = Vector::new(CD::from_int(0));
    }
}

/// One tile product by one plane through the manual MMA API: the lanes load their registers of
/// `A` and `B` at the positions the target names, multiply them into a zero accumulator, and
/// store their sums into `out`, each operand addressed through its strides between rows and
/// between columns.
///
/// Per plane, it reads the `m × k` elements of `A` and the `k × n` of `B`, and writes the
/// `m × n` of `out`.
#[cfg(feature = "amdgpu")]
#[cube(launch)]
fn manual_product<A: Scalar, B: Scalar, CD: Numeric>(
    lhs: &[A],
    rhs: &[B],
    out: &mut [CD],
    a_rows: u32,
    a_cols: u32,
    b_rows: u32,
    b_cols: u32,
    out_rows: u32,
    out_cols: u32,
    #[comptime] m: usize,
    #[comptime] n: usize,
    #[comptime] k: usize,
) {
    let def = cmma::MmaDefinition::<A, B, CD>::new(m, n, k);
    let size!(NA) = def.vector_size(cmma::MatrixIdent::A);
    let size!(NB) = def.vector_size(cmma::MatrixIdent::B);
    let size!(NC) = def.vector_size(cmma::MatrixIdent::Accumulator);
    let mut registers_a = Array::<Vector<A, NA>>::new(def.vectors_per_lane(cmma::MatrixIdent::A));
    let mut registers_b = Array::<Vector<B, NB>>::new(def.vectors_per_lane(cmma::MatrixIdent::B));
    let mut registers_c =
        Array::<Vector<CD, NC>>::new(def.vectors_per_lane(cmma::MatrixIdent::Accumulator));

    plane_load_manual_registers(
        &def,
        lhs,
        a_rows,
        a_cols,
        &mut registers_a,
        cmma::MatrixIdent::A,
    );
    plane_load_manual_registers(
        &def,
        rhs,
        b_rows,
        b_cols,
        &mut registers_b,
        cmma::MatrixIdent::B,
    );
    plane_zero_manual_sums(&mut registers_c);
    let registers_d = def.execute(&registers_a, &registers_b, &registers_c);
    plane_store_manual_sums(&def, &registers_d, out, out_rows, out_cols);
}

/// The manual MMA register layout every backend gives CDNA, the one the HIP runtime hands its
/// devices.
#[cfg(feature = "amdgpu")]
fn cdna_target_properties() -> TargetProperties {
    use cubecl_core::ir::amd::{AmdMatrixCore, AmdMfma};
    TargetProperties {
        mma: AmdMatrixCore::Mfma(AmdMfma::Cdna3).mma_properties(),
    }
}

/// The runtime tests' quantized tile product of `config` on CDNA: a cube of one 64-lane plane,
/// on a device offering it.
#[cfg(feature = "amdgpu")]
pub(crate) fn cdna_quantized_product_kernel<
    A: Scalar + cubecl_core::CubeElement,
    B: Scalar + cubecl_core::CubeElement,
    S: Scalar + cubecl_core::CubeElement,
>(
    config: cubecl_core::ir::features::QuantizedMmaConfig,
) -> impl CubeKernel {
    use cubecl_core::runtime_tests::cmma::kernel_quantized_mma;
    const PLANE_DIM: u32 = 64;
    let settings = KernelSettings::new(
        *CubeDim::new_1d(PLANE_DIM),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    let mut props = (*device_properties(PLANE_DIM)).clone();
    props.features.matmul.quantized_mma.insert(config);
    let buffer = || BufferCompilationArg { inplace: None };
    kernel_quantized_mma::KernelQuantizedMma::<A, B, S>::new(
        settings,
        Arc::new(props),
        Arc::new(cdna_target_properties()),
        buffer(),
        buffer(),
        buffer(),
        buffer(),
        buffer(),
        buffer(),
        // The six strides are runtime scalars.
        (),
        (),
        (),
        (),
        (),
        (),
        config,
    )
}

/// One `(m, n, k)` manual tile product on `core`: a cube of one plane of its wavefront's width,
/// with the manual MMA register layout the HIP runtime hands its devices.
#[cfg(feature = "amdgpu")]
pub(crate) fn manual_product_kernel<
    A: Scalar + cubecl_core::CubeElement,
    B: Scalar + cubecl_core::CubeElement,
    CD: Numeric + cubecl_core::CubeElement,
>(
    core: cubecl_core::ir::amd::AmdMatrixCore,
    (m, n, k): (usize, usize, usize),
) -> impl CubeKernel {
    use cubecl_core::ir::amd::AmdMatrixCore;
    let plane_dim = match core {
        AmdMatrixCore::Wmma(_) => 32,
        AmdMatrixCore::Mfma(_) => 64,
    };
    let settings = KernelSettings::new(
        *CubeDim::new_1d(plane_dim),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    let mut props = (*device_properties(plane_dim)).clone();
    props.features.matmul.mma.insert(MmaConfig {
        a_type: A::cube_type(),
        b_type: B::cube_type(),
        cd_type: CD::cube_type(),
        m: m as u32,
        n: n as u32,
        k: k as u32,
    });
    manual_product::ManualProduct::<A, B, CD>::new(
        settings,
        Arc::new(props),
        Arc::new(TargetProperties {
            mma: core.mma_properties(),
        }),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
        // The six strides are runtime scalars.
        (),
        (),
        (),
        (),
        (),
        (),
        m,
        n,
        k,
    )
}

/// One `(m, n, k)` tile product of `A` by `B` accumulating in `CD`.
pub(crate) fn tile_product_kernel<
    A: Scalar + cubecl_core::CubeElement,
    B: Scalar + cubecl_core::CubeElement,
    CD: Numeric + cubecl_core::CubeElement,
>(
    shape: (usize, usize, usize),
) -> impl CubeKernel {
    const PLANE_DIM: u32 = 32;
    tile_product_in_plane::<A, B, CD>(shape, PLANE_DIM)
}

/// [`tile_product_kernel`] for one plane of `plane_dim` units, which is a whole cube.
pub(crate) fn tile_product_in_plane<
    A: Scalar + cubecl_core::CubeElement,
    B: Scalar + cubecl_core::CubeElement,
    CD: Numeric + cubecl_core::CubeElement,
>(
    (m, n, k): (usize, usize, usize),
    plane_dim: u32,
) -> impl CubeKernel {
    let settings = KernelSettings::new(
        *CubeDim::new_1d(plane_dim),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    let mut props = (*device_properties(plane_dim)).clone();
    props.features.matmul.cmma.insert(MmaConfig {
        a_type: A::cube_type(),
        b_type: B::cube_type(),
        cd_type: CD::cube_type(),
        m: m as u32,
        n: n as u32,
        k: k as u32,
    });
    tile_product::TileProduct::<A, B, CD>::new(
        settings,
        Arc::new(props),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
        m,
        n,
        k,
    )
}

#[cfg(feature = "nvptx")]
#[cube(launch)]
fn plane_group_product<I: Numeric, A: Numeric>(
    lhs: &[I],
    rhs: &[I],
    out: &mut [A],
    #[comptime] n: usize,
    #[comptime] k: usize,
    #[comptime] a: ProductA,
) {
    let a_layout = comptime![wgmma::WgmmaTileLayout {
        major: wgmma::Major::K,
        swizzle: wgmma::Swizzle::None,
        rows: 64,
        k,
    }];
    // `B` is swizzled 32 bytes wide, a pattern that repeats every 256.
    let b_layout = comptime![wgmma::WgmmaTileLayout {
        major: wgmma::Major::K,
        swizzle: wgmma::Swizzle::B32,
        rows: n,
        k,
    }];
    let mut smem_a = Shared::new_aligned_slice(64 * k, 128usize);
    let mut smem_b = Shared::new_aligned_slice(n * k, 256usize);
    let unit = UNIT_POS as usize;
    if unit < 64 * k {
        smem_a[unit] = lhs[unit];
    }
    if unit < n * k {
        smem_b[unit] = rhs[unit];
    }
    sync_async_proxy_shared();
    sync_cube();

    let b = wgmma::MatrixDescriptor::new(&smem_b, b_layout);
    let mut acc = wgmma::Accumulator::<A>::new(n).start();
    if comptime![a == ProductA::Registers] {
        let mut fragment = wgmma::Fragment::<I>::new();
        #[unroll]
        for nth in 0..fragment.len() {
            fragment.set(nth, lhs[unit * 16 + nth]);
        }
        acc.execute_registers(&fragment, &b);
    } else {
        let a = wgmma::MatrixDescriptor::new(&smem_a, a_layout);
        acc.execute(&a, &b);
    }
    let acc = acc.wait();

    let len = acc.len();
    #[unroll]
    for nth in 0..len {
        out[unit * len + nth] = acc.get(nth);
    }
}

/// `stages` tiles of K, one stage of MMAs committed per iteration of a loop the compiler can't
/// unroll: each iteration waits for the previous stage's group, while its own runs on.
#[cfg(feature = "nvptx")]
#[cube(launch)]
fn plane_group_pipeline(input: &[f16], out: &mut [f32], stages: u32) {
    let layout = comptime![wgmma::WgmmaTileLayout {
        major: wgmma::Major::K,
        swizzle: wgmma::Swizzle::B128,
        rows: 64,
        k: 64,
    }];
    let mut tiles = Shared::new_aligned_slice(8192usize, 1024usize);
    let unit = UNIT_POS as usize;
    #[unroll]
    for i in 0..64usize {
        tiles[i * 128 + unit] = input[i * 128 + unit];
    }
    sync_async_proxy_shared();
    sync_cube();

    let mut acc = wgmma::Accumulator::<f32>::new(64usize).start();
    let mut released = acc.commit();
    for stage in 0..stages {
        let at = (stage % 2) as usize * 4096;
        let a = wgmma::MatrixDescriptor::new(&tiles[at..at + 4096], layout);
        let b = wgmma::MatrixDescriptor::new(&tiles[at..at + 4096], layout);
        #[unroll]
        for step in 0..4usize {
            acc.execute(&a.at(0usize, step * 16), &b.at(0usize, step * 16));
        }
        let read = acc.commit();
        released.wait();
        released = read;
    }
    let acc = acc.wait();
    out[unit] = acc.get(0usize);
}

#[cfg(feature = "nvptx")]
pub(crate) fn plane_group_pipeline_kernel() -> impl CubeKernel {
    let settings = KernelSettings::new(
        *CubeDim::new_1d(128),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    let mut props = (*device_properties(32)).clone();
    props
        .features
        .matmul
        .wgmma
        .extend(cubecl_core::ir::nvidia::SmArch::HOPPER.supported_wgmma_combinations());
    plane_group_pipeline::PlaneGroupPipeline::new(
        settings,
        Arc::new(props),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
        (),
    )
}

/// A `64 x 16` MMA whose `B` tile holds only 8 rows.
#[cfg(feature = "nvptx")]
#[cube(launch)]
fn plane_group_short_tile(out: &mut [f32]) {
    let a_layout = comptime![wgmma::WgmmaTileLayout {
        major: wgmma::Major::K,
        swizzle: wgmma::Swizzle::None,
        rows: 64,
        k: 16,
    }];
    let b_layout = comptime![wgmma::WgmmaTileLayout {
        rows: 8,
        ..a_layout
    }];
    let tiles = Shared::<[f16]>::new_aligned_slice(72 * 16usize, 128usize);
    let a = wgmma::MatrixDescriptor::new(&tiles[0..1024], a_layout);
    let b = wgmma::MatrixDescriptor::new(&tiles[1024..1152], b_layout);
    let mut acc = wgmma::Accumulator::<f32>::new(16usize).start();
    acc.execute(&a, &b);
    let acc = acc.wait();
    out[UNIT_POS as usize] = acc.get(0usize);
}

#[cfg(feature = "nvptx")]
pub(crate) fn plane_group_short_tile_kernel() -> impl CubeKernel {
    let settings = KernelSettings::new(
        *CubeDim::new_1d(128),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    let mut props = (*device_properties(32)).clone();
    props
        .features
        .matmul
        .wgmma
        .extend(cubecl_core::ir::nvidia::SmArch::HOPPER.supported_wgmma_combinations());
    plane_group_short_tile::PlaneGroupShortTile::new(
        settings,
        Arc::new(props),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
    )
}

/// Where [`plane_group_product`] reads `A` from.
#[cfg(feature = "nvptx")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ProductA {
    Shared,
    Registers,
}

/// One plane group MMA of `I` operands accumulating in `A`, `64 x n x k`.
#[cfg(feature = "nvptx")]
pub(crate) fn plane_group_product_kernel<
    I: Numeric + cubecl_core::CubeElement,
    A: Numeric + cubecl_core::CubeElement,
>(
    shape: MatrixShape,
    a: ProductA,
) -> impl CubeKernel {
    let MatrixShape { n, k, .. } = shape;
    let settings = KernelSettings::new(
        *CubeDim::new_1d(128),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    let mut props = (*device_properties(32)).clone();
    props
        .features
        .matmul
        .wgmma
        .insert(cubecl_core::ir::features::WgmmaConfig {
            elems: cubecl_core::ir::features::WgmmaElems {
                a: I::cube_type(),
                b: I::cube_type(),
                cd: A::cube_type(),
            },
            m: 64,
            n_granularity: n as u32,
            n_max: n as u32,
            k: k as u32,
        });
    plane_group_product::PlaneGroupProduct::<I, A>::new(
        settings,
        Arc::new(props),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
        n,
        k,
        a,
    )
}

/// Device properties of a Hopper with TMA, for kernels that use it.
#[cfg(feature = "nvptx")]
fn tma_properties() -> Arc<DeviceProperties> {
    use cubecl_core::ir::{OpaqueType, features::Tma};

    let mut props = (*device_properties(32)).clone();
    props.features.tma.insert(Tma::Base);
    props.register_opaque_type(OpaqueType::TensorMap);
    props.register_opaque_type(OpaqueType::Barrier);
    Arc::new(props)
}

#[cfg(feature = "nvptx")]
fn tma_settings() -> KernelSettings {
    KernelSettings::new(
        *CubeDim::new_2d(32, 16),
        ExecutionMode::Unchecked,
        AddressType::U32,
    )
}

/// A tile loaded by TMA, which unit 0 issues and every unit waits on.
#[cfg(feature = "nvptx")]
#[cube(launch)]
fn tma_tile_load(input: &TensorMap<f32, Tiled>, output: &mut [f32]) {
    let barrier = Barrier::shared(CUBE_DIM, UNIT_POS == 0);
    sync_async_proxy_shared();
    let mut stage = Shared::<[f32]>::new_aligned_slice(32usize * 16, 128usize);

    let expected = select(UNIT_POS == 0, 32u32 * 16 * 4, 0);
    if UNIT_POS == 0 {
        barrier.tma_load_2d(input, stage.as_mut_slice(), 0, 8);
    }
    let token = barrier.arrive_and_expect_tx(1, expected);
    barrier.wait(token);

    output[UNIT_POS as usize] = stage[UNIT_POS as usize];
}

#[cfg(feature = "nvptx")]
pub(crate) fn tma_tile_load_kernel() -> impl CubeKernel {
    tma_tile_load::TmaTileLoad::new(
        tma_settings(),
        tma_properties(),
        Arc::new(TargetProperties::default()),
        (),
        BufferCompilationArg { inplace: None },
    )
}

/// Tiles loaded by TMA lap after lap, a constant number of laps, one a lap into one stage, each
/// summed into the output: the walk of a pipeline's filling plane.
#[cfg(feature = "nvptx")]
#[cube(launch)]
fn tma_tile_laps(input: &TensorMap<f32, Tiled>, output: &mut [f32]) {
    let barrier = Barrier::shared(CUBE_DIM, UNIT_POS == 0);
    sync_async_proxy_shared();
    let mut stage = Shared::<[f32]>::new_aligned_slice(32usize * 16, 128usize);
    let mut sum = 0.0f32;

    for lap in 0..8u32 {
        let expected = select(UNIT_POS == 0, 32u32 * 16 * 4, 0);
        if UNIT_POS == 0 {
            barrier.tma_load_2d(input, stage.as_mut_slice(), 0, (lap * 16) as i32);
        }
        let token = barrier.arrive_and_expect_tx(1, expected);
        barrier.wait(token);
        sum += stage[UNIT_POS as usize];
        sync_cube();
    }

    output[UNIT_POS as usize] = sum;
}

#[cfg(feature = "nvptx")]
pub(crate) fn tma_tile_laps_kernel() -> impl CubeKernel {
    tma_tile_laps::TmaTileLaps::new(
        tma_settings(),
        tma_properties(),
        Arc::new(TargetProperties::default()),
        (),
        BufferCompilationArg { inplace: None },
    )
}

/// A tile stored by TMA from shared memory the units wrote.
#[cfg(feature = "nvptx")]
#[cube(launch)]
fn tma_tile_store(input: &[f32], output: &mut TensorMap<f32, Tiled>) {
    let mut stage = Shared::<[f32]>::new_aligned_slice(32usize * 16, 128usize);
    stage[UNIT_POS as usize] = input[UNIT_POS as usize];
    sync_async_proxy_shared();
    sync_cube();

    if UNIT_POS == 0 {
        // Two stores in flight: the first is done reading once at most one group is left.
        let first = tma_store_2d(&stage[0..256], output, 0, 0);
        let second = tma_store_2d(&stage[256..512], output, 16, 8);
        first.wait();
        second.wait();
    }
}

#[cfg(feature = "nvptx")]
pub(crate) fn tma_tile_store_kernel() -> impl CubeKernel {
    tma_tile_store::TmaTileStore::new(
        tma_settings(),
        tma_properties(),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
        (),
    )
}

/// An im2col load, waited on by phase, next to a one-dimensional bulk copy on the same barrier.
#[cfg(feature = "nvptx")]
#[cube(launch)]
fn tma_im2col_load(input: &TensorMap<f32, Im2col>, bias: &[f32], output: &mut [f32]) {
    let barrier = Barrier::shared(1u32, UNIT_POS == 0);
    sync_async_proxy_shared();
    let mut stage = Shared::<[f32]>::new_aligned_slice(32usize * 16, 128usize);
    let mut stage_bias = Shared::<[f32]>::new_aligned_slice(32usize, 128usize);

    if UNIT_POS == 0 {
        barrier.tma_load_im2col_4d(input, stage.as_mut_slice(), 0, -1, -1, 0, 1u16, 2u16);
        barrier.memcpy_async_tx(&bias[0..32], stage_bias.as_mut_slice());
        barrier.arrive_and_expect_tx(1, 32u32 * 16 * 4 + 32 * 4);
    }
    barrier.wait_parity(0);

    output[UNIT_POS as usize] = stage[UNIT_POS as usize] + stage_bias[(UNIT_POS % 32) as usize];
}

#[cfg(feature = "nvptx")]
pub(crate) fn tma_im2col_load_kernel() -> impl CubeKernel {
    tma_im2col_load::TmaIm2colLoad::new(
        tma_settings(),
        tma_properties(),
        Arc::new(TargetProperties::default()),
        (),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
    )
}

/// `memcpy_async` on a unit barrier, then a cooperative one on a cube barrier.
#[cfg(feature = "nvptx")]
#[cube(launch)]
fn barrier_copies(input: &[f32], output: &mut [f32]) {
    let mut own = Shared::<[f32]>::new_aligned_slice(512usize, 16usize);
    let mut all = Shared::<[f32]>::new_aligned_slice(512usize, 16usize);
    let unit = UNIT_POS as usize;

    let local = Barrier::local();
    local.memcpy_async(&input[unit..unit + 1], &mut own[unit..unit + 1]);
    local.arrive_and_wait();

    let shared = Barrier::shared(CUBE_DIM, UNIT_POS == 0);
    shared.memcpy_async_cooperative(&input[0..512], all.as_mut_slice());
    shared.arrive_and_wait();

    output[unit] = own[unit] + all[511 - unit];
}

#[cfg(feature = "nvptx")]
pub(crate) fn barrier_copies_kernel() -> impl CubeKernel {
    barrier_copies::BarrierCopies::new(
        tma_settings(),
        tma_properties(),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
    )
}

/// A unit's `copy_async` of a 16-byte vector, committed on a cube barrier.
#[cfg(feature = "nvptx")]
#[cube(launch)]
fn unit_async_copy(input: &[Vector<f32, Const<4>>], output: &mut [Vector<f32, Const<4>>]) {
    let mut stage = Shared::<[Vector<f32, Const<4>>]>::new_aligned_slice(32usize, 16usize);
    let unit = UNIT_POS as usize;

    let landed = Barrier::shared(CUBE_DIM, UNIT_POS == 0);
    sync_cube();
    copy_async(&input[unit..unit + 1], &mut stage[unit..unit + 1], 4u32);
    landed.commit_copy_async();
    landed.arrive_and_wait();

    output[unit] = stage[31 - unit];
}

/// A cube barrier ended and another initialized in its place, as a ring built in a loop does.
#[cfg(feature = "nvptx")]
#[cube(launch)]
fn barrier_ended_then_reused(output: &mut [u32]) {
    let first = Barrier::shared(CUBE_DIM, UNIT_POS == 0);
    first.arrive_and_wait();
    sync_cube();
    if UNIT_POS == 0 {
        first.invalidate();
    }
    let second = Barrier::shared(CUBE_DIM, UNIT_POS == 0);
    second.arrive_and_wait();
    output[UNIT_POS as usize] = UNIT_POS;
}

#[cfg(feature = "nvptx")]
pub(crate) fn barrier_ended_then_reused_kernel() -> impl CubeKernel {
    barrier_ended_then_reused::BarrierEndedThenReused::new(
        KernelSettings::new(
            *CubeDim::new_1d(32),
            ExecutionMode::Unchecked,
            AddressType::U32,
        ),
        tma_properties(),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
    )
}

#[cfg(feature = "nvptx")]
pub(crate) fn unit_async_copy_kernel() -> impl CubeKernel {
    unit_async_copy::UnitAsyncCopy::new(
        KernelSettings::new(
            *CubeDim::new_1d(32),
            ExecutionMode::Unchecked,
            AddressType::U32,
        ),
        tma_properties(),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
    )
}

/// A manual `mma` of a 16-bit A by an `f32` B, a pairing no instruction takes.
#[cfg(feature = "nvptx")]
#[cube(launch)]
fn mismatched_mma(output: &mut [f32]) {
    let def = cmma::MmaDefinition::<f16, f32, f32>::new(16usize, 8usize, 16usize);
    let mut registers_a = Array::<Vector<f16, Const<2>>>::new(4usize);
    let mut registers_b = Array::<Vector<f32, Const<1>>>::new(4usize);
    let mut registers_c = Array::<Vector<f32, Const<2>>>::new(2usize);
    #[unroll]
    for i in 0..4usize {
        registers_a[i] = Vector::new(f16::from_int(1));
        registers_b[i] = Vector::new(1.0);
    }
    #[unroll]
    for i in 0..2usize {
        registers_c[i] = Vector::new(0.0);
    }
    let registers_d = def.execute(&registers_a, &registers_b, &registers_c);
    output[UNIT_POS as usize] = registers_d[0].extract(0usize);
}

#[cfg(feature = "nvptx")]
pub(crate) fn mismatched_mma_kernel() -> impl CubeKernel {
    mismatched_mma::MismatchedMma::new(
        KernelSettings::new(
            *CubeDim::new_1d(32),
            ExecutionMode::Unchecked,
            AddressType::U32,
        ),
        tma_properties(),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
    )
}

/// A manual FP8 `mma` of `m16n8k32`: an `e4m3` A by an `e4m3` B into `f32`, four codes to each
/// of A's four registers and B's two, read from `a` and `b`.
#[cfg(feature = "nvptx")]
#[cube(launch)]
fn fp8_mma(
    a: &[Vector<cubecl_core::e4m3, Const<4>>],
    b: &[Vector<cubecl_core::e4m3, Const<4>>],
    output: &mut [f32],
) {
    let def = cmma::MmaDefinition::<cubecl_core::e4m3, cubecl_core::e4m3, f32>::new(
        16usize, 8usize, 32usize,
    );
    let mut registers_a = Array::<Vector<cubecl_core::e4m3, Const<4>>>::new(4usize);
    let mut registers_b = Array::<Vector<cubecl_core::e4m3, Const<4>>>::new(2usize);
    let mut registers_c = Array::<Vector<f32, Const<2>>>::new(2usize);
    #[unroll]
    for i in 0..4usize {
        registers_a[i] = a[i];
    }
    #[unroll]
    for i in 0..2usize {
        registers_b[i] = b[i];
        registers_c[i] = Vector::new(0.0);
    }
    let registers_d = def.execute(&registers_a, &registers_b, &registers_c);
    output[UNIT_POS as usize] = registers_d[0].extract(0usize);
}

#[cfg(feature = "nvptx")]
pub(crate) fn fp8_mma_kernel() -> impl CubeKernel {
    fp8_mma::Fp8Mma::new(
        KernelSettings::new(
            *CubeDim::new_1d(32),
            ExecutionMode::Unchecked,
            AddressType::U32,
        ),
        tma_properties(),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
    )
}

/// A manual `f16` `mma` repeated by a loop of 256 turns, whose registers sit in local arrays
/// at constant indices.
#[cfg(feature = "nvptx")]
#[cube(launch)]
fn mma_rounds(output: &mut [f32]) {
    let def = cmma::MmaDefinition::<f16, f16, f32>::new(16usize, 8usize, 16usize);
    let mut registers_a = Array::<Vector<f16, Const<2>>>::new(4usize);
    let mut registers_b = Array::<Vector<f16, Const<2>>>::new(2usize);
    let mut registers_c = Array::<Vector<f32, Const<2>>>::new(2usize);
    #[unroll]
    for i in 0..4usize {
        registers_a[i] = Vector::new(f16::from_int(1));
    }
    #[unroll]
    for i in 0..2usize {
        registers_b[i] = Vector::new(f16::from_int(1));
        registers_c[i] = Vector::new(0.0);
    }
    for _ in 0..256u32 {
        let registers_d = def.execute(&registers_a, &registers_b, &registers_c);
        #[unroll]
        for i in 0..2usize {
            registers_c[i] = registers_d[i];
        }
    }
    output[UNIT_POS as usize] = registers_c[0usize].extract(0usize);
}

#[cfg(feature = "nvptx")]
pub(crate) fn mma_rounds_kernel() -> impl CubeKernel {
    mma_rounds::MmaRounds::new(
        walk_settings(),
        device_properties(32),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
    )
}

/// How a kernel of [`group_waits`] commits and waits.
#[cfg(feature = "nvptx")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum WaitCase {
    /// A store on one branch only, between the first store and its wait.
    OneBranchStores,
    /// A store on both branches.
    BothBranchesStore,
    /// Two stores per iteration, the wait on the last store of the previous one.
    TwoStoresPerIteration,
    /// The stores between a wait and the token it waits on are in a loop that may not run.
    MaybeEmptyInnerLoop,
    /// A plane group MMA group committed after the store, which the store's wait doesn't count.
    OtherKind,
    /// A store whose completion nothing waits on.
    Dropped,
    /// Three stages in flight, one token each in a sequence, in a loop unrolled over them.
    Ring,
    /// A wait for the first of two stores to perform its writes, not only read its source.
    Complete,
}

/// Bulk stores of a tile, committed and waited on as `case` says.
#[cfg(feature = "nvptx")]
#[cube(launch)]
fn group_waits(output: &mut TensorMap<f32, Tiled>, count: u32, #[comptime] case: WaitCase) {
    let stage = Shared::<[f32]>::new_aligned_slice(32usize * 16, 128usize);
    let tile = stage.as_slice();
    match case {
        WaitCase::OneBranchStores => {
            let first = tma_store_2d(tile, output, 0, 0);
            if count > 1 {
                let _ = tma_store_2d(tile, output, 16, 0);
            }
            first.wait();
        }
        WaitCase::BothBranchesStore => {
            let first = tma_store_2d(tile, output, 0, 0);
            if count > 1 {
                let _ = tma_store_2d(tile, output, 16, 0);
            } else {
                let _ = tma_store_2d(tile, output, 32, 0);
            }
            first.wait();
        }
        WaitCase::TwoStoresPerIteration => {
            let mut previous = tma_store_2d(tile, output, 0, 0);
            for i in 0..count {
                let _ = tma_store_2d(tile, output, i as i32, 0);
                let second = tma_store_2d(tile, output, i as i32, 8);
                previous.wait();
                previous = second;
            }
        }
        WaitCase::MaybeEmptyInnerLoop => {
            let mut previous = tma_store_2d(tile, output, 0, 0);
            for i in 0..count {
                for j in 0..i {
                    let _ = tma_store_2d(tile, output, j as i32, 0);
                }
                previous.wait();
                previous = tma_store_2d(tile, output, i as i32, 8);
            }
        }
        WaitCase::OtherKind => {
            let stored = tma_store_2d(tile, output, 0, 0);
            let mut acc = wgmma::Accumulator::<f32>::new(8usize).start();
            let _ = acc.commit();
            stored.wait();
            let _ = acc.wait();
        }
        WaitCase::Ring => {
            let mut stored = Sequence::<Pending<()>>::new();
            #[unroll]
            for s in 0..3u32 {
                // A slot is assigned again below, so it holds a variable, not the value itself.
                #[allow(unused_mut)]
                let mut first = tma_store_2d(tile, output, s as i32 * 16, 0);
                stored.push(first);
            }
            for i in 0..count {
                #[unroll]
                for s in 0..3usize {
                    stored.index(s).wait();
                    *stored.index_mut(s) = tma_store_2d(tile, output, i as i32, 0);
                }
            }
        }
        WaitCase::Dropped => {
            let _ = tma_store_2d(tile, output, 0, 0);
        }
        WaitCase::Complete => {
            let first = tma_store_2d(tile, output, 0, 0);
            let _ = tma_store_2d(tile, output, 16, 0);
            first.wait_complete();
        }
    }
}

#[cfg(feature = "nvptx")]
pub(crate) fn group_waits_kernel(case: WaitCase) -> impl CubeKernel {
    group_waits::GroupWaits::new(
        KernelSettings::new(
            *CubeDim::new_1d(128),
            ExecutionMode::Unchecked,
            AddressType::U32,
        ),
        tma_properties(),
        Arc::new(TargetProperties::default()),
        (),
        (),
        case,
    )
}

/// Stages A and B tiles into unaligned `Shared::new_slice` buffers and executes one Wave32 WMMA
/// instruction per tile row.
#[cfg(feature = "amdgpu")]
#[cube(launch)]
fn shared_tile_product<I: Float, A: Float>(
    lhs: &[I],
    rhs: &[I],
    out: &mut [A],
    #[comptime] ldk: usize,
) {
    let tid = UNIT_POS_X as usize;
    let total = 16usize * ldk;
    let mut sh_a = Shared::<[I]>::new_slice(total);
    let mut sh_b = Shared::<[I]>::new_slice(total);
    let mut idx = tid;
    while idx < total {
        sh_a[idx] = lhs[idx];
        sh_b[idx] = rhs[idx];
        idx += 32usize;
    }
    sync_cube();
    let a = cmma::Matrix::<I>::from_slice(
        cmma::MatrixIdent::A,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        sh_a.slice(0usize, total),
        ldk as u32,
    );
    let b = cmma::Matrix::<I>::from_slice(
        cmma::MatrixIdent::B,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::ColMajor,
        sh_b.slice(0usize, total),
        ldk as u32,
    );
    let c = cmma::Matrix::<A>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::Undefined,
        A::from_int(0),
    );
    cmma::execute(&a, &b, &c, &c);
    cmma::store(out, &c, 16u32, cmma::MatrixLayout::RowMajor);
}

/// Shared-memory staged `16x16x16` tile product with row stride `ldk`.
#[cfg(feature = "amdgpu")]
pub(crate) fn shared_tile_product_kernel<
    I: Float + cubecl_core::CubeElement,
    A: Float + cubecl_core::CubeElement,
>(
    ldk: usize,
) -> impl CubeKernel {
    let settings = KernelSettings::new(
        *CubeDim::new_1d(32),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    let mut props = (*device_properties(32)).clone();
    props.features.matmul.cmma.insert(MmaConfig {
        a_type: I::cube_type(),
        b_type: I::cube_type(),
        cd_type: A::cube_type(),
        m: 16,
        n: 16,
        k: 16,
    });
    shared_tile_product::SharedTileProduct::<I, A>::new(
        settings,
        Arc::new(props),
        Arc::new(TargetProperties::default()),
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
        BufferCompilationArg { inplace: None },
        ldk,
    )
}
