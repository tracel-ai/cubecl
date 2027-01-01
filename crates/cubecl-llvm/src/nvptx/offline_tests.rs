//! Real kernels compiled to PTX without a device, checked on the assembly.

use crate::shared::offline_kernels::{
    ProductA, Wait, bf16_math_kernel, byte_permutes_kernel, carried_sum_around_walk_kernel,
    counted_walk_kernel, fast_math_scope_kernel, fast_transcendentals_kernel, fence_poll_kernel,
    fence_send_kernel, fragment_registers_kernel, keep_largest_kernel, keep_largest_rounds_kernel,
    mma_rounds_kernel, nested_calls_kernel, nested_calls_with_source_kernel,
    packed_dot_products_kernel, plane_moves_kernel, relay_kernel, scale_kernel,
    strided_walk_kernel, struct_fields_kernel, tally_kernel, tile_product_kernel,
};
use crate::target::LlvmTarget;
use crate::{PlironArtifact, PlironCompiler, PlironOptions, nvptx::ptx_version::PtxVersion};
use cubecl_core::Compiler;
use cubecl_core::ir::{
    AddressType, FragmentPositions, TargetProperties, nvidia::SmArch, settings::DebugInfo,
};
use cubecl_core::prelude::{MemoryOrder, SyncScope};
use cubecl_core::runtime_tests::offline::SOURCE_PATH;
use cubecl_runtime::kernel::CubeKernel;
use std::ffi::CStr;

/// A byte permute is one instruction past the one that packs its selectors into nibbles.
#[test]
fn a_byte_permute_is_a_prmt() {
    let ptx = ptx_of(byte_permutes_kernel(), 60);
    assert_eq!(ptx.matches("prmt.b32").count(), 2, "{ptx}");
}

/// From `sm_61` a packed dot product is the part's own instruction; before it, the polyfill.
#[test]
fn a_packed_dot_product_is_a_dp4a_on_the_part_that_has_it() {
    let ptx = ptx_of(packed_dot_products_kernel(), 61);
    assert_eq!(ptx.matches("dp4a.s32.s32").count(), 1, "{ptx}");
    let ptx = ptx_of(packed_dot_products_kernel(), 60);
    assert!(!ptx.contains("dp4a"), "{ptx}");
}

/// Only the function that allows for it gets the approximate instructions.
#[test]
fn fast_math_approximates_f32_in_its_own_scope() {
    let ptx = ptx_of(fast_math_scope_kernel::<f32>(), 89);
    for (op, count) in [
        ("div.rn.f32", 1),
        ("sqrt.rn.f32", 2),
        ("rcp.rn.f32", 1),
        ("div.approx.ftz.f32", 1),
        ("\tsqrt.approx.ftz.f32", 1),
        ("rsqrt.approx.ftz.f32", 1),
    ] {
        assert_eq!(ptx.matches(op).count(), count, "{op}:\n{ptx}");
    }
}

/// One instruction a lane, and nothing of libdevice.
#[test]
fn fast_math_approximates_each_lane_of_a_vector() {
    let ptx = ptx_of(fast_transcendentals_kernel(), 89);
    for op in ["ex2", "lg2", "sin", "cos"] {
        let instruction = format!("{op}.approx.ftz.f32");
        assert_eq!(ptx.matches(&instruction).count(), 2, "{op}:\n{ptx}");
    }
    assert!(!ptx.contains(".func"), "{ptx}");
}

#[test]
fn fast_math_keeps_f64_exact() {
    let ptx = ptx_of(fast_math_scope_kernel::<f64>(), 89);
    assert!(!ptx.contains(".approx"), "{ptx}");
}

#[test]
fn a_1d_cube_reads_only_the_x_thread_id() {
    let ptx = ptx_of(scale_kernel(AddressType::U32), 60);
    assert!(
        ptx.contains(".reqntid 64, 1, 1"),
        "exact launch bounds:\n{ptx}"
    );
    assert!(ptx.contains("%tid.x"), "{ptx}");
    assert!(
        !ptx.contains("%tid.y") && !ptx.contains("%tid.z"),
        "an axis of one unit is zero, not a register:\n{ptx}"
    );
}

/// An `e2m1x2` cast compiles on a part with no fp4 conversion of its own, an L4's: the codec is
/// integer work on the word and `f16` pairs, and no fp4 conversion instruction is emitted.
#[test]
fn fp4_casts_compile_to_the_software_codec() {
    let ptx = ptx_of(crate::shared::offline_kernels::fp4_round_trip_kernel(), 89);
    assert!(
        !ptx.contains("e2m1"),
        "no fp4 conversion instruction:\n{ptx}"
    );
    assert!(
        ptx.contains("shr") || ptx.contains("bfe"),
        "the codes are shifted out:\n{ptx}"
    );
}

/// On a Blackwell part the decode is the part's own conversion, a pair an instruction; the
/// encode stays the software codec, so no conversion to `e2m1x2` is emitted.
#[test]
fn fp4_decodes_on_the_part_where_it_converts() {
    let ptx = ptx_of(crate::shared::offline_kernels::fp4_round_trip_kernel(), 120);
    assert_eq!(
        ptx.matches("cvt.rn.f16x2.e2m1x2").count(),
        4,
        "one conversion per pair of the word:\n{ptx}"
    );
    assert!(
        !ptx.contains(".e2m1x2.f32"),
        "the encode is the software codec:\n{ptx}"
    );
}

/// From `sm_89` an `e4m3` decode is the part's own conversion, a pair an instruction; from
/// `sm_70` to `sm_88` it decodes through `f16` placement; below `sm_70` it falls back to `f32`.
#[test]
fn e4m3_decodes_on_the_part_where_it_converts() {
    let ptx = ptx_of(
        crate::shared::offline_kernels::e4m3_decode_kernel::<half::f16>(),
        89,
    );
    assert_eq!(
        ptx.matches("cvt.rn.f16x2.e4m3x2").count(),
        2,
        "one conversion per pair of the word:\n{ptx}"
    );
    let ptx = ptx_of(
        crate::shared::offline_kernels::e4m3_decode_kernel::<half::f16>(),
        80,
    );
    assert!(!ptx.contains("e4m3x2"), "the software codec:\n{ptx}");
    assert!(
        ptx.contains("mul.f16") || ptx.contains("mul.rn.f16"),
        "sm_80 decodes through f16 placement:\n{ptx}"
    );
    let ptx = ptx_of(
        crate::shared::offline_kernels::e4m3_decode_kernel::<half::f16>(),
        60,
    );
    assert!(!ptx.contains("e4m3x2"), "the software codec:\n{ptx}");
    assert!(
        !ptx.contains("mul.f16") && !ptx.contains("mul.rn.f16"),
        "sm_60 falls back to f32 decode:\n{ptx}"
    );
}

/// From `sm_89` an `e4m3` encode from `f32` is the part's own conversion too, a pair an
/// instruction, its pairs joined into the word; before it, the software codec.
#[test]
fn e4m3_encodes_on_the_part_where_it_converts() {
    let ptx = ptx_of(crate::shared::offline_kernels::e4m3_encode_kernel(), 89);
    assert_eq!(
        ptx.matches("cvt.rn.satfinite.e4m3x2.f32").count(),
        2,
        "one conversion per pair of the word:\n{ptx}"
    );
    let ptx = ptx_of(crate::shared::offline_kernels::e4m3_encode_kernel(), 80);
    assert!(!ptx.contains("e4m3x2"), "the software codec:\n{ptx}");
}

/// The fields of a buffer struct load at constant offsets from one struct address, not from an
/// address of their own each.
#[test]
fn struct_fields_load_at_offsets_from_the_struct() {
    let ptx = ptx_of(struct_fields_kernel(), 60);
    let loads: Vec<&str> = ptx
        .lines()
        .filter(|line| line.contains("ld.global"))
        .collect();
    assert_eq!(loads.len(), 4, "one load per field:\n{ptx}");
    fn base(line: &str) -> Option<&str> {
        line.split('[').nth(1)?.split(['+', ']']).next()
    }
    assert!(
        loads.iter().all(|line| base(line) == base(loads[0])),
        "one address for the record:\n{ptx}"
    );
    for offset in ["+4]", "+8]", "+12]"] {
        assert!(
            loads.iter().any(|line| line.contains(offset)),
            "a field at {offset}:\n{ptx}"
        );
    }
}

#[test]
fn plane_moves_are_native_shuffles() {
    let ptx = ptx_of(plane_moves_kernel(), 60);
    assert!(ptx.contains("shfl.sync.idx"), "the broadcast:\n{ptx}");
    assert!(ptx.contains("shfl.sync.bfly"), "the XOR:\n{ptx}");
    // Volta and later schedule a plane's lanes independently, so a full member mask is
    // undefined inside a branch only some of them take.
    assert!(
        ptx.contains("activemask.b32"),
        "the executing lanes as the mask:\n{ptx}"
    );
}

/// `bf16` arithmetic runs on Ampere's packed `bf16x2` instructions and converts with one `cvt`;
/// a part without them computes in `f32`.
#[test]
fn bf16_is_native_where_the_part_has_it() {
    let ampere = ptx_of(bf16_math_kernel(), 80);
    assert!(
        ampere.contains("fma.rn.bf16x2"),
        "packed bf16 arithmetic:\n{ampere}"
    );
    assert!(
        ampere.contains("cvt.rn.bf16.f32"),
        "a native conversion:\n{ampere}"
    );

    let pascal = ptx_of(bf16_math_kernel(), 60);
    assert!(!pascal.contains("bf16x2"), "{pascal}");
    assert!(pascal.contains("fma.rn.f32"), "promoted to f32:\n{pascal}");
}

/// A `bf16` tile product is one tensor core instruction on Ampere, accumulating in `f32`, for
/// every tile WMMA has: the tiles that are not square size A and B apart.
#[test]
fn bf16_tiles_multiply_on_the_tensor_cores() {
    for (m, n, k) in [(16, 16, 16), (32, 8, 16), (8, 32, 16)] {
        let ptx = ptx_of(
            tile_product_kernel::<half::bf16, half::bf16, f32>((m, n, k)),
            80,
        );
        let mma = format!("wmma.mma.sync.aligned.row.col.m{m}n{n}k{k}.f32.bf16.bf16.f32");
        assert!(ptx.contains(&mma), "{ptx}");
    }
}

/// A loop of a constant trip count that indexes a local array is unrolled, so every index is a
/// constant and the array becomes registers rather than local memory.
#[test]
fn a_local_array_under_a_constant_loop_is_registers() {
    let ptx = ptx_of(keep_largest_kernel(64), 60);
    assert!(
        !ptx.contains("ld.local") && !ptx.contains("st.local"),
        "the array is in local memory:\n{ptx}"
    );
}

/// A constant loop around an array walk is not itself unrolled: its counter does not reach the
/// index, so unrolling it would not make an index constant, and the walk inside is unrolled on
/// its own.
#[test]
fn a_loop_around_an_array_walk_stays_a_loop() {
    let ptx = ptx_of(keep_largest_rounds_kernel(64), 60);
    assert!(
        ptx.matches("ld.global").count() < 16,
        "the rounds are unrolled:\n{ptx}"
    );
    assert!(
        !ptx.contains("ld.local"),
        "the array is in local memory:\n{ptx}"
    );
}

/// A value the outer loop carries does not make the walk's counter vary with the outer loop, so
/// only the inner walk is unrolled.
#[test]
fn a_carried_sum_does_not_unroll_the_loop_around_the_walk() {
    let ptx = ptx_of(carried_sum_around_walk_kernel(), 60);
    assert!(ptx.matches("add.f32").count() < 256, "{ptx}");
}

/// The registers of a manual `mma` are local arrays at constant indices, so a loop of many
/// `mma` turns stays a loop with one instruction.
#[test]
fn a_loop_over_manual_mma_stays_a_loop() {
    let ptx = ptx_of(mma_rounds_kernel(), 80);
    assert!(ptx.matches("mma.sync").count() < 16, "{ptx}");
    assert!(
        !ptx.contains("ld.local"),
        "the registers are in local memory:\n{ptx}"
    );
}

/// A counter kept in a variable steps from turn to turn, so unrolling still makes the index a
/// constant.
#[test]
fn a_counter_in_a_variable_still_unrolls() {
    let ptx = ptx_of(counted_walk_kernel(), 60);
    assert!(
        !ptx.contains("ld.local"),
        "the array is in local memory:\n{ptx}"
    );
}

/// The address of a strided walk advances by an add each iteration. Rebuilding it from the loop
/// counter instead costs a multiply per load, and `ptxas` then interleaves the loads with the
/// arithmetic that waits on them.
#[test]
fn a_strided_walk_advances_its_address() {
    let ptx = ptx_of(strided_walk_kernel(), 75);
    let body = loop_body(&ptx).expect("the walk is a loop");
    assert!(
        !body.contains("mad.lo") && !body.contains("mul.lo"),
        "the address is rebuilt from the counter:\n{body}"
    );
}

/// A cube that waits on a counter reads what the cube before it wrote within the launch: the
/// carry some cube writes is loaded coherently, and the weights no cube writes through the
/// non-coherent cache.
#[test]
fn a_relay_loads_what_its_cubes_write_coherently() {
    for wait in [Wait::Load, Wait::CompareExchange] {
        let ptx = ptx_of(relay_kernel(wait), 70);
        let non_coherent = ptx.matches("ld.global.nc").count();
        assert_eq!(
            non_coherent, 1,
            "{wait:?}: the weights alone go through the non-coherent cache:\n{ptx}"
        );
    }
}

/// An `atomic_add` whose result is dropped observes no other cube, so the input beside it still
/// loads through the non-coherent cache.
#[test]
fn a_dropped_atomic_add_keeps_the_non_coherent_load() {
    let ptx = ptx_of(tally_kernel(), 70);
    assert!(ptx.contains("ld.global.nc"), "the input:\n{ptx}");
}

/// The instructions from the first label to the branch that jumps back to it.
fn loop_body(ptx: &str) -> Option<String> {
    let lines: Vec<&str> = ptx.lines().collect();
    for (start, line) in lines.iter().enumerate() {
        let Some(label) = line.strip_suffix(':') else {
            continue;
        };
        let back_edge = format!("bra \t{label};");
        if let Some(end) = lines[start..].iter().position(|l| l.contains(&back_edge)) {
            return Some(lines[start..=start + end].join("\n"));
        }
    }
    None
}

/// With debug data, the PTX has the `.file` and `.loc` directives, but its `.target` has no
/// `debug`: with `debug`, the driver compiles the kernel for a debugger, which changes the
/// optimization. `ptxas` rejects a `.file` directive with a source text, so full debug data gives
/// NVPTX no text.
#[test]
fn debug_data_is_line_directives_only() {
    let mut ptxs = vec![ptx_of(nested_calls_with_source_kernel(), 60)];
    if cubecl_runtime::config::compilation::PROFILE_DEBUG_INFO != DebugInfo::None {
        ptxs.push(ptx_of(nested_calls_kernel(DebugInfo::LineTables), 60));
    }
    for ptx in ptxs {
        assert!(ptx.contains(".loc"), "no line table:\n{ptx}");
        let target = ptx
            .lines()
            .find(|line| line.starts_with(".target"))
            .unwrap_or_else(|| panic!("no `.target`:\n{ptx}"));
        assert!(!target.contains("debug"), "{target}");
        assert!(
            ptx.lines()
                .filter(|line| line.trim_start().starts_with(".file"))
                .all(|line| !line.contains(" source ")),
            "{ptx}"
        );
    }
}

/// `ptxas` cannot take the source text, so the `.file` directive gives the absolute path of the
/// file on this computer: Nsight Compute and `cuda-gdb` then find it from any directory.
#[test]
fn the_file_directive_is_the_absolute_path() {
    if cubecl_runtime::config::compilation::PROFILE_DEBUG_INFO == DebugInfo::None {
        return;
    }
    let ptx = ptx_of(nested_calls_kernel(DebugInfo::LineTables), 60);
    let path = ptx
        .lines()
        .find_map(|line| line.trim_start().strip_prefix(".file\t1 \""))
        .and_then(|rest| rest.split_once('"'))
        .map_or_else(|| panic!("no `.file 1`:\n{ptx}"), |(path, _)| path);
    assert!(path.ends_with(SOURCE_PATH), "{path}");
    assert!(std::path::Path::new(path).is_absolute(), "{path}");
    assert!(std::path::Path::new(path).is_file(), "{path}");
}

/// Each inlined `#[cube]` function is a `.loc` with `inlined_at` and the name of the function.
/// `ptxas` copies the name to the cubin, and Nsight Compute shows it in the inline frames.
#[test]
fn inlined_functions_are_named_inline_frames() {
    if cubecl_runtime::config::compilation::PROFILE_DEBUG_INFO == DebugInfo::None {
        return;
    }
    let ptx = ptx_of(nested_calls_kernel(DebugInfo::LineTables), 60);
    let labels: Vec<&str> = ptx
        .lines()
        .filter_map(|line| line.split_once("function_name ")?.1.split_once(','))
        .map(|(label, _)| label)
        .collect();
    assert!(!labels.is_empty(), "no inline frame:\n{ptx}");
    for name in ["doubled", "square_third"] {
        let label = ptx_string_label(&ptx, name).unwrap_or_else(|| panic!("no `{name}`:\n{ptx}"));
        assert!(
            labels.contains(&label.as_str()),
            "`{name}` is not a frame:\n{ptx}"
        );
    }
}

/// The label of the `.debug_str` string `text` in `ptx`. NVPTX writes each string as one
/// `.b8` line for each byte, after its label.
fn ptx_string_label(ptx: &str, text: &str) -> Option<String> {
    let mut lines = ptx.lines().peekable();
    while let Some(line) = lines.next() {
        let Some(label) = line.strip_suffix(':') else {
            continue;
        };
        let mut bytes = Vec::new();
        while let Some(byte) = lines
            .peek()
            .and_then(|line| line.trim_start().strip_prefix(".b8 "))
            .and_then(|rest| rest.split_whitespace().next()?.parse::<u8>().ok())
        {
            bytes.push(byte);
            lines.next();
        }
        if bytes.last() == Some(&0) && bytes[..bytes.len() - 1] == *text.as_bytes() {
            return Some(label.to_string());
        }
    }
    None
}

/// What compiling `kernel` for `sm_{arch}` gives.
fn compile(
    kernel: impl CubeKernel,
    arch: u32,
) -> Result<PlironArtifact, cubecl_runtime::compiler::CompilationError> {
    let mut compiler = PlironCompiler {
        target: LlvmTarget::Nvptx,
    };
    let options = PlironOptions {
        sm_arch: Some(SmArch::new(arch, false)),
        ptx_version: PtxVersion::for_driver(12080),
        keep_ir: true,
        ..Default::default()
    };
    compiler.compile(kernel.define(), &options)
}

/// The module `kernel` compiles to for `sm_{arch}`.
fn module_of(kernel: impl CubeKernel, arch: u32) -> crate::NvptxModule {
    match compile(kernel, arch).unwrap() {
        PlironArtifact::NvptxCode(module) => module,
        #[allow(unreachable_patterns)]
        _ => unreachable!("the NVPTX target produces PTX"),
    }
}

/// The PTX `kernel` compiles to for `sm_{arch}`.
fn ptx_of(kernel: impl CubeKernel, arch: u32) -> String {
    let module = module_of(kernel, arch);
    // SAFETY: the module's PTX is NUL-terminated.
    unsafe { CStr::from_ptr(module.ptx.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

#[test]
fn tf32_vector_casts_round_each_lane() {
    let ptx = ptx_of(crate::shared::offline_kernels::tf32_round_kernel(), 80);
    assert_eq!(
        ptx.matches("cvt.rna.tf32.f32").count(),
        4,
        "TF32 casts must round every lane:\n{ptx}"
    );
}

#[test]
fn tf32_constant_casts_preserve_rounding() {
    let ptx = ptx_of(
        crate::shared::offline_kernels::tf32_round_constants_kernel(),
        80,
    );
    assert_eq!(
        ptx.matches("cvt.rna.tf32.f32").count(),
        4,
        "constant float and integer casts must retain TF32 rounding through an FP32 round trip:\n{ptx}"
    );
}

/// A plane group MMA is one `wgmma.mma_async` between the fence and the group it is committed in,
/// reading the tiles the units staged after fencing the async proxy.
#[test]
fn a_plane_group_product_is_one_async_mma() {
    let ptx = ptx_of(
        crate::shared::offline_kernels::plane_group_product_kernel::<half::f16, f32>(
            shape(64, 16),
            ProductA::Shared,
        ),
        90,
    );
    assert!(ptx.contains(".target sm_90a"), "{ptx}");
    assert!(ptx.contains("fence.proxy.async.shared::cta"), "{ptx}");
    assert!(ptx.contains("wgmma.fence.sync.aligned"), "{ptx}");
    assert_eq!(
        ptx.matches("wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16")
            .count(),
        1,
        "{ptx}"
    );
    assert!(ptx.contains("wgmma.commit_group.sync.aligned"), "{ptx}");
    assert!(ptx.contains("wgmma.wait_group.sync.aligned \t0;"), "{ptx}");
    assert!(
        !ptx.contains("ld.local") && !ptx.contains("st.local"),
        "the accumulator is registers:\n{ptx}"
    );
}

/// `A` in registers is four 32-bit registers per unit, and the 16-bit forms name only `B`'s
/// transpose.
#[test]
fn a_plane_group_product_takes_a_from_registers() {
    let ptx = ptx_of(
        crate::shared::offline_kernels::plane_group_product_kernel::<half::bf16, f32>(
            shape(32, 16),
            ProductA::Registers,
        ),
        90,
    );
    let mma = ptx
        .lines()
        .find(|line| line.contains("wgmma.mma_async"))
        .unwrap_or_else(|| panic!("no MMA:\n{ptx}"));
    assert!(mma.contains("m64n32k16.f32.bf16.bf16"), "{mma}");
    // The 16 accumulator registers, then the four of `A`.
    let lists: Vec<usize> = mma
        .split('{')
        .skip(1)
        .map(|list| list.split('}').next().unwrap_or("").split(',').count())
        .collect();
    assert_eq!(lists, [16, 4], "{mma}");
}

/// The integer forms take neither the operand negation nor the transposes.
#[test]
fn an_integer_plane_group_product_has_no_immediates() {
    let ptx = ptx_of(
        crate::shared::offline_kernels::plane_group_product_kernel::<i8, i32>(
            shape(32, 32),
            ProductA::Shared,
        ),
        90,
    );
    let mma = ptx
        .lines()
        .find(|line| line.contains("wgmma.mma_async"))
        .unwrap_or_else(|| panic!("no MMA:\n{ptx}"));
    assert!(mma.contains("m64n32k32.s32.s8.s8"), "{mma}");
    assert!(mma.trim_end().ends_with(", p;"), "{mma}");
}

/// PTX wants every write to `A`'s registers ahead of the `wgmma.fence` before the MMA that reads
/// them. Pinned by `fence_operand`, the compiler cannot sink them past it.
#[test]
fn the_registers_a_plane_group_product_reads_are_written_before_its_fence() {
    let ptx = ptx_of(
        crate::shared::offline_kernels::plane_group_product_kernel::<half::f16, f32>(
            shape(32, 16),
            ProductA::Registers,
        ),
        90,
    );
    let mma = ptx
        .find("wgmma.mma_async")
        .unwrap_or_else(|| panic!("no MMA:\n{ptx}"));
    let fence = ptx[..mma]
        .rfind("wgmma.fence.sync.aligned")
        .unwrap_or_else(|| panic!("no fence before the MMA:\n{ptx}"));
    let between = &ptx[fence..mma];
    let mma_line = ptx[mma..].lines().next().expect("the MMA's line");
    // The operands are the accumulator's registers, then `A`'s.
    let a_registers = mma_line
        .split('{')
        .nth(2)
        .and_then(|operands| operands.split('}').next())
        .unwrap_or_else(|| panic!("no A registers: {mma_line}"));
    for register in a_registers.split(',').map(str::trim) {
        let written = between
            .lines()
            .any(|line| line.split_whitespace().nth(1) == Some(&format!("{register},")));
        assert!(
            !written,
            "{register} written between the fence and the MMA:\n{between}"
        );
    }
}

/// A `64 x n x k` plane group MMA.
fn shape(n: usize, k: usize) -> cubecl_core::ir::types::MatrixShape {
    cubecl_core::ir::types::MatrixShape { m: 64, n, k }
}

/// The `n` of each wait on a commit group of `kind`, in program order, but for the wait for
/// every bulk group a kernel ends with ([`exit_waits`]).
fn group_waits(ptx: &str, kind: &str) -> Vec<u32> {
    let lines: Vec<&str> = ptx.lines().map(str::trim).collect();
    lines
        .iter()
        .enumerate()
        .filter(|&(i, _)| !before_ret(&lines, i))
        .filter_map(|(_, line)| line.strip_prefix(kind))
        .map(|n| {
            n.trim()
                .trim_end_matches(';')
                .parse()
                .unwrap_or_else(|_| panic!("a count: {n}"))
        })
        .collect()
}

/// Whether the line after `i` returns.
fn before_ret(lines: &[&str], i: usize) -> bool {
    lines
        .get(i + 1)
        .is_some_and(|next| next.starts_with("ret;"))
}

/// The waits for bulk groups a kernel ends with, right before it returns.
fn exit_waits(ptx: &str) -> Vec<String> {
    let lines: Vec<&str> = ptx.lines().map(str::trim).collect();
    lines
        .iter()
        .enumerate()
        .filter(|&(i, line)| line.starts_with("cp.async.bulk.wait_group") && before_ret(&lines, i))
        .map(|(_, line)| line.to_string())
        .collect()
}

/// A store whose completion is dropped is still waited for before the kernel returns: the
/// cube's shared memory goes to the next cube once it retires.
#[test]
fn a_dropped_store_is_waited_for_before_the_kernel_returns() {
    use crate::shared::offline_kernels::{WaitCase, group_waits_kernel};

    let ptx = ptx_of(group_waits_kernel(WaitCase::Dropped), 90);
    assert_eq!(
        exit_waits(&ptx),
        ["cp.async.bulk.wait_group.read \t0;"],
        "{ptx}"
    );
}

/// Each wait lets run the fewest groups committed after its token's on any path to it.
#[test]
fn a_wait_counts_the_groups_on_the_shortest_path() {
    use crate::shared::offline_kernels::{WaitCase, group_waits_kernel};

    // LLVM may unroll or duplicate a wait, so every copy of it must agree.
    let bulk = |case| {
        let ptx = ptx_of(group_waits_kernel(case), 90);
        let waits = group_waits(&ptx, "cp.async.bulk.wait_group.read");
        assert!(!waits.is_empty(), "no wait in {case:?}:\n{ptx}");
        assert!(waits.iter().all(|&n| n == waits[0]), "{case:?}: {waits:?}");
        waits[0]
    };
    // The path around the branch commits nothing.
    assert_eq!(bulk(WaitCase::OneBranchStores), 0);
    assert_eq!(bulk(WaitCase::BothBranchesStore), 1);
    // Both stores of the iteration follow the previous iteration's second, or the store before
    // the loop.
    assert_eq!(bulk(WaitCase::TwoStoresPerIteration), 2);
    assert_eq!(bulk(WaitCase::MaybeEmptyInnerLoop), 0);
    // Each stage's wait lets the two newer stages run on.
    assert_eq!(bulk(WaitCase::Ring), 2);
    // A plane group group is no bulk group.
    assert_eq!(bulk(WaitCase::OtherKind), 0);
    let ptx = ptx_of(group_waits_kernel(WaitCase::OtherKind), 90);
    assert_eq!(group_waits(&ptx, "wgmma.wait_group.sync.aligned"), [0]);
}

/// An MMA reads `n` rows of `B`, which a tile with fewer can't hold.
#[test]
fn a_tile_too_small_for_the_mma_is_rejected() {
    let kernel = crate::shared::offline_kernels::plane_group_short_tile_kernel();
    let Err(err) = compile(kernel, 90) else {
        panic!("an 8-row tile of B compiled for a 64 x 16 MMA");
    };
    let err = format!("{err:?}");
    assert!(err.contains("reads 16 rows and 16 of K of B"), "{err}");
}

/// A wait for a store to complete waits for its writes too, counted as a wait for its read.
#[test]
fn a_complete_wait_waits_for_the_writes() {
    use crate::shared::offline_kernels::{WaitCase, group_waits_kernel};

    let ptx = ptx_of(group_waits_kernel(WaitCase::Complete), 90);
    assert_eq!(group_waits(&ptx, "cp.async.bulk.wait_group "), [1], "{ptx}");
    assert!(
        group_waits(&ptx, "cp.async.bulk.wait_group.read").is_empty(),
        "only the kernel's exit waits for a read alone:\n{ptx}"
    );
}

/// A tensor map is a 128-byte parameter the kernel reads in place: had LLVM copied it to the
/// stack, the copy would be in local memory, which TMA cannot read.
#[test]
fn a_tensor_map_is_a_grid_constant_parameter() {
    let ptx = ptx_of(crate::shared::offline_kernels::tma_tile_load_kernel(), 90);
    assert!(
        ptx.contains(".param .align 64 .b8 tma_tile_load"),
        "the map is passed by value:\n{ptx}"
    );
    assert!(
        !ptx.contains("st.local") && !ptx.contains("ld.local"),
        "the map was copied to local memory:\n{ptx}"
    );

    // The map is no buffer, so it gets none of their aliasing promises, while the output does.
    let module = module_of(crate::shared::offline_kernels::tma_tile_load_kernel(), 90);
    let ir = module.ir.as_deref().expect("module_of should retain IR");
    let define = ir
        .lines()
        .find(|line| line.starts_with("define"))
        .unwrap_or_else(|| panic!("no entry point:\n{ir}"));
    let (map, rest) = define
        .split_once("%0,")
        .unwrap_or_else(|| panic!("no map parameter: {define}"));
    assert!(map.contains("nvvm.grid_constant"), "{map}");
    assert!(
        !map.contains("noalias") && !map.contains("readonly"),
        "{map}"
    );
    assert!(rest.contains("noalias"), "{rest}");
}

/// A cube barrier's end lowers to `mbarrier.inval`, ahead of the `init` that reuses its memory.
#[test]
fn an_ended_cube_barrier_is_invalidated_before_it_is_initialized_again() {
    let ptx = ptx_of(
        crate::shared::offline_kernels::barrier_ended_then_reused_kernel(),
        90,
    );
    let inval = ptx.find("mbarrier.inval.shared").expect(&ptx);
    let reinit = ptx.rfind("mbarrier.init.shared").expect(&ptx);
    assert!(inval < reinit, "{ptx}");
}

/// A tiled load completes on the barrier as a transaction: the units expect its bytes, arrive,
/// and spin until the phase completes.
#[test]
fn a_tma_load_completes_on_an_mbarrier() {
    let ptx = ptx_of(crate::shared::offline_kernels::tma_tile_load_kernel(), 90);
    assert!(ptx.contains("mbarrier.init.shared"), "{ptx}");
    assert!(
        ptx.contains(
            "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
        ),
        "{ptx}"
    );
    assert!(ptx.contains("mbarrier.expect_tx"), "{ptx}");
    assert!(ptx.contains("mbarrier.arrive"), "{ptx}");
    assert!(ptx.contains("mbarrier.try_wait.shared::cta.b64"), "{ptx}");
}

/// A loop that loads a tile by TMA each lap stays a loop, a constant number of laps or not: its one
/// copy is issued from the loop's body rather than once a lap unrolled.
#[test]
fn a_loop_issuing_tma_loads_stays_a_loop() {
    let ptx = ptx_of(crate::shared::offline_kernels::tma_tile_laps_kernel(), 90);
    let copies = ptx.matches("cp.async.bulk.tensor.2d").count();
    assert_eq!(copies, 1, "the laps are unrolled:\n{ptx}");
    assert!(loop_body(&ptx).is_some(), "no loop:\n{ptx}");
}

/// Each store is its own bulk group. The first store's wait lets the second's group run on,
/// and the second's waits for both.
#[test]
fn a_tma_store_is_tracked_by_a_bulk_group() {
    let ptx = ptx_of(crate::shared::offline_kernels::tma_tile_store_kernel(), 90);
    assert!(ptx.contains("fence.proxy.async.shared::cta"), "{ptx}");
    assert_eq!(
        ptx.matches("cp.async.bulk.tensor.2d.global.shared::cta")
            .count(),
        2,
        "{ptx}"
    );
    assert_eq!(
        ptx.matches("cp.async.bulk.commit_group").count(),
        2,
        "{ptx}"
    );
    let waits: Vec<&str> = ptx
        .lines()
        .filter(|line| line.contains("cp.async.bulk.wait_group.read"))
        .map(str::trim)
        .collect();
    assert_eq!(
        waits,
        [
            "cp.async.bulk.wait_group.read \t1;",
            "cp.async.bulk.wait_group.read \t0;",
            // The kernel's exit, which waits for every bulk group whatever was waited on.
            "cp.async.bulk.wait_group.read \t0;"
        ],
        "{ptx}"
    );
}

/// In a loop that commits a stage of MMAs per iteration, the wait on the previous stage lets
/// the stage just committed run on, and the accumulator's wait drains every group.
#[test]
fn a_pipelined_wait_lets_the_newest_stage_run() {
    let ptx = ptx_of(
        crate::shared::offline_kernels::plane_group_pipeline_kernel(),
        90,
    );
    let body = loop_body(&ptx).unwrap_or_else(|| panic!("no loop:\n{ptx}"));
    assert_eq!(
        body.matches("wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16")
            .count(),
        4,
        "{body}"
    );
    assert!(body.contains("wgmma.commit_group.sync.aligned"), "{body}");
    assert!(
        body.contains("wgmma.wait_group.sync.aligned \t1;"),
        "{body}"
    );
    assert!(
        !body.contains("wgmma.wait_group.sync.aligned \t0;"),
        "{body}"
    );
    assert!(ptx.contains("wgmma.wait_group.sync.aligned \t0;"), "{ptx}");
}

/// An im2col load and a one-dimensional bulk copy both complete on the same `mbarrier`, as
/// transactions of the bytes they wrote, and the units wait on its phase parity.
#[test]
fn an_im2col_load_and_a_bulk_copy_share_a_barrier() {
    let ptx = ptx_of(crate::shared::offline_kernels::tma_im2col_load_kernel(), 90);
    assert!(
        ptx.contains("cp.async.bulk.tensor.4d.shared::cluster.global.im2col"),
        "{ptx}"
    );
    assert!(
        ptx.contains("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"),
        "{ptx}"
    );
    assert!(
        ptx.contains("mbarrier.try_wait.parity.shared::cta.b64"),
        "{ptx}"
    );
}

/// A unit's `copy_async` is the copy engine's `cp.async`, as the C++ backend issues it, and its
/// commit arrives on the cube barrier the units then wait on.
#[test]
fn unit_async_copies_complete_on_the_barrier() {
    for arch in [90, 120] {
        let ptx = ptx_of(
            crate::shared::offline_kernels::unit_async_copy_kernel(),
            arch,
        );
        assert!(
            ptx.contains("cp.async.cg.shared.global"),
            "a 16-byte copy through L2 on sm_{arch}:\n{ptx}"
        );
        assert!(
            ptx.contains("cp.async.mbarrier.arrive.shared"),
            "the commit arrives on the barrier on sm_{arch}:\n{ptx}"
        );
    }
}

/// A manual FP8 `mma` lowers to the `m16n8k32` instruction on `e4m3` operands, accumulating in
/// `f32`, on the parts that have it: Ada's and Blackwell's consumer ones.
#[test]
fn an_fp8_mma_is_the_m16n8k32_instruction() {
    for arch in [89, 120] {
        let ptx = ptx_of(crate::shared::offline_kernels::fp8_mma_kernel(), arch);
        assert!(
            ptx.contains("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32"),
            "sm_{arch}:\n{ptx}"
        );
    }
}

/// A manual `mma` whose B element differs from A's is refused as a compile error, as the C++
/// backend's compile of it fails, rather than reaching instruction selection, which aborts.
#[test]
fn an_mma_of_mismatched_operands_is_a_compile_error() {
    let Err(error) = compile(crate::shared::offline_kernels::mismatched_mma_kernel(), 120) else {
        panic!("no instruction takes a 16-bit A and an f32 B");
    };
    assert!(
        format!("{error:?}").contains("no `mma` instruction multiplies"),
        "{error:?}"
    );
}

/// A fragment copied into registers is refused as a compile error: `wmma` hides which lane holds
/// a cell, so NVPTX has no lowering for the copy, even where a target claims to state it.
#[test]
fn a_fragment_copied_into_registers_is_a_compile_error() {
    let mut target = TargetProperties::default();
    target.mma.fragment_positions = FragmentPositions::AsElementPositions;
    let Err(error) = compile(fragment_registers_kernel::<f32>(target, 32), 80) else {
        panic!("NVPTX should not lower a fragment's registers");
    };
    assert!(format!("{error:?}").contains("RegistersOp"), "{error:?}");
}

/// `memcpy_async` copies synchronously: on a unit barrier there is nothing to wait for, and a
/// cooperative copy splits the elements over the cube before its units meet on the `mbarrier`.
#[test]
fn barrier_copies_are_synchronous() {
    let ptx = ptx_of(crate::shared::offline_kernels::barrier_copies_kernel(), 90);
    assert_eq!(
        ptx.matches("mbarrier.try_wait").count(),
        1,
        "only the cube barrier waits:\n{ptx}"
    );
    assert!(
        !ptx.contains("cp.async"),
        "the copies are synchronous:\n{ptx}"
    );
}

/// A unit's fence at system scope is `fence.acq_rel.sys` ahead of the flag's system-scope store,
/// and after the flag's system-scope load.
#[test]
fn a_unit_fence_is_a_system_fence_around_the_flag() {
    let line_of = |ptx: &str, op: &str| {
        ptx.lines()
            .position(|line| line.contains(op))
            .unwrap_or_else(|| panic!("{op}:\n{ptx}"))
    };
    let send = ptx_of(
        fence_send_kernel(MemoryOrder::Release, SyncScope::System),
        80,
    );
    let fence = line_of(&send, "fence.acq_rel.sys");
    let flag = line_of(&send, "st.relaxed.sys.global");
    assert!(fence < flag, "the flag follows the release:\n{send}");

    let poll = ptx_of(
        fence_poll_kernel(MemoryOrder::Acquire, SyncScope::System),
        80,
    );
    let load = line_of(&poll, "ld.relaxed.sys.global");
    let fence = line_of(&poll, "fence.acq_rel.sys");
    assert!(load < fence, "the acquire follows the load:\n{poll}");
}

/// Each scope is the PTX fence of that scope, a unit's own scope emits no fence, and a fence is
/// never a barrier.
#[test]
fn a_unit_fence_lowers_to_the_ptx_scope_of_its_scope() {
    let table = [
        (SyncScope::Unit, None),
        (SyncScope::Plane, Some("fence.acq_rel.cta")),
        (SyncScope::Cube, Some("fence.acq_rel.cta")),
        (SyncScope::Device, Some("fence.acq_rel.gpu")),
        (SyncScope::System, Some("fence.acq_rel.sys")),
    ];
    for (sync, fence) in table {
        for ptx in [
            ptx_of(fence_send_kernel(MemoryOrder::Release, sync), 80),
            ptx_of(fence_poll_kernel(MemoryOrder::Acquire, sync), 80),
            ptx_of(fence_send_kernel(MemoryOrder::AcqRel, sync), 80),
        ] {
            match fence {
                Some(fence) => assert!(ptx.contains(fence), "{sync:?}:\n{ptx}"),
                None => assert!(!ptx.contains("fence."), "{sync:?}:\n{ptx}"),
            }
            assert!(
                !ptx.contains("bar.sync") && !ptx.contains("barrier.sync"),
                "{sync:?}:\n{ptx}"
            );
        }
    }
}

/// A read-only streaming buffer emits `ld.global.cs` across 1-, 2-, 4-, 8-, and 16-byte widths on
/// NVPTX, while a non-streaming buffer beside it keeps a regular global load.
#[test]
fn streaming_buffer_emits_ld_global_cs_across_widths() {
    use cubecl_core::{
        compute::KernelBuilder,
        ir::{
            ElemType, FloatKind, UIntKind,
            dialect::memory::{IndexOp, LoadOp, StoreOp},
            settings::{Dim3, ExecutionMode, KernelSettings},
            types::VectorType,
        },
    };

    let cases = [
        (ElemType::UInt(UIntKind::U8), 1, "ld.global.cs.u8"),
        (ElemType::Float(FloatKind::F16), 1, "ld.global.cs.b16"),
        (ElemType::Float(FloatKind::F32), 1, "ld.global.cs.b32"),
        (ElemType::UInt(UIntKind::U32), 2, "ld.global.cs.v2.b32"),
        (ElemType::Float(FloatKind::F32), 4, "ld.global.cs.v4.b32"),
        (ElemType::Float(FloatKind::BF16), 8, "ld.global.cs.v4.b32"),
    ];

    for (elem, width, expected_ptx) in cases {
        let mut settings =
            KernelSettings::new(Dim3::new_1d(32), ExecutionMode::Unchecked, AddressType::U32);
        settings.kernel_name = "streaming_test".to_string();
        let mut builder = KernelBuilder::new(settings);
        let scalar_ty = elem.to_type(builder.scope.ctx());
        let ty = match width {
            1 => scalar_ty,
            w => VectorType::get(builder.scope.ctx(), scalar_ty, w).into(),
        };
        let streamed = builder.streaming_buffer(ty);
        let regular = builder.buffer(ty);
        let out = builder.buffer(ty);
        let zero = builder.scope.const_usize(0);
        let one = builder.scope.const_usize(1);

        let ptr_s = {
            let op = IndexOp::new(builder.scope.ctx_mut(), streamed, zero, None);
            builder.scope.register_with_result(&op)
        };
        let ptr_r = {
            let op = IndexOp::new(builder.scope.ctx_mut(), regular, zero, None);
            builder.scope.register_with_result(&op)
        };
        let ptr_o0 = {
            let op = IndexOp::new(builder.scope.ctx_mut(), out, zero, None);
            builder.scope.register_with_result(&op)
        };
        let ptr_o1 = {
            let op = IndexOp::new(builder.scope.ctx_mut(), out, one, None);
            builder.scope.register_with_result(&op)
        };
        let val_s = {
            let op = LoadOp::new(builder.scope.ctx_mut(), ptr_s);
            builder.scope.register_with_result(&op)
        };
        let val_r = {
            let op = LoadOp::new(builder.scope.ctx_mut(), ptr_r);
            builder.scope.register_with_result(&op)
        };
        let store_s = StoreOp::new(builder.scope.ctx_mut(), ptr_o0, val_s);
        builder.scope.register(&store_s);
        let store_r = StoreOp::new(builder.scope.ctx_mut(), ptr_o1, val_r);
        builder.scope.register(&store_r);

        let mut compiler = PlironCompiler {
            target: LlvmTarget::Nvptx,
        };
        let options = PlironOptions {
            sm_arch: Some(SmArch::new(80, false)),
            ptx_version: PtxVersion::for_driver(12080),
            keep_ir: true,
            ..Default::default()
        };
        let module = match compiler
            .compile(builder.build(), &options)
            .expect("streaming kernel should compile")
        {
            PlironArtifact::NvptxCode(module) => module,
            #[allow(unreachable_patterns)]
            _ => unreachable!("the NVPTX target produces PTX"),
        };
        // SAFETY: the module's PTX is NUL-terminated.
        let ptx = unsafe { CStr::from_ptr(module.ptx.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        assert_eq!(
            ptx.matches(expected_ptx).count(),
            1,
            "{elem}x{width}: expected `{expected_ptx}` once:\n{ptx}"
        );
        let regular_loads = ptx
            .lines()
            .filter(|line| line.contains("ld.global") && !line.contains("ld.global.cs"))
            .count();
        assert!(
            regular_loads >= 1,
            "{elem}x{width}: non-streaming buffer should keep a regular global load:\n{ptx}"
        );
    }
}

/// Streaming read-only `CopyAsyncOp` emits `createpolicy.fractional.L2::evict_first.b64` and
/// `cp.async.{cg,ca}.shared::cta.global.L2::cache_hint` on PTX >= 7.4, while non-streaming copies
/// and PTX < 7.4 keep the plain `cp.async` instruction.
#[test]
fn streaming_copy_async_emits_l2_evict_first_on_nvptx() {
    use cubecl_core::{
        compute::KernelBuilder,
        ir::{
            ElemType, UIntKind,
            dialect::{
                barrier::CopyAsyncOp,
                memory::{IndexOp, LoadOp, StoreOp},
            },
            settings::{Dim3, ExecutionMode, KernelSettings},
            types::{ArrayType, VectorType},
        },
    };

    let build = |copy_bytes: usize, checked: bool, streaming: bool| {
        let mut settings =
            KernelSettings::new(Dim3::new_1d(32), ExecutionMode::Unchecked, AddressType::U32);
        settings.kernel_name = "copy_async_streaming_test".to_string();
        let mut builder = KernelBuilder::new(settings);
        let u32_ty = ElemType::UInt(UIntKind::U32).to_type(builder.scope.ctx());
        let width = copy_bytes / 4;
        let ty = match width {
            1 => u32_ty,
            w => VectorType::get(builder.scope.ctx(), u32_ty, w).into(),
        };
        let src = if streaming {
            builder.streaming_buffer(ty)
        } else {
            builder.buffer(ty)
        };
        let out = builder.buffer(ty);
        let smem_ty = ArrayType::get(builder.scope.ctx(), ty, 4);
        let smem = builder.scope.create_shared(smem_ty, Some(16));
        let zero = builder.scope.const_usize(0);
        let src_ptr = {
            let op = IndexOp::new(builder.scope.ctx_mut(), src, zero, None);
            builder.scope.register_with_result(&op)
        };
        let smem_ptr = {
            let op = IndexOp::new(builder.scope.ctx_mut(), smem, zero, None);
            builder.scope.register_with_result(&op)
        };
        let src_len = builder.scope.const_usize(copy_bytes);
        let copy = CopyAsyncOp::new(
            builder.scope.ctx_mut(),
            src_ptr,
            smem_ptr,
            src_len,
            copy_bytes,
            checked,
        );
        builder.scope.register(&copy);
        let val = {
            let op = LoadOp::new(builder.scope.ctx_mut(), smem_ptr);
            builder.scope.register_with_result(&op)
        };
        let out_ptr = {
            let op = IndexOp::new(builder.scope.ctx_mut(), out, zero, None);
            builder.scope.register_with_result(&op)
        };
        let store = StoreOp::new(builder.scope.ctx_mut(), out_ptr, val);
        builder.scope.register(&store);
        builder.build()
    };

    let compile = |def, driver: i32| {
        let mut compiler = PlironCompiler {
            target: LlvmTarget::Nvptx,
        };
        let options = PlironOptions {
            sm_arch: Some(SmArch::new(80, false)),
            ptx_version: PtxVersion::for_driver(driver),
            keep_ir: true,
            ..Default::default()
        };
        let module = match compiler
            .compile(def, &options)
            .expect("copy_async kernel should compile")
        {
            PlironArtifact::NvptxCode(module) => module,
            #[allow(unreachable_patterns)]
            _ => unreachable!("the NVPTX target produces PTX"),
        };
        // SAFETY: the module's PTX is NUL-terminated.
        unsafe { CStr::from_ptr(module.ptx.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    };

    for (bytes, cache) in [(16, "cg"), (8, "ca"), (4, "ca")] {
        for checked in [false, true] {
            let streaming_ptx = compile(build(bytes, checked, true), 12080);
            assert!(
                streaming_ptx.contains("createpolicy.fractional.L2::evict_first.b64"),
                "bytes={bytes}, checked={checked}:\n{streaming_ptx}"
            );
            assert!(
                streaming_ptx.contains(&format!(
                    "cp.async.{cache}.shared::cta.global.L2::cache_hint"
                )),
                "bytes={bytes}, checked={checked}:\n{streaming_ptx}"
            );

            let plain_ptx = compile(build(bytes, checked, false), 12080);
            assert!(
                !plain_ptx.contains("createpolicy"),
                "bytes={bytes}, checked={checked}:\n{plain_ptx}"
            );
            assert!(
                !plain_ptx.contains("L2::cache_hint"),
                "bytes={bytes}, checked={checked}:\n{plain_ptx}"
            );
            assert!(
                plain_ptx.contains(&format!("cp.async.{cache}.shared.global")),
                "bytes={bytes}, checked={checked}:\n{plain_ptx}"
            );
        }
    }

    // Drivers below CUDA 11.4 (PTX < 7.4) fall back to plain cp.async without L2::cache_hint.
    let old_ptx = compile(build(16, false, true), 11020);
    assert!(!old_ptx.contains("createpolicy"), "{old_ptx}");
    assert!(!old_ptx.contains("L2::cache_hint"), "{old_ptx}");
}
