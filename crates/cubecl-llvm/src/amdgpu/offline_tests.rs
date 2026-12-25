//! Real kernels compiled for AMDGPU without a device, checked on the assembly.

use crate::amdgpu::code_object::CodeObject;
use crate::shared::offline_kernels::{
    Wait, bf16_math_kernel, byte_permutes_kernel, cdna_quantized_product_kernel,
    cube_meeting_kernel, fence_poll_kernel, fence_send_kernel, fp8_decode_kernel,
    fp8_encode_kernel, fragment_registers_kernel, keep_largest_kernel, manual_product_kernel,
    narrow_input_scale_kernel, nested_calls_with_source_kernel, peer_tally_kernel,
    pick_held_kernel, plane_moves_kernel, register_lines_kernel, relay_kernel, scale_held_kernel,
    scale_kernel, tally_kernel, tile_product_in_plane, tile_product_kernel,
    transposed_stage_product_kernel,
};
use crate::target::LlvmTarget;
use crate::{
    AmdGpuModule, PlironArtifact, PlironCompiler, PlironOptions,
    amdgpu::codegen::{Assembly, compile_to_object},
};
use cubecl_core::ir::{
    AddressType, ElemType, FragmentPositions, MmaProperties, TargetProperties,
    amd::{AmdMatrixCore, AmdMfma, AmdWmma, GfxArch},
    devices::llvm::{
        MatrixForm, MfmaForm,
        instruction::{BF16, E4M3, E5M2, F16, F32, I8, I32},
    },
    features::{MmaConfig, QuantizedMmaConfig},
};
use cubecl_core::prelude::{MemoryOrder, Numeric, Scalar, SyncScope};
use cubecl_core::runtime_tests::offline::SOURCE_PATH;
use cubecl_core::{Compiler, CubeElement};
use cubecl_runtime::kernel::CubeKernel;

#[test]
fn a_32_bit_kernel_indexes_in_32_bits() {
    let asm = asm_of(scale_kernel(AddressType::U32), "gfx1201");
    assert!(
        !asm.contains("s_mul_u64") && !asm.contains("_u64_e32"),
        "no 64-bit index arithmetic:\n{asm}"
    );
    assert!(
        asm.contains("v_cmpx_gt_u32"),
        "a 32-bit bounds check:\n{asm}"
    );
}

#[test]
fn a_64_bit_kernel_indexes_in_64_bits() {
    let asm = asm_of(scale_kernel(AddressType::U64), "gfx1201");
    assert!(asm.contains("_u64"), "a 64-bit bounds check:\n{asm}");
}

/// A narrow binding is indexed by a 32-bit byte offset, which AMDGPU loads from a base in scalar
/// registers; the output, unmarked, keeps its 64-bit address.
#[test]
fn a_narrow_binding_loads_from_a_scalar_base() {
    let asm = asm_of(narrow_input_scale_kernel(), "gfx1201");
    let load = asm
        .lines()
        .find(|line| line.contains("global_load_b32"))
        .expect("the kernel loads its input");
    assert!(load.contains(", s["), "the input's base is scalar:\n{asm}");
    let store = asm
        .lines()
        .find(|line| line.contains("global_store_b32"))
        .expect("the kernel stores its output");
    assert!(
        store.contains(", off"),
        "the output keeps its own address:\n{asm}"
    );
}

/// Without a narrow binding, every access keeps its element index and its 64-bit address.
#[test]
fn an_unmarked_binding_keeps_its_element_index() {
    let arch = GfxArch::parse("gfx1201");
    let module = module_of(scale_kernel(AddressType::U32), &arch);
    let ir = module.ir.as_deref().expect("module_of should retain IR");
    assert!(
        !ir.contains("getelementptr inbounds nuw i8"),
        "no byte offset:\n{ir}"
    );
    let asm = asm_of(scale_kernel(AddressType::U32), "gfx1201");
    let load = asm
        .lines()
        .find(|line| line.contains("global_load_b32"))
        .expect("the kernel loads its input");
    assert!(load.contains(", off"), "the input's own address:\n{asm}");
}

/// Every shuffle is lowered to `ds_bpermute`, and the backend is what turns one with a known
/// source lane into a register move: `v_readlane` for a broadcast, DPP for a small XOR. A
/// change that hid the lane from it would put every such move back through LDS.
#[test]
fn a_constant_lane_moves_without_lds() {
    let asm = asm_of(plane_moves_kernel(), "gfx1201");
    assert!(
        asm.contains("v_readlane_b32"),
        "the broadcast is a readlane:\n{asm}"
    );
    assert!(
        asm.contains("quad_perm:[1,0,3,2]"),
        "the XOR is DPP:\n{asm}"
    );
    assert!(
        !asm.contains("ds_bpermute"),
        "nothing goes through LDS:\n{asm}"
    );
}

#[test]
fn a_1d_cube_ignores_the_y_and_z_work_item_ids() {
    let asm = asm_of(scale_kernel(AddressType::U32), "gfx1201");
    // The three ids arrive packed in `v0`, 10 bits each: y at bit 10, z at bit 20.
    assert!(!asm.contains("v_bfe_u32"), "no id is unpacked:\n{asm}");
}

/// The code object of a kernel whose values fit its registers reports no spill.
#[test]
fn a_kernel_within_its_registers_reports_no_spill() {
    let module = module_of(scale_held_kernel(64), &GfxArch::parse("gfx1151"));
    let report = CodeObject::from_bytes(&module.code_object)
        .spill_report()
        .expect("the code object counts spills");

    assert_eq!(report.spill_store_bytes, 0);
}

/// A local array indexed by a value the kernel reads lives in scratch memory, and that is no
/// spill.
#[test]
fn a_dynamically_indexed_array_is_no_spill() {
    let module = module_of(pick_held_kernel(256), &GfxArch::parse("gfx1151"));
    let report = CodeObject::from_bytes(&module.code_object)
        .spill_report()
        .expect("the code object counts spills");

    assert!(
        report.scratch_bytes > 0,
        "the array is in scratch: {report:?}"
    );
    assert!(!report.spills(), "{report:?}");
}

/// A local array of more values than a unit has VGPRs, all live across a loop, spills, and the
/// code object reports it.
#[test]
fn a_kernel_past_its_registers_reports_its_spill() {
    let module = module_of(
        scale_held_kernel(SPILLING_ARRAY_LEN),
        &GfxArch::parse("gfx1151"),
    );
    let report = CodeObject::from_bytes(&module.code_object)
        .spill_report()
        .expect("the code object counts spills");

    assert!(report.spills(), "{report:?}");
}

/// The length of a local array that cannot fit in one unit's 256 VGPRs.
const SPILLING_ARRAY_LEN: usize = 320;

/// A loop of a constant trip count that indexes a local array is unrolled, so every index is a
/// constant and the array becomes VGPRs rather than scratch memory.
#[test]
fn a_local_array_under_a_constant_loop_is_registers() {
    let asm = asm_of(keep_largest_kernel(64), "gfx1201");
    assert!(
        !asm.contains("scratch_"),
        "the array is in scratch memory:\n{asm}"
    );
}

/// Full debug data embeds the kernel source, with its MD5, in the DWARF 5 line table.
#[test]
fn full_debug_info_embeds_the_source_text() {
    let asm = asm_of(nested_calls_with_source_kernel(), "gfx1201");
    let file = asm
        .lines()
        .find(|line| line.contains(SOURCE_PATH) && line.contains(" source "))
        .unwrap_or_else(|| panic!("no `.file` with a source text:\n{asm}"));
    assert!(file.contains(" md5 0x"), "{file}");
    assert!(file.contains("fn nested_calls_with_source"), "{file}");
}

/// CDNA4 rounds `f32` to `bf16` itself, where CDNA3 does it in integer arithmetic.
#[test]
fn cdna4_rounds_to_bf16_in_one_instruction() {
    for (arch, converts) in [(MI350, true), (MI300, false)] {
        let asm = asm_of(bf16_math_kernel(), arch);
        assert_eq!(
            asm.contains("v_cvt_pk_bf16_f32"),
            converts,
            "{arch}:\n{asm}"
        );
    }
}

/// CDNA2 and RDNA have no `bf16` arithmetic, so LLVM computes a `bf16` kernel in `f32` there.
#[test]
fn bf16_computes_in_f32_without_a_bf16_alu() {
    for arch in ["gfx90a", "gfx1151"] {
        let asm = asm_of(bf16_math_kernel(), arch);
        assert!(asm.contains("v_sqrt_f32"), "the math runs in f32:\n{asm}");
    }
}

/// A half-precision tile product is one WMMA instruction on RDNA3 and RDNA4, into an `f32` or
/// a 16-bit accumulator.
#[test]
fn half_precision_tiles_multiply_on_the_matrix_cores() {
    use half::{bf16, f16};
    for arch in ["gfx1151", "gfx1201"] {
        let asm = asm_of(tile_product_kernel::<bf16, bf16, f32>((16, 16, 16)), arch);
        assert!(asm.contains("v_wmma_f32_16x16x16_bf16"), "{arch}:\n{asm}");
        let asm = asm_of(tile_product_kernel::<bf16, bf16, bf16>((16, 16, 16)), arch);
        assert!(asm.contains("v_wmma_bf16_16x16x16_bf16"), "{arch}:\n{asm}");
        let asm = asm_of(tile_product_kernel::<f16, f16, f16>((16, 16, 16)), arch);
        assert!(asm.contains("v_wmma_f16_16x16x16_f16"), "{arch}:\n{asm}");
    }
}

/// A `B` stage laid with each column's `k` contiguous, filled by blocks transposed in registers,
/// is stored in lines of `k` and read by its fragment in whole runs: no 2-byte value crosses
/// shared memory, and no register spills. RDNA reads a lane's 16 values of `k` 16 bytes at a time,
/// CDNA its four 8 bytes at a time.
#[test]
fn a_k_contiguous_b_stage_loads_and_stores_whole_runs() {
    for (arch, read, narrow_read, narrow_write) in [
        ("gfx1151", "ds_load_b128", "ds_load_u16", "ds_store_b16"),
        ("gfx1201", "ds_load_b128", "ds_load_u16", "ds_store_b16"),
        ("gfx942", "ds_read_b64", "ds_read_u16", "ds_write_b16"),
        ("gfx950", "ds_read_b64", "ds_read_u16", "ds_write_b16"),
    ] {
        let asm = asm_of(transposed_stage_product_kernel(&GfxArch::parse(arch)), arch);
        keep_asm(&asm, &format!("transposed_stage_product_{arch}"));
        assert!(asm.contains(read), "{arch}: the runs load whole:\n{asm}");
        assert!(
            !asm.contains(narrow_read),
            "{arch}: no run loads element by element:\n{asm}"
        );
        assert!(
            !asm.contains(narrow_write),
            "{arch}: no column stores element by element:\n{asm}"
        );
        assert!(
            !asm.contains("scratch_") && !asm.contains("buffer_store"),
            "{arch}: no register spills:\n{asm}"
        );
    }
}

/// RDNA4 multiplies `e4m3` (`fp8`) and `e5m2` (`bf8`) operands into `f32`, each side its own
/// format, the instruction given B as its A.
#[test]
fn fp8_tiles_multiply_on_rdna4_matrix_cores() {
    use cubecl_core::{e4m3, e5m2};
    let asm = asm_of(
        tile_product_kernel::<e4m3, e4m3, f32>((16, 16, 16)),
        "gfx1201",
    );
    assert!(asm.contains("v_wmma_f32_16x16x16_fp8_fp8"), "{asm}");
    let asm = asm_of(
        tile_product_kernel::<e4m3, e5m2, f32>((16, 16, 16)),
        "gfx1201",
    );
    assert!(asm.contains("v_wmma_f32_16x16x16_bf8_fp8"), "{asm}");
    let asm = asm_of(
        tile_product_kernel::<e5m2, e4m3, f32>((16, 16, 16)),
        "gfx1201",
    );
    assert!(asm.contains("v_wmma_f32_16x16x16_fp8_bf8"), "{asm}");
    let asm = asm_of(
        tile_product_kernel::<e5m2, e5m2, f32>((16, 16, 16)),
        "gfx1201",
    );
    assert!(asm.contains("v_wmma_f32_16x16x16_bf8_bf8"), "{asm}");
}

/// A byte permute is one instruction, its selectors masked ahead of it.
#[test]
fn a_byte_permute_is_one_instruction() {
    for arch in ["gfx90a", "gfx942", "gfx1151", "gfx1201"] {
        let asm = asm_of(byte_permutes_kernel(), arch);
        assert_eq!(asm.matches("v_perm_b32").count(), 1, "{arch}:\n{asm}");
    }
}

/// RDNA4 and CDNA4 convert `e4m3` themselves, an instruction a code decoded and one a pair
/// encoded; RDNA3 has no conversion and CDNA3's are of another format, so there it is the software
/// codec.
#[test]
fn e4m3_converts_on_the_part_where_it_is_ocp() {
    use cubecl_core::e4m3;
    let count = |asm: &str, op: &str| asm.matches(op).count();
    for arch in ["gfx1201", MI350] {
        let asm = asm_of(fp8_decode_kernel::<e4m3>(), arch);
        assert_eq!(
            count(&asm, "v_cvt_f32_fp8"),
            4,
            "{arch}, one a code:\n{asm}"
        );
        let asm = asm_of(fp8_encode_kernel::<e4m3>(), arch);
        assert_eq!(
            count(&asm, "v_cvt_pk_fp8_f32"),
            2,
            "{arch}, one a pair:\n{asm}"
        );
    }
    for arch in ["gfx1151", "gfx942"] {
        let asm = asm_of(fp8_encode_kernel::<e4m3>(), arch);
        assert_eq!(count(&asm, "fp8"), 0, "{arch}, the software codec:\n{asm}");
    }
}

/// CDNA4 converts both fp8 formats itself, each value brought within the format's largest first: the
/// conversion alone takes one past it to a special code. CDNA3 leaves both to the software codec.
#[test]
fn cdna4_converts_both_fp8_formats_and_saturates() {
    use cubecl_core::{e4m3, e5m2, ir::types::Fp8Format};
    let e4m3_kernels = |arch: &str| {
        let decode = asm_of(fp8_decode_kernel::<e4m3>(), arch);
        (decode, asm_of(fp8_encode_kernel::<e4m3>(), arch))
    };
    let e5m2_kernels = |arch: &str| {
        let decode = asm_of(fp8_decode_kernel::<e5m2>(), arch);
        (decode, asm_of(fp8_encode_kernel::<e5m2>(), arch))
    };
    for (name, format, on_cdna4, on_cdna3) in [
        (
            "fp8",
            Fp8Format::E4M3,
            e4m3_kernels(MI350),
            e4m3_kernels(MI300),
        ),
        (
            "bf8",
            Fp8Format::E5M2,
            e5m2_kernels(MI350),
            e5m2_kernels(MI300),
        ),
    ] {
        let decodes = format!("v_cvt_f32_{name}");
        let encodes = format!("v_cvt_pk_{name}_f32");
        let (decode, encode) = on_cdna4;
        assert_eq!(decode.matches(&decodes).count(), 4, "one a code:\n{decode}");
        assert_eq!(encode.matches(&encodes).count(), 2, "one a pair:\n{encode}");

        // Only the conversion reads the bounded values, so a bound left in the assembly precedes it.
        for bounds in ["v_maximum3_f32", "v_minimum3_f32"] {
            let count = encode.matches(bounds).count();
            assert_eq!(count, 4, "{name}: one {bounds} a value:\n{encode}");
        }
        for bound in [format.max_value(), -format.max_value()] {
            let bits = format!("{:#x}", bound.to_bits());
            assert!(
                encode.contains(&bits),
                "{name}: bounded by {bound}:\n{encode}"
            );
        }

        let (decode, encode) = on_cdna3;
        assert!(!decode.contains(&decodes), "the software codec:\n{decode}");
        assert!(!encode.contains(&encodes), "the software codec:\n{encode}");
    }
}

/// An 8-bit integer product tells the instruction which operand is signed through `neg_lo`, and
/// an unsigned pair sets none. RDNA is given B as its A, so a signed A is the instruction's B.
#[test]
fn int8_tiles_carry_each_operands_sign() {
    for (arch, a_signed) in [("gfx1151", "neg_lo:[0,1,0]"), ("gfx1201", "neg_lo:[0,1,0]")] {
        let asm = asm_of(tile_product_kernel::<i8, u8, i32>((16, 16, 16)), arch);
        assert!(asm.contains("v_wmma_i32_16x16x16_iu8"), "{arch}:\n{asm}");
        assert!(asm.contains(a_signed), "{arch}: a signed:\n{asm}");
        let asm = asm_of(tile_product_kernel::<u8, u8, i32>((16, 16, 16)), arch);
        assert!(asm.contains("v_wmma_i32_16x16x16_iu8"), "{arch}:\n{asm}");
        assert!(!asm.contains("neg_lo"), "{arch}: both unsigned:\n{asm}");
    }
}

/// A tile 32 deep is two 16-deep instructions: neither generation has a 32-deep form for these
/// operands.
/// A manual 16-bit sum multiplies on the WMMA that accumulates in its own type: on RDNA3, which
/// holds each sum in the low half of a 32-bit register, as on RDNA4, which packs them.
#[test]
fn a_manual_half_precision_sum_multiplies_in_its_own_type() {
    use half::{bf16, f16};
    for (arch, core) in [
        ("gfx1151", AmdMatrixCore::Wmma(AmdWmma::Rdna3)),
        ("gfx1201", AmdMatrixCore::Wmma(AmdWmma::Rdna4)),
    ] {
        let shape = (16, 16, 16);
        let asm = asm_of(manual_product_kernel::<f16, f16, f16>(core, shape), arch);
        assert!(asm.contains("v_wmma_f16_16x16x16_f16"), "{arch}:\n{asm}");
        let asm = asm_of(manual_product_kernel::<bf16, bf16, bf16>(core, shape), arch);
        assert!(asm.contains("v_wmma_bf16_16x16x16_bf16"), "{arch}:\n{asm}");
    }
}

#[test]
fn a_tile_two_instructions_deep_issues_two() {
    use cubecl_core::e4m3;
    use half::f16;
    let count = |asm: &str, op: &str| asm.matches(op).count();
    for arch in ["gfx1151", "gfx1201"] {
        let asm = asm_of(tile_product_kernel::<f16, f16, f32>((16, 16, 32)), arch);
        assert_eq!(count(&asm, "v_wmma_f32_16x16x16_f16"), 2, "{arch}:\n{asm}");
        let asm = asm_of(tile_product_kernel::<i8, i8, i32>((16, 16, 32)), arch);
        assert_eq!(count(&asm, "v_wmma_i32_16x16x16_iu8"), 2, "{arch}:\n{asm}");
    }
    let asm = asm_of(
        tile_product_kernel::<e4m3, e4m3, f32>((16, 16, 32)),
        "gfx1201",
    );
    assert_eq!(count(&asm, "v_wmma_f32_16x16x16_fp8_fp8"), 2, "{asm}");
}

/// MI300 and MI200 multiply half-precision tiles on MFMA, one 16-deep instruction per 16 of `k`.
/// The assembler spells the same instructions differently on each.
#[test]
fn half_precision_tiles_multiply_on_mfma() {
    use half::{bf16, f16};
    let count = |asm: &str, op: &str| asm.matches(op).count();
    for (arch, f16_op, bf16_op) in [
        (
            "gfx942",
            "v_mfma_f32_16x16x16_f16",
            "v_mfma_f32_16x16x16_bf16",
        ),
        (
            "gfx90a",
            "v_mfma_f32_16x16x16f16",
            "v_mfma_f32_16x16x16bf16_1k",
        ),
    ] {
        let asm = asm_of(tile_product_kernel::<f16, f16, f32>((16, 16, 16)), arch);
        assert_eq!(count(&asm, f16_op), 1, "{arch}:\n{asm}");
        let asm = asm_of(tile_product_kernel::<bf16, bf16, f32>((16, 16, 32)), arch);
        assert_eq!(count(&asm, bf16_op), 2, "{arch}:\n{asm}");
    }
}

/// MI300's 8-bit integer MFMA is 32 deep, MI200's 16.
#[test]
fn int8_tiles_multiply_on_mfma() {
    let asm = asm_of(tile_product_kernel::<i8, i8, i32>((16, 16, 32)), "gfx942");
    assert_eq!(asm.matches("v_mfma_i32_16x16x32_i8").count(), 1, "{asm}");
    let asm = asm_of(tile_product_kernel::<i8, i8, i32>((16, 16, 32)), "gfx90a");
    assert_eq!(asm.matches("v_mfma_i32_16x16x16").count(), 2, "{asm}");
}

/// The target properties of `core` with its fragments' positions stated, as the HIP runtime
/// states them for its LLVM backend.
fn stating_positions(core: AmdMatrixCore) -> TargetProperties {
    TargetProperties {
        mma: MmaProperties {
            fragment_positions: FragmentPositions::AsElementPositions,
            ..core.mma_properties()
        },
    }
}

/// A sum copied out of its fragment into registers compiles on RDNA3, RDNA4 and MI300, the
/// product still one matrix instruction and no register spilled to scratch: an `f32` sum on
/// each, and RDNA3's 16-bit sum, which its accumulator holds padded.
#[test]
fn a_fragment_copies_into_registers_on_every_matrix_core() {
    let rdna3 = AmdMatrixCore::Wmma(AmdWmma::Rdna3);
    let rdna4 = AmdMatrixCore::Wmma(AmdWmma::Rdna4);
    let parts = [
        ("gfx1151", rdna3, 32, "v_wmma_f32_16x16x16_f16"),
        ("gfx1201", rdna4, 32, "v_wmma_f32_16x16x16_f16"),
        (MI300, CDNA3, MI300_PLANE_DIM, "v_mfma_f32_16x16x16_f16"),
    ];
    for (arch, core, plane_dim, product) in parts {
        let kernel = fragment_registers_kernel::<f32>(stating_positions(core), plane_dim);
        let asm = asm_of(kernel, arch);
        assert!(asm.contains(product), "{arch}:\n{asm}");
        assert!(!asm.contains("scratch_"), "{arch}:\n{asm}");
    }
    let kernel = fragment_registers_kernel::<half::f16>(stating_positions(rdna3), 32);
    let asm = asm_of(kernel, "gfx1151");
    assert!(asm.contains("v_wmma_f16_16x16x16_f16"), "{asm}");
    assert!(!asm.contains("scratch_"), "{asm}");
}

/// A destination bound four `f32` values a line takes a sum out of its registers in 16-byte
/// stores, through no shared memory, barrier or scratch: as an RDNA4 lane holds its lines; on
/// RDNA3, whose lanes split a row by column parity with the lane half a wave away, after one
/// `permlanex16` exchange a pair of cells; and on CDNA, whose lanes hold columns, after a regroup
/// by DPP moves within each quad.
#[test]
fn a_sum_drains_in_b128_lines_from_registers() {
    let rdna3 = AmdMatrixCore::Wmma(AmdWmma::Rdna3);
    let rdna4 = AmdMatrixCore::Wmma(AmdWmma::Rdna4);
    for (arch, core, lines, store, moves) in [
        ("gfx1201", rdna4, 2, "global_store_b128", [0, 0]),
        ("gfx1151", rdna3, 2, "global_store_b128", [0, 4]),
        (MI300, CDNA3, 1, "global_store_dwordx4", [4, 0]),
    ] {
        let kernel = register_lines_kernel(&GfxArch::parse(arch), stating_positions(core));
        let asm = asm_of(kernel, arch);
        keep_asm(&asm, &format!("register_lines_{arch}"));
        assert_eq!(
            [
                asm.matches("quad_perm").count(),
                asm.matches("v_permlanex16").count()
            ],
            moves,
            "{arch}: one move within a quad of lanes, or across the halves, a cell:\n{asm}"
        );
        assert_eq!(
            asm.matches(store).count(),
            lines,
            "{arch}: {lines} lines of four cells a lane:\n{asm}"
        );
        assert!(
            !asm.contains("ds_") && !asm.contains("s_barrier") && !asm.contains("scratch_"),
            "{arch}: no cell moves through shared memory or scratch:\n{asm}"
        );
    }
}

/// The architecture the MI300 tests compile for.
const MI300: &str = "gfx942";

/// The lanes of one MI300 plane.
const MI300_PLANE_DIM: u32 = 64;

/// MI300's matrix cores.
const CDNA3: AmdMatrixCore = AmdMatrixCore::Mfma(AmdMfma::Cdna3);

/// The architecture the MI350 tests compile for, its planes as wide as MI300's.
const MI350: &str = "gfx950";

/// MI350's matrix cores.
const CDNA4: AmdMatrixCore = AmdMatrixCore::Mfma(AmdMfma::Cdna4);

/// Keeps `asm` as `<what>.s` in `CUBECL_OFFLINE_ASM_DIR`, where it is set, for reading.
fn keep_asm(asm: &str, what: &str) {
    let Some(dir) = std::env::var_os("CUBECL_OFFLINE_ASM_DIR") else {
        return;
    };
    let path = std::path::Path::new(&dir).join(format!("{what}.s"));
    std::fs::write(path, asm).unwrap();
}

/// What a kernel compiled for a CDNA part is checked for: `instructions` of `op`, and nothing on
/// scratch, which a fragment the lowering held in memory would read as.
struct Mfmas<'a> {
    op: &'a str,
    instructions: usize,
}

impl Mfmas<'_> {
    fn check(&self, asm: &str, what: &str) {
        keep_asm(asm, what);
        let count = asm.matches(self.op).count();
        assert_eq!(count, self.instructions, "{what}:\n{asm}");
        assert!(!asm.contains("scratch_"), "{what} spills:\n{asm}");
        assert!(
            asm.contains(".wavefront_size: 64"),
            "{what} is wave64:\n{asm}"
        );
    }
}

/// MI300's quantized MMA multiplies 8-bit float codes on its FNUZ MFMA, clearing negative zeros
/// first and scaling the sum into the accumulator with one `fma` a cell, and 8-bit integer codes
/// on its integer MFMA with no clearing, for a cube of one 64-lane plane and nothing on scratch.
#[test]
fn mi300_quantized_mma_compiles_to_mfma() {
    use cubecl_core::{
        e4m3, e5m2,
        quant::scheme::{QuantValue, ScaleDtype},
        ue8m0,
    };
    let config = |a, b, k, block_k| QuantizedMmaConfig {
        a,
        b,
        scales: ScaleDtype::UE8M0,
        block_k,
        m: 16,
        n: 16,
        k,
    };
    // The clearing masks the low seven bits of every code, which nothing else does.
    let check = |asm: String, what: &str, mfmas: Mfmas, clears_negative_zeros: bool| {
        mfmas.check(&asm, what);
        let fma = asm.contains("v_fma_f32") || asm.contains("v_pk_fma_f32");
        assert!(fma, "{what} scales its sum with an fma:\n{asm}");
        let clears = asm.contains("0x7f7f7f7f");
        assert_eq!(clears, clears_negative_zeros, "{what} clears -0:\n{asm}");
    };

    let fp8_k32 = config(QuantValue::E4M3, QuantValue::E5M2, 32, 32);
    let asm = asm_of(
        cdna_quantized_product_kernel::<e4m3, e5m2, ue8m0>(fp8_k32),
        MI300,
    );
    let mfmas = Mfmas {
        op: "v_mfma_f32_16x16x32_fp8_bf8",
        instructions: 1,
    };
    check(asm, "quantized_fp8_k32", mfmas, true);

    let fp8_k64 = config(QuantValue::E4M3, QuantValue::E4M3, 64, 128);
    let asm = asm_of(
        cdna_quantized_product_kernel::<e4m3, e4m3, ue8m0>(fp8_k64),
        MI300,
    );
    let mfmas = Mfmas {
        op: "v_mfma_f32_16x16x32_fp8_fp8",
        instructions: 2,
    };
    check(asm, "quantized_fp8_k64", mfmas, true);

    let int8_k32 = config(QuantValue::Q8S, QuantValue::Q8S, 32, 64);
    let asm = asm_of(
        cdna_quantized_product_kernel::<i8, i8, ue8m0>(int8_k32),
        MI300,
    );
    let mfmas = Mfmas {
        op: "v_mfma_i32_16x16x32_i8",
        instructions: 1,
    };
    check(asm, "quantized_i8_k32", mfmas, false);
}

/// MI350's quantized MMA multiplies the codes MI300's does on the same instructions, but reads its
/// 8-bit floats as OCP: no negative zero is cleared, and no factor multiplies the scale.
#[test]
fn mi350_quantized_fp8_takes_no_fnuz_correction() {
    use cubecl_core::{
        e4m3, e5m2,
        quant::scheme::{QuantValue, ScaleDtype},
        ue8m0,
    };
    let config = QuantizedMmaConfig {
        a: QuantValue::E4M3,
        b: QuantValue::E5M2,
        scales: ScaleDtype::UE8M0,
        block_k: 32,
        m: 16,
        n: 16,
        k: 32,
    };
    let module_for = |arch: &str| {
        let kernel = cdna_quantized_product_kernel::<e4m3, e5m2, ue8m0>(config);
        let module = module_of(kernel, &GfxArch::parse(arch));
        module.ir.expect("module_of should retain IR")
    };
    let fnuz_factor = "float 4.000000e+00";
    let fnuz_mask = "2139062143";
    for (arch, corrects) in [(MI350, false), (MI300, true)] {
        let ir = module_for(arch);
        assert_eq!(ir.contains(fnuz_factor), corrects, "{arch}:\n{ir}");
        assert_eq!(ir.contains(fnuz_mask), corrects, "{arch}:\n{ir}");
    }
    let asm = asm_of(
        cdna_quantized_product_kernel::<e4m3, e5m2, ue8m0>(config),
        MI350,
    );
    Mfmas {
        op: "v_mfma_f32_16x16x32_fp8_bf8",
        instructions: 1,
    }
    .check(&asm, "mi350_quantized_fp8_k32");
}

/// The instruction MI350 multiplies `a` by `b` on, and its depth.
///
/// # Panics
///
/// On operands no test here compiles a kernel for.
fn mi350_instruction(a: ElemType, b: ElemType) -> (&'static str, usize) {
    match (a, b) {
        (F16, F16) => ("v_mfma_f32_16x16x16_f16", 16),
        (BF16, BF16) => ("v_mfma_f32_16x16x16_bf16", 16),
        (I8, I8) => ("v_mfma_i32_16x16x32_i8", 32),
        (E4M3, E4M3) => ("v_mfma_f32_16x16x32_fp8_fp8", 32),
        (E4M3, E5M2) => ("v_mfma_f32_16x16x32_fp8_bf8", 32),
        (E5M2, E4M3) => ("v_mfma_f32_16x16x32_bf8_fp8", 32),
        (E5M2, E5M2) => ("v_mfma_f32_16x16x32_bf8_bf8", 32),
        _ => panic!("MI350 offers {a:?} by {b:?}, which has no instruction here"),
    }
}

/// Checks that `asm` multiplies a tile `k` deep of `a` by `b` on their one instruction, and on no
/// other: none of them is the XF32 MI350 lacks.
fn check_mi350_product(asm: &str, (a, b, k): (ElemType, ElemType, u32), what: &str) {
    let (op, instruction_k) = mi350_instruction(a, b);
    let instructions = k as usize / instruction_k;
    Mfmas { op, instructions }.check(asm, what);
    let mfmas = asm.matches("v_mfma_").count();
    assert_eq!(mfmas, instructions, "{what}:\n{asm}");
}

/// One tile product of `config` compiled for MI350 through the fragment API and the manual one.
fn mi350_products<A, B, CD>(config: MmaConfig) -> [(&'static str, String); 2]
where
    A: Scalar + CubeElement,
    B: Scalar + CubeElement,
    CD: Numeric + CubeElement,
{
    let shape = (config.m as usize, config.n as usize, config.k as usize);
    let fragments = tile_product_in_plane::<A, B, CD>(shape, MI300_PLANE_DIM);
    let manual = manual_product_kernel::<A, B, CD>(CDNA4, shape);
    [
        ("cmma", asm_of(fragments, MI350)),
        ("manual", asm_of(manual, MI350)),
    ]
}

/// Every form MI350 offers, read from its own list, compiles for a cube of one 64-lane plane,
/// through the fragment API and the manual one alike, to one MFMA per instruction deep.
#[test]
fn every_mi350_form_compiles_for_a_wave64_plane() {
    use cubecl_core::{e4m3, e5m2};
    use half::{bf16, f16};
    let configs = MfmaForm::configs(AmdMfma::Cdna4);
    assert!(!configs.is_empty());
    for config in configs {
        let (a, b, k) = (config.a_type, config.b_type, config.k);
        let products = match (a, b, config.cd_type) {
            (F16, F16, F32) => mi350_products::<f16, f16, f32>(config),
            (BF16, BF16, F32) => mi350_products::<bf16, bf16, f32>(config),
            (I8, I8, I32) => mi350_products::<i8, i8, i32>(config),
            (E4M3, E4M3, F32) => mi350_products::<e4m3, e4m3, f32>(config),
            (E4M3, E5M2, F32) => mi350_products::<e4m3, e5m2, f32>(config),
            (E5M2, E4M3, F32) => mi350_products::<e5m2, e4m3, f32>(config),
            (E5M2, E5M2, F32) => mi350_products::<e5m2, e5m2, f32>(config),
            _ => panic!("MI350 offers {config:?}, which no kernel here compiles"),
        };
        for (api, asm) in products {
            let what = format!("mi350_{api}_{a:?}_{b:?}_k{k}");
            check_mi350_product(&asm, (a, b, k), &what);
        }
    }
}

/// The quantized product of `config`, its codes held in `A` and `B`, compiled for MI350.
fn mi350_quantized_product<A, B>(config: QuantizedMmaConfig) -> String
where
    A: Scalar + CubeElement,
    B: Scalar + CubeElement,
{
    use cubecl_core::{e4m3, quant::scheme::ScaleDtype, ue8m0};
    use half::{bf16, f16};
    match config.scales {
        ScaleDtype::F32 => asm_of(cdna_quantized_product_kernel::<A, B, f32>(config), MI350),
        ScaleDtype::F16 => asm_of(cdna_quantized_product_kernel::<A, B, f16>(config), MI350),
        ScaleDtype::BF16 => asm_of(cdna_quantized_product_kernel::<A, B, bf16>(config), MI350),
        ScaleDtype::UE8M0 => asm_of(cdna_quantized_product_kernel::<A, B, ue8m0>(config), MI350),
        ScaleDtype::UE4M3 => asm_of(cdna_quantized_product_kernel::<A, B, e4m3>(config), MI350),
    }
}

/// Every quantized form MI350 offers, read from its own list, compiles for a cube of one 64-lane
/// plane to one MFMA per instruction deep.
#[test]
fn every_mi350_quantized_form_compiles_for_a_wave64_plane() {
    use cubecl_core::{e4m3, e5m2};
    let configs = MatrixForm::quantized_configs(CDNA4);
    assert!(!configs.is_empty());
    for config in configs {
        let a = ElemType::from_quant_value(config.a);
        let b = ElemType::from_quant_value(config.b);
        let asm = match (a, b) {
            (I8, I8) => mi350_quantized_product::<i8, i8>(config),
            (E4M3, E4M3) => mi350_quantized_product::<e4m3, e4m3>(config),
            (E4M3, E5M2) => mi350_quantized_product::<e4m3, e5m2>(config),
            (E5M2, E4M3) => mi350_quantized_product::<e5m2, e4m3>(config),
            (E5M2, E5M2) => mi350_quantized_product::<e5m2, e5m2>(config),
            _ => panic!("MI350 offers {config:?}, which no kernel here compiles"),
        };
        let what = format!(
            "mi350_quantized_{:?}_{:?}_{:?}_k{}_block{}",
            config.a, config.b, config.scales, config.k, config.block_k
        );
        check_mi350_product(&asm, (a, b, config.k), &what);
    }
}

/// Every form MI300 offers compiles for a cube of one 64-lane plane, through the fragment API and
/// the manual one alike, to one MFMA per instruction deep and nothing on scratch.
#[test]
fn every_mi300_form_compiles_for_a_wave64_plane() {
    use half::{bf16, f16};
    for (k, instructions) in [(16, 1), (32, 2)] {
        let shape = (16, 16, k);
        let f16_mfmas = Mfmas {
            op: "v_mfma_f32_16x16x16_f16",
            instructions,
        };
        let bf16_mfmas = Mfmas {
            op: "v_mfma_f32_16x16x16_bf16",
            instructions,
        };
        let asm = asm_of(
            tile_product_in_plane::<f16, f16, f32>(shape, MI300_PLANE_DIM),
            MI300,
        );
        f16_mfmas.check(&asm, &format!("cmma_f16_k{k}"));
        let asm = asm_of(
            tile_product_in_plane::<bf16, bf16, f32>(shape, MI300_PLANE_DIM),
            MI300,
        );
        bf16_mfmas.check(&asm, &format!("cmma_bf16_k{k}"));
        let asm = asm_of(manual_product_kernel::<f16, f16, f32>(CDNA3, shape), MI300);
        f16_mfmas.check(&asm, &format!("manual_f16_k{k}"));
        let asm = asm_of(
            manual_product_kernel::<bf16, bf16, f32>(CDNA3, shape),
            MI300,
        );
        bf16_mfmas.check(&asm, &format!("manual_bf16_k{k}"));
    }
    for (k, instructions) in [(32, 1), (64, 2)] {
        let shape = (16, 16, k);
        let mfmas = Mfmas {
            op: "v_mfma_i32_16x16x32_i8",
            instructions,
        };
        let asm = asm_of(
            tile_product_in_plane::<i8, i8, i32>(shape, MI300_PLANE_DIM),
            MI300,
        );
        mfmas.check(&asm, &format!("cmma_i8_k{k}"));
        let asm = asm_of(manual_product_kernel::<i8, i8, i32>(CDNA3, shape), MI300);
        mfmas.check(&asm, &format!("manual_i8_k{k}"));
    }
}

/// A cube that waits on a counter reads what the cube before it wrote within the launch: the
/// buffers some cube writes are promised nothing, or a read after the handoff could be a scalar
/// load from a cache the acquire leaves stale. The weights no cube writes keep both promises.
#[test]
fn a_relay_promises_nothing_about_what_its_cubes_write() {
    for wait in [Wait::Load, Wait::CompareExchange] {
        let params = entry_params(relay_kernel(wait), "gfx1151");
        for (binding, name) in [(0, "turns"), (1, "carry"), (3, "out")] {
            assert!(
                !params[binding].contains("noalias"),
                "{wait:?}: some cube writes `{name}` within the launch:\n{params:#?}"
            );
        }
        assert!(
            params[2].contains("noalias") && params[2].contains("readonly"),
            "{wait:?}: no cube writes the weights:\n{params:#?}"
        );
    }
}

/// An `atomic_add` whose result is dropped observes no other cube, so the read-only buffers beside
/// it keep their promises.
#[test]
fn a_dropped_atomic_add_keeps_the_read_only_promises() {
    let params = entry_params(tally_kernel(), "gfx1151");
    assert!(
        params[0].contains("noalias") && params[0].contains("readonly"),
        "the input:\n{params:#?}"
    );
    assert!(
        !params[1].contains("noalias"),
        "the output is written, so it is promised nothing:\n{params:#?}"
    );
}

/// A `Peer` buffer may be written by another device while the kernel runs, so it is promised
/// nothing, and an atomic on it synchronizes at system scope and is not promised device-local
/// memory, which would make a float add one that is not atomic across the link. The kernel's
/// own read-only buffers keep their promises.
#[test]
fn a_peer_buffer_is_promised_nothing() {
    let params = entry_params(peer_tally_kernel(), "gfx1151");
    assert!(
        !params[2].contains("noalias") && !params[2].contains("readonly"),
        "a peer may write the tally:\n{params:#?}"
    );
    assert!(
        params[0].contains("noalias") && params[0].contains("readonly"),
        "the input:\n{params:#?}"
    );
    assert!(
        !params[1].contains("noalias"),
        "the output is written, so it is promised nothing:\n{params:#?}"
    );
    let module = module_of(peer_tally_kernel(), &GfxArch::parse("gfx1151"));
    let ir = module.ir.as_deref().expect("module_of should retain IR");
    let add = ir
        .lines()
        .find(|line| line.contains("atomicrmw add"))
        .expect("the kernel counts into the tally");
    assert!(
        !add.contains("syncscope"),
        "an atomic on a peer buffer synchronizes at system scope: {add}"
    );
    assert!(
        !ir.contains("amdgpu.no.remote.memory"),
        "an atomic of a peer kernel may touch remote memory:\n{ir}"
    );
}

/// The cube barrier orders shared memory alone: it waits for the cube's own accesses to it, and
/// neither for the stores to global memory ahead of it nor for a cache to be invalidated.
#[test]
fn a_cube_barrier_waits_for_shared_memory_alone() {
    let asm = asm_of(cube_meeting_kernel(), "gfx1201");
    let mut lines = asm.lines().map(str::trim_start);
    let meeting: Vec<&str> = lines
        .by_ref()
        .skip_while(|line| !line.starts_with("ds_store"))
        .take_while(|line| !line.starts_with("ds_load"))
        .collect();
    assert!(
        meeting.iter().any(|line| line.starts_with("s_barrier")),
        "the cube meets:\n{asm}"
    );
    assert!(
        meeting.iter().any(|line| line.starts_with("s_wait_dscnt")),
        "the store to shared memory is waited for:\n{asm}"
    );
    for global in ["s_wait_storecnt", "s_wait_loadcnt", "global_inv"] {
        assert!(
            !meeting.iter().any(|line| line.starts_with(global)),
            "{global} at a barrier on shared memory:\n{asm}"
        );
    }
}

/// A release fence before a flag is a write-back of the caches and an acquire after it an
/// invalidation, both at system scope and with no barrier.
#[test]
fn a_unit_fence_is_a_cache_operation_without_a_barrier() {
    let line_of = |asm: &str, op: &str| {
        asm.lines()
            .position(|line| line.contains(op) && line.contains("scope:SCOPE_SYS"))
            .unwrap_or_else(|| panic!("{op} at system scope:\n{asm}"))
    };
    let send = asm_of(
        fence_send_kernel(MemoryOrder::Release, SyncScope::System),
        "gfx1201",
    );
    let write_back = line_of(&send, "global_wb");
    let flag = line_of(&send, "global_store_b32");
    assert!(write_back < flag, "the flag follows the release:\n{send}");

    let poll = asm_of(
        fence_poll_kernel(MemoryOrder::Acquire, SyncScope::System),
        "gfx1201",
    );
    let load = line_of(&poll, "global_load_b32");
    let invalidate = line_of(&poll, "global_inv");
    assert!(load < invalidate, "the acquire follows the load:\n{poll}");
}

/// Each scope is LLVM's syncscope of that name, unnamed for the system, a unit's own scope emits
/// no fence, and a fence is never a barrier.
#[test]
fn a_unit_fence_lowers_to_the_syncscope_of_its_scope() {
    let table = [
        (SyncScope::Unit, None),
        (SyncScope::Plane, Some("syncscope(\"wavefront\") ")),
        (SyncScope::Cube, Some("syncscope(\"workgroup\") ")),
        (SyncScope::Device, Some("syncscope(\"agent\") ")),
        (SyncScope::System, Some("")),
    ];
    fn check(kernel: impl CubeKernel, sync: SyncScope, name: Option<&str>, order: &str) {
        let module = module_of(kernel, &GfxArch::parse("gfx1201"));
        let ir = module.ir.as_deref().expect("module_of should retain IR");
        let fenced = ir
            .lines()
            .any(|line| line.trim_start().starts_with("fence "));
        match name {
            Some(name) => assert!(
                ir.contains(&format!("fence {name}{order}")),
                "{sync:?} {order}:\n{ir}"
            ),
            None => assert!(!fenced, "{sync:?} {order}:\n{ir}"),
        }
        assert!(!ir.contains("s.barrier"), "{ir}");
    }
    for (sync, name) in table {
        check(
            fence_send_kernel(MemoryOrder::Release, sync),
            sync,
            name,
            "release",
        );
        check(
            fence_poll_kernel(MemoryOrder::Acquire, sync),
            sync,
            name,
            "acquire",
        );
        check(
            fence_send_kernel(MemoryOrder::AcqRel, sync),
            sync,
            name,
            "acq_rel",
        );
    }
}

/// A kernel without atomics promises its read-only buffers, and nothing about the ones it writes.
#[test]
fn a_kernel_without_atomics_promises_only_what_it_reads() {
    let params = entry_params(scale_kernel(AddressType::U32), "gfx1151");
    assert!(
        params[0].contains("noalias") && params[0].contains("readonly"),
        "the input:\n{params:#?}"
    );
    assert!(
        !params[1].contains("noalias"),
        "the output is written, so it is promised nothing:\n{params:#?}"
    );
}

/// An `e2m1x2` cast compiles on a part with no fp4 conversion of its own, a Strix Halo's: the
/// software codec, no fp4 conversion instruction.
#[test]
fn fp4_casts_compile_to_the_software_codec() {
    let asm = asm_of(
        crate::shared::offline_kernels::fp4_round_trip_kernel(),
        "gfx1151",
    );
    let fp4_conversion = asm
        .lines()
        .any(|line| line.trim_start().starts_with("v_cvt") && line.contains("fp4"));
    assert!(!fp4_conversion, "no fp4 conversion instruction:\n{asm}");
    assert!(
        asm.contains("v_lshr") || asm.contains("v_bfe"),
        "the codes are shifted out:\n{asm}"
    );
}

/// The assembly `kernel` compiles to for `arch`.
fn asm_of(kernel: impl CubeKernel, arch: &str) -> String {
    let arch = GfxArch::parse(arch);
    let module = module_of(kernel, &arch);
    let ir = module.ir.as_deref().expect("module_of should retain IR");
    compile_to_object(ir, &arch, Assembly::Keep)
        .unwrap()
        .1
        .unwrap()
}

/// The attributes on each parameter of the entry point `kernel` finalizes to for `arch`.
fn entry_params(kernel: impl CubeKernel, arch: &str) -> Vec<String> {
    let module = module_of(kernel, &GfxArch::parse(arch));
    let ir = module.ir.as_deref().expect("module_of should retain IR");
    let signature = ir
        .lines()
        .find(|line| line.starts_with("define"))
        .expect("the module defines its entry point");
    let open = signature.find('(').unwrap();
    let close = signature.rfind(')').unwrap();
    signature[open + 1..close]
        .split(',')
        .map(str::to_string)
        .collect()
}

/// The module the pliron compiler produces for `kernel` on `arch`.
fn module_of(kernel: impl CubeKernel, arch: &GfxArch) -> AmdGpuModule {
    let mut compiler = PlironCompiler {
        target: LlvmTarget::AmdGpu,
    };
    let options = PlironOptions {
        arch: Some(arch.clone()),
        keep_ir: true,
        ..Default::default()
    };
    match compiler.compile(kernel.define(), &options).unwrap() {
        PlironArtifact::AmdGpuCode(module) => module,
        #[allow(unreachable_patterns)]
        _ => unreachable!("the AMDGPU target produces a code object"),
    }
}

/// A read-only streaming buffer attaches `!nontemporal` to its LLVM load on AMDGPU, while a
/// non-streaming buffer beside it does not.
#[test]
fn streaming_buffer_attaches_nontemporal_load_metadata() {
    use cubecl_core::{
        compute::KernelBuilder,
        ir::{
            dialect::memory::{IndexOp, LoadOp, StoreOp},
            settings::{Dim3, ExecutionMode, KernelSettings},
            types::{VectorType, scalar::Float32Type},
        },
    };

    let mut settings =
        KernelSettings::new(Dim3::new_1d(32), ExecutionMode::Unchecked, AddressType::U32);
    settings.kernel_name = "streaming_test".to_string();
    let mut builder = KernelBuilder::new(settings);
    let f32_ty = Float32Type::get(builder.scope.ctx()).to_handle();
    let vec_ty = VectorType::get(builder.scope.ctx(), f32_ty, 4).into();
    let streamed = builder.streaming_buffer(vec_ty);
    let regular = builder.buffer(vec_ty);
    let out = builder.buffer(vec_ty);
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
        target: LlvmTarget::AmdGpu,
    };
    let options = PlironOptions {
        arch: Some(GfxArch::parse("gfx1201")),
        keep_ir: true,
        ..Default::default()
    };
    let module = match compiler
        .compile(builder.build(), &options)
        .expect("streaming kernel should compile")
    {
        PlironArtifact::AmdGpuCode(module) => module,
        #[allow(unreachable_patterns)]
        _ => unreachable!("the AMDGPU target produces a code object"),
    };
    let ir = module.ir.as_deref().expect("keep_ir should retain LLVM IR");
    assert_eq!(
        ir.matches("!nontemporal").count(),
        1,
        "only the streaming load should carry !nontemporal:\n{ir}"
    );
}
