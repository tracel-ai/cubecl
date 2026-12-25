//! What the LLVM backend declares it lowers for a device, out of what the device has.
//!
//! A GPU device report states each generation's hardware features, whichever backend compiles for
//! them. The LLVM backend runs ordinary kernels: arithmetic, memory, shared memory, the plane
//! operations, the two barriers and the matrix instructions it has register shapes for, plus the
//! copy engine's unit copies (`cp.async`), Hopper's TMA and plane group MMA and Blackwell's
//! block-scaled fp4 and fp8 MMA on NVPTX. Everything else is taken away here rather than left to
//! fail at compile time, because a consumer picks its algorithm off these properties: cubek's
//! matmul selectors ask for `mma` before they ask anything else, and an advertisement that cannot
//! be honoured is a launch that fails rather than one that falls back.
//! The CPU runtime builds its properties from what this backend lowers, so it has nothing to
//! narrow.

#[cfg(feature = "amd")]
use crate::amd::AmdMatrixCore;
use crate::{ComplexKind, DeviceProperties, ElemType, FloatKind, OpaqueType};
#[cfg(feature = "nvidia")]
use crate::{
    IntKind, UIntKind,
    nvidia::SmArch,
    types::{LdMatrixForm, StMatrixForm},
};

#[cfg(any(test, feature = "nvidia"))]
const HALF: ElemType = ElemType::Float(FloatKind::F16);
const BF16: ElemType = ElemType::Float(FloatKind::BF16);

/// The GPU target the LLVM backend declares its support for, with what its lowering depends on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuTarget {
    /// `arch` is the part's architecture.
    #[cfg(feature = "nvidia")]
    Nvptx { arch: SmArch },
    /// `matrix` is the part's matrix core, `None` on a part without one this backend lowers.
    #[cfg(feature = "amd")]
    AmdGpu { matrix: Option<AmdMatrixCore> },
}

impl GpuTarget {
    /// Narrows `props` to what the LLVM backend lowers for this target: the matrix forms it has
    /// register shapes for, and nothing that neither target lowers. It also adds what only this
    /// backend lowers, which the report behind `props` never states: Hopper's plane group MMA.
    pub fn declare_support(self, props: &mut DeviceProperties) {
        props.features.matmul.wgmma.clear();
        // The quantized MMA lowers through AMDGPU's plain one alone, so only that target offers it.
        props.features.matmul.quantized_mma.clear();
        // 32-bit byte offsets into narrow bindings lower on AMDGPU alone.
        props.features.narrow_bindings = false;
        match self {
            #[cfg(feature = "nvidia")]
            GpuTarget::Nvptx { arch } => {
                keep_nvptx_matrix_forms(props);
                keep_nvptx_scaled_forms(props);
                keep_nvptx_tma(props);
                let configs = arch.supported_wgmma_combinations();
                props.features.matmul.wgmma.extend(configs);
            }
            #[cfg(feature = "amd")]
            GpuTarget::AmdGpu { matrix } => {
                advertise_amdgpu_matrix_forms(props, matrix);
                let quantized = matrix.map(super::MatrixForm::quantized_configs);
                props.features.matmul.quantized_mma = quantized.into_iter().flatten().collect();
                props.features.matmul.scaled_mma = Default::default();
                // `copy_async` lowers to NVPTX's `cp.async` alone.
                props.features.copy_async = false;
                // A narrow binding's loads take their base from scalar registers.
                props.features.narrow_bindings = true;
                remove_tma(props);
            }
        }
        restrict_common(props);
    }
}

/// Keeps TMA where the device has it: the tiled and im2col tensor copies, the bulk groups, and
/// the cube barriers they complete on. Every barrier operation lowers to an `mbarrier`
/// instruction from Hopper, so a device without TMA keeps no barrier either. `im2colWide` is
/// Blackwell's and has no lowering.
#[cfg(feature = "nvidia")]
fn keep_nvptx_tma(props: &mut DeviceProperties) {
    use crate::features::Tma;

    if !props.features.tma.contains(Tma::Base) {
        remove_tma(props);
        return;
    }
    props.features.tma.remove(Tma::Im2colWide);
}

/// No TMA, and no `mbarrier` behind it.
fn remove_tma(props: &mut DeviceProperties) {
    props.features.tma = Default::default();
    props.features.types.opaque.remove(&OpaqueType::TensorMap);
    props.features.types.opaque.remove(&OpaqueType::Barrier);
}

/// An accumulator the half-precision matrix instructions of NVPTX write.
#[cfg(feature = "nvidia")]
fn is_half_or_single(ty: ElemType) -> bool {
    matches!(
        ty,
        ElemType::Float(FloatKind::F16) | ElemType::Float(FloatKind::F32)
    )
}

/// Whether `ty` is an FP8 element the NVPTX backend lowers in matrix instructions.
#[cfg(feature = "nvidia")]
fn is_fp8(ty: ElemType) -> bool {
    matches!(
        ty,
        ElemType::Float(FloatKind::E4M3) | ElemType::Float(FloatKind::E5M2)
    )
}

/// Keeps the matrix forms NVPTX has register shapes for.
#[cfg(feature = "nvidia")]
fn keep_nvptx_matrix_forms(props: &mut DeviceProperties) {
    // Both matrix families support f16, bf16 and TF32 operands, and the manual one FP8 too.
    // TF32 uses FP32 storage, rounded casts, and opaque i32 registers at the NVVM matrix call
    // boundary; bf16 packs two `bfloat` lanes to an i32 register and accumulates in f32; FP8
    // packs four codes to an i32 register, as the integer bytes do. Keep only the TF32
    // geometries NVVM implements.
    let byte = |ty: ElemType| {
        matches!(
            ty,
            ElemType::Int(IntKind::I8) | ElemType::UInt(UIntKind::U8)
        )
    };

    let tf32 = ElemType::Float(FloatKind::TF32);
    let f32 = ElemType::Float(FloatKind::F32);
    let matmul = &mut props.features.matmul;
    matmul.cmma.retain(|config| {
        let half =
            config.a_type == HALF && config.b_type == HALF && is_half_or_single(config.cd_type);
        let bf16 = config.a_type == BF16 && config.b_type == BF16 && config.cd_type == f32;
        let tf32 = config.a_type == tf32
            && config.b_type == tf32
            && config.cd_type == f32
            && (config.m, config.n, config.k) == (16, 16, 8);
        half || bf16 || tf32
    });
    matmul.mma.retain(|config| {
        let floats = (config.a_type == HALF || config.a_type == BF16)
            && config.b_type == config.a_type
            && config.cd_type == ElemType::Float(FloatKind::F32);
        // The four signed/unsigned pairings are four instructions over the same registers, so
        // the operands are taken independently.
        let integers = byte(config.a_type)
            && byte(config.b_type)
            && config.cd_type == ElemType::Int(IntKind::I32);
        let tf32 = config.a_type == tf32
            && config.b_type == tf32
            && config.cd_type == f32
            && config.m == 16
            && config.n == 8
            && matches!(config.k, 4 | 8);
        // The FP8 forms of `m16n8k32` into `f32`, any pairing of `e4m3` and `e5m2`, which the
        // runtime advertises from Ada on.
        let fp8 = is_fp8(config.a_type)
            && is_fp8(config.b_type)
            && config.cd_type == f32
            && (config.m, config.n, config.k) == (16, 8, 32);
        floats || integers || tf32 || fp8
    });
    // The manual `mma.sync` family, `ldmatrix` and `stmatrix` are advertised as lowered;
    // `test_cmma_manual` checks them element by element, and
    // `test_ldmatrix_forms_place_each_byte_where_ptx_says` the 8-bit transposing `ldmatrix`
    // (inline PTX, which NVVM has no intrinsic for).
    matmul
        .ldmatrix_forms
        .retain(|form| matches!(form, LdMatrixForm::M8N8B16 | LdMatrixForm::M16N16B8));
    matmul
        .stmatrix_forms
        .retain(|form| *form == StMatrixForm::M8N8B16);
}

/// Keeps the block-scaled `mma` forms NVPTX lowers into `f32`: `e2m1x2` pairs scaled two times
/// along `k` by `ue8m0` (MXFP4) or four times by `ue4m3` or `ue8m0` (NVFP4), and any pairing of
/// `e4m3` and `e5m2` (`16×8×32`) scaled once along `k` by `ue8m0` (MXFP8).
#[cfg(feature = "nvidia")]
fn keep_nvptx_scaled_forms(props: &mut DeviceProperties) {
    let pairs = ElemType::Float(FloatKind::E2M1x2);
    let ue8m0 = ElemType::Float(FloatKind::UE8M0);
    let e4m3 = ElemType::Float(FloatKind::E4M3);
    let f32 = ElemType::Float(FloatKind::F32);
    props.features.matmul.scaled_mma.retain(|config| {
        if config.cd_type != f32 {
            return false;
        }
        let fp4 = config.a_type == pairs
            && config.b_type == pairs
            && (config.m, config.n, config.k) == (16, 8, 64)
            && match config.scales_factor {
                2 => config.scales_type == ue8m0,
                4 => config.scales_type == ue8m0 || config.scales_type == e4m3,
                _ => false,
            };
        let fp8 = is_fp8(config.a_type)
            && is_fp8(config.b_type)
            && (config.m, config.n, config.k) == (16, 8, 32)
            && config.scales_factor == 1
            && config.scales_type == ue8m0;
        fp4 || fp8
    });
}

/// Advertises the matrix forms AMDGPU lowers, in place of the ones the C++ backend's rocWMMA
/// table offers: RDNA's WMMA for `f16` and `bf16` operands accumulating in their own type or `f32`,
/// 8-bit integers into `i32`, and on RDNA4 `e4m3` and `e5m2` into `f32`
/// ([`WmmaForm::configs`](super::WmmaForm::configs)), and CDNA's MFMA for `f16`
/// and `bf16` into `f32`, signed 8-bit integers into `i32`, and on CDNA4 `e4m3` and `e5m2` into
/// `f32`
/// ([`MfmaForm::configs`](super::MfmaForm::configs)). The plane operations work
/// under divergence, since they read the active lanes from `exec`, so they are left as
/// advertised.
#[cfg(feature = "amd")]
fn advertise_amdgpu_matrix_forms(props: &mut DeviceProperties, matrix: Option<AmdMatrixCore>) {
    let configs = match matrix {
        Some(AmdMatrixCore::Wmma(generation)) => super::WmmaForm::configs(generation),
        Some(AmdMatrixCore::Mfma(generation)) => super::MfmaForm::configs(generation),
        None => Default::default(),
    };
    props.hardware.min_tensor_cores_dim = (!configs.is_empty()).then_some(16);
    let matmul = &mut props.features.matmul;
    matmul.cmma = configs.iter().copied().collect();
    matmul.mma = configs.into_iter().collect();
}

/// What neither GPU target lowers.
fn restrict_common(props: &mut DeviceProperties) {
    // The cube-level matrix API.
    let matmul = &mut props.features.matmul;
    matmul.cube_mma = Default::default();
    matmul.cmma_tensor_addressing = false;
    if matmul.cmma.is_empty() && matmul.mma.is_empty() {
        props.hardware.num_tensor_cores = None;
        props.hardware.min_tensor_cores_dim = None;
    }

    // No clusters. `memcpy_async` lowers with the barriers.
    props.features.cube_cluster = false;

    // A unit's async copies complete on a barrier, and the C++ backend never advertises them
    // without one: a device left without the barrier type keeps no `copy_async`.
    if !props.features.types.opaque.contains(&OpaqueType::Barrier) {
        props.features.copy_async = false;
    }

    // `bf16` atomics have no test on any target this backend lowers for, so they are not
    // offered until one checks the read-modify-write LLVM expands them into.
    props
        .features
        .types
        .atomic
        .retain(|ty, _| ty.elem_type() != BF16);
    props
        .features
        .types
        .shared_atomic
        .retain(|ty, _| ty.elem_type() != BF16);

    // Complex arithmetic is lowered by the C++ backends, not by this one.
    props.features.types.complex.clear();
    for kind in [ComplexKind::C32, ComplexKind::C64] {
        props.features.types.elem.remove(&ElemType::Complex(kind));
    }

    // The fp6 formats are converted by the C++ backends alone: a cast from or to `e2m3` or `e3m2`
    // has no lowering here, so a device offering them would hand over kernels that fail to compile.
    for kind in [FloatKind::E2M3, FloatKind::E3M2] {
        props.features.types.elem.remove(&ElemType::Float(kind));
    }

    // Vectorized float atomics: the shared atomic lowering handles the scalar widths, and a
    // vector `atomicrmw` is not one instruction on either target.
    props
        .features
        .types
        .atomic
        .retain(|ty, _| ty.vector_size() == 1);
    props
        .features
        .types
        .shared_atomic
        .retain(|ty, _| ty.vector_size() == 1);
}

#[cfg(all(test, feature = "amd"))]
mod tests {
    use super::*;
    use crate::devices::llvm::support::offline::device_properties;
    use crate::{
        IntKind, Type,
        amd::GfxArch,
        features::{AtomicUsage, MmaConfig, TypeUsage},
    };

    /// `copy_async` has no AMDGPU lowering, so a part keeps none whatever it advertised.
    #[test]
    fn a_part_keeps_no_copy_async() {
        let mut props = advertising_every_matrix_form();
        props.features.copy_async = true;
        GpuTarget::AmdGpu {
            matrix: GfxArch::parse("gfx1201").matrix_core(),
        }
        .declare_support(&mut props);
        assert!(!props.features.copy_async);
    }

    /// A part with neither WMMA nor MFMA has no matrix lowering at all, so it must offer none.
    #[test]
    fn a_part_without_a_matrix_core_advertises_no_matrix_form() {
        for arch in ["gfx1030", "gfx908"] {
            let props = restricted_for(arch);
            assert!(props.features.matmul.cmma.is_empty(), "{arch}");
            assert!(props.features.matmul.mma.is_empty(), "{arch}");
            assert_eq!(props.hardware.num_tensor_cores, None, "{arch}");
        }
    }

    /// MI300 offers its MFMA forms, all accumulating in 32 bits: the 16-bit accumulator and the
    /// 32x32 form the C++ backend's table had are gone.
    #[test]
    fn cdna3_offers_the_mfma_forms_its_lowering_emits() {
        let props = restricted_for("gfx942");
        let f32 = ElemType::Float(FloatKind::F32);
        let i8 = ElemType::Int(IntKind::I8);
        let i32 = ElemType::Int(IntKind::I32);
        for offered in [&props.features.matmul.cmma, &props.features.matmul.mma] {
            assert!(offered.contains(&config(HALF, f32)));
            assert!(offered.contains(&config(BF16, f32)));
            assert!(offered.contains(&MmaConfig {
                k: 32,
                ..config(i8, i32)
            }));
            assert!(!offered.contains(&config(i8, i32)), "MI300 is 32 deep");
            assert!(!offered.contains(&config(HALF, HALF)));
            assert!(
                offered
                    .iter()
                    .all(|config| config.m == 16 && config.n == 16)
            );
        }
        assert_eq!(props.hardware.min_tensor_cores_dim, Some(16));
    }

    /// MI350 offers 8-bit floats to the plain MMA too, 32 deep, which MI300 reads as FNUZ and
    /// leaves to the quantized one.
    #[test]
    fn cdna4_alone_among_cdna_offers_plain_fp8() {
        let fp8 = MmaConfig {
            b_type: ElemType::Float(FloatKind::E5M2),
            k: 32,
            ..config(
                ElemType::Float(FloatKind::E4M3),
                ElemType::Float(FloatKind::F32),
            )
        };
        for (arch, offered) in [("gfx950", true), ("gfx942", false)] {
            let matmul = restricted_for(arch).features.matmul;
            assert_eq!(matmul.mma.contains(&fp8), offered, "{arch}");
            assert_eq!(matmul.cmma.contains(&fp8), offered, "{arch}");
        }
    }

    /// RDNA4 offers what its lowering emits, fp8 among it, whatever the C++ backend's table
    /// said: a form only that table had is gone, and one it lacked or garbled is there.
    #[test]
    fn rdna4_offers_the_forms_its_lowering_emits() {
        let props = restricted_for("gfx1201");
        let e4m3 = ElemType::Float(FloatKind::E4M3);
        let e5m2 = ElemType::Float(FloatKind::E5M2);
        let f32 = ElemType::Float(FloatKind::F32);
        for offered in [&props.features.matmul.cmma, &props.features.matmul.mma] {
            assert!(offered.contains(&MmaConfig {
                b_type: e5m2,
                k: 32,
                ..config(e4m3, f32)
            }));
            assert!(offered.contains(&config(
                ElemType::Int(IntKind::I8),
                ElemType::Int(IntKind::I32)
            )));
            assert!(!offered.contains(&MmaConfig {
                m: 32,
                n: 32,
                ..config(HALF, f32)
            }));
        }
        assert_eq!(props.hardware.min_tensor_cores_dim, Some(16));
    }

    /// MI300 offers the quantized MMA over its 8-bit float and integer codes; RDNA2 has no matrix
    /// core to lower it through.
    #[test]
    fn mi300_offers_quantized_fp8() {
        use cubecl_common::quant::scheme::QuantValue;
        let props = restricted_for("gfx942");
        let quantized = &props.features.matmul.quantized_mma;
        assert!(quantized.iter().any(|config| config.a == QuantValue::E4M3));
        assert!(quantized.iter().any(|config| config.a == QuantValue::Q8S));
        assert!(
            restricted_for("gfx1030")
                .features
                .matmul
                .quantized_mma
                .is_empty()
        );
    }

    /// RDNA3 has no fp8 WMMA.
    #[test]
    fn rdna3_offers_no_fp8_form() {
        let props = restricted_for("gfx1151");
        let e4m3 = ElemType::Float(FloatKind::E4M3);
        assert!(!props.features.matmul.mma.is_empty());
        assert!(
            props
                .features
                .matmul
                .mma
                .iter()
                .all(|config| config.a_type != e4m3)
        );
    }

    /// `bf16` lowers as LLVM `bfloat`, arithmetic and conversions alike; its atomics are not
    /// offered.
    #[test]
    fn bf16_is_offered_without_its_atomics() {
        let bf16 = ElemType::Float(FloatKind::BF16);
        let mut props = device_properties();
        props.register_type_usage(bf16, TypeUsage::all());
        props.register_atomic_type_usage(Type::atomic(bf16), AtomicUsage::all());
        GpuTarget::AmdGpu { matrix: None }.declare_support(&mut props);
        assert!(props.features.types.elem.contains_key(&bf16));
        assert!(
            props
                .features
                .types
                .atomic
                .keys()
                .all(|ty| ty.elem_type() != bf16)
        );
    }

    /// AMDGPU addresses a narrow binding's loads from a scalar base, so it offers narrow bindings.
    #[test]
    fn amdgpu_offers_narrow_bindings() {
        let mut props = device_properties();
        GpuTarget::AmdGpu { matrix: None }.declare_support(&mut props);
        assert!(props.features.narrow_bindings);
    }

    fn restricted_for(arch: &str) -> DeviceProperties {
        let mut props = advertising_every_matrix_form();
        let matrix = GfxArch::parse(arch).matrix_core();
        GpuTarget::AmdGpu { matrix }.declare_support(&mut props);
        props
    }

    fn config(a: ElemType, cd: ElemType) -> MmaConfig {
        MmaConfig {
            a_type: a,
            b_type: a,
            cd_type: cd,
            m: 16,
            n: 16,
            k: 16,
        }
    }

    /// What the C++ backend may hand over: forms the lowering has, and a CDNA form it does not.
    fn advertising_every_matrix_form() -> DeviceProperties {
        let mut props = device_properties();
        let f32 = ElemType::Float(FloatKind::F32);
        let forms = [
            config(HALF, f32),
            config(HALF, HALF),
            config(ElemType::Float(FloatKind::BF16), f32),
            config(ElemType::Int(IntKind::I8), ElemType::Int(IntKind::I32)),
            MmaConfig {
                m: 32,
                n: 32,
                ..config(HALF, f32)
            },
        ];
        props.features.matmul.cmma.extend(forms);
        props.features.matmul.mma.extend(forms);
        props
    }
}

#[cfg(all(test, feature = "nvidia"))]
mod nvptx_tests {
    use super::*;
    use crate::devices::llvm::support::offline::device_properties;
    use crate::features::MmaConfig;

    /// NVPTX keeps element-indexed addresses, so a property claiming otherwise is taken away.
    #[test]
    fn nvptx_offers_no_narrow_bindings() {
        let mut props = device_properties();
        props.features.narrow_bindings = true;
        GpuTarget::Nvptx {
            arch: SmArch::new(80, true),
        }
        .declare_support(&mut props);
        assert!(!props.features.narrow_bindings);
    }

    #[test]
    fn tf32_keeps_only_supported_matrix_shapes() {
        let mut props = device_properties();
        let tf32 = ElemType::Float(FloatKind::TF32);
        let f32 = ElemType::Float(FloatKind::F32);
        let config = |m, n, k| MmaConfig {
            a_type: tf32,
            b_type: tf32,
            cd_type: f32,
            m,
            n,
            k,
        };
        let forms = [
            config(16, 16, 8),
            config(16, 8, 4),
            config(16, 8, 8),
            config(16, 8, 16),
        ];
        props.features.matmul.cmma.extend(forms);
        props.features.matmul.mma.extend(forms);
        GpuTarget::Nvptx {
            arch: SmArch::new(80, true),
        }
        .declare_support(&mut props);
        assert_eq!(props.features.matmul.cmma.len(), 1);
        assert!(props.features.matmul.cmma.contains(&config(16, 16, 8)));
        assert_eq!(props.features.matmul.mma.len(), 2);
        assert!(props.features.matmul.mma.contains(&config(16, 8, 4)));
        assert!(props.features.matmul.mma.contains(&config(16, 8, 8)));
    }

    /// `bf16` operands accumulate in `f32` only: no WMMA or `mma.sync` form writes `bf16`.
    #[test]
    fn bf16_keeps_its_f32_accumulator_forms() {
        let mut props = device_properties();
        let f32 = ElemType::Float(FloatKind::F32);
        let config = |cd_type, m, n, k| MmaConfig {
            a_type: BF16,
            b_type: BF16,
            cd_type,
            m,
            n,
            k,
        };
        props.features.matmul.cmma.extend([
            config(f32, 16, 16, 16),
            config(f32, 32, 8, 16),
            config(BF16, 16, 16, 16),
        ]);
        props
            .features
            .matmul
            .mma
            .extend([config(f32, 16, 8, 16), config(BF16, 16, 8, 16)]);
        GpuTarget::Nvptx {
            arch: SmArch::new(80, true),
        }
        .declare_support(&mut props);
        assert_eq!(props.features.matmul.cmma.len(), 2);
        assert!(props.features.matmul.cmma.iter().all(|c| c.cd_type == f32));
        assert_eq!(props.features.matmul.mma.len(), 1);
        assert!(props.features.matmul.mma.contains(&config(f32, 16, 8, 16)));
    }
}

#[cfg(all(test, feature = "nvidia"))]
mod nvptx_tma_tests {
    use super::*;
    use crate::devices::llvm::support::offline::device_properties;
    use crate::features::Tma;

    fn restricted(tma: &[Tma]) -> DeviceProperties {
        let mut props = device_properties();
        props.register_opaque_type(OpaqueType::Barrier);
        if !tma.is_empty() {
            props.register_opaque_type(OpaqueType::TensorMap);
        }
        for &feature in tma {
            props.features.tma.insert(feature);
        }
        GpuTarget::Nvptx {
            arch: SmArch::new(90, true),
        }
        .declare_support(&mut props);
        props
    }

    /// Hopper keeps TMA and the barriers its loads complete on, but not Blackwell's
    /// `im2colWide`, which has no lowering.
    #[test]
    fn a_device_with_tma_keeps_it() {
        let props = restricted(&[Tma::Base, Tma::Im2colWide]);
        assert!(props.features.tma.contains(Tma::Base));
        assert!(!props.features.tma.contains(Tma::Im2colWide));
        assert!(props.features.types.opaque.contains(&OpaqueType::TensorMap));
        assert!(props.features.types.opaque.contains(&OpaqueType::Barrier));
    }

    /// NVPTX lowers `copy_async` to `cp.async`, so a device that keeps its barriers keeps the
    /// `copy_async` its C++ backend advertised.
    #[test]
    fn a_device_with_barriers_keeps_the_copy_async_it_advertises() {
        for advertised in [true, false] {
            let mut props = device_properties();
            props.register_opaque_type(OpaqueType::Barrier);
            props.register_opaque_type(OpaqueType::TensorMap);
            props.features.tma.insert(Tma::Base);
            props.features.copy_async = advertised;
            GpuTarget::Nvptx {
                arch: SmArch::new(90, true),
            }
            .declare_support(&mut props);
            assert_eq!(props.features.copy_async, advertised);
        }
    }

    /// A device without TMA keeps no barrier, so it keeps no `copy_async` either, though its C++
    /// backend advertised it from `sm_80`: the copies would have nothing to complete on.
    #[test]
    fn a_device_without_barriers_keeps_no_copy_async() {
        let mut props = device_properties();
        props.register_opaque_type(OpaqueType::Barrier);
        props.features.copy_async = true;
        GpuTarget::Nvptx {
            arch: SmArch::new(80, true),
        }
        .declare_support(&mut props);
        assert!(!props.features.copy_async);
    }

    /// Hopper alone gets plane group MMA.
    #[test]
    fn only_hopper_gets_plane_group_mma() {
        for (sm, expected) in [(80, false), (90, true), (100, false)] {
            let mut props = device_properties();
            let arch = SmArch::new(sm, true);
            GpuTarget::Nvptx { arch }.declare_support(&mut props);
            assert_eq!(!props.features.matmul.wgmma.is_empty(), expected, "sm_{sm}");
        }
    }

    /// Every barrier operation is an `mbarrier` instruction from Hopper, so an older device
    /// keeps no barrier.
    #[test]
    fn a_device_without_tma_keeps_no_barrier() {
        let props = restricted(&[]);
        assert!(props.features.tma.is_empty());
        assert!(!props.features.types.opaque.contains(&OpaqueType::Barrier));
    }

    /// A Blackwell part advertising the fp6 formats, as the C++ backend's properties do, keeps
    /// none: no cast from or to them lowers here.
    #[test]
    fn a_device_offering_fp6_keeps_none() {
        use crate::features::TypeUsage;

        let mut props = device_properties();
        for kind in [FloatKind::E2M3, FloatKind::E3M2] {
            props.register_type_usage(ElemType::Float(kind), TypeUsage::Conversion);
        }
        GpuTarget::Nvptx {
            arch: SmArch::new(120, true),
        }
        .declare_support(&mut props);
        for kind in [FloatKind::E2M3, FloatKind::E3M2] {
            assert!(
                !props
                    .features
                    .types
                    .elem
                    .contains_key(&ElemType::Float(kind)),
                "{kind:?}"
            );
        }
    }

    /// A Blackwell part keeps `mxf4nvf4` (`2x`/`4x`) and `mxf8f6f4` FP8 (`e4m3`/`e5m2`, `1x`
    /// `ue8m0`) scaled MMA forms on NVPTX, and strips FP6 and unpacked `e2m1` pairings that have no
    /// lowering.
    #[test]
    fn blackwell_keeps_fp4_and_fp8_scaled_mma_only() {
        use crate::nvidia::CudaToolkitVersion;

        let arch = SmArch::new(120, true);
        let mut props = device_properties();
        props.features.matmul.scaled_mma.extend(
            arch.supported_scaled_mma_combinations(CudaToolkitVersion::FIRST_WITH_PTX_ISA_9_1),
        );
        GpuTarget::Nvptx { arch }.declare_support(&mut props);
        let kept = &props.features.matmul.scaled_mma;
        let has = |a, b, scales, factor, k| {
            kept.iter().any(|c| {
                c.a_type == ElemType::Float(a)
                    && c.b_type == ElemType::Float(b)
                    && c.scales_type == ElemType::Float(scales)
                    && c.scales_factor == factor
                    && c.k == k
            })
        };
        const EXPECTED: &[(FloatKind, FloatKind, FloatKind, u32, u32)] = &[
            (FloatKind::E4M3, FloatKind::E4M3, FloatKind::UE8M0, 1, 32),
            (FloatKind::E4M3, FloatKind::E5M2, FloatKind::UE8M0, 1, 32),
            (FloatKind::E5M2, FloatKind::E4M3, FloatKind::UE8M0, 1, 32),
            (FloatKind::E5M2, FloatKind::E5M2, FloatKind::UE8M0, 1, 32),
            (
                FloatKind::E2M1x2,
                FloatKind::E2M1x2,
                FloatKind::UE8M0,
                2,
                64,
            ),
            (FloatKind::E2M1x2, FloatKind::E2M1x2, FloatKind::E4M3, 4, 64),
            (
                FloatKind::E2M1x2,
                FloatKind::E2M1x2,
                FloatKind::UE8M0,
                4,
                64,
            ),
        ];
        for &(a, b, scales, factor, k) in EXPECTED {
            assert!(
                has(a, b, scales, factor, k),
                "missing {a:?} x {b:?} ({scales:?} {factor}x, k={k})"
            );
        }
        assert_eq!(kept.len(), EXPECTED.len());
    }
}

#[cfg(test)]
mod offline {
    use crate::{
        DeviceIdentity, DeviceProperties, HardwareProperties, MemoryDeviceProperties, VectorSize,
        features::Features,
    };
    use alloc::string::ToString;
    use cubecl_common::profile::TimingMethod;

    /// A device with no feature or type registered, for a test to register what it narrows.
    pub(super) fn device_properties() -> DeviceProperties {
        let hardware = HardwareProperties {
            load_width: 128,
            vector_register_count: None,
            max_unit_register_count: None,
            plane_size_min: 32,
            plane_size_max: 32,
            max_bindings: 32,
            max_shared_memory_size: 65536,
            max_cube_count: (u32::MAX, u32::from(u16::MAX), u32::from(u16::MAX)),
            max_units_per_cube: 1024,
            max_cube_dim: (1024, 1024, 1024),
            num_streaming_multiprocessors: None,
            num_tensor_cores: None,
            min_tensor_cores_dim: None,
            num_cpu_cores: None,
            num_cpu_physical_cores: None,
            last_level_cache_size: None,
            max_vector_size: VectorSize::MAX,
            cube_mma_reserved_shared_memory: 0,
        };
        DeviceProperties::new(
            Features::default(),
            MemoryDeviceProperties::new(u64::MAX, 256),
            hardware,
            TimingMethod::Device,
            DeviceIdentity {
                name: "offline".to_string(),
                fingerprint: "offline".to_string(),
                physical: None,
            },
        )
    }
}
