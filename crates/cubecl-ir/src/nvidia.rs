//! What an NVIDIA compute capability is, for every backend that generates code for one.
//!
//! The CUDA runtime drives two of them, and the `-arch` a kernel is built for has to be the
//! same answer whichever one compiles it. The counterpart of [`amd`](crate::amd), kept
//! separate because the two name their devices nothing alike: AMD has a gfx string the driver
//! reports verbatim, NVIDIA a pair of integers.

use crate::{
    CoordinatePart, ElemType, ElementIndex, ElementPositions, FloatKind, IntKind, UIntKind,
    VectorSize,
    dialect::matrix::{PLANE_GROUP_M, plane_group_k},
    features::{MmaConfig, ScaledMmaConfig, WgmmaConfig, WgmmaElems},
    types::matrix::MatrixIdent,
};
use alloc::{format, string::String, vec, vec::Vec};
use itertools::Itertools;

/// The bits each register of an `mma.sync` fragment holds.
const REGISTER_BITS: usize = 32;

/// First compute capability with WMMA tensor-core instructions (Volta).
const WMMA_MINIMUM_VERSION: u32 = 70;

/// The most columns of `N` a plane group MMA takes.
const WGMMA_N_MAX: u32 = 256;

/// The CUDA toolkit version, spelled as `CUDA_VERSION` spells it: `1000 * major + 10 * minor`.
///
/// # Assumptions
///
/// The wrapped integer encodes `major` and `minor` as `1000 * major + 10 * minor`.
///
/// # Guarantees
///
/// Ordering compares toolkit versions chronologically when the encoding assumption holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct CudaToolkitVersion(pub u32);

impl CudaToolkitVersion {
    /// First CUDA toolkit version with PTX ISA 9.1 (CUDA 13.1).
    pub const FIRST_WITH_PTX_ISA_9_1: Self = Self(13010);
    pub const V12_8: Self = Self(12080);
}

/// A compute capability, as `cuDeviceGetAttribute` reports it.
///
/// Held as the packed two-digit form the CUDA tooling is written in — 8.6 is `86` — because
/// that is what `sm_86` and every threshold in the feature tables are spelled with.
///
/// # Assumptions
///
/// Compute capability versions are passed in packed two-digit form `10 * major + minor` (for
/// example `86` for 8.6 and `120` for 12.0).
///
/// # Guarantees
///
/// `target_cpu` emits `sm_<version>a` from `sm_90` upward and `sm_<version>` below; `tensor_cores`
/// reports the flag supplied to [`Self::new`] without re-deriving it from the capability version.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct SmArch {
    version: u32,
    /// Whether the die has tensor cores. Compute capability cannot say this on its own: the
    /// GTX-branded Turings report 7.5 like every other Turing and have none. Carried here so
    /// both backends read one answer rather than each deciding.
    tensor_cores: bool,
    /// Whether the architecture-specific (`a`) variant is the one to target. Blackwell and
    /// Hopper gate their tensor-core instructions behind it, and a `sm_90` kernel cannot
    /// reach them.
    arch_specific: bool,
}

impl SmArch {
    /// A Hopper part with its tensor cores, the one architecture with plane group MMA.
    pub const HOPPER: Self = Self {
        version: 90,
        tensor_cores: true,
        arch_specific: true,
    };

    /// The architecture the runtime probed, with `tensor_cores` as it decided.
    pub fn new(version: u32, tensor_cores: bool) -> Self {
        Self {
            version,
            tensor_cores,
            // The same threshold the C++ backend's `--gpu-architecture` uses.
            arch_specific: version >= 90,
        }
    }

    /// Whether the die has tensor cores, decided by marketing name where compute capability alone
    /// cannot tell: TU116 and TU117 report 7.5 like every other Turing and have none.
    ///
    /// # Guarantees
    ///
    /// Returns `false` below compute capability 7.0, `false` at 7.5 when `name` contains `"GTX"`
    /// or has the model of a TU117 card sold without that brand as one of its words (both
    /// case-insensitively), and `true` otherwise.
    pub fn has_tensor_cores(version: u32, name: &str) -> bool {
        has_tensor_cores(version, name)
    }

    /// The packed two-digit capability: 8.6 is `86`.
    pub fn version(&self) -> u32 {
        self.version
    }

    /// Whether the die has tensor cores at all.
    pub fn tensor_cores(&self) -> bool {
        self.tensor_cores
    }

    /// The `-mcpu` the NVPTX target machine takes, and the `.target` directive the emitted
    /// PTX carries — `sm_86`, or `sm_90a` where the architecture-specific variant exists.
    pub fn target_cpu(&self) -> String {
        if self.arch_specific {
            format!("sm_{}a", self.version)
        } else {
            format!("sm_{}", self.version)
        }
    }

    /// A warp is 32 lanes on every CUDA device there has ever been, which is why this is a
    /// constant here where the AMD side has to consult a table.
    pub fn plane_dim(&self) -> u32 {
        32
    }

    /// Whether the part has `dp4a`, the dot product of four packed bytes, which the PTX ISA gives
    /// to `sm_61` on.
    pub fn has_dp4a(&self) -> bool {
        self.version >= 61
    }

    /// Whether the part converts FP4 and FP6 itself. They are explicitly not marked as forward
    /// compatible, only compatible within a major version, so each new major is added by hand.
    pub fn converts_fp4(&self) -> bool {
        matches!(self.version / 10, 10..=12)
    }

    /// Where the elements a lane holds of operand `ident`, of `elem`, lie in it, in the manual
    /// `mma.sync` matrix API.
    ///
    /// NVIDIA documents that mapping, and every backend generating `mma.sync` has to agree with it
    /// exactly -- a kernel that indexes its own fragment differently from the way the instruction
    /// reads it computes a wrong answer rather than failing -- so it is written once here.
    ///
    /// Derived from the PTX shape documentation:
    /// <https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-for-mma>
    pub fn element_positions(ident: MatrixIdent, elem: ElemType) -> ElementPositions {
        let register = REGISTER_BITS / (elem.size() * 8 / elem.packing_factor());
        let (lane, nth) = (
            CoordinatePart::of(ElementIndex::Lane),
            CoordinatePart::of(ElementIndex::Nth),
        );
        // The lanes come in groups of four, and their registers in pairs.
        let group = lane.in_runs_of(4);
        let lane_of_group = lane.counted_over(4);
        let of_register = nth.counted_over(register);
        let of_pair = |part: CoordinatePart| part.counted_over(2);
        match ident {
            MatrixIdent::A => ElementPositions {
                row: vec![group, of_pair(nth.in_runs_of(register)).spaced_by(8)],
                col: vec![
                    lane_of_group.spaced_by(register),
                    of_register,
                    of_pair(nth.in_runs_of(2 * register)).spaced_by(4 * register),
                ],
            },
            MatrixIdent::B => ElementPositions {
                row: vec![
                    lane_of_group.spaced_by(register),
                    of_register,
                    nth.in_runs_of(register).spaced_by(4 * register),
                ],
                col: vec![group],
            },
            MatrixIdent::Accumulator => ElementPositions {
                row: vec![group, of_pair(nth.in_runs_of(2)).spaced_by(8)],
                col: vec![lane_of_group.spaced_by(2), of_pair(nth)],
            },
        }
    }

    /// The consecutive elements of operand `ident`, of `elem`, a lane holds in one register of
    /// `mma.sync`: as many of A's and B's as a register packs, two of the accumulator's.
    pub fn contiguous_elements(ident: MatrixIdent, elem: ElemType) -> VectorSize {
        match ident {
            MatrixIdent::A | MatrixIdent::B => REGISTER_BITS / (elem.size() * 8),
            MatrixIdent::Accumulator => 2,
        }
    }

    /// Cooperative matrix-multiply (WMMA) configurations supported by this architecture.
    ///
    /// # Guarantees
    ///
    /// Returns an empty list without tensor cores or below `sm_70`; offers FP16, `i8`, and `u8`
    /// shapes from `sm_70` upward and adds `bf16` and `tf32` shapes from `sm_80` upward.
    pub fn supported_cmma_combinations(&self) -> Vec<MmaConfig> {
        supported_cmma_combinations(self.version, self.tensor_cores)
    }

    /// Manual `mma.sync` configurations supported by this architecture.
    ///
    /// # Guarantees
    ///
    /// Returns an empty list without tensor cores or below `sm_75`; offers Turing `16x8x8` FP16
    /// from `sm_75`, Ampere shapes from `sm_80`, FP8 `16x8x32` pairs from `sm_89`, and FP6/FP4
    /// `16x8x32` pairs only in the `sm_120` family (`120..130`).
    pub fn supported_mma_combinations(&self) -> Vec<MmaConfig> {
        supported_mma_combinations(self.version, self.tensor_cores)
    }

    /// The plane group MMA forms this architecture has: Hopper's alone, since Blackwell replaced
    /// them with `tcgen05`.
    pub fn supported_wgmma_combinations(&self) -> Vec<WgmmaConfig> {
        supported_wgmma_combinations(self.version)
    }

    /// Block-scaled manual MMA configurations supported by this architecture and CUDA `toolkit`.
    ///
    /// # Guarantees
    ///
    /// Returns an empty list without tensor cores or outside the `sm_120` family (`120..130`);
    /// includes `scale_vec::4X` with `UE8M0` scales only when
    /// `toolkit >= CudaToolkitVersion::FIRST_WITH_PTX_ISA_9_1`.
    pub fn supported_scaled_mma_combinations(
        &self,
        toolkit: CudaToolkitVersion,
    ) -> Vec<ScaledMmaConfig> {
        supported_scaled_mma_combinations(self.version, self.tensor_cores, toolkit)
    }
}

const WMMA_SHAPES: [(u32, u32, u32); 3] = [(16, 16, 16), (32, 8, 16), (8, 32, 16)];
const FP8_TYPES: [FloatKind; 2] = [FloatKind::E4M3, FloatKind::E5M2];
const FP6_FP4_TYPES: [FloatKind; 3] = [FloatKind::E3M2, FloatKind::E2M3, FloatKind::E2M1];
/// Matched as whole words, so that a `T4` or a `T10` is not taken for one of them.
const UNBRANDED_TU117_MODELS: [&str; 9] = [
    "T400", "T500", "T550", "T600", "T1000", "T1200", "T2000", "MX450", "MX550",
];

fn has_tensor_cores(version: u32, name: &str) -> bool {
    match version {
        // Tensor cores arrive with Volta.
        ..WMMA_MINIMUM_VERSION => false,
        // TU116 and TU117 are the only later dies without them.
        75 => !is_tu11x(name),
        _ => true,
    }
}

fn is_tu11x(name: &str) -> bool {
    let name = name.to_uppercase();
    name.contains("GTX")
        || name
            .split_whitespace()
            .any(|word| UNBRANDED_TU117_MODELS.contains(&word))
}

fn supported_cmma_combinations(version: u32, tensor_cores: bool) -> Vec<MmaConfig> {
    if !tensor_cores || version < WMMA_MINIMUM_VERSION {
        return Vec::new();
    }
    let mut result = volta_cmma_combinations();
    // `bf16` and TF32 WMMA arrive with Ampere.
    if version >= 80 {
        result.extend(ampere_cmma_combinations());
    }
    result
}

fn volta_cmma_combinations() -> Vec<MmaConfig> {
    let types = [
        (
            ElemType::Float(FloatKind::F16),
            ElemType::Float(FloatKind::F16),
            ElemType::Float(FloatKind::F16),
        ),
        (
            ElemType::Float(FloatKind::F16),
            ElemType::Float(FloatKind::F16),
            ElemType::Float(FloatKind::F32),
        ),
        (
            ElemType::Int(IntKind::I8),
            ElemType::Int(IntKind::I8),
            ElemType::Int(IntKind::I32),
        ),
        (
            ElemType::UInt(UIntKind::U8),
            ElemType::UInt(UIntKind::U8),
            ElemType::Int(IntKind::I32),
        ),
    ];
    types
        .into_iter()
        .cartesian_product(WMMA_SHAPES)
        .map(|((a, b, c), (m, n, k))| MmaConfig {
            a_type: a,
            b_type: b,
            cd_type: c,
            m,
            n,
            k,
        })
        .collect()
}

fn ampere_cmma_combinations() -> Vec<MmaConfig> {
    WMMA_SHAPES
        .into_iter()
        .map(|(m, n, k)| MmaConfig {
            a_type: ElemType::Float(FloatKind::BF16),
            b_type: ElemType::Float(FloatKind::BF16),
            cd_type: ElemType::Float(FloatKind::F32),
            m,
            n,
            k,
        })
        .chain(core::iter::once(MmaConfig {
            a_type: ElemType::Float(FloatKind::TF32),
            b_type: ElemType::Float(FloatKind::TF32),
            cd_type: ElemType::Float(FloatKind::F32),
            m: 16,
            n: 16,
            k: 8,
        }))
        .collect()
}

fn supported_mma_combinations(version: u32, tensor_cores: bool) -> Vec<MmaConfig> {
    if !tensor_cores {
        return Vec::new();
    }
    let mut result = Vec::new();
    result.extend(ampere_mma_combinations(version));
    result.extend(fp8_mma_combinations(version));
    result.extend(sm120_fp6_fp4_mma_combinations(version));
    result.extend(half_depth_f16_mma_combinations(version));
    result.extend(half_depth_bf16_mma_combinations(version));
    result
}

fn ampere_mma_combinations(version: u32) -> Vec<MmaConfig> {
    if version < 80 {
        return Vec::new();
    }
    vec![
        MmaConfig {
            a_type: ElemType::Float(FloatKind::F16),
            b_type: ElemType::Float(FloatKind::F16),
            cd_type: ElemType::Float(FloatKind::F32),
            m: 16,
            n: 8,
            k: 16,
        },
        MmaConfig {
            a_type: ElemType::Float(FloatKind::BF16),
            b_type: ElemType::Float(FloatKind::BF16),
            cd_type: ElemType::Float(FloatKind::F32),
            m: 16,
            n: 8,
            k: 16,
        },
        MmaConfig {
            a_type: ElemType::Float(FloatKind::TF32),
            b_type: ElemType::Float(FloatKind::TF32),
            cd_type: ElemType::Float(FloatKind::F32),
            m: 16,
            n: 8,
            k: 8,
        },
        MmaConfig {
            a_type: ElemType::Int(IntKind::I8),
            b_type: ElemType::Int(IntKind::I8),
            cd_type: ElemType::Int(IntKind::I32),
            m: 16,
            n: 8,
            k: 32,
        },
        MmaConfig {
            a_type: ElemType::UInt(UIntKind::U8),
            b_type: ElemType::UInt(UIntKind::U8),
            cd_type: ElemType::Int(IntKind::I32),
            m: 16,
            n: 8,
            k: 32,
        },
        MmaConfig {
            a_type: ElemType::Int(IntKind::I8),
            b_type: ElemType::UInt(UIntKind::U8),
            cd_type: ElemType::Int(IntKind::I32),
            m: 16,
            n: 8,
            k: 32,
        },
        MmaConfig {
            a_type: ElemType::UInt(UIntKind::U8),
            b_type: ElemType::Int(IntKind::I8),
            cd_type: ElemType::Int(IntKind::I32),
            m: 16,
            n: 8,
            k: 32,
        },
    ]
}

fn fp8_mma_combinations(version: u32) -> Vec<MmaConfig> {
    if version < 89 {
        return Vec::new();
    }
    FP8_TYPES
        .iter()
        .cartesian_product(FP8_TYPES.iter())
        .map(|(&a_type, &b_type)| minifloat_mma_m16n8k32_accumulating_in_f32(a_type, b_type))
        .collect()
}

// sm_120f: ptxas refuses an FP6 or FP4 operand of `mma.sync` outside the sm_120 family,
// sm_100a included.
fn sm120_fp6_fp4_mma_combinations(version: u32) -> Vec<MmaConfig> {
    if !(120..130).contains(&version) {
        return Vec::new();
    }
    let f8f6f4_types = FP8_TYPES.iter().chain(FP6_FP4_TYPES.iter());
    f8f6f4_types
        .clone()
        .cartesian_product(f8f6f4_types)
        .filter(|(a_type, b_type)| FP6_FP4_TYPES.contains(a_type) || FP6_FP4_TYPES.contains(b_type))
        .map(|(&a_type, &b_type)| minifloat_mma_m16n8k32_accumulating_in_f32(a_type, b_type))
        .collect()
}

// Turing on, not Volta: ptxas refuses `.m16n8k8` below sm_75, and sm_70 has `m8n8k4` alone.
fn half_depth_f16_mma_combinations(version: u32) -> Option<MmaConfig> {
    if version < 75 {
        return None;
    }
    Some(MmaConfig {
        a_type: ElemType::Float(FloatKind::F16),
        b_type: ElemType::Float(FloatKind::F16),
        cd_type: ElemType::Float(FloatKind::F32),
        m: 16,
        n: 8,
        k: 8,
    })
}

fn half_depth_bf16_mma_combinations(version: u32) -> Option<MmaConfig> {
    if version < 80 {
        return None;
    }
    Some(MmaConfig {
        a_type: ElemType::Float(FloatKind::BF16),
        b_type: ElemType::Float(FloatKind::BF16),
        cd_type: ElemType::Float(FloatKind::F32),
        m: 16,
        n: 8,
        k: 8,
    })
}

fn supported_wgmma_combinations(version: u32) -> Vec<WgmmaConfig> {
    if version != SmArch::HOPPER.version {
        return Vec::new();
    }
    let f16 = ElemType::Float(FloatKind::F16);
    let bf16 = ElemType::Float(FloatKind::BF16);
    let tf32 = ElemType::Float(FloatKind::TF32);
    let f32 = ElemType::Float(FloatKind::F32);
    let e4m3 = ElemType::Float(FloatKind::E4M3);
    let e5m2 = ElemType::Float(FloatKind::E5M2);
    let s8 = ElemType::Int(IntKind::I8);
    let u8 = ElemType::UInt(UIntKind::U8);
    let s32 = ElemType::Int(IntKind::I32);

    // Every form reads 32 bytes of K, and takes any `n` that is a multiple of 8.
    let config = |a: ElemType, b, cd| WgmmaConfig {
        elems: WgmmaElems { a, b, cd },
        m: PLANE_GROUP_M as u32,
        n_granularity: 8,
        n_max: WGMMA_N_MAX,
        k: plane_group_k(a.size()) as u32,
    };

    let mut configs = vec![
        config(f16, f16, f16),
        config(f16, f16, f32),
        config(bf16, bf16, f32),
        config(tf32, tf32, f32),
    ];
    for a in [e4m3, e5m2] {
        for b in [e4m3, e5m2] {
            configs.push(config(a, b, f16));
            configs.push(config(a, b, f32));
        }
    }
    // Integer forms also take n = 8 and 24, but every other size is a multiple of 16.
    for a in [s8, u8] {
        for b in [s8, u8] {
            configs.push(WgmmaConfig {
                n_granularity: 16,
                ..config(a, b, s32)
            });
        }
    }
    configs
}

fn supported_scaled_mma_combinations(
    version: u32,
    tensor_cores: bool,
    toolkit: CudaToolkitVersion,
) -> Vec<ScaledMmaConfig> {
    // sm_120f
    if !tensor_cores || !(120..130).contains(&version) {
        return Vec::new();
    }
    let mut result = sm120_base_scaled_mma_combinations();
    // ptxas refuses `scale_vec::4X` with `ue8m0` scales below PTX ISA 9.1.
    if toolkit >= CudaToolkitVersion::FIRST_WITH_PTX_ISA_9_1 {
        result.push(ue8m0_4x_scaled_mma_config());
    }
    result
}

fn sm120_base_scaled_mma_combinations() -> Vec<ScaledMmaConfig> {
    let f8f6f4_types = [
        FloatKind::E4M3,
        FloatKind::E5M2,
        FloatKind::E3M2,
        FloatKind::E2M3,
        FloatKind::E2M1,
    ];
    f8f6f4_types
        .iter()
        .flat_map(|t1| f8f6f4_types.iter().map(move |t2| (*t1, *t2)))
        .map(|(t1, t2)| ScaledMmaConfig {
            a_type: ElemType::Float(t1),
            b_type: ElemType::Float(t2),
            cd_type: ElemType::Float(FloatKind::F32),
            scales_type: ElemType::Float(FloatKind::UE8M0),
            m: 16,
            n: 8,
            k: 32,
            scales_factor: 1,
        })
        .chain([
            ScaledMmaConfig {
                a_type: ElemType::Float(FloatKind::E2M1x2),
                b_type: ElemType::Float(FloatKind::E2M1x2),
                cd_type: ElemType::Float(FloatKind::F32),
                scales_type: ElemType::Float(FloatKind::UE8M0),
                m: 16,
                n: 8,
                k: 64,
                scales_factor: 2,
            },
            // Sign of scales is ignored
            ScaledMmaConfig {
                a_type: ElemType::Float(FloatKind::E2M1x2),
                b_type: ElemType::Float(FloatKind::E2M1x2),
                cd_type: ElemType::Float(FloatKind::F32),
                scales_type: ElemType::Float(FloatKind::E4M3),
                m: 16,
                n: 8,
                k: 64,
                scales_factor: 4,
            },
        ])
        .collect()
}

fn ue8m0_4x_scaled_mma_config() -> ScaledMmaConfig {
    ScaledMmaConfig {
        a_type: ElemType::Float(FloatKind::E2M1x2),
        b_type: ElemType::Float(FloatKind::E2M1x2),
        cd_type: ElemType::Float(FloatKind::F32),
        scales_type: ElemType::Float(FloatKind::UE8M0),
        m: 16,
        n: 8,
        k: 64,
        scales_factor: 4,
    }
}

fn minifloat_mma_m16n8k32_accumulating_in_f32(a_type: FloatKind, b_type: FloatKind) -> MmaConfig {
    MmaConfig {
        a_type: ElemType::Float(a_type),
        b_type: ElemType::Float(b_type),
        cd_type: ElemType::Float(FloatKind::F32),
        m: 16,
        n: 8,
        k: 32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FloatKind, types::matrix::MatrixShape};
    use alloc::string::ToString;

    /// Every cell of an operand is held once, whatever its elements' width.
    #[test]
    fn the_lanes_of_a_plane_hold_an_operand_together() {
        const LANES: usize = 32;
        for (elem, shape) in [
            (FloatKind::F32, (16, 8, 8)),
            (FloatKind::F16, (16, 8, 16)),
            (FloatKind::E4M3, (16, 8, 32)),
        ] {
            let shape = MatrixShape::from(shape);
            for ident in [MatrixIdent::A, MatrixIdent::B, MatrixIdent::Accumulator] {
                let cells = shape.num_elems(ident);
                let held = SmArch::element_positions(ident, ElemType::Float(elem)).held_cells(
                    (shape, ident),
                    LANES,
                    cells / LANES,
                );
                assert_eq!(held, vec![1; cells], "{elem:?} {ident}");
            }
        }
    }

    /// Hopper and Blackwell need the `a` suffix to reach their tensor-core instructions;
    /// everything before it must not carry one, since `sm_86a` is not a target that exists.
    #[test]
    fn only_hopper_and_later_ask_for_the_architecture_specific_variant() {
        assert_eq!(SmArch::new(86, true).target_cpu(), "sm_86".to_string());
        assert_eq!(SmArch::new(89, true).target_cpu(), "sm_89".to_string());
        assert_eq!(SmArch::new(90, true).target_cpu(), "sm_90a".to_string());
        assert_eq!(SmArch::new(120, true).target_cpu(), "sm_120a".to_string());
    }

    /// The tensor-core answer is the runtime's, not the version's: two dies reporting 7.5
    /// differ on it, and a backend that re-derived it from the version would disagree with
    /// the features the runtime advertised.
    #[test]
    fn the_tensor_core_answer_is_carried_not_rederived() {
        assert!(!SmArch::new(75, false).tensor_cores());
        assert!(SmArch::new(75, true).tensor_cores());
    }

    #[test]
    fn turing_without_tensor_cores_is_told_apart_from_turing_with_them() {
        assert!(!SmArch::has_tensor_cores(
            75,
            "NVIDIA GeForce GTX 1660 SUPER"
        ));
        assert!(!SmArch::has_tensor_cores(75, "nvidia geforce gtx 1650"));
        assert!(SmArch::has_tensor_cores(75, "NVIDIA GeForce RTX 2060"));
    }

    #[test]
    fn a_model_is_matched_as_a_whole_word() {
        assert!(!SmArch::has_tensor_cores(75, "Quadro T1000"));
        assert!(SmArch::has_tensor_cores(75, "Tesla T10"));
    }

    #[test]
    fn the_gtx_exception_applies_only_to_turing() {
        assert!(SmArch::has_tensor_cores(80, "NVIDIA A100-GTX-ish"));
        assert!(SmArch::has_tensor_cores(75, "Tesla T4"));
    }

    #[test]
    fn nothing_before_volta_has_tensor_cores() {
        assert!(!SmArch::has_tensor_cores(61, "NVIDIA GeForce GTX 1080"));
        assert!(!SmArch::has_tensor_cores(52, "NVIDIA GeForce GTX 980"));
        assert!(SmArch::has_tensor_cores(70, "Tesla V100-SXM2"));
    }

    #[test]
    fn an_unnamed_turing_device_keeps_what_its_version_says() {
        assert!(SmArch::has_tensor_cores(75, "unknown CUDA device"));
    }

    #[test]
    fn cmma_requires_volta_and_tensor_cores() {
        assert!(
            SmArch::new(61, true)
                .supported_cmma_combinations()
                .is_empty()
        );
        assert!(
            SmArch::new(75, false)
                .supported_cmma_combinations()
                .is_empty()
        );
        assert!(
            !SmArch::new(70, true)
                .supported_cmma_combinations()
                .is_empty()
        );
    }

    #[test]
    fn cmma_adds_bf16_and_tf32_at_ampere() {
        let volta = SmArch::new(70, true).supported_cmma_combinations();
        assert!(
            !volta
                .iter()
                .any(|c| c.a_type == ElemType::Float(FloatKind::BF16))
        );
        assert!(
            !volta
                .iter()
                .any(|c| c.a_type == ElemType::Float(FloatKind::TF32))
        );

        let ampere = SmArch::new(80, true).supported_cmma_combinations();
        assert!(
            ampere
                .iter()
                .any(|c| c.a_type == ElemType::Float(FloatKind::BF16))
        );
        assert!(
            ampere
                .iter()
                .any(|c| c.a_type == ElemType::Float(FloatKind::TF32))
        );
    }

    fn mma_shapes(version: u32) -> Vec<(u32, u32, u32)> {
        SmArch::new(version, true)
            .supported_mma_combinations()
            .into_iter()
            .map(|config| (config.m, config.n, config.k))
            .collect()
    }

    fn minifloat_mma_pairs(version: u32) -> Vec<(FloatKind, FloatKind)> {
        let is_minifloat = |ty: ElemType| match ty {
            ElemType::Float(kind) => FP8_TYPES.contains(&kind) || FP6_FP4_TYPES.contains(&kind),
            _ => false,
        };
        SmArch::new(version, true)
            .supported_mma_combinations()
            .into_iter()
            .filter(|config| is_minifloat(config.a_type) || is_minifloat(config.b_type))
            .map(|config| match (config.a_type, config.b_type) {
                (ElemType::Float(a_kind), ElemType::Float(b_kind)) => (a_kind, b_kind),
                pair => panic!("a minifloat MMA pairs two floats, got {pair:?}"),
            })
            .collect()
    }

    #[test]
    fn a_turing_die_without_tensor_cores_offers_no_mma() {
        let gtx = SmArch::new(
            75,
            SmArch::has_tensor_cores(75, "NVIDIA GeForce GTX 1660 SUPER"),
        );
        let rtx = SmArch::new(75, SmArch::has_tensor_cores(75, "NVIDIA GeForce RTX 2060"));
        assert!(gtx.supported_mma_combinations().is_empty());
        assert!(!rtx.supported_mma_combinations().is_empty());
    }

    #[test]
    fn volta_is_offered_no_mma_shape() {
        assert!(mma_shapes(70).is_empty());
    }

    #[test]
    fn turing_keeps_its_one_mma_shape() {
        assert_eq!(mma_shapes(75), vec![(16, 8, 8)]);
    }

    #[test]
    fn ampere_expands_mma_and_keeps_the_half_depth_shape() {
        assert!(mma_shapes(80).len() > mma_shapes(75).len());
        assert!(mma_shapes(80).contains(&(16, 8, 8)));
        assert!(mma_shapes(120).contains(&(16, 8, 8)));
    }

    #[test]
    fn every_fp8_mma_pair_is_offered_from_sm_89_on() {
        for version in [89, 90, 100, 103, 110, 120, 121] {
            let offered = minifloat_mma_pairs(version);
            for pair in FP8_TYPES.into_iter().cartesian_product(FP8_TYPES) {
                assert!(
                    offered.contains(&pair),
                    "sm_{version} does not offer {pair:?}"
                );
            }
        }
    }

    #[test]
    fn no_fp8_mma_pair_is_offered_below_sm_89() {
        for version in [75, 80, 86] {
            assert_eq!(minifloat_mma_pairs(version), vec![], "sm_{version}");
        }
    }

    #[test]
    fn fp6_and_fp4_mma_pairs_are_offered_only_in_the_sm_120_family() {
        for version in [89, 90, 100, 103, 110, 130] {
            for (a_kind, b_kind) in minifloat_mma_pairs(version) {
                assert!(
                    FP8_TYPES.contains(&a_kind) && FP8_TYPES.contains(&b_kind),
                    "sm_{version} offers {a_kind:?} x {b_kind:?}"
                );
            }
        }
        let sm120 = minifloat_mma_pairs(120);
        assert!(sm120.contains(&(FloatKind::E2M1, FloatKind::E2M1)));
        assert!(sm120.contains(&(FloatKind::E4M3, FloatKind::E2M3)));
    }

    #[test]
    fn scaled_mma_requires_tensor_cores_and_sm_120_family() {
        let toolkit = CudaToolkitVersion::FIRST_WITH_PTX_ISA_9_1;
        assert!(
            SmArch::new(120, false)
                .supported_scaled_mma_combinations(toolkit)
                .is_empty()
        );
        for version in [89, 90, 100, 110, 130] {
            assert!(
                SmArch::new(version, true)
                    .supported_scaled_mma_combinations(toolkit)
                    .is_empty(),
                "sm_{version}"
            );
        }
    }

    #[test]
    fn scaled_mma_gates_ue8m0_4x_on_ptx_isa_9_1_toolkit() {
        let arch = SmArch::new(120, true);
        let ue8m0_4x = ue8m0_4x_scaled_mma_config();

        let older = arch.supported_scaled_mma_combinations(CudaToolkitVersion(
            CudaToolkitVersion::FIRST_WITH_PTX_ISA_9_1.0 - 10,
        ));
        assert!(!older.is_empty());
        assert!(!older.contains(&ue8m0_4x));

        let newer =
            arch.supported_scaled_mma_combinations(CudaToolkitVersion::FIRST_WITH_PTX_ISA_9_1);
        assert_eq!(newer.len(), older.len() + 1);
        assert!(newer.contains(&ue8m0_4x));
    }
}
