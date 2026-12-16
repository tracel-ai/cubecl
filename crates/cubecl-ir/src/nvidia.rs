//! What an NVIDIA compute capability is, for every backend that generates code for one.
//!
//! The CUDA runtime drives two of them, and the `-arch` a kernel is built for has to be the
//! same answer whichever one compiles it. The counterpart of [`amd`](crate::amd), kept
//! separate because the two name their devices nothing alike: AMD has a gfx string the driver
//! reports verbatim, NVIDIA a pair of integers.

use crate::{
    CoordinatePart, ElemType, ElementIndex, ElementPositions, FloatKind, IntKind, UIntKind,
    VectorSize,
    features::{MmaConfig, ScaledMmaConfig},
    types::matrix::MatrixIdent,
};
use alloc::{format, string::String, vec, vec::Vec};
use itertools::Itertools;

/// The bits each register of an `mma.sync` fragment holds.
const REGISTER_BITS: usize = 32;

/// First compute capability with WMMA tensor-core instructions (Volta).
const WMMA_MINIMUM_VERSION: u32 = 70;

/// First CUDA toolkit version (`1000 * major + 10 * minor`) with PTX ISA 9.1.
pub const FIRST_CUDA_TOOLKIT_WITH_PTX_ISA_9_1: u32 = 13010;

/// A compute capability, as `cuDeviceGetAttribute` reports it.
///
/// Held as the packed two-digit form the CUDA tooling is written in — 8.6 is `86` — because
/// that is what `sm_86` and every threshold in the feature tables are spelled with.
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
    /// cannot tell: GTX-branded Turings report 7.5 like every other Turing and have none.
    pub fn has_tensor_cores(version: u32, name: &str) -> bool {
        match version {
            // Tensor cores arrive with Volta.
            ..70 => false,
            // The GTX-branded Turings are the only later dies without them.
            75 => !name.to_uppercase().contains("GTX"),
            _ => true,
        }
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
    pub fn supported_cmma_combinations(&self) -> Vec<MmaConfig> {
        let mut result = Vec::new();
        if self.version >= WMMA_MINIMUM_VERSION && self.tensor_cores {
            let tdims = [(16, 16, 16), (32, 8, 16), (8, 32, 16)];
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
            result.extend(types.into_iter().cartesian_product(tdims).map(
                |((a, b, c), (m, n, k))| MmaConfig {
                    a_type: a,
                    b_type: b,
                    cd_type: c,
                    m,
                    n,
                    k,
                },
            ));
            // `bf16` and TF32 WMMA arrive with Ampere.
            if self.version >= 80 {
                result.extend(tdims.iter().map(|&(m, n, k)| MmaConfig {
                    a_type: ElemType::Float(FloatKind::BF16),
                    b_type: ElemType::Float(FloatKind::BF16),
                    cd_type: ElemType::Float(FloatKind::F32),
                    m,
                    n,
                    k,
                }));
                result.push(MmaConfig {
                    a_type: ElemType::Float(FloatKind::TF32),
                    b_type: ElemType::Float(FloatKind::TF32),
                    cd_type: ElemType::Float(FloatKind::F32),
                    m: 16,
                    n: 16,
                    k: 8,
                });
            }
        }
        result
    }

    /// Manual `mma.sync` configurations supported by this architecture.
    pub fn supported_mma_combinations(&self) -> Vec<MmaConfig> {
        if !self.tensor_cores {
            return Vec::new();
        }
        let mut result = Vec::new();
        if self.version >= 80 {
            result.extend([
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
            ]);
        }
        let fp8_types = [FloatKind::E4M3, FloatKind::E5M2];
        let fp6_fp4_types = [FloatKind::E3M2, FloatKind::E2M3, FloatKind::E2M1];
        if self.version >= 89 {
            let fp8_pairs = fp8_types.iter().cartesian_product(fp8_types.iter());
            result.extend(fp8_pairs.map(|(&a_type, &b_type)| {
                minifloat_mma_m16n8k32_accumulating_in_f32(a_type, b_type)
            }));
        }
        // sm_120f: ptxas refuses an FP6 or FP4 operand of `mma.sync` outside the sm_120 family,
        // sm_100a included.
        if (120..130).contains(&self.version) {
            let f8f6f4_types = fp8_types.iter().chain(fp6_fp4_types.iter());
            let pairs_with_an_fp6_or_fp4_operand = f8f6f4_types
                .clone()
                .cartesian_product(f8f6f4_types)
                .filter(|(a_type, b_type)| {
                    fp6_fp4_types.contains(a_type) || fp6_fp4_types.contains(b_type)
                });
            result.extend(pairs_with_an_fp6_or_fp4_operand.map(|(&a_type, &b_type)| {
                minifloat_mma_m16n8k32_accumulating_in_f32(a_type, b_type)
            }));
        }
        // Turing on, not Volta: ptxas refuses `.m16n8k8` below sm_75, and sm_70 has
        // `m8n8k4` alone.
        if self.version >= 75 {
            result.push(MmaConfig {
                a_type: ElemType::Float(FloatKind::F16),
                b_type: ElemType::Float(FloatKind::F16),
                cd_type: ElemType::Float(FloatKind::F32),
                m: 16,
                n: 8,
                k: 8,
            });
        }
        if self.version >= 80 {
            result.push(MmaConfig {
                a_type: ElemType::Float(FloatKind::BF16),
                b_type: ElemType::Float(FloatKind::BF16),
                cd_type: ElemType::Float(FloatKind::F32),
                m: 16,
                n: 8,
                k: 8,
            });
        }
        result
    }

    /// Block-scaled manual MMA configurations supported by this architecture and CUDA toolkit
    /// version (`1000 * major + 10 * minor`).
    pub fn supported_scaled_mma_combinations(&self, cuda_version: u32) -> Vec<ScaledMmaConfig> {
        if !self.tensor_cores {
            return Vec::new();
        }
        let mut result = Vec::new();
        // sm_120f
        if (120..130).contains(&self.version) {
            let f8f6f4_types = [
                FloatKind::E4M3,
                FloatKind::E5M2,
                FloatKind::E3M2,
                FloatKind::E2M3,
                FloatKind::E2M1,
            ];
            let combinations = f8f6f4_types
                .iter()
                .flat_map(|t1| f8f6f4_types.iter().map(move |t2| (*t1, *t2)));

            result.extend(combinations.map(|(t1, t2)| ScaledMmaConfig {
                a_type: ElemType::Float(t1),
                b_type: ElemType::Float(t2),
                cd_type: ElemType::Float(FloatKind::F32),
                scales_type: ElemType::Float(FloatKind::UE8M0),
                m: 16,
                n: 8,
                k: 32,
                scales_factor: 1,
            }));

            result.extend([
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
            ]);

            // ptxas refuses `scale_vec::4X` with `ue8m0` scales below PTX ISA 9.1.
            if cuda_version >= FIRST_CUDA_TOOLKIT_WITH_PTX_ISA_9_1 {
                result.push(ScaledMmaConfig {
                    a_type: ElemType::Float(FloatKind::E2M1x2),
                    b_type: ElemType::Float(FloatKind::E2M1x2),
                    cd_type: ElemType::Float(FloatKind::F32),
                    scales_type: ElemType::Float(FloatKind::UE8M0),
                    m: 16,
                    n: 8,
                    k: 64,
                    scales_factor: 4,
                });
            }
        }
        result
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
}
