use cubecl_core::ir::nvidia::SmArch;

use crate::{
    cuda::arch::{CudaArchitecture, CudaToolkitVersion},
    shared::{SupportedMmaCombinations, SupportedScaledMmaCombinations},
};

pub fn supported_mma_combinations(arch: &CudaArchitecture) -> SupportedMmaCombinations {
    SmArch::new(arch.version, arch.tensor_cores).supported_mma_combinations()
}

pub fn supported_scaled_mma_combinations(
    arch: &CudaArchitecture,
    toolkit: CudaToolkitVersion,
) -> SupportedScaledMmaCombinations {
    SmArch::new(arch.version, arch.tensor_cores).supported_scaled_mma_combinations(toolkit.0)
}

#[cfg(test)]
mod tests {
    use super::supported_mma_combinations;
    use crate::cuda::arch::CudaArchitecture;
    use cubecl_core::ir::{ElemType, FloatKind};
    use itertools::Itertools;

    /// A die with no tensor cores offers no MMA at all, so nothing downstream can pick a tile
    /// and measure the FP16 pipeline in units that claim tensor hardware.
    #[test]
    fn a_turing_die_without_tensor_cores_offers_no_mma() {
        let turing = |name: &str| CudaArchitecture {
            version: 75,
            tensor_cores: CudaArchitecture::has_tensor_cores(75, name),
        };

        assert!(supported_mma_combinations(&turing("NVIDIA GeForce GTX 1660 SUPER")).is_empty());
        assert!(!supported_mma_combinations(&turing("NVIDIA GeForce RTX 2060")).is_empty());
    }

    fn shapes(version: u32) -> Vec<(u32, u32, u32)> {
        supported_mma_combinations(&CudaArchitecture {
            version,
            tensor_cores: true,
        })
        .into_iter()
        .map(|config| (config.m, config.n, config.k))
        .collect()
    }

    /// `ptxas -arch=sm_70`: "Feature `.m16n8k8` requires `.target sm_75` or higher".
    /// Offering it there ends in `LLVM ERROR: Cannot select: intrinsic
    /// llvm.nvvm.mma.m16n8k8`, which aborts the process rather than failing a launch.
    #[test]
    fn volta_is_offered_no_mma_shape() {
        assert!(shapes(70).is_empty());
    }

    #[test]
    fn turing_keeps_its_one_shape() {
        assert_eq!(shapes(75), vec![(16, 8, 8)]);
    }

    /// The shapes from 80 on are their own set, reached by a separate branch.
    #[test]
    fn ampere_is_offered_more_than_turing() {
        assert!(shapes(80).len() > shapes(75).len());
    }

    /// The `k = 8` shape stays offered past Turing: its `A` fragment is an `m16n8`
    /// accumulator's layout, what a product contracting its own output reads.
    #[test]
    fn ampere_keeps_the_half_depth_shape() {
        assert!(shapes(80).contains(&(16, 8, 8)));
        assert!(shapes(120).contains(&(16, 8, 8)));
    }

    const FP8_KINDS: [FloatKind; 2] = [FloatKind::E4M3, FloatKind::E5M2];
    const FP6_FP4_KINDS: [FloatKind; 3] = [FloatKind::E3M2, FloatKind::E2M3, FloatKind::E2M1];

    fn minifloat_operand_pairs(version: u32) -> Vec<(FloatKind, FloatKind)> {
        let is_minifloat = |ty: ElemType| match ty {
            ElemType::Float(kind) => FP8_KINDS.contains(&kind) || FP6_FP4_KINDS.contains(&kind),
            _ => false,
        };
        supported_mma_combinations(&CudaArchitecture {
            version,
            tensor_cores: true,
        })
        .into_iter()
        .filter(|config| is_minifloat(config.a_type) || is_minifloat(config.b_type))
        .map(|config| match (config.a_type, config.b_type) {
            (ElemType::Float(a_kind), ElemType::Float(b_kind)) => (a_kind, b_kind),
            pair => panic!("a minifloat MMA pairs two floats, got {pair:?}"),
        })
        .collect()
    }

    /// The kind-less FP8 `mma.sync` assembles from `sm_89` on, so every FP8 pairing is offered there.
    #[test]
    fn every_fp8_pair_is_offered_from_sm_89_on() {
        for version in [89, 90, 100, 103, 110, 120, 121] {
            let offered = minifloat_operand_pairs(version);
            for pair in FP8_KINDS.into_iter().cartesian_product(FP8_KINDS) {
                assert!(
                    offered.contains(&pair),
                    "sm_{version} does not offer {pair:?}"
                );
            }
        }
    }

    /// ptxas refuses an FP6 or FP4 operand of `mma.sync` outside the `sm_120` family.
    #[test]
    fn no_fp6_or_fp4_pair_is_offered_outside_the_sm_120_family() {
        for version in [89, 90, 100, 103, 110] {
            for (a_kind, b_kind) in minifloat_operand_pairs(version) {
                assert!(
                    FP8_KINDS.contains(&a_kind) && FP8_KINDS.contains(&b_kind),
                    "sm_{version} offers {a_kind:?} x {b_kind:?}"
                );
            }
        }
    }

    /// ptxas has no FP8 `mma.sync` below `sm_89`.
    #[test]
    fn no_fp8_pair_is_offered_below_sm_89() {
        for version in [75, 80, 86] {
            assert_eq!(minifloat_operand_pairs(version), vec![], "sm_{version}");
        }
    }
}
