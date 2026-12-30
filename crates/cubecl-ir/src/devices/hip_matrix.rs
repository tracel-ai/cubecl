//! The matrix instructions HIP C++ writes, through rocWMMA and by hand.

use crate::{ElemType, FloatKind, IntKind, amd::AMDArchitecture, features::MmaConfig};
use alloc::{vec, vec::Vec};

/// The matrix forms HIP C++ offers on one architecture.
pub struct HipCppMatrices {
    /// The cooperative matrices rocWMMA has.
    pub cmma: Vec<MmaConfig>,
    /// The manual MMA instructions written as intrinsics.
    pub mma: Vec<MmaConfig>,
}

impl HipCppMatrices {
    pub fn of(arch: &AMDArchitecture) -> Self {
        Self {
            cmma: rocwmma_combinations(arch),
            mma: manual_combinations(arch),
        }
    }
}

/// The cooperative matrices rocWMMA has for this architecture.
///
/// Each entry pairs `(input_type, compute_type)` with the `(BlockM, BlockN, BlockK)` shapes
/// specialized by `<rocwmma/internal/mfma_impl.hpp>` (CDNA) or `<rocwmma/internal/wmma_impl.hpp>`
/// (RDNA3/RDNA4). Both `matrix_a` and `matrix_b` carry `input_type`.
fn rocwmma_combinations(arch: &AMDArchitecture) -> Vec<MmaConfig> {
    let combinations = match arch {
        AMDArchitecture::GFX12 => {
            let tdims = vec![(16, 16, 16), (16, 16, 32)];
            let types = vec![
                (
                    ElemType::Float(FloatKind::E5M2), // rocwmma::bfloat8_t
                    ElemType::Float(FloatKind::F32),
                ),
                (
                    ElemType::Float(FloatKind::E4M3), // rocwmma::float8_t
                    ElemType::Float(FloatKind::F32),
                ),
                (ElemType::Int(IntKind::I8), ElemType::Int(IntKind::I32)),
                (
                    ElemType::Float(FloatKind::F16),
                    ElemType::Float(FloatKind::F32),
                ),
                (
                    ElemType::Float(FloatKind::F16),
                    ElemType::Float(FloatKind::F16),
                ),
                (
                    ElemType::Float(FloatKind::BF16),
                    ElemType::Float(FloatKind::F32),
                ),
                (
                    ElemType::Float(FloatKind::BF16),
                    ElemType::Float(FloatKind::BF16),
                ),
            ];
            types.into_iter().map(|it| (it, tdims.clone())).collect()
        }
        AMDArchitecture::GFX11 => {
            let tdims = vec![(16, 16, 16), (16, 16, 32)];
            let types = vec![
                (ElemType::Int(IntKind::I8), ElemType::Int(IntKind::I32)),
                (
                    ElemType::Float(FloatKind::F16),
                    ElemType::Float(FloatKind::F32),
                ),
                (
                    ElemType::Float(FloatKind::F16),
                    ElemType::Float(FloatKind::F16),
                ),
                (
                    ElemType::Float(FloatKind::BF16),
                    ElemType::Float(FloatKind::F32),
                ),
                (
                    ElemType::Float(FloatKind::BF16),
                    ElemType::Float(FloatKind::BF16),
                ),
            ];
            types.into_iter().map(|it| (it, tdims.clone())).collect()
        }
        AMDArchitecture::GFX908 => {
            vec![
                (
                    (
                        ElemType::Float(FloatKind::F32),
                        ElemType::Float(FloatKind::F32),
                    ),
                    vec![
                        (16, 16, 4),
                        (16, 16, 8),
                        (16, 16, 16),
                        (16, 16, 32),
                        (32, 32, 2),
                        (32, 32, 4),
                        (32, 32, 8),
                        (32, 32, 16),
                        (32, 32, 32),
                    ],
                ),
                (
                    (
                        ElemType::Float(FloatKind::F16),
                        ElemType::Float(FloatKind::F32),
                    ),
                    vec![
                        (16, 16, 16),
                        (16, 16, 32),
                        (32, 32, 8),
                        (32, 32, 16),
                        (32, 32, 32),
                    ],
                ),
                (
                    (
                        ElemType::Float(FloatKind::F16),
                        ElemType::Float(FloatKind::F16),
                    ),
                    vec![
                        (16, 16, 16),
                        (16, 16, 32),
                        (32, 32, 8),
                        (32, 32, 16),
                        (32, 32, 32),
                    ],
                ),
                (
                    (
                        ElemType::Float(FloatKind::BF16),
                        ElemType::Float(FloatKind::F32),
                    ),
                    vec![
                        (16, 16, 8),
                        (16, 16, 16),
                        (16, 16, 32),
                        (32, 32, 4),
                        (32, 32, 8),
                        (32, 32, 16),
                        (32, 32, 32),
                    ],
                ),
                (
                    (
                        ElemType::Float(FloatKind::BF16),
                        ElemType::Float(FloatKind::BF16),
                    ),
                    vec![
                        (16, 16, 8),
                        (16, 16, 16),
                        (16, 16, 32),
                        (32, 32, 4),
                        (32, 32, 8),
                        (32, 32, 16),
                        (32, 32, 32),
                    ],
                ),
                (
                    (ElemType::Int(IntKind::I8), ElemType::Int(IntKind::I32)),
                    vec![
                        (16, 16, 16),
                        (16, 16, 32),
                        (32, 32, 8),
                        (32, 32, 16),
                        (32, 32, 32),
                    ],
                ),
            ]
        }
        AMDArchitecture::GFX90A | AMDArchitecture::GFX94 => {
            let i8_dims = match arch {
                // GFX94 (`MI300`) doubled `KPerMfma` for `int8_t` (`16x16x32`, `32x32x16`).
                AMDArchitecture::GFX94 => vec![(16, 16, 32), (32, 32, 16), (32, 32, 32)],
                _ => vec![
                    (16, 16, 16),
                    (16, 16, 32),
                    (32, 32, 8),
                    (32, 32, 16),
                    (32, 32, 32),
                ],
            };
            vec![
                (
                    (
                        ElemType::Float(FloatKind::F32),
                        ElemType::Float(FloatKind::F32),
                    ),
                    vec![
                        (16, 16, 4),
                        (16, 16, 8),
                        (16, 16, 16),
                        (16, 16, 32),
                        (32, 32, 2),
                        (32, 32, 4),
                        (32, 32, 8),
                        (32, 32, 16),
                        (32, 32, 32),
                    ],
                ),
                (
                    (
                        ElemType::Float(FloatKind::F16),
                        ElemType::Float(FloatKind::F32),
                    ),
                    vec![
                        (16, 16, 16),
                        (16, 16, 32),
                        (32, 32, 8),
                        (32, 32, 16),
                        (32, 32, 32),
                    ],
                ),
                (
                    (
                        ElemType::Float(FloatKind::F16),
                        ElemType::Float(FloatKind::F16),
                    ),
                    vec![
                        (16, 16, 16),
                        (16, 16, 32),
                        (32, 32, 8),
                        (32, 32, 16),
                        (32, 32, 32),
                    ],
                ),
                (
                    (
                        ElemType::Float(FloatKind::BF16),
                        ElemType::Float(FloatKind::F32),
                    ),
                    vec![
                        (16, 16, 16),
                        (16, 16, 32),
                        (32, 32, 8),
                        (32, 32, 16),
                        (32, 32, 32),
                    ],
                ),
                (
                    (
                        ElemType::Float(FloatKind::BF16),
                        ElemType::Float(FloatKind::BF16),
                    ),
                    vec![
                        (16, 16, 16),
                        (16, 16, 32),
                        (32, 32, 8),
                        (32, 32, 16),
                        (32, 32, 32),
                    ],
                ),
                (
                    (ElemType::Int(IntKind::I8), ElemType::Int(IntKind::I32)),
                    i8_dims,
                ),
            ]
        }
        // RDNA1 and RDNA2 have no WMMA instructions; they arrive with RDNA3.
        AMDArchitecture::GFX9
        | AMDArchitecture::GFX101
        | AMDArchitecture::GFX103
        | AMDArchitecture::Other => vec![],
    };
    combinations
        .into_iter()
        .flat_map(|(ty, sizes)| sizes.into_iter().map(move |size| (ty, size)))
        .map(|((ab_elem, cd_elem), (m, n, k))| MmaConfig {
            a_type: ab_elem,
            b_type: ab_elem,
            cd_type: cd_elem,
            m,
            n,
            k,
        })
        .collect()
}

fn manual_combinations(arch: &AMDArchitecture) -> Vec<MmaConfig> {
    // Reference: https://gpuopen.com/learn/wmma_on_rdna3/
    // Feel free to add more if additional intrinsics are supported for execute
    let mut result: Vec<MmaConfig> = vec![];
    if arch.wmma_generation().is_some() {
        // Types fully supported.
        let types = vec![
            (
                ElemType::Float(FloatKind::F16),
                ElemType::Float(FloatKind::F32),
            ),
            (
                ElemType::Float(FloatKind::BF16),
                ElemType::Float(FloatKind::F32),
            ),
        ];
        let combinations = types.into_iter().map(|(ab_elem, cd_elem)| MmaConfig {
            a_type: ab_elem,
            b_type: ab_elem,
            cd_type: cd_elem,
            m: 16,
            n: 16,
            k: 16,
        });
        result.extend(combinations);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gfx103_rdna2_has_no_wmma() {
        let rdna2 = HipCppMatrices::of(&AMDArchitecture::GFX103);
        assert!(rdna2.cmma.is_empty());
        assert!(rdna2.mma.is_empty());
        let rdna3 = HipCppMatrices::of(&AMDArchitecture::GFX11);
        assert!(!rdna3.cmma.is_empty());
        assert!(!rdna3.mma.is_empty());
    }

    #[test]
    fn rocwmma_combinations_have_matching_input_types_and_valid_tiles() {
        for arch in [
            AMDArchitecture::GFX908,
            AMDArchitecture::GFX90A,
            AMDArchitecture::GFX94,
            AMDArchitecture::GFX11,
            AMDArchitecture::GFX12,
        ] {
            let matrices = HipCppMatrices::of(&arch);
            assert!(!matrices.cmma.is_empty(), "{arch:?} should expose rocWMMA");
            for config in &matrices.cmma {
                assert_eq!(
                    config.a_type, config.b_type,
                    "rocWMMA only specializes symmetric A/B input types ({arch:?}: {config:?})"
                );
            }
            assert!(
                matrices.cmma.iter().any(|c| {
                    c.a_type == ElemType::Int(IntKind::I8)
                        && c.cd_type == ElemType::Int(IntKind::I32)
                }),
                "{arch:?} should expose I8 -> I32 CMMA"
            );
        }

        // GFX94 (`MI300`) uses 16x16x32 (not 16x16x16) for I8 MFMA, whereas GFX90A (`MI210`)
        // supports 16x16x16.
        let mi210 = HipCppMatrices::of(&AMDArchitecture::GFX90A);
        assert!(mi210.cmma.contains(&MmaConfig {
            a_type: ElemType::Int(IntKind::I8),
            b_type: ElemType::Int(IntKind::I8),
            cd_type: ElemType::Int(IntKind::I32),
            m: 16,
            n: 16,
            k: 16,
        }));

        let mi300 = HipCppMatrices::of(&AMDArchitecture::GFX94);
        assert!(!mi300.cmma.contains(&MmaConfig {
            a_type: ElemType::Int(IntKind::I8),
            b_type: ElemType::Int(IntKind::I8),
            cd_type: ElemType::Int(IntKind::I32),
            m: 16,
            n: 16,
            k: 16,
        }));
        assert!(mi300.cmma.contains(&MmaConfig {
            a_type: ElemType::Int(IntKind::I8),
            b_type: ElemType::Int(IntKind::I8),
            cd_type: ElemType::Int(IntKind::I32),
            m: 16,
            n: 16,
            k: 32,
        }));

        // GFX12 (`RDNA4`) exposes symmetric OCP FP8 (`E4M3`/`E5M2` -> `F32`).
        let rdna4 = HipCppMatrices::of(&AMDArchitecture::GFX12);
        for fp8 in [FloatKind::E4M3, FloatKind::E5M2] {
            assert!(rdna4.cmma.contains(&MmaConfig {
                a_type: ElemType::Float(fp8),
                b_type: ElemType::Float(fp8),
                cd_type: ElemType::Float(FloatKind::F32),
                m: 16,
                n: 16,
                k: 16,
            }));
        }
    }
}
