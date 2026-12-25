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
fn rocwmma_combinations(arch: &AMDArchitecture) -> Vec<MmaConfig> {
    let combinations = match arch {
        AMDArchitecture::GFX12 => {
            // Group types by their tile dimensions for readability
            let tdims_16_16_32 = vec![(16, 16, 32)];
            let types_16_16_32 = vec![
                (
                    ElemType::Float(FloatKind::E5M2), // bfloat8_t / bf8
                    ElemType::Float(FloatKind::F32),
                    ElemType::Float(FloatKind::F32),
                ),
                (
                    ElemType::Float(FloatKind::E4M3), // float8_t / f8
                    ElemType::Float(FloatKind::F32),
                    ElemType::Float(FloatKind::F32),
                ),
            ];

            let tdims_16_16_16 = vec![(16, 16, 16)];
            let types_16_16_16 = vec![
                (
                    ElemType::Int(IntKind::I8),
                    ElemType::Int(IntKind::I32),
                    ElemType::Int(IntKind::I32),
                ),
                (
                    ElemType::Int(IntKind::I8),
                    ElemType::Int(IntKind::I8),
                    ElemType::Int(IntKind::I32),
                ),
                (
                    ElemType::Float(FloatKind::F16),
                    ElemType::Float(FloatKind::F32),
                    ElemType::Float(FloatKind::F32),
                ),
                (
                    ElemType::Float(FloatKind::F16),
                    ElemType::Float(FloatKind::F16),
                    ElemType::Float(FloatKind::F32),
                ),
                (
                    ElemType::Float(FloatKind::F16),
                    ElemType::Float(FloatKind::F16),
                    ElemType::Float(FloatKind::F16),
                ),
                (
                    ElemType::Float(FloatKind::BF16),
                    ElemType::Float(FloatKind::F32),
                    ElemType::Float(FloatKind::F32),
                ),
                (
                    ElemType::Float(FloatKind::BF16),
                    ElemType::Float(FloatKind::BF16),
                    ElemType::Float(FloatKind::F32),
                ),
                (
                    ElemType::Float(FloatKind::BF16),
                    ElemType::Float(FloatKind::BF16),
                    ElemType::Float(FloatKind::BF16),
                ),
            ];

            // Combine all type-dimension pairs
            types_16_16_32
                .into_iter()
                .map(|it| (it, tdims_16_16_32.clone()))
                .chain(
                    types_16_16_16
                        .into_iter()
                        .map(|it| (it, tdims_16_16_16.clone())),
                )
                .collect()
        }
        AMDArchitecture::GFX11 => {
            // For gfx11 the supported tile dimensions are always the same
            //                                   m   n   k
            let tdims = vec![(16, 16, 16), (16, 16, 32)];
            let types = vec![
                (
                    ElemType::Float(FloatKind::F16), // m / i
                    ElemType::Float(FloatKind::F32), // n / o
                    ElemType::Float(FloatKind::F32), // k / c
                ),
                (
                    ElemType::Float(FloatKind::F16),
                    ElemType::Float(FloatKind::F16),
                    ElemType::Float(FloatKind::F32),
                ),
                (
                    ElemType::Float(FloatKind::F16),
                    ElemType::Float(FloatKind::F16),
                    ElemType::Float(FloatKind::F16),
                ),
                (
                    ElemType::Float(FloatKind::BF16),
                    ElemType::Float(FloatKind::F32),
                    ElemType::Float(FloatKind::F32),
                ),
                (
                    ElemType::Float(FloatKind::BF16),
                    ElemType::Float(FloatKind::BF16),
                    ElemType::Float(FloatKind::F32),
                ),
                (
                    ElemType::Float(FloatKind::BF16),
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
                        ElemType::Float(FloatKind::F32), // m / i
                        ElemType::Float(FloatKind::F32), // n / o
                        ElemType::Float(FloatKind::F32),
                    ), // k / c
                    vec![
                        //m  n   k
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
            ]
        }
        AMDArchitecture::GFX90A | AMDArchitecture::GFX94 | AMDArchitecture::GFX950 => {
            vec![
                (
                    (
                        ElemType::Float(FloatKind::F32), // m / i
                        ElemType::Float(FloatKind::F32), // n / o
                        ElemType::Float(FloatKind::F32),
                    ), // k / c
                    vec![
                        //m  n   k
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
            ]
        }
        // RDNA1 has no WMMA instructions; they arrive with RDNA3.
        AMDArchitecture::GFX9
        | AMDArchitecture::GFX101
        | AMDArchitecture::GFX103
        | AMDArchitecture::Other => vec![],
    };
    combinations
        .into_iter()
        .flat_map(|(ty, sizes)| sizes.into_iter().map(move |size| (ty, size)))
        .map(|((i, o, c), (m, n, k))| MmaConfig {
            a_type: i,
            b_type: o,
            cd_type: c,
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
}
