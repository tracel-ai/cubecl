use alloc::collections::BTreeSet;
use cubecl_core::ir::{
    ElemType, FloatKind,
    features::{Features, MmaConfig, ScaledMmaConfig, TypeUsage},
};
use cubecl_runtime::{
    client::Client,
    throughput::{CmmaDims, ComputeCmmaConfig},
};

use crate::throughput::compute_direct;

/// The operand types and vector widths an arithmetic ceiling is measured in.
pub(super) struct Arithmetic;

impl Arithmetic {
    /// Without an fma of its own for `dtype` a device emulates one per
    /// operation, and a kernel converts and accumulates in f32 rather than pay
    /// that, so both are measured and the faster kept.
    pub(super) fn dtypes(client: &Client, dtype: ElemType) -> alloc::vec::Vec<ElemType> {
        let mut dtypes = alloc::vec![dtype];

        if let Some(accumulator) = Self::promoted(dtype)
            && client.properties().features.supports_type(accumulator)
        {
            dtypes.push(accumulator);
        }

        dtypes
    }

    /// Whether the device of `features` does arithmetic in `dtype`, rather than only converting
    /// or storing it: a type it does not has no arithmetic probe that lowers.
    pub(super) fn computed_in(features: &Features, dtype: ElemType) -> bool {
        features
            .types
            .elem
            .get(&dtype)
            .is_some_and(|uses| uses.contains(TypeUsage::Arithmetic))
    }

    /// The probe issues no loads, so it sweeps down from the widest vector kept in registers.
    pub(super) fn widths(client: &Client, dtype: ElemType) -> alloc::vec::Vec<usize> {
        client
            .properties()
            .vector_sizes_in_registers(dtype.size(), compute_direct::LIVE_VECTORS)
            .collect()
    }

    /// What a kernel with `dtype` operands accumulates in when the device has no
    /// arithmetic of its own for them, or `None` where `dtype` is already the
    /// widest of the two.
    fn promoted(dtype: ElemType) -> Option<ElemType> {
        let accumulator = ElemType::Float(FloatKind::F32);
        let narrower_float =
            matches!(dtype, ElemType::Float(_)) && dtype.size() < accumulator.size();

        narrower_float.then_some(accumulator)
    }
}

/// The hardware matrix instruction a compute-cmma probe launches, chosen from what the device
/// advertises across cooperative, manual plane, and block-scaled matrix families.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MatrixInstruction {
    /// Cooperative matrix fragment instruction (`cmma::execute`).
    Cmma {
        dtype: ElemType,
        config: ComputeCmmaConfig,
    },
    /// Manual plane matrix instruction (`MmaDefinition::execute_inplace`).
    Mma {
        dtype: ElemType,
        config: ComputeCmmaConfig,
    },
    /// Block-scaled manual plane matrix instruction (`MmaDefinition::execute_scaled`).
    ScaledMma(ScaledMmaConfig),
}

impl MatrixInstruction {
    /// The symmetric matrix instruction of `features` that computes `dtype` into `config`,
    /// preferring cooperative matrix over manual plane MMA over block-scaled MMA. `None` where no
    /// family advertises the shape.
    pub(super) fn resolve(
        features: &Features,
        dtype: ElemType,
        config: ComputeCmmaConfig,
    ) -> Option<Self> {
        let canonical = ComputeCmmaConfig::canonical_input(dtype);
        if let Some(matched) = find_mma(&features.matmul.cmma, canonical, config) {
            return Some(Self::Cmma {
                dtype: matched.a_type,
                config,
            });
        }
        if let Some(matched) = find_mma(&features.matmul.mma, canonical, config) {
            return Some(Self::Mma {
                dtype: matched.a_type,
                config,
            });
        }
        find_scaled_mma(&features.matmul.scaled_mma, canonical, config).map(Self::ScaledMma)
    }
}

/// A symmetric `MmaConfig` in `configs` matching `(canonical, config)`.
fn find_mma(
    configs: &BTreeSet<MmaConfig>,
    canonical: ElemType,
    config: ComputeCmmaConfig,
) -> Option<MmaConfig> {
    configs
        .iter()
        .find(|it| {
            it.a_type == it.b_type
                && ComputeCmmaConfig::canonical_input(it.a_type) == canonical
                && it.cd_type == config.accumulator_type
                && CmmaDims::from(*it) == config.cmma_dims
        })
        .copied()
}

/// The deterministic symmetric `ScaledMmaConfig` in `configs` matching `(canonical, config)`:
/// smallest scale factor first, then lowest `scales_type` in `ElemType`'s order.
fn find_scaled_mma(
    configs: &BTreeSet<ScaledMmaConfig>,
    canonical: ElemType,
    config: ComputeCmmaConfig,
) -> Option<ScaledMmaConfig> {
    configs
        .iter()
        .filter(|it| {
            it.a_type == it.b_type
                && ComputeCmmaConfig::canonical_input(it.a_type) == canonical
                && it.cd_type == config.accumulator_type
                && CmmaDims::from(*it) == config.cmma_dims
        })
        .min_by_key(|it| (it.scales_factor, it.scales_type))
        .copied()
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl_core::ir::{IntKind, UIntKind};

    const F32: ElemType = ElemType::Float(FloatKind::F32);

    /// Where the device does the arithmetic itself, its rate is the ceiling and
    /// a second measurement of the same thing costs a probe for nothing.
    #[test]
    fn nothing_as_wide_as_the_accumulator_is_promoted() {
        assert_eq!(Arithmetic::promoted(F32), None);
        assert_eq!(Arithmetic::promoted(ElemType::Float(FloatKind::F64)), None);
    }

    /// The probe retires a multiply for an integer, which no float rate bounds.
    #[test]
    fn an_integer_is_not_promoted() {
        assert_eq!(Arithmetic::promoted(ElemType::Int(IntKind::I8)), None);
        assert_eq!(Arithmetic::promoted(ElemType::UInt(UIntKind::U16)), None);
    }

    #[test]
    fn every_float_narrower_than_the_accumulator_is_promoted() {
        for dtype in [FloatKind::F16, FloatKind::BF16, FloatKind::E4M3] {
            assert_eq!(Arithmetic::promoted(ElemType::Float(dtype)), Some(F32));
        }
    }

    #[test]
    fn resolve_prefers_cmma_then_mma_then_scaled_mma() {
        let e4m3 = ElemType::Float(FloatKind::E4M3);
        let dims = CmmaDims { m: 16, n: 8, k: 32 };
        let config = ComputeCmmaConfig {
            accumulator_type: F32,
            cmma_dims: dims,
        };
        let mma = MmaConfig {
            a_type: e4m3,
            b_type: e4m3,
            cd_type: F32,
            m: 16,
            n: 8,
            k: 32,
        };
        let scaled = ScaledMmaConfig {
            a_type: e4m3,
            b_type: e4m3,
            cd_type: F32,
            scales_type: ElemType::Float(FloatKind::UE8M0),
            m: 16,
            n: 8,
            k: 32,
            scales_factor: 1,
        };

        let mut features = Features::default();
        features.matmul.scaled_mma.insert(scaled);
        assert_eq!(
            MatrixInstruction::resolve(&features, e4m3, config),
            Some(MatrixInstruction::ScaledMma(scaled))
        );

        features.matmul.mma.insert(mma);
        assert_eq!(
            MatrixInstruction::resolve(&features, e4m3, config),
            Some(MatrixInstruction::Mma {
                dtype: e4m3,
                config,
            })
        );

        features.matmul.cmma.insert(mma);
        assert_eq!(
            MatrixInstruction::resolve(&features, e4m3, config),
            Some(MatrixInstruction::Cmma {
                dtype: e4m3,
                config,
            })
        );
    }

    #[test]
    fn resolve_matches_e2m1_against_e2m1x2_scaled_mma_deterministically() {
        let e2m1 = ElemType::Float(FloatKind::E2M1);
        let e2m1x2 = ElemType::Float(FloatKind::E2M1x2);
        let config = ComputeCmmaConfig {
            accumulator_type: F32,
            cmma_dims: CmmaDims { m: 16, n: 8, k: 64 },
        };
        let mxfp4 = ScaledMmaConfig {
            a_type: e2m1x2,
            b_type: e2m1x2,
            cd_type: F32,
            scales_type: ElemType::Float(FloatKind::UE8M0),
            m: 16,
            n: 8,
            k: 64,
            scales_factor: 2,
        };
        let nvfp4 = ScaledMmaConfig {
            scales_type: ElemType::Float(FloatKind::E4M3),
            scales_factor: 4,
            ..mxfp4
        };

        let mut features = Features::default();
        features.matmul.scaled_mma.insert(nvfp4);
        assert_eq!(
            MatrixInstruction::resolve(&features, e2m1, config),
            Some(MatrixInstruction::ScaledMma(nvfp4))
        );

        features.matmul.scaled_mma.insert(mxfp4);
        assert_eq!(
            MatrixInstruction::resolve(&features, e2m1, config),
            Some(MatrixInstruction::ScaledMma(mxfp4))
        );
        assert_eq!(
            MatrixInstruction::resolve(&features, e2m1x2, config),
            Some(MatrixInstruction::ScaledMma(mxfp4))
        );
    }

    #[test]
    fn resolve_rejects_asymmetric_instructions() {
        let e4m3 = ElemType::Float(FloatKind::E4M3);
        let e5m2 = ElemType::Float(FloatKind::E5M2);
        let config = ComputeCmmaConfig {
            accumulator_type: F32,
            cmma_dims: CmmaDims { m: 16, n: 8, k: 32 },
        };
        let mut features = Features::default();
        features.matmul.mma.insert(MmaConfig {
            a_type: e4m3,
            b_type: e5m2,
            cd_type: F32,
            m: 16,
            n: 8,
            k: 32,
        });

        assert_eq!(MatrixInstruction::resolve(&features, e4m3, config), None);
    }
}
