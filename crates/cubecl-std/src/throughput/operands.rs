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
pub enum MatrixInstruction {
    /// Cooperative matrix fragment instruction (`cmma::execute`).
    Cmma(ElemType),
    /// Manual plane matrix instruction (`MmaDefinition::execute_inplace`).
    Mma(ElemType),
    /// Block-scaled manual plane matrix instruction (`MmaDefinition::execute_scaled`).
    ScaledMma(ScaledMmaConfig),
}

impl MatrixInstruction {
    /// The symmetric matrix instruction of `features` that computes `dtype` into `config`,
    /// preferring cooperative matrix over manual plane MMA over block-scaled MMA. `None` where no
    /// family advertises a probeable instruction of that shape.
    pub fn resolve(
        features: &Features,
        dtype: ElemType,
        config: ComputeCmmaConfig,
    ) -> Option<Self> {
        let canonical = ComputeCmmaConfig::canonical_input(dtype);
        if let Some(matched) = find_mma(&features.matmul.cmma, canonical, config) {
            return Some(Self::Cmma(matched.a_type));
        }
        if let Some(matched) = find_mma(&features.matmul.mma, canonical, config) {
            return Some(Self::Mma(matched.a_type));
        }
        find_scaled_mma(&features.matmul.scaled_mma, canonical, config).map(Self::ScaledMma)
    }
}

/// Whether an instruction with operands `(a_type, b_type, cd_type, dims)` is a symmetric,
/// probeable match for `(canonical, config)`.
///
/// Unpacked `E2M1` manual/scaled MMA fragments do not lower uniformly across backends; 4-bit
/// matrix peaks are probed through the packed `E2M1x2` form instead.
fn matches_symmetric(
    a_type: ElemType,
    b_type: ElemType,
    cd_type: ElemType,
    dims: CmmaDims,
    canonical: ElemType,
    config: ComputeCmmaConfig,
) -> bool {
    a_type == b_type
        && a_type != ElemType::Float(FloatKind::E2M1)
        && ComputeCmmaConfig::canonical_input(a_type) == canonical
        && cd_type == config.accumulator_type
        && dims == config.cmma_dims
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
            matches_symmetric(
                it.a_type,
                it.b_type,
                it.cd_type,
                CmmaDims::from(*it),
                canonical,
                config,
            )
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
            matches_symmetric(
                it.a_type,
                it.b_type,
                it.cd_type,
                CmmaDims::from(*it),
                canonical,
                config,
            )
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
            Some(MatrixInstruction::Mma(e4m3))
        );

        features.matmul.cmma.insert(mma);
        assert_eq!(
            MatrixInstruction::resolve(&features, e4m3, config),
            Some(MatrixInstruction::Cmma(e4m3))
        );
    }

    #[test]
    fn resolve_matches_e2m1_and_e2m1x2_to_packed_scaled_mma() {
        let e2m1 = ElemType::Float(FloatKind::E2M1);
        let e2m1x2 = ElemType::Float(FloatKind::E2M1x2);
        let config = ComputeCmmaConfig {
            accumulator_type: F32,
            cmma_dims: CmmaDims { m: 16, n: 8, k: 64 },
        };
        let nvfp4 = ScaledMmaConfig {
            a_type: e2m1x2,
            b_type: e2m1x2,
            cd_type: F32,
            scales_type: ElemType::Float(FloatKind::E4M3),
            m: 16,
            n: 8,
            k: 64,
            scales_factor: 4,
        };
        let mut features = Features::default();
        features.matmul.scaled_mma.insert(nvfp4);

        assert_eq!(
            MatrixInstruction::resolve(&features, e2m1, config),
            Some(MatrixInstruction::ScaledMma(nvfp4))
        );
        assert_eq!(
            MatrixInstruction::resolve(&features, e2m1x2, config),
            Some(MatrixInstruction::ScaledMma(nvfp4))
        );
    }

    #[test]
    fn resolve_breaks_scaled_mma_ties_by_scales_factor_then_scales_type() {
        let e2m1x2 = ElemType::Float(FloatKind::E2M1x2);
        let config = ComputeCmmaConfig {
            accumulator_type: F32,
            cmma_dims: CmmaDims { m: 16, n: 8, k: 64 },
        };
        let ue8m0_sf2 = ScaledMmaConfig {
            a_type: e2m1x2,
            b_type: e2m1x2,
            cd_type: F32,
            scales_type: ElemType::Float(FloatKind::UE8M0),
            m: 16,
            n: 8,
            k: 64,
            scales_factor: 2,
        };
        let e4m3_sf2 = ScaledMmaConfig {
            scales_type: ElemType::Float(FloatKind::E4M3),
            ..ue8m0_sf2
        };
        let e4m3_sf4 = ScaledMmaConfig {
            scales_factor: 4,
            ..e4m3_sf2
        };
        let mut features = Features::default();
        features.matmul.scaled_mma.insert(e4m3_sf4);
        features.matmul.scaled_mma.insert(ue8m0_sf2);
        assert_eq!(
            MatrixInstruction::resolve(&features, e2m1x2, config),
            Some(MatrixInstruction::ScaledMma(ue8m0_sf2))
        );

        features.matmul.scaled_mma.insert(e4m3_sf2);
        let expected_sf2 = if e4m3_sf2.scales_type < ue8m0_sf2.scales_type {
            e4m3_sf2
        } else {
            ue8m0_sf2
        };
        assert_eq!(
            MatrixInstruction::resolve(&features, e2m1x2, config),
            Some(MatrixInstruction::ScaledMma(expected_sf2))
        );
    }

    #[test]
    fn resolve_declines_unpacked_e2m1_mma() {
        let e2m1 = ElemType::Float(FloatKind::E2M1);
        let config = ComputeCmmaConfig {
            accumulator_type: F32,
            cmma_dims: CmmaDims { m: 16, n: 8, k: 32 },
        };
        let mut features = Features::default();
        features.matmul.mma.insert(MmaConfig {
            a_type: e2m1,
            b_type: e2m1,
            cd_type: F32,
            m: 16,
            n: 8,
            k: 32,
        });

        assert_eq!(MatrixInstruction::resolve(&features, e2m1, config), None);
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
