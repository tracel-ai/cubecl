use cubecl_core::ir::{
    ElemType, FloatKind,
    features::{Features, TypeUsage},
};
use cubecl_runtime::{
    client::Client,
    throughput::{ComputeCmmaConfig, ComputeScaledMmaConfig},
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

/// The cooperative matrix a compute-cmma probe launches.
pub(super) struct CooperativeMatrix;

impl CooperativeMatrix {
    /// A non-empty capability list says the device has tensor hardware, not this
    /// shape of it. `mma` is not consulted: the probe issues `cmma::execute`.
    pub(super) fn implemented(
        features: &Features,
        dtype: ElemType,
        config: ComputeCmmaConfig,
    ) -> bool {
        features.matmul.cmma.iter().any(|it| {
            it.a_type == dtype
                && it.b_type == dtype
                && it.cd_type == config.accumulator_type
                && it.m as usize == config.cmma_dims.m
                && it.n as usize == config.cmma_dims.n
                && it.k as usize == config.cmma_dims.k
        })
    }
}

/// The block-scaled matrix instruction a compute-scaled-mma probe launches.
pub(super) struct ScaledMatrix;

impl ScaledMatrix {
    /// Whether the compute-scaled-mma probe can launch an instruction of these element types.
    pub(super) fn probeable(
        dtype: ElemType,
        accumulator_type: ElemType,
        scales_type: ElemType,
    ) -> bool {
        dtype == ElemType::Float(FloatKind::E2M1x2)
            && accumulator_type == ElemType::Float(FloatKind::F32)
            && matches!(
                scales_type,
                ElemType::Float(FloatKind::E4M3 | FloatKind::UE8M0)
            )
    }

    /// Whether `features` advertises the block-scaled MMA instruction for `dtype` and `config`
    /// and the probe can launch it.
    pub(super) fn implemented(
        features: &Features,
        dtype: ElemType,
        config: ComputeScaledMmaConfig,
    ) -> bool {
        Self::probeable(dtype, config.accumulator_type, config.scales_type)
            && features.matmul.scaled_mma.iter().any(|it| {
                it.a_type == dtype
                    && it.b_type == dtype
                    && it.cd_type == config.accumulator_type
                    && it.scales_type == config.scales_type
                    && it.m as usize == config.cmma_dims.m
                    && it.n as usize == config.cmma_dims.n
                    && it.k as usize == config.cmma_dims.k
                    && it.scales_factor == config.scales_factor
            })
    }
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
}
