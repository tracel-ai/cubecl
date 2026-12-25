use super::{
    CodeReading, CodeSum, MfmaForm, WmmaForm,
    instruction::{INSTRUCTION_K, INSTRUCTION_M, INSTRUCTION_N, TILE_DEPTHS},
};
use crate::{
    ElemType,
    amd::{AmdMatrixCore, AmdMfma},
    features::QuantizedMmaConfig,
};
use alloc::vec::Vec;
use cubecl_common::quant::scheme::{QuantValue, ScaleDtype};

/// The value pairs whose codes an 8-bit float form multiplies.
const FP8_PAIRS: [(QuantValue, QuantValue); 4] = [
    (QuantValue::E4M3, QuantValue::E4M3),
    (QuantValue::E4M3, QuantValue::E5M2),
    (QuantValue::E5M2, QuantValue::E4M3),
    (QuantValue::E5M2, QuantValue::E5M2),
];

/// The value pairs whose codes an 8-bit integer form multiplies: both are held in `i8`, so each
/// pair lowers alike, and each is offered so a scheme of either finds its own.
const INT8_PAIRS: [(QuantValue, QuantValue); 4] = [
    (QuantValue::Q8S, QuantValue::Q8S),
    (QuantValue::Q8S, QuantValue::Q8F),
    (QuantValue::Q8F, QuantValue::Q8S),
    (QuantValue::Q8F, QuantValue::Q8F),
];

/// Every scale type a block may be stored in: each is decoded to `f32` before the product.
const SCALES: [ScaleDtype; 5] = [
    ScaleDtype::F32,
    ScaleDtype::F16,
    ScaleDtype::BF16,
    ScaleDtype::UE8M0,
    ScaleDtype::UE4M3,
];

/// The block sizes along `k` offered.
const BLOCK_KS: [usize; 3] = [32, 64, 128];

/// The instruction a tile's element types select on the part's matrix core.
#[derive(Clone, Copy, Debug)]
pub enum MatrixForm {
    Wmma(WmmaForm),
    Mfma(MfmaForm, AmdMfma),
}

impl MatrixForm {
    /// The form multiplying `a` by `b` into `cd` on `core`, FNUZ forms among them, where it has
    /// one.
    pub fn of(core: AmdMatrixCore, a: ElemType, b: ElemType, cd: ElemType) -> Option<Self> {
        match core {
            AmdMatrixCore::Wmma(generation) => {
                WmmaForm::of(generation, a, b, cd).map(MatrixForm::Wmma)
            }
            AmdMatrixCore::Mfma(generation) => {
                MfmaForm::of(generation, a, b, cd).map(|form| MatrixForm::Mfma(form, generation))
            }
        }
    }

    /// How the form reads its 8-bit float bytes.
    pub fn code_reading(&self) -> CodeReading {
        match self {
            MatrixForm::Wmma(_) => CodeReading::Ocp,
            MatrixForm::Mfma(form, generation) => form.code_reading(*generation),
        }
    }

    /// How deep one instruction is.
    pub fn instruction_k(&self) -> usize {
        match self {
            MatrixForm::Wmma(_) => INSTRUCTION_K,
            MatrixForm::Mfma(form, generation) => form.instruction_k(*generation),
        }
    }

    /// Every quantized MMA `core` lowers: each value pair it has a form for, under every scale type
    /// and block, at a 16x16 output one or two instructions deep and within one block. The form is
    /// the one `mma_quantized` lowers to, chosen the same way.
    pub fn quantized_configs(core: AmdMatrixCore) -> Vec<QuantizedMmaConfig> {
        let instruction_k = |a: QuantValue, b: QuantValue| {
            let (a, b) = (ElemType::from_quant_value(a), ElemType::from_quant_value(b));
            let form = Self::of(core, a, b, CodeSum::of(a).elem())?;
            Some(form.instruction_k())
        };
        FP8_PAIRS
            .into_iter()
            .chain(INT8_PAIRS)
            .filter_map(|(a, b)| Some((a, b, instruction_k(a, b)?)))
            .flat_map(|(a, b, instruction_k)| {
                SCALES.into_iter().flat_map(move |scales| {
                    TILE_DEPTHS.into_iter().flat_map(move |depth| {
                        let k = depth * instruction_k;
                        BLOCK_KS
                            .into_iter()
                            .filter(move |block_k| block_k.is_multiple_of(k))
                            .map(move |block_k| QuantizedMmaConfig {
                                a,
                                b,
                                scales,
                                block_k: block_k as u32,
                                m: INSTRUCTION_M as u32,
                                n: INSTRUCTION_N as u32,
                                k: k as u32,
                            })
                    })
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::amd::{AmdMfma, AmdWmma};

    /// MI350 and MI300 offer 8-bit floats and integers, MI200 integers only, RDNA4 both and RDNA3
    /// integers, every tile lying within one block.
    #[test]
    fn each_core_offers_the_codes_it_multiplies() {
        let offers =
            |configs: &[QuantizedMmaConfig], value| configs.iter().any(|config| config.a == value);
        for (core, has_fp8) in [
            (AmdMatrixCore::Mfma(AmdMfma::Cdna4), true),
            (AmdMatrixCore::Mfma(AmdMfma::Cdna3), true),
            (AmdMatrixCore::Mfma(AmdMfma::Cdna2), false),
            (AmdMatrixCore::Wmma(AmdWmma::Rdna4), true),
            (AmdMatrixCore::Wmma(AmdWmma::Rdna3), false),
        ] {
            let configs = MatrixForm::quantized_configs(core);
            assert_eq!(offers(&configs, QuantValue::E4M3), has_fp8, "{core:?}");
            assert!(offers(&configs, QuantValue::Q8S), "{core:?}");
            assert!(
                configs
                    .iter()
                    .all(|config| config.block_k.is_multiple_of(config.k)),
                "{core:?}"
            );
        }
        let cdna3 = MatrixForm::quantized_configs(AmdMatrixCore::Mfma(AmdMfma::Cdna3));
        assert!(cdna3.contains(&QuantizedMmaConfig {
            a: QuantValue::E4M3,
            b: QuantValue::E5M2,
            scales: ScaleDtype::UE8M0,
            block_k: 32,
            m: 16,
            n: 16,
            k: 32,
        }));
        let fp8_depth = 32;
        assert!(
            cdna3.iter().all(|config| config.k >= fp8_depth),
            "MI300's forms are 32 deep"
        );
    }
}
