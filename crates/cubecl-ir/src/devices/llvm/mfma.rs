//! Which MFMA forms there are, for the lowering to emit and a device's properties to offer.

use super::instruction::{
    BF16, E4M3, E5M2, F16, F32, I8, I32, INSTRUCTION_M, INSTRUCTION_N, TILE_DEPTHS,
};
use crate::{ElemType, amd::AmdMfma, features::MmaConfig};
use alloc::vec::Vec;

/// The depth of the 16-bit float forms and of CDNA2's integer one.
const SHALLOW_K: usize = 16;

/// The depth of the 8-bit forms from CDNA3 on.
const DEEP_K: usize = 32;

/// What one product of an FNUZ form reads its operands at: half each, so a quarter.
const FNUZ_PRODUCT_FACTOR: f32 = 4.0;

/// The MFMA instruction a tile's element types select.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MfmaForm {
    /// `f16` or `bf16` operands accumulating in `f32`, 16 deep.
    Half { ab: ElemType },
    /// Signed 8-bit operands accumulating in `i32`: 16 deep on CDNA2, 32 deep on CDNA3
    /// and CDNA4.
    Int8,
    /// 8-bit float operands, each side its own format, accumulating in `f32`, 32 deep.
    /// CDNA3 reads its bytes as FNUZ ([`CodeReading::Fnuz`]), CDNA4 as OCP, and CDNA2 has none.
    Fp8 { a: ElemType, b: ElemType },
}

/// How a matrix instruction reads the bytes of its 8-bit float operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodeReading {
    /// As the OCP formats cubecl holds, or the form reads no 8-bit floats.
    Ocp,
    /// As AMD's FNUZ formats: an exponent bias one higher, so a finite code reads as half its
    /// OCP value, and `0x80`, OCP's negative zero, as the one NaN. Only the quantized MMA, which
    /// clears negative zeros and folds the halving into its scales, emits such a form.
    Fnuz,
}

impl CodeReading {
    /// What one product reads at, against the OCP values of its operands, where it differs.
    pub fn product_factor(self) -> Option<f32> {
        match self {
            CodeReading::Ocp => None,
            CodeReading::Fnuz => Some(FNUZ_PRODUCT_FACTOR),
        }
    }
}

impl MfmaForm {
    /// The form multiplying `a` by `b` into `cd` on `generation`, where MFMA has one. MFMA
    /// accumulates in 32 bits only, its 8-bit integer forms take signed operands on both sides,
    /// and CDNA2 has no 8-bit float form.
    pub fn of(generation: AmdMfma, a: ElemType, b: ElemType, cd: ElemType) -> Option<Self> {
        match (a, b, cd) {
            (F16 | BF16, _, F32) if b == a => Some(MfmaForm::Half { ab: a }),
            (I8, I8, I32) => Some(MfmaForm::Int8),
            (E4M3 | E5M2, E4M3 | E5M2, F32) if generation != AmdMfma::Cdna2 => {
                Some(MfmaForm::Fp8 { a, b })
            }
            _ => None,
        }
    }

    /// How the form reads its 8-bit float bytes on `generation`.
    pub fn code_reading(&self, generation: AmdMfma) -> CodeReading {
        match (self, generation) {
            (MfmaForm::Fp8 { .. }, AmdMfma::Cdna2 | AmdMfma::Cdna3) => CodeReading::Fnuz,
            (MfmaForm::Fp8 { .. }, AmdMfma::Cdna4)
            | (MfmaForm::Half { .. } | MfmaForm::Int8, _) => CodeReading::Ocp,
        }
    }

    /// Every tile a plain MMA lowers to on `generation`: each form at a 16x16 output, one or two
    /// instructions deep. An FNUZ form is left to the quantized MMA, which corrects its reading.
    pub fn configs(generation: AmdMfma) -> Vec<MmaConfig> {
        [
            (F16, F16, F32),
            (BF16, BF16, F32),
            (I8, I8, I32),
            (E4M3, E4M3, F32),
            (E4M3, E5M2, F32),
            (E5M2, E4M3, F32),
            (E5M2, E5M2, F32),
        ]
        .into_iter()
        .filter_map(|(a, b, cd)| Some((a, b, cd, Self::of(generation, a, b, cd)?)))
        .filter(|(.., form)| form.code_reading(generation) == CodeReading::Ocp)
        .flat_map(|(a, b, cd, form)| {
            TILE_DEPTHS.map(|depth| MmaConfig {
                a_type: a,
                b_type: b,
                cd_type: cd,
                m: INSTRUCTION_M as u32,
                n: INSTRUCTION_N as u32,
                k: (depth * form.instruction_k(generation)) as u32,
            })
        })
        .collect()
    }

    /// How deep one instruction is.
    pub fn instruction_k(&self, generation: AmdMfma) -> usize {
        match (self, generation) {
            (MfmaForm::Half { .. }, _) | (MfmaForm::Int8, AmdMfma::Cdna2) => SHALLOW_K,
            (MfmaForm::Int8, AmdMfma::Cdna3 | AmdMfma::Cdna4) | (MfmaForm::Fp8 { .. }, _) => DEEP_K,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::devices::llvm::instruction::U8;

    #[test]
    fn mfma_accumulates_in_32_bits_from_matching_operands() {
        let cdna3 = AmdMfma::Cdna3;
        assert_eq!(
            MfmaForm::of(cdna3, F16, F16, F32),
            Some(MfmaForm::Half { ab: F16 })
        );
        assert_eq!(
            MfmaForm::of(cdna3, BF16, BF16, F32),
            Some(MfmaForm::Half { ab: BF16 })
        );
        assert_eq!(MfmaForm::of(cdna3, I8, I8, I32), Some(MfmaForm::Int8));
        assert_eq!(MfmaForm::of(cdna3, F16, F16, F16), None);
        assert_eq!(MfmaForm::of(cdna3, F16, BF16, F32), None);
        assert_eq!(
            MfmaForm::of(cdna3, U8, I8, I32),
            None,
            "MFMA has no unsigned form"
        );
    }

    /// CDNA2 has no 8-bit float form, CDNA3's read their bytes as FNUZ and are left out of the
    /// plain MMA.
    #[test]
    fn cdna3_reads_its_8_bit_floats_as_fnuz() {
        let fp8 = MfmaForm::of(AmdMfma::Cdna3, E4M3, E5M2, F32);
        assert_eq!(fp8, Some(MfmaForm::Fp8 { a: E4M3, b: E5M2 }));
        assert_eq!(
            fp8.map(|form| form.code_reading(AmdMfma::Cdna3)),
            Some(CodeReading::Fnuz)
        );
        assert!(
            MfmaForm::configs(AmdMfma::Cdna3)
                .iter()
                .all(|config| config.a_type != E4M3 && config.a_type != E5M2)
        );
        assert_eq!(MfmaForm::of(AmdMfma::Cdna2, E4M3, E4M3, F32), None);
        assert_eq!(
            MfmaForm::Int8.code_reading(AmdMfma::Cdna3),
            CodeReading::Ocp
        );
    }

    /// CDNA4 reads OCP's bytes, so its product takes no factor and every pair is a plain MMA.
    #[test]
    fn cdna4_reads_its_8_bit_floats_as_ocp() {
        let configs = MfmaForm::configs(AmdMfma::Cdna4);
        for (a, b) in [(E4M3, E4M3), (E4M3, E5M2), (E5M2, E4M3), (E5M2, E5M2)] {
            let form = MfmaForm::of(AmdMfma::Cdna4, a, b, F32).expect("CDNA4 has the form");
            let reading = form.code_reading(AmdMfma::Cdna4);
            assert_eq!(reading, CodeReading::Ocp);
            assert_eq!(reading.product_factor(), None);
            let depths: Vec<_> = configs
                .iter()
                .filter(|config| config.a_type == a && config.b_type == b)
                .map(|config| config.k as usize)
                .collect();
            assert_eq!(depths, [DEEP_K, 2 * DEEP_K]);
        }
    }

    #[test]
    fn cdna3_doubled_the_depth_of_its_integer_form() {
        assert_eq!(MfmaForm::Int8.instruction_k(AmdMfma::Cdna2), SHALLOW_K);
        assert_eq!(MfmaForm::Int8.instruction_k(AmdMfma::Cdna3), DEEP_K);
        assert_eq!(MfmaForm::Int8.instruction_k(AmdMfma::Cdna4), DEEP_K);
    }

    #[test]
    fn each_form_is_offered_one_and_two_instructions_deep() {
        let configs = MfmaForm::configs(AmdMfma::Cdna3);
        let forms = 3;
        assert_eq!(configs.len(), forms * TILE_DEPTHS.len());
        let depths = |ab| {
            configs
                .iter()
                .filter(|config| config.a_type == ab)
                .map(|config| config.k as usize)
                .collect::<Vec<_>>()
        };
        assert_eq!(depths(F16), [SHALLOW_K, 2 * SHALLOW_K]);
        assert_eq!(depths(I8), [DEEP_K, 2 * DEEP_K]);
        assert!(
            configs
                .iter()
                .all(|config| config.m == 16 && config.n == 16)
        );
    }
}
